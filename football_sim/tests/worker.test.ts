import { describe, expect, test } from 'bun:test';
import { Database } from 'bun:sqlite';
import { createStarterClub, getPlayerStatSum } from '../club/generator';
import { runScenario } from '../engine/simulator';
import type { LinearBrainWeights, Player } from '../engine/types';
import weightsBundle from '../training/weights_default.json';
import type { CfDurableObjectState, CfSqlStorage, CfSqlStorageCursor } from '../worker/cf_types';
import {
  LeagueLadderDO,
  MAX_STAT_SUM,
  computeEloUpdate,
  sanitizeAndValidateSnapshot,
} from '../worker/league_do';
import {
  type ChallengeResponse,
  type LadderClubSnapshot,
  type StandingsResponse,
  type SyncClubResponse,
  buildLadderMatchScenario,
} from '../worker/protocol';

const DEFAULT_LINEAR_WEIGHTS: LinearBrainWeights = (
  weightsBundle as { weights: LinearBrainWeights }
).weights;

/**
 * Minimal in-memory `bun:sqlite` adapter implementing Cloudflare DO `SqlStorage.exec`.
 */
function createInMemoryDoState(): { state: CfDurableObjectState; db: Database } {
  const db = new Database(':memory:');
  const sql: CfSqlStorage = {
    exec<T = Record<string, unknown>>(query: string, ...bindings: unknown[]): CfSqlStorageCursor<T> {
      const trimmed = query.trim().toUpperCase();
      if (trimmed.startsWith('SELECT')) {
        const rows = db.query<T>(query).all(...bindings);
        return {
          toArray: () => rows,
          one: () => rows[0],
        };
      }
      if (bindings.length > 0) {
        db.prepare(query).run(...bindings);
      } else {
        db.exec(query);
      }
      return {
        toArray: () => [],
      };
    },
  };

  const state: CfDurableObjectState = {
    id: { toString: () => 'test-global-ladder-v1' },
    storage: { sql },
    async blockConcurrencyWhile<T>(fn: () => Promise<T>): Promise<T> {
      return fn();
    },
  };
  return { state, db };
}

function makeSnapshotFromStarter(seed: number, clubId: string, clubName?: string): LadderClubSnapshot {
  const club = createStarterClub(seed);
  const lineupIds = Object.values(club.activeTactics.lineup);
  const starters: Player[] = [];
  for (const id of lineupIds) {
    const p = club.roster.find((r) => r.id === id);
    if (p) starters.push(p);
  }
  return {
    clubId,
    clubName: clubName ?? club.clubName,
    clubMonogram: club.clubMonogram,
    formation: club.activeTactics.formation,
    mentality: club.defaultMentality,
    starters,
    pairChemistry: club.pairChemistry,
    formationMastery: club.formationMastery,
  };
}

describe('Worker & LeagueLadderDO — Global Async Ladder', () => {
  test('Auto-seeds 8 distinct NPC ladder clubs across all 4 AI schools (1120..1280 Elo)', async () => {
    const { state, db } = createInMemoryDoState();
    const ladder = new LeagueLadderDO(state);

    const resp = await ladder.fetch(new Request('https://football.oldcai.com/api/ladder/standings'));
    expect(resp.status).toBe(200);
    const data = (await resp.json()) as StandingsResponse;

    expect(data.ok).toBe(true);
    expect(data.clubs.length).toBe(8);
    expect(data.totalHumanClubs).toBe(0);
    expect(data.totalMatches).toBe(0);
    expect(data.clubs[0].elo).toBe(1280);
    expect(data.clubs[data.clubs.length - 1].elo).toBe(1120);

    const uniqueNames = new Set(data.clubs.map((c) => c.clubName));
    expect(uniqueNames.size).toBe(8);
    expect(data.speciesLeaderboard.length).toBe(4);
    db.close();
  });

  test('Anti-cheat validation clamps stats [20..95], caps total stat sum <= 428, clamps playstyle/skills/chem, and requires 1 GK + 4 OF', () => {
    const raw = makeSnapshotFromStarter(701, 'club_hack_test', '   超长外挂测试俱乐部名称超过十六个字符   ');
    // Inflate stats beyond legal caps (6x 99 = 594 >> 428)
    const hackedStarters = raw.starters.map((p) => {
      if (p.position === 'GK') {
        return {
          ...p,
          stats: { reflex: 120, positioning: 110, rush: 99, distribution: 99, physical: 99, stamina: 99 },
          skills: { dribbleBeat: 5.0, wallPass: -2.0 },
        };
      }
      return {
        ...p,
        stats: { pace: 150, stamina: 120, agility: 100, control: 100, power: 100, accuracy: 100 },
        style: { verticality: 9, teamwork: -9, aggression: 3, forwardRuns: -4 },
        skills: { dribbleBeat: 99, wallPass: -5 },
      };
    });
    // Also swap GK out of index 0 to test canonical reordering
    const swapped = [hackedStarters[1], hackedStarters[0], hackedStarters[2], hackedStarters[3], hackedStarters[4]];
    const res = sanitizeAndValidateSnapshot({
      ...raw,
      starters: swapped,
      pairChemistry: { 'a|b': 5.5, 'c|d': -3.0 },
    });

    expect(res.ok).toBe(true);
    if (!res.ok) return;

    expect(res.snapshot.clubName.length).toBeLessThanOrEqual(16);
    expect(res.snapshot.starters[0].position).toBe('GK');
    for (const p of res.snapshot.starters) {
      expect(getPlayerStatSum(p)).toBeLessThanOrEqual(MAX_STAT_SUM);
      expect(p.skills!.dribbleBeat).toBeGreaterThanOrEqual(0);
      expect(p.skills!.dribbleBeat).toBeLessThanOrEqual(1);
      expect(p.skills!.wallPass).toBeGreaterThanOrEqual(0);
      expect(p.skills!.wallPass).toBeLessThanOrEqual(1);
      for (const v of Object.values(p.stats)) {
        expect(v).toBeGreaterThanOrEqual(20);
        expect(v).toBeLessThanOrEqual(95);
      }
      if (p.position === 'OUTFIELD') {
        for (const s of Object.values(p.style)) {
          expect(s).toBeGreaterThanOrEqual(-1);
          expect(s).toBeLessThanOrEqual(1);
        }
      }
    }
    expect(res.snapshot.pairChemistry['a|b']).toBe(1);
    expect(res.snapshot.pairChemistry['c|d']).toBe(0);

    // Reject 0 GK roster
    const badNoGk = sanitizeAndValidateSnapshot({
      ...raw,
      starters: [raw.starters[1], raw.starters[2], raw.starters[3], raw.starters[4], raw.starters[4]],
    });
    expect(badNoGk.ok).toBe(false);
  });

  test('Elo calculation is zero-sum and monotonic by match result', () => {
    const win = computeEloUpdate(1200, 1200, 3, 1);
    const draw = computeEloUpdate(1200, 1200, 2, 2);
    const loss = computeEloUpdate(1200, 1200, 0, 2);
    expect(win.homeDelta).toBe(14);
    expect(win.awayDelta).toBe(-14);
    expect(draw.homeDelta).toBe(0);
    expect(loss.homeDelta).toBe(-14);

    // Beating a higher-Elo opponent yields more points than beating a lower-Elo opponent
    const upset = computeEloUpdate(1100, 1300, 1, 0);
    const fav = computeEloUpdate(1300, 1100, 1, 0);
    expect(upset.homeDelta).toBeGreaterThan(fav.homeDelta);
  });

  test('clubSecret ownership prevents unauthorized updates, challenges, and bot hijacking', async () => {
    const { state, db } = createInMemoryDoState();
    const ladder = new LeagueLadderDO(state);
    const snap = makeSnapshotFromStarter(801, 'human_club_alpha', '星尘飞翼 FC');

    // First registration succeeds
    const r1 = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/sync', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ clubSecret: 'secret-alpha-1234', snapshot: snap }),
      })
    );
    expect(r1.status).toBe(200);
    const d1 = (await r1.json()) as SyncClubResponse;
    expect(d1.ok).toBe(true);
    expect(d1.club.clubId).toBe('human_club_alpha');
    expect(d1.totalClubs).toBe(9);

    // Same secret can update club name
    const r2 = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/sync', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          clubSecret: 'secret-alpha-1234',
          snapshot: { ...snap, clubName: '星尘飞翼联' },
        }),
      })
    );
    expect(r2.status).toBe(200);
    const d2 = (await r2.json()) as SyncClubResponse;
    expect(d2.club.clubName).toBe('星尘飞翼联');

    // Wrong secret is rejected with 403 on sync AND challenge
    const rBadSync = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/sync', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ clubSecret: 'wrong-secret-9999', snapshot: snap }),
      })
    );
    expect(rBadSync.status).toBe(403);

    const rBadChal = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/challenge', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          challengerClubId: 'human_club_alpha',
          clubSecret: 'wrong-secret-9999',
        }),
      })
    );
    expect(rBadChal.status).toBe(403);

    // Cannot overwrite an official NPC bot club
    const rBotHijack = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/sync', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          clubSecret: 'secret-alpha-1234',
          snapshot: { ...snap, clubId: 'bot_xinghe_rnn' },
        }),
      })
    );
    expect(rBotHijack.status).toBe(403);
    db.close();
  });

  test('100% bit-for-bit server-vs-client replay parity on /api/ladder/challenge (stamina ON & OFF)', async () => {
    const { state, db } = createInMemoryDoState();
    const ladder = new LeagueLadderDO(state);

    const clubA = makeSnapshotFromStarter(901, 'human_parity_a', '极光联队');
    const clubB = makeSnapshotFromStarter(902, 'human_parity_b', '苍穹竞技');

    // Sync clubB first so clubA can challenge both human & bot clubs (including identical local player IDs!)
    const syncB = await ladder.fetch(
      new Request('https://football.oldcai.com/api/ladder/sync', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ clubSecret: 'secret-b-9999', snapshot: clubB }),
      })
    );
    expect(syncB.status).toBe(200);

    const configs = [
      { opponentClubId: 'human_parity_b', staminaEnabled: true },
      { opponentClubId: 'bot_xinghe_rnn', staminaEnabled: false },
      { opponentClubId: undefined, staminaEnabled: true },
    ];

    for (const cfg of configs) {
      const resp = await ladder.fetch(
        new Request('https://football.oldcai.com/api/ladder/challenge', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            challengerClubId: 'human_parity_a',
            clubSecret: 'secret-a-8888',
            opponentClubId: cfg.opponentClubId,
            staminaEnabled: cfg.staminaEnabled,
            snapshot: clubA, // auto-sync before match!
          }),
        })
      );
      expect(resp.status).toBe(200);
      const data = (await resp.json()) as ChallengeResponse;
      expect(data.ok).toBe(true);
      expect(data.staminaEnabled).toBe(cfg.staminaEnabled);
      expect(data.eloAfter).toBe(data.eloBefore + data.eloDelta);

      // Independent client-side 60Hz replay from returned { matchSeed, homeSnapshot, awaySnapshot }
      const clientScenario = buildLadderMatchScenario(
        data.homeSnapshot,
        data.awaySnapshot,
        data.staminaEnabled,
        false
      );
      const clientRes = runScenario(
        clientScenario,
        data.match.matchSeed,
        { cmaesLinearWeights: DEFAULT_LINEAR_WEIGHTS },
        false
      );

      let clientHomeShots = 0;
      let clientAwayShots = 0;
      for (const p of clientRes.finalState.players) {
        if (p.team === 'HOME') clientHomeShots += p.shots;
        else clientAwayShots += p.shots;
      }

      expect(clientRes.homeScore).toBe(data.authoritative.homeScore);
      expect(clientRes.awayScore).toBe(data.authoritative.awayScore);
      expect(clientHomeShots).toBe(data.authoritative.homeShots);
      expect(clientAwayShots).toBe(data.authoritative.awayShots);
      expect(clientRes.diagnostics.nanDetected).toBe(false);
      expect(clientRes.diagnostics.deadlockDetected).toBe(false);
    }

    // Confirm standings & species_stats & recentMatches persisted cleanly
    const stResp = await ladder.fetch(new Request('https://football.oldcai.com/api/ladder/standings'));
    const standings = (await stResp.json()) as StandingsResponse;
    expect(standings.totalMatches).toBe(3);
    expect(standings.totalHumanClubs).toBe(2);
    expect(standings.recentMatches.length).toBe(3);
    const totalSpeciesMatches = standings.speciesLeaderboard.reduce((acc, s) => acc + s.matches, 0);
    expect(totalSpeciesMatches).toBeGreaterThanOrEqual(6);
    db.close();
  });
});
