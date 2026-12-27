import { describe, expect, test } from 'bun:test';
import {
  MIN_SQUAD_SIZE,
  advanceOffseason,
  deserializeSeasonState,
  getMarketRerollFee,
  getSortedStandings,
  rerollMarket,
  runTrialScrimmage,
  sellRosterPlayer,
  serializeSeasonState,
  settleWeekAndAdvance,
  signMarketPlayer,
  toggleFreezeMarketPlayer,
} from '../club/economy';
import {
  CAREER_GROWTH_MAX,
  ClubRng,
  GK_STAT_KEYS,
  HIGH_STAT_THRESHOLD,
  MAX_HIGH_STATS,
  MIN_CAREER_SPREAD,
  OUTFIELD_STAT_KEYS,
  PHASE1_SPECIES,
  STARTER_SHIRT_NUMBERS,
  TIER_CONFIG,
  USER_CLUB_ID,
  applyGrowthStat,
  canApplyGrowth,
  computeSaleValue,
  createStarterClub,
  generatePlayer,
  getPlayerStatSum,
  getPlayerStatValues,
  validatePlayerAsymmetry,
} from '../club/generator';
import {
  MIN_FITNESS_FLOOR,
  VENUE_FITNESS_COST,
  countAssistedGoalsBetween,
  getPairChemistryLevel,
  previewTrainingSession,
  runTrainingSession,
} from '../club/training';
import type { BrainSpeciesId, MatchEvent, Player, TrainingConfig } from '../engine/types';

describe('M3/M4 — Asymmetric Player Generator & Career Invariants', () => {
  test('Zero hexagon warriors across 200 generated players (all 4 tiers, Outfield & GK)', () => {
    const rng = new ClubRng(20261228);
    const seenSpecies = new Set<BrainSpeciesId>();
    const seenArchetypes = new Set<string>();

    for (let i = 0; i < 200; i++) {
      const tier = ((i % 4) + 1) as 1 | 2 | 3 | 4;
      const position = i % 5 === 0 ? 'GK' : 'OUTFIELD';
      const p = generatePlayer(rng, {
        id: `gen_${i}`,
        position,
        tier,
      });

      expect(/^[a-zA-Z0-9_-]+$/.test(p.id)).toBe(true);
      expect(getPlayerStatSum(p)).toBe(TIER_CONFIG[tier].budget);

      const vals = getPlayerStatValues(p);
      const minV = Math.min(...vals);
      const maxV = Math.max(...vals);
      expect(minV).toBeGreaterThanOrEqual(20);
      expect(maxV).toBeLessThanOrEqual(95);
      expect(minV).toBeLessThanOrEqual(TIER_CONFIG[tier].flawCeiling);
      expect(maxV).toBeGreaterThanOrEqual(TIER_CONFIG[tier].minPeak);
      expect(maxV - minV).toBeGreaterThanOrEqual(MIN_CAREER_SPREAD);
      expect(vals.filter((v) => v >= HIGH_STAT_THRESHOLD).length).toBeLessThanOrEqual(MAX_HIGH_STATS);

      const violations = validatePlayerAsymmetry(p);
      expect(violations).toEqual([]);

      seenSpecies.add(p.brainSpecies);
      seenArchetypes.add(p.archetypeTag);
    }

    for (const sp of PHASE1_SPECIES) {
      expect(seenSpecies.has(sp)).toBe(true);
    }
    expect(seenArchetypes.size).toBeGreaterThanOrEqual(8);
  });

  test('canApplyGrowth() invariant prevents erasing flaws or creating hexagon warriors even after max training', () => {
    const rng = new ClubRng(998877);
    for (let i = 0; i < 40; i++) {
      const tier = ((i % 4) + 1) as 1 | 2 | 3 | 4;
      let p: Player = generatePlayer(rng, {
        id: `grow_${i}`,
        position: i % 4 === 0 ? 'GK' : 'OUTFIELD',
        tier,
        age: 22,
      });
      const keys = p.position === 'GK' ? GK_STAT_KEYS : OUTFIELD_STAT_KEYS;

      // Repeatedly attempt maximum growth on every stat axis (trying to force hexagon warrior)
      for (let round = 0; round < 30; round++) {
        for (const k of keys) {
          const res = applyGrowthStat(p, k, 5);
          p = res.player;
        }
      }

      expect(p.careerGrowthUsed).toBeLessThanOrEqual(CAREER_GROWTH_MAX);
      expect(validatePlayerAsymmetry(p)).toEqual([]);

      // Verify negative/zero/invalid deltas rejected
      expect(canApplyGrowth(p, keys[0], 0)).toBe(false);
      expect(canApplyGrowth(p, keys[0], -2)).toBe(false);
      expect(canApplyGrowth(p, 'nonexistent_stat', 1)).toBe(false);
    }

    // Explicit flaw-ceiling & high-stat-count enforcement test
    const base = generatePlayer(new ClubRng(42), {
      id: 'flaw_test',
      position: 'OUTFIELD',
      tier: 1,
      age: 22,
    });
    if (base.position !== 'OUTFIELD') throw new Error('Expected outfield player');
    const flawedStats = {
      pace: 88,
      stamina: 82,
      agility: 60,
      control: 46,
      power: 22,
      accuracy: 42,
    };
    const rigged: Player = {
      ...base,
      stats: flawedStats,
      potentialCap: { pace: 95, stamina: 95, agility: 95, control: 95, power: 95, accuracy: 95 },
      initialBudget: 340,
      careerGrowthUsed: 0,
      careerDecline: 0,
    };
    // Already has 2 stats >= 80 (pace=88, stamina=82); raising agility to 80 must be rejected!
    expect(canApplyGrowth(rigged, 'agility', 20)).toBe(false);
    // Raising power past flawCeiling 42 must be rejected!
    expect(canApplyGrowth(rigged, 'power', 25)).toBe(false);
  });

  test('createStarterClub(seed) builds 晨星联 FC (8 players, mixed species) + 7 rivals + 14-round schedule', () => {
    const state = createStarterClub(2026);
    expect(state.clubName).toBe('晨星联 FC');
    expect(state.roster.length).toBe(8);
    expect(state.bench.length).toBe(3);

    const byName = (name: string) => state.roster.find((p) => p.name === name);
    expect(byName('陈守')?.position).toBe('GK');
    expect(byName('陈守')?.brainSpecies).toBe('rule_utility');
    expect(byName('赵铁')?.brainSpecies).toBe('sparse_growth_rnn');
    expect(byName('林羽')?.brainSpecies).toBe('cmaes_linear');
    expect(byName('周明')?.brainSpecies).toBe('cmaes_linear');
    expect(byName('陆远')?.brainSpecies).toBe('nca_local_field');
    expect(STARTER_SHIRT_NUMBERS['ms_lw_07']).toBe(7);
    expect(STARTER_SHIRT_NUMBERS['ms_st_09']).toBe(9);
    expect(STARTER_SHIRT_NUMBERS['ms_cm_08']).toBe(8);
    expect(STARTER_SHIRT_NUMBERS['ms_cb_04']).toBe(4);
    expect(STARTER_SHIRT_NUMBERS['ms_gk_01']).toBe(1);

    // 7 distinct AI rival clubs with required names & mixed formations/species
    expect(state.aiClubs.length).toBe(7);
    const rivalNames = new Set(state.aiClubs.map((c) => c.name));
    for (const expectedName of ['铁锤竞技', '蓝鲸联队', '星火城', '赤风体育', '灰狼竞技', '银翼俱乐部', '绿茵新星']) {
      expect(rivalNames.has(expectedName)).toBe(true);
    }
    const formations = new Set(state.aiClubs.map((c) => c.formation));
    expect(formations.size).toBe(4);

    // All players across starter + AI clubs pass asymmetry checks
    for (const p of state.roster) expect(validatePlayerAsymmetry(p)).toEqual([]);
    for (const c of state.aiClubs) {
      for (const p of c.roster) expect(validatePlayerAsymmetry(p)).toEqual([]);
    }

    // 8-team double round-robin = 14 rounds, 56 fixtures, each team plays 14 times
    expect(state.fixtures.length).toBe(56);
    const weeks = new Set(state.fixtures.map((f) => f.week));
    expect(weeks.size).toBe(14);
    const allIds = [USER_CLUB_ID, ...state.aiClubs.map((c) => c.teamId)];
    for (const id of allIds) {
      const playedCount = state.fixtures.filter((f) => f.homeTeamId === id || f.awayTeamId === id).length;
      expect(playedCount).toBe(14);
      const vsPairs = new Map<string, number>();
      for (const f of state.fixtures) {
        if (f.homeTeamId === id) vsPairs.set(f.awayTeamId, (vsPairs.get(f.awayTeamId) ?? 0) + 1);
        if (f.awayTeamId === id) vsPairs.set(f.homeTeamId, (vsPairs.get(f.homeTeamId) ?? 0) + 1);
      }
      for (const opp of allIds) {
        if (opp === id) continue;
        expect(vsPairs.get(opp)).toBe(2);
      }
    }
  });
});

describe('M3 — Three Training Venues, Preview & Fitness Toggle', () => {
  test('previewTrainingSession() is zero-slot and returns playable drill frames', () => {
    const state = createStarterClub(2026);
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };

    const preview = previewTrainingSession(
      state,
      { venue: 'pair_chemistry', playerAId: 'ms_lw_07', playerBId: 'ms_st_09' },
      cfg
    );
    expect(preview.eligibility.eligible).toBe(true);
    expect(preview.previewFrames.length).toBeGreaterThan(20);
    // Original state completely untouched
    expect(state.training.slotsLeft).toBe(2);
    expect(state.training.participantsThisWeek.length).toBe(0);
    expect(state.roster.find((p) => p.id === 'ms_lw_07')!.preMatchFitness).toBe(1.0);
  });

  test('All 3 venues execute cleanly with fitnessCostEnabled = true (cost, floor, slot & per-player guards)', () => {
    let state = createStarterClub(2026);
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };

    // 1. solo_drill (stat mode)
    const solo = runTrainingSession(
      state,
      {
        venue: 'solo_drill',
        drillId: 'd_solo_1',
        playerId: 'ms_lw_07',
        mode: 'stat',
        targetStats: ['pace', 'control'],
      },
      cfg
    );
    expect(solo.ok).toBe(true);
    expect(solo.frames.length).toBeGreaterThan(10);
    expect(solo.state.training.slotsLeft).toBe(1);
    expect(solo.state.training.participantsThisWeek.includes('ms_lw_07')).toBe(true);
    const lwAfter = solo.state.roster.find((p) => p.id === 'ms_lw_07')!;
    expect(Math.abs(lwAfter.preMatchFitness - (1.0 - VENUE_FITNESS_COST.solo_drill))).toBeLessThan(1e-4);
    expect(validatePlayerAsymmetry(lwAfter)).toEqual([]);

    // Same player cannot train twice in the same week
    const doublePlayer = runTrainingSession(
      solo.state,
      {
        venue: 'solo_drill',
        playerId: 'ms_lw_07',
        mode: 'style',
        styleAxis: 'verticality',
        styleDirection: 1,
      },
      cfg
    );
    expect(doublePlayer.ok).toBe(false);

    // Duplicate drillId cannot settle twice
    const replayDrill = runTrainingSession(
      solo.state,
      {
        venue: 'solo_drill',
        drillId: 'd_solo_1',
        playerId: 'ms_st_09',
        mode: 'stat',
      },
      cfg
    );
    expect(replayDrill.ok).toBe(false);

    // 2. pair_chemistry (2v2 + GK)
    const pair = runTrainingSession(
      solo.state,
      {
        venue: 'pair_chemistry',
        playerAId: 'ms_cm_08',
        playerBId: 'ms_st_09',
        nudgeTeamwork: true,
      },
      cfg
    );
    expect(pair.ok).toBe(true);
    expect(pair.frames.length).toBeGreaterThan(30);
    expect(pair.state.training.slotsLeft).toBe(0);
    expect(pair.summary?.chemistryLevelAfter).toBeGreaterThanOrEqual(1);
    expect(pair.summary?.chemistryLevelAfter).toBeLessThanOrEqual(5);
    const stAfterPair = pair.state.roster.find((p) => p.id === 'ms_st_09')!.preMatchFitness;
    expect(Math.abs(stAfterPair - (1.0 - VENUE_FITNESS_COST.pair_chemistry))).toBeLessThan(1e-4);

    // Club weekly slots exhausted -> blocked
    const thirdSlot = runTrainingSession(
      pair.state,
      {
        venue: 'team_scrimmage',
        playerIds: ['ms_gk_01', 'ms_cb_04', 'ms_mf_10', 'ms_fw_11', 'ms_lw_07'],
        formation: '2-2',
      },
      cfg
    );
    expect(thirdSlot.ok).toBe(false);

    // Fitness floor >= 0.60 guard
    const tiredState = createStarterClub(2026);
    const tiredIdx = tiredState.roster.findIndex((p) => p.id === 'ms_cb_04');
    tiredState.roster[tiredIdx] = { ...tiredState.roster[tiredIdx], preMatchFitness: 0.65 };
    const blockedTired = runTrainingSession(
      tiredState,
      {
        venue: 'solo_drill',
        playerId: 'ms_cb_04',
        mode: 'stat',
      },
      cfg
    );
    expect(blockedTired.ok).toBe(false);
    expect(MIN_FITNESS_FLOOR).toBe(0.60);

    // Team scrimmage increases formationMastery with diminishing return
    const scrim = runTrainingSession(
      createStarterClub(2026),
      {
        venue: 'team_scrimmage',
        playerIds: ['ms_gk_01', 'ms_cb_04', 'ms_lw_07', 'ms_cm_08', 'ms_st_09'],
        formation: '2-1-1',
      },
      cfg
    );
    expect(scrim.ok).toBe(true);
    expect(scrim.frames.length).toBeGreaterThan(20);
    const mBefore = state.formationMastery['2-1-1'];
    const mAfter = scrim.state.formationMastery['2-1-1'];
    expect(Math.abs(mAfter - (mBefore + 0.18 * (1 - mBefore)))).toBeLessThan(1e-4);
    state = scrim.state;
    const cbAfterScrim = state.roster.find((p) => p.id === 'ms_cb_04')!.preMatchFitness;
    expect(Math.abs(cbAfterScrim - (1.0 - VENUE_FITNESS_COST.team_scrimmage))).toBeLessThan(1e-4);
  });

  test('All 3 venues work cleanly with fitnessCostEnabled = false (no fitness deduction, slot & per-player guards active)', () => {
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: false };
    let state = createStarterClub(2026);
    // Even a player at 0.60 floor can train when fitnessCostEnabled = false!
    state.roster[0] = { ...state.roster[0], preMatchFitness: 0.60 };
    state.roster[1] = { ...state.roster[1], preMatchFitness: 0.60 };

    const soloStyle = runTrainingSession(
      state,
      {
        venue: 'solo_drill',
        playerId: 'ms_cb_04',
        mode: 'style',
        styleAxis: 'aggression',
        styleDirection: 1,
      },
      cfg
    );
    expect(soloStyle.ok).toBe(true);
    expect(soloStyle.summary?.fitnessCostApplied).toBe(0);
    expect(soloStyle.state.roster.find((p) => p.id === 'ms_cb_04')!.preMatchFitness).toBe(0.60);

    // GK cannot do style mode
    const gkStyle = runTrainingSession(
      soloStyle.state,
      {
        venue: 'solo_drill',
        playerId: 'ms_gk_01',
        mode: 'style',
        styleAxis: 'teamwork',
        styleDirection: 1,
      },
      cfg
    );
    expect(gkStyle.ok).toBe(false);

    // team_scrimmage consumes second slot with zero fitness deduction
    const scrim = runTrainingSession(
      soloStyle.state,
      {
        venue: 'team_scrimmage',
        playerIds: ['ms_gk_01', 'ms_mf_10', 'ms_fw_11', 'ms_lw_07', 'ms_st_09'],
        formation: '3-1',
      },
      cfg
    );
    expect(scrim.ok).toBe(true);
    expect(scrim.summary?.fitnessCostApplied).toBe(0);
    expect(scrim.state.roster.find((p) => p.id === 'ms_gk_01')!.preMatchFitness).toBe(0.60);
    expect(scrim.state.training.slotsLeft).toBe(0);

    // Per-player-per-week & slot guards still enforced when fitnessCostEnabled = false
    const extra = runTrainingSession(
      scrim.state,
      {
        venue: 'pair_chemistry',
        playerAId: 'ms_cm_08',
        playerBId: 'ms_lw_07',
      },
      cfg
    );
    expect(extra.ok).toBe(false);
  });

  test('Pure-outcome assisted-goal filter rejects broken sequences & maps chemistry levels Lv.1..5', () => {
    const cleanEvents: MatchEvent[] = [
      { tick: 100, activeTick: 100, type: 'PASS', team: 'HOME', actorId: 'A', targetId: 'B' },
      { tick: 210, activeTick: 210, type: 'GOAL', team: 'HOME', actorId: 'B', targetId: 'A' },
    ];
    expect(countAssistedGoalsBetween(cleanEvents, 'A', 'B')).toBe(1);
    expect(countAssistedGoalsBetween(cleanEvents, 'B', 'A')).toBe(1);

    const brokenEvents: MatchEvent[] = [
      { tick: 100, activeTick: 100, type: 'PASS', team: 'HOME', actorId: 'A', targetId: 'B' },
      { tick: 160, activeTick: 160, type: 'SAVE', team: 'AWAY', actorId: 'GK_AWAY' },
      { tick: 210, activeTick: 210, type: 'GOAL', team: 'HOME', actorId: 'B', targetId: 'A' },
    ];
    expect(countAssistedGoalsBetween(brokenEvents, 'A', 'B')).toBe(0);

    expect(getPairChemistryLevel(0.0)).toBe(1);
    expect(getPairChemistryLevel(0.21)).toBe(2);
    expect(getPairChemistryLevel(0.45)).toBe(3);
    expect(getPairChemistryLevel(0.65)).toBe(4);
    expect(getPairChemistryLevel(0.92)).toBe(5);
  });
});

describe('M4 — Transfer Market, Idempotent Settlement, Serialization & 5-Season Solvency', () => {
  test('Market reroll, freeze toggle, trial scrimmage, sign, sell & min-squad protection', () => {
    let state = createStarterClub(2026);
    expect(state.market.listings.length).toBeGreaterThanOrEqual(4);
    expect(state.market.listings.length).toBeLessThanOrEqual(6);

    // Freeze first listing
    const frozenId = state.market.listings[0].id;
    const fz = toggleFreezeMarketPlayer(state, frozenId);
    expect(fz.ok).toBe(true);
    expect(fz.state.market.frozenPlayerId).toBe(frozenId);
    state = fz.state;

    // Reroll preserves frozen player & increments fee
    const fee0 = getMarketRerollFee(state.market.rerollsUsed);
    const coinsBeforeReroll = state.coins;
    const rr = rerollMarket(state);
    expect(rr.ok).toBe(true);
    expect(rr.state.coins).toBe(coinsBeforeReroll - fee0);
    expect(rr.state.market.listings.some((p) => p.id === frozenId)).toBe(true);
    expect(getMarketRerollFee(rr.state.market.rerollsUsed)).toBe(fee0 + 50);
    state = rr.state;

    // Trial Scrimmage runs live scenario, returns frames & marks scouted WITHOUT mutating real fitness
    const trialTarget = state.market.listings[0];
    const fitnessBefore = state.roster.map((p) => p.preMatchFitness);
    const trial = runTrialScrimmage(state, trialTarget.id);
    expect(trial.ok).toBe(true);
    expect(trial.data!.frames.length).toBeGreaterThan(20);
    expect(trial.state.market.scoutedPlayerIds.includes(trialTarget.id)).toBe(true);
    expect(trial.state.roster.map((p) => p.preMatchFitness)).toEqual(fitnessBefore);
    state = trial.state;

    // Unfreeze toggle (free)
    const unfz = toggleFreezeMarketPlayer(state, frozenId);
    expect(unfz.ok).toBe(true);
    expect(unfz.state.market.frozenPlayerId).toBeNull();
    state = unfz.state;

    // Sign market player (increases weeklyWageLiability immediately)
    const wageBefore = state.weeklyWageLiability;
    const coinsBeforeSign = state.coins;
    const signedTarget = state.market.listings[0];
    const signRes = signMarketPlayer(state, signedTarget.id);
    expect(signRes.ok).toBe(true);
    expect(signRes.state.coins).toBe(coinsBeforeSign - signedTarget.contractValue);
    expect(signRes.state.weeklyWageLiability).toBe(wageBefore + signedTarget.weeklyWage);
    expect(signRes.state.roster.length).toBe(9);
    state = signRes.state;

    // Sell surplus player (~65% value, does NOT dodge current week's wage liability)
    const sellTarget = state.roster.find((p) => p.id === 'ms_fw_11')!;
    const wageBeforeSell = state.weeklyWageLiability;
    const coinsBeforeSell = state.coins;
    const sellRes = sellRosterPlayer(state, sellTarget.id);
    expect(sellRes.ok).toBe(true);
    expect(sellRes.data!.saleValue).toBe(Math.floor(sellTarget.contractValue * 0.65));
    expect(sellRes.state.coins).toBe(coinsBeforeSell + Math.floor(sellTarget.contractValue * 0.65));
    expect(sellRes.state.weeklyWageLiability).toBe(wageBeforeSell);
    state = sellRes.state;

    // Selling down to minimum squad: cannot drop below 5 or sell last GK
    while (state.roster.length > MIN_SQUAD_SIZE) {
      const candidate = state.roster.find((p) => {
        const gks = state.roster.filter((x) => x.position === 'GK').length;
        const ofs = state.roster.filter((x) => x.position === 'OUTFIELD').length;
        if (p.position === 'GK') return gks > 1;
        return ofs > 4;
      });
      if (!candidate) break;
      const r = sellRosterPlayer(state, candidate.id);
      expect(r.ok).toBe(true);
      state = r.state;
    }
    expect(state.roster.length).toBe(MIN_SQUAD_SIZE);
    const blockedSell = sellRosterPlayer(state, state.roster[0].id);
    expect(blockedSell.ok).toBe(false);
  });

  test('Idempotent settleWeekAndAdvance() & JSON serialize/deserialize round-trip', () => {
    const initial = createStarterClub(2026);
    const s1 = settleWeekAndAdvance(initial, { userGF: 3, userGA: 1 });
    expect(s1.alreadySettled).toBe(false);
    expect(s1.state.week).toBe(2);
    expect(s1.state.lastSettledWeekId).toBe('S1-W1');

    // Re-calling on original snapshot week 1 OR mutated copy with same weekId is a no-op
    const coinsAfter = s1.state.coins;
    const dupState = { ...s1.state, week: 1 };
    const s1Dup = settleWeekAndAdvance(dupState, { userGF: 5, userGA: 0 });
    expect(s1Dup.alreadySettled).toBe(true);
    expect(s1Dup.state.coins).toBe(coinsAfter);
    expect(s1Dup.state.settledWeeks.filter((w) => w === 'S1-W1').length).toBe(1);

    // JSON round-trip preserves everything cleanly
    const raw = serializeSeasonState(s1.state);
    const restored = deserializeSeasonState(raw);
    expect(restored.clubName).toBe(s1.state.clubName);
    expect(restored.coins).toBe(s1.state.coins);
    expect(restored.week).toBe(s1.state.week);
    expect(restored.settledWeeks).toEqual(s1.state.settledWeeks);
    expect(restored.roster.length).toBe(s1.state.roster.length);
  });

  test('5-Season worst-case solvency & mass-retirement stress test (zero soft-lock, always >=5 with >=1 GK)', () => {
    let state = createStarterClub(77777);
    // Start with deliberately tight cash and push squad near retirement to stress-test Academy Rescue
    state.coins = 50;

    let totalRescues = 0;
    let totalRetired = 0;
    let bailoutsSeen = 0;

    for (let season = 1; season <= 5; season++) {
      // Force mass aging/retirement stress every season by pushing veterans close to retirement
      state.roster = state.roster.map((p, idx) =>
        idx < 4 ? { ...p, age: p.retirementAge - 1 } : p
      );

      for (let week = 1; week <= 14; week++) {
        // Worst-case: lose every single match 0-5
        const settled = settleWeekAndAdvance(state, { userGF: 0, userGA: 5 });
        expect(settled.alreadySettled).toBe(false);
        state = settled.state;
        if (settled.summary?.bailoutTriggered) bailoutsSeen++;

        // Invariant: squad size >= 5 and >= 1 GK every single week
        expect(state.roster.length).toBeGreaterThanOrEqual(MIN_SQUAD_SIZE);
        expect(state.roster.filter((p) => p.position === 'GK').length).toBeGreaterThanOrEqual(1);
        expect(Number.isFinite(state.coins)).toBe(true);
      }

      expect(state.phase).toBe('OFFSEASON');
      const standings = getSortedStandings(state);
      expect(standings.length).toBe(8);
      for (const s of standings) expect(s.played).toBe(14);

      const off = advanceOffseason(state);
      state = off.state;
      totalRescues += off.summary.rescuedPlayers.length;
      totalRetired += off.summary.retiredPlayers.length;
      if (off.summary.bailoutTriggered) bailoutsSeen++;

      // Hard post-offseason invariants: zero negative cash soft-lock, >=5 players, >=1 GK
      expect(state.coins).toBeGreaterThanOrEqual(0);
      expect(state.roster.length).toBeGreaterThanOrEqual(MIN_SQUAD_SIZE);
      expect(state.roster.filter((p) => p.position === 'GK').length).toBeGreaterThanOrEqual(1);
      expect(state.fixtures.length).toBe(56);
      expect(state.week).toBe(1);
      expect(state.phase).toBe('PREPARATION');

      // Rescue players must be non-sellable (saleValue = 0)
      for (const r of off.summary.rescuedPlayers) {
        expect(r.academyRescue).toBe(true);
        expect(computeSaleValue(r)).toBe(0);
        const attemptSell = sellRosterPlayer(state, r.id);
        expect(attemptSell.ok).toBe(false);
      }
    }

    expect(state.season).toBe(6);
    expect(totalRetired).toBeGreaterThan(0);
    expect(totalRescues).toBeGreaterThan(0);
    expect(bailoutsSeen).toBeGreaterThanOrEqual(0);
  });

  test('Direct emergency bailout triggers cleanly when club is insolvent at minimum squad size', () => {
    let state = createStarterClub(4242);
    // Sell down to minimum 5 players
    while (state.roster.length > MIN_SQUAD_SIZE) {
      const candidate = state.roster.find((p) => {
        const gks = state.roster.filter((x) => x.position === 'GK').length;
        const ofs = state.roster.filter((x) => x.position === 'OUTFIELD').length;
        return p.position === 'GK' ? gks > 1 : ofs > 4;
      });
      if (!candidate) break;
      state = sellRosterPlayer(state, candidate.id).state;
    }
    state.coins = 0;
    state.weeklyWageLiability = 1500; // exceeds sponsor+loss income
    const res = settleWeekAndAdvance(state, { userGF: 0, userGA: 4 });
    expect(res.summary?.bailoutTriggered).toBe(true);
    expect(res.state.coins).toBe(0);
    expect(res.state.bailoutsUsedThisSeason).toBe(1);
    expect(res.state.roster.length).toBe(MIN_SQUAD_SIZE);
  });
});
