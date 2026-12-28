import { describe, expect, test } from 'bun:test';
import {
  MIN_SQUAD_SIZE,
  advanceOffseason,
  deserializeSeasonState,
  dismissClubRenamePrompt,
  getMarketRerollFee,
  getRivalMentality,
  getSortedStandings,
  renameUserClub,
  rerollMarket,
  runTrialScrimmage,
  sellRosterPlayer,
  serializeSeasonState,
  setDefaultFormation,
  setDefaultMentality,
  settleWeekAndAdvance,
  shouldPromptClubRename,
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
  generateEntropySeed,
  generatePlayer,
  getDefaultSkillsForPlayer,
  getPlayerStatSum,
  getPlayerStatValues,
  getSkillLevel,
  validatePlayerAsymmetry,
} from '../club/generator';
import {
  MIN_FITNESS_FLOOR,
  VENUE_FITNESS_COST,
  ZONE_CAPS,
  applyTacticsRecommendedTraining,
  assignStartersToTeamZone,
  countAssistedGoalsBetween,
  ensureZoneOrder,
  evaluateDailyTrainingPlan,
  getPairChemistryLevel,
  getPlayersInTrainingZone,
  getTacticsTrainingRecommendation,
  movePlayerToTrainingZone,
  previewTrainingSession,
  reconcileTrainingPlanForNextWeek,
  runDailyTrainingPlan,
  runTrainingSession,
  setPairNudgeTeamwork,
  setSoloPlayerFocus,
  setTeamTrainingFormation,
} from '../club/training';
import {
  type BrainSpeciesId,
  type MatchEvent,
  type Player,
  type TrainingConfig,
  getPairChem,
} from '../engine/types';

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

  test('createStarterClub(seed) builds 8-player mixed-species squad + 7 distinct rivals + unique names + 14-round schedule', () => {
    const state = createStarterClub(2026);
    expect(state.clubName.length).toBeGreaterThanOrEqual(2);
    expect(state.clubMonogram.length).toBe(2);
    expect(state.clubRenamed).toBe(false);
    expect(state.renamePromptDismissed).toBe(false);
    expect(state.matchesCompleted).toBe(0);
    expect(state.roster.length).toBe(8);
    expect(state.bench.length).toBe(3);

    const byId = (id: string) => state.roster.find((p) => p.id === id);
    expect(byId('ms_gk_01')?.position).toBe('GK');
    expect(byId('ms_gk_01')?.brainSpecies).toBe('rule_utility');
    expect(byId('ms_cb_04')?.brainSpecies).toBe('sparse_growth_rnn');
    expect(byId('ms_lw_07')?.brainSpecies).toBe('cmaes_linear');
    expect(byId('ms_cm_08')?.brainSpecies).toBe('cmaes_linear');
    expect(byId('ms_st_09')?.brainSpecies).toBe('nca_local_field');
    expect(STARTER_SHIRT_NUMBERS['ms_lw_07']).toBe(7);
    expect(STARTER_SHIRT_NUMBERS['ms_st_09']).toBe(9);
    expect(STARTER_SHIRT_NUMBERS['ms_cm_08']).toBe(8);
    expect(STARTER_SHIRT_NUMBERS['ms_cb_04']).toBe(4);
    expect(STARTER_SHIRT_NUMBERS['ms_gk_01']).toBe(1);

    // 7 distinct AI rival clubs with 8 unique club names & mixed formations/species
    expect(state.aiClubs.length).toBe(7);
    const allClubNames = new Set([state.clubName, ...state.aiClubs.map((c) => c.name)]);
    expect(allClubNames.size).toBe(8);
    const formations = new Set(state.aiClubs.map((c) => c.formation));
    expect(formations.size).toBe(4);

    // Zero duplicate player names across all 8 league clubs + initial market
    const allPlayerNames = [
      ...state.roster.map((p) => p.name),
      ...state.aiClubs.flatMap((c) => c.roster.map((p) => p.name)),
      ...state.market.listings.map((p) => p.name),
    ];
    expect(new Set(allPlayerNames).size).toBe(allPlayerNames.length);

    // Determinism on explicit seed vs distinct names on different seeds
    const sameSeed = createStarterClub(2026);
    expect(sameSeed.clubName).toBe(state.clubName);
    expect(sameSeed.roster.map((p) => p.name)).toEqual(state.roster.map((p) => p.name));

    const otherSeed = createStarterClub(900123);
    expect(otherSeed.clubName === state.clubName && otherSeed.roster[0].name === state.roster[0].name).toBe(false);
    const sA = generateEntropySeed();
    const sB = generateEntropySeed();
    expect(typeof sA).toBe('number');
    expect(sA).toBeGreaterThan(0);
    expect(sB).toBeGreaterThan(0);
    expect(createStarterClub(sA).roster.map((p) => p.name).join(',')).not.toBe(
      createStarterClub(sB).roster.map((p) => p.name).join(',')
    );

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

describe('M3+ — Persistent Spatial Drag-and-Drop DailyTrainingPlan', () => {
  test('Default trainingPlan assigns #7+#9 to pair, #8 to solo, others to rest', () => {
    const state = createStarterClub(2026);
    expect(state.trainingPlan.inheritedFromWeek).toBeNull();
    expect(state.trainingPlan.assignments['ms_lw_07']).toBe('pair');
    expect(state.trainingPlan.assignments['ms_st_09']).toBe('pair');
    expect(state.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(state.trainingPlan.soloFocus['ms_cm_08']?.mode).toBe('stat');
    expect(getPlayersInTrainingZone(state, 'pair').length).toBe(2);
    expect(getPlayersInTrainingZone(state, 'solo').length).toBe(1);
    expect(getPlayersInTrainingZone(state, 'team').length).toBe(0);
    expect(getPlayersInTrainingZone(state, 'rest').length).toBe(5);
    // Every roster player belongs to exactly one zone
    expect(Object.keys(state.trainingPlan.assignments).length).toBe(state.roster.length);
  });

  test('movePlayerToTrainingZone keeps zone order without eviction, allows low-fitness & evaluates queue status', () => {
    let state = createStarterClub(2026);
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };

    // GK rejected in pair
    const gkPair = movePlayerToTrainingZone(state, 'ms_gk_01', 'pair', cfg);
    expect(gkPair.ok).toBe(false);
    expect(gkPair.reason).toBe('双人配合场仅限外场球员');

    // Moving a 3rd outfielder into 'pair' (cap 2) KEEPS all 3 in 'pair' (NO eviction!)
    expect(ZONE_CAPS.pair).toBe(2);
    const queuePair = movePlayerToTrainingZone(state, 'ms_mf_10', 'pair', cfg);
    expect(queuePair.ok).toBe(true);
    expect(getPlayersInTrainingZone(queuePair.state, 'pair').length).toBe(3);
    const pairEval = evaluateDailyTrainingPlan(queuePair.state, cfg);
    expect(pairEval.playerStatus['ms_lw_07']).toBe('ACTIVE');
    expect(pairEval.playerStatus['ms_st_09']).toBe('ACTIVE');
    expect(pairEval.playerStatus['ms_mf_10']).toBe('OVER_CAP');
    state = queuePair.state;

    // Putting 2 GKs in 'team' keeps BOTH without eviction; 2nd GK is OVER_CAP
    const teamGk1 = movePlayerToTrainingZone(state, 'ms_gk_01', 'team', cfg);
    expect(teamGk1.ok).toBe(true);
    const teamGk2 = movePlayerToTrainingZone(teamGk1.state, 'ms_gk_12', 'team', cfg);
    expect(teamGk2.ok).toBe(true);
    expect(getPlayersInTrainingZone(teamGk2.state, 'team').length).toBe(2);
    const teamEval = evaluateDailyTrainingPlan(teamGk2.state, cfg);
    expect(teamEval.playerStatus['ms_gk_01']).toBe('WAITING_PARTNER');
    expect(teamEval.playerStatus['ms_gk_12']).toBe('OVER_CAP');
    state = teamGk2.state;

    // Low-fitness player CAN be dragged into 'solo' (never rejected!), marked LOW_FITNESS
    const tired = {
      ...state,
      roster: state.roster.map((p) => (p.id === 'ms_cb_04' ? { ...p, preMatchFitness: 0.65 } : p)),
    };
    const movedTired = movePlayerToTrainingZone(tired, 'ms_cb_04', 'solo', cfg);
    expect(movedTired.ok).toBe(true);
    expect(movedTired.state.trainingPlan.assignments['ms_cb_04']).toBe('solo');
    expect(evaluateDailyTrainingPlan(movedTired.state, cfg).playerStatus['ms_cb_04']).toBe('LOW_FITNESS');

    // assignStartersToTeamZone puts starting 5 into team (including low-fitness starters!)
    const starters = assignStartersToTeamZone(state, cfg);
    expect(starters.ok).toBe(true);
    expect(getPlayersInTrainingZone(starters.state, 'team').length).toBe(5);
    expect(starters.skippedLowFitness.length).toBe(0);

    // Manual soloFocus & formation helpers clear inheritedFromWeek
    const inherited = {
      ...starters.state,
      trainingPlan: { ...starters.state.trainingPlan, inheritedFromWeek: 1 },
    };
    const focused = setSoloPlayerFocus(inherited, 'ms_cm_08', {
      mode: 'style',
      styleAxis: 'verticality',
      styleDirection: 1,
    });
    expect(focused.ok).toBe(true);
    expect(focused.state.trainingPlan.inheritedFromWeek).toBeNull();
    expect(setTeamTrainingFormation(inherited, '2-2').trainingPlan.inheritedFromWeek).toBeNull();
    expect(setPairNudgeTeamwork(inherited, true).trainingPlan.inheritedFromWeek).toBeNull();
    // GK style focus rejected
    expect(
      setSoloPlayerFocus(inherited, 'ms_gk_01', { mode: 'style', styleAxis: 'teamwork', styleDirection: 1 }).ok
    ).toBe(false);
  });

  test('3-player solo queue, LOW_FITNESS auto-rest-in-place, WAITING_PARTNER pair, and auto-resume next round', () => {
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };
    let state = createStarterClub(2026);

    // Put 3 fit players in 'solo' (cap 2): #1=ms_cm_08, #2=ms_mf_10, #3=ms_fw_11
    state = movePlayerToTrainingZone(state, 'ms_mf_10', 'solo', cfg).state;
    state = movePlayerToTrainingZone(state, 'ms_fw_11', 'solo', cfg).state;
    expect(ensureZoneOrder(state).solo).toEqual(['ms_cm_08', 'ms_mf_10', 'ms_fw_11']);

    const evalAllFit = evaluateDailyTrainingPlan(state, cfg);
    expect(evalAllFit.playerStatus['ms_cm_08']).toBe('ACTIVE');
    expect(evalAllFit.playerStatus['ms_mf_10']).toBe('ACTIVE');
    expect(evalAllFit.playerStatus['ms_fw_11']).toBe('OVER_CAP');

    // Make #1 (ms_cm_08) low-fitness -> #2 and #3 AUTOMATICALLY become the 2 ACTIVE trainees!
    // Also make ms_lw_07 low-fitness in 'pair' -> ms_st_09 becomes WAITING_PARTNER!
    state = {
      ...state,
      roster: state.roster.map((p) => {
        if (p.id === 'ms_cm_08') return { ...p, preMatchFitness: 0.62 };
        if (p.id === 'ms_lw_07') return { ...p, preMatchFitness: 0.62 };
        return p;
      }),
    };
    const evalSub = evaluateDailyTrainingPlan(state, cfg);
    expect(evalSub.playerStatus['ms_cm_08']).toBe('LOW_FITNESS');
    expect(evalSub.playerStatus['ms_mf_10']).toBe('ACTIVE');
    expect(evalSub.playerStatus['ms_fw_11']).toBe('ACTIVE');
    expect(evalSub.playerStatus['ms_lw_07']).toBe('LOW_FITNESS');
    expect(evalSub.playerStatus['ms_st_09']).toBe('WAITING_PARTNER');

    // Run daily plan: #1 (cm_08), lw_07, st_09 stay IN THEIR ZONES and recover +12% (0.62 -> 0.74)!
    const exec = runDailyTrainingPlan(state, cfg);
    expect(exec.ok).toBe(true);
    expect(exec.state.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(exec.state.trainingPlan.assignments['ms_lw_07']).toBe('pair');
    expect(exec.state.trainingPlan.assignments['ms_st_09']).toBe('pair');
    const cmAfter = exec.state.roster.find((p) => p.id === 'ms_cm_08')!;
    const lwAfter = exec.state.roster.find((p) => p.id === 'ms_lw_07')!;
    expect(Math.abs(cmAfter.preMatchFitness - 0.74)).toBeLessThan(1e-4);
    expect(Math.abs(lwAfter.preMatchFitness - 0.74)).toBeLessThan(1e-4);

    // Next round: BOTH automatically resume ACTIVE in their exact zones with ZERO user interaction!
    const nextEval = evaluateDailyTrainingPlan(exec.state, cfg);
    expect(nextEval.playerStatus['ms_cm_08']).toBe('ACTIVE');
    expect(nextEval.playerStatus['ms_mf_10']).toBe('ACTIVE');
    expect(nextEval.playerStatus['ms_fw_11']).toBe('OVER_CAP');
    expect(nextEval.playerStatus['ms_lw_07']).toBe('ACTIVE');
    expect(nextEval.playerStatus['ms_st_09']).toBe('ACTIVE');
  });

  test('runDailyTrainingPlan runs all zones atomically, is idempotent, and Day 2 inherits + auto-rests low fitness', () => {
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };
    let state = createStarterClub(2026);
    // Assign partial team (2 outfielders) to verify auto-padding up to 5 alongside default pair + solo!
    state = movePlayerToTrainingZone(state, 'ms_cb_04', 'team', cfg).state;
    state = movePlayerToTrainingZone(state, 'ms_mf_10', 'team', cfg).state;
    // Lower a rested player to test recovery without double-recovery during settleWeekAndAdvance
    state = {
      ...state,
      roster: state.roster.map((p) => (p.id === 'ms_fw_11' ? { ...p, preMatchFitness: 0.75 } : p)),
    };

    const mBefore = state.formationMastery[state.trainingPlan.teamFormation];
    const exec1 = runDailyTrainingPlan(state, cfg);
    expect(exec1.ok).toBe(true);
    expect(exec1.alreadyExecuted).toBe(false);
    expect(exec1.pairPreviewFrames.length).toBeGreaterThan(20);
    expect(exec1.teamPreviewFrames.length).toBeGreaterThan(20);
    expect(exec1.soloPreviewFrames['ms_cm_08']?.length).toBeGreaterThan(10);
    expect(exec1.state.trainingSettledWeek).toBe(1);
    expect(exec1.state.lastTrainingReport).not.toBeNull();
    expect(exec1.state.formationMastery[state.trainingPlan.teamFormation]).toBeGreaterThan(mBefore);

    // Rested player recovered +0.12 exactly once (0.75 -> 0.87)
    const fwAfterDaily = exec1.state.roster.find((p) => p.id === 'ms_fw_11')!;
    expect(Math.abs(fwAfterDaily.preMatchFitness - 0.87)).toBeLessThan(1e-4);

    // Assignments preserved intact (NOT wiped!)
    expect(exec1.state.trainingPlan.assignments['ms_lw_07']).toBe('pair');
    expect(exec1.state.trainingPlan.assignments['ms_st_09']).toBe('pair');
    expect(exec1.state.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(exec1.state.trainingPlan.assignments['ms_cb_04']).toBe('team');

    // Second call on same week is idempotent (no double deductions or double mastery!)
    const masteryAfter1 = exec1.state.formationMastery[state.trainingPlan.teamFormation];
    const exec2 = runDailyTrainingPlan(exec1.state, cfg);
    expect(exec2.alreadyExecuted).toBe(true);
    expect(exec2.state.formationMastery[state.trainingPlan.teamFormation]).toBe(masteryAfter1);

    // Force one active player (ms_cm_08) below fitness threshold to test Day 2 auto-rest
    const beforeAdvance = {
      ...exec1.state,
      roster: exec1.state.roster.map((p) => (p.id === 'ms_cm_08' ? { ...p, preMatchFitness: 0.62 } : p)),
    };
    const settled = settleWeekAndAdvance(beforeAdvance, { userGF: 2, userGA: 1 }, cfg);
    expect(settled.state.week).toBe(2);
    expect(settled.state.trainingSettledWeek).toBeNull();
    // Day 2 automatically inherits Day 1 assignments!
    expect(settled.state.trainingPlan.inheritedFromWeek).toBe(1);
    expect(settled.state.trainingPlan.assignments['ms_lw_07']).toBe('pair');
    expect(settled.state.trainingPlan.assignments['ms_st_09']).toBe('pair');
    expect(settled.state.trainingPlan.assignments['ms_cb_04']).toBe('team');
    // ms_cm_08 stays parked in 'solo' (NOT evicted!) with informational autoRestedNotes
    const cmName = exec1.state.roster.find((p) => p.id === 'ms_cm_08')!.name;
    expect(settled.state.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(evaluateDailyTrainingPlan(settled.state, cfg).playerStatus['ms_cm_08']).toBe('LOW_FITNESS');
    expect(settled.state.trainingPlan.autoRestedNotes.length).toBe(1);
    expect(settled.state.trainingPlan.autoRestedNotes[0].includes(cmName)).toBe(true);
    // Rested ms_fw_11 did NOT double-recover during settleWeekAndAdvance (stays 0.87!)
    const fwAfterSettle = settled.state.roster.find((p) => p.id === 'ms_fw_11')!;
    expect(Math.abs(fwAfterSettle.preMatchFitness - 0.87)).toBeLessThan(1e-4);

    // Sign & sell reconcile cleanly
    const targetSign = settled.state.market.listings[0];
    const signed = signMarketPlayer(settled.state, targetSign.id);
    expect(signed.ok).toBe(true);
    expect(signed.state.trainingPlan.assignments[targetSign.id]).toBe('rest');
    const sold = sellRosterPlayer(signed.state, targetSign.id);
    expect(sold.ok).toBe(true);
    expect(targetSign.id in sold.state.trainingPlan.assignments).toBe(false);

    // Reconcile when fitnessCostEnabled = false keeps all zones without auto-rest notes
    const recOff = reconcileTrainingPlanForNextWeek(
      {
        ...beforeAdvance,
        trainingPlan: { ...beforeAdvance.trainingPlan, assignments: { ...beforeAdvance.trainingPlan.assignments } },
      },
      { weeklySlots: 2, fitnessCostEnabled: false },
      { markInheritedFromWeek: 1 }
    );
    expect(recOff.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(recOff.trainingPlan.autoRestedNotes.length).toBe(0);
  });

  test('Serialization preserves trainingPlan & safely migrates legacy saves lacking it', () => {
    const state = createStarterClub(2026);
    const exec = runDailyTrainingPlan(state, { weeklySlots: 2, fitnessCostEnabled: true });
    const raw = serializeSeasonState(exec.state);
    const restored = deserializeSeasonState(raw);
    expect(restored.trainingPlan.assignments).toEqual(exec.state.trainingPlan.assignments);
    expect(restored.trainingSettledWeek).toBe(1);
    expect(restored.lastTrainingReport?.highlights.length).toBeGreaterThan(0);

    // Legacy save lacking trainingPlan / lastTrainingReport / trainingSettledWeek / rename state
    const legacyObj = JSON.parse(raw);
    delete legacyObj.trainingPlan;
    delete legacyObj.lastTrainingReport;
    delete legacyObj.trainingSettledWeek;
    delete legacyObj.clubMonogram;
    delete legacyObj.clubRenamed;
    delete legacyObj.renamePromptDismissed;
    delete legacyObj.matchesCompleted;
    delete legacyObj.defaultMentality;
    const migrated = deserializeSeasonState(JSON.stringify(legacyObj));
    expect(migrated.trainingPlan.assignments['ms_lw_07']).toBe('pair');
    expect(migrated.trainingPlan.assignments['ms_st_09']).toBe('pair');
    expect(migrated.trainingPlan.assignments['ms_cm_08']).toBe('solo');
    expect(migrated.lastTrainingReport).toBeNull();
    expect(migrated.trainingSettledWeek).toBeNull();
    expect(migrated.clubMonogram.length).toBe(2);
    expect(migrated.clubRenamed).toBe(false);
    expect(migrated.renamePromptDismissed).toBe(false);
    expect(migrated.matchesCompleted).toBe(0);
    expect(migrated.defaultMentality).toBe('BALANCED');
    expect(setDefaultMentality(migrated, 'ALL_OUT_ATTACK').defaultMentality).toBe('ALL_OUT_ATTACK');
    expect(getRivalMentality('3-1')).toBe('PARK_THE_BUS');
    expect(getRivalMentality('2-1-1')).toBe('ALL_OUT_ATTACK');
    expect(getRivalMentality('1-2-1')).toBe('BALANCED');
    expect(getRivalMentality('2-2')).toBe('BALANCED');
  });

  test('Club rename onboarding triggers at matches 1–2 and stops after rename or dismiss', () => {
    let state = createStarterClub(2026);
    expect(shouldPromptClubRename(state)).toBe(false); // 0 matches played

    // After match 1 -> prompt ON
    state = settleWeekAndAdvance(state, { userGF: 2, userGA: 1 }).state;
    expect(state.matchesCompleted).toBe(1);
    expect(shouldPromptClubRename(state)).toBe(true);

    // Invalid names rejected
    expect(renameUserClub(state, 'A').ok).toBe(false);
    expect(renameUserClub(state, '这是一个超过十六个字符限制的超长俱乐部名称').ok).toBe(false);

    // Branch 1: Rename stops prompt & updates clubName, clubMonogram, and standings row
    const renamed = renameUserClub(state, '  星河竞技  ');
    expect(renamed.ok).toBe(true);
    expect(renamed.state.clubName).toBe('星河竞技');
    expect(renamed.state.clubMonogram.length).toBe(2);
    expect(renamed.state.clubRenamed).toBe(true);
    expect(renamed.state.renamePromptDismissed).toBe(true);
    expect(renamed.state.standings.find((s) => s.teamId === USER_CLUB_ID)?.name).toBe('星河竞技');
    expect(shouldPromptClubRename(renamed.state)).toBe(false);

    // Branch 2: Match 2 still prompts, Dismiss stops prompt
    const afterM2 = settleWeekAndAdvance(state, { userGF: 1, userGA: 1 }).state;
    expect(afterM2.matchesCompleted).toBe(2);
    expect(shouldPromptClubRename(afterM2)).toBe(true);
    const dismissed = dismissClubRenamePrompt(afterM2);
    expect(dismissed.renamePromptDismissed).toBe(true);
    expect(shouldPromptClubRename(dismissed)).toBe(false);

    // Branch 3: After match 3 -> auto-stops prompting
    const afterM3 = settleWeekAndAdvance(afterM2, { userGF: 0, userGA: 1 }).state;
    expect(afterM3.matchesCompleted).toBe(3);
    expect(shouldPromptClubRename(afterM3)).toBe(false);
  });

  test('Trainable skills (dribbleBeat / wallPass), legacy backfill & Tactics->Training linkage', () => {
    const cfg: TrainingConfig = { weeklySlots: 2, fitnessCostEnabled: true };
    let state = createStarterClub(2026);

    // Every generated starter carries realistic skills; new market listings start at 0!
    for (const p of state.roster) {
      expect(typeof p.skills?.dribbleBeat).toBe('number');
      expect(typeof p.skills?.wallPass).toBe('number');
      if (p.position === 'GK') {
        expect(p.skills!.dribbleBeat).toBe(0.15);
        expect(p.skills!.wallPass).toBe(0.20);
      } else if (['ms_cb_04', 'ms_lw_07', 'ms_cm_08', 'ms_st_09'].includes(p.id)) {
        expect(p.skills!.dribbleBeat).toBeGreaterThanOrEqual(0.44);
        expect(p.skills!.dribbleBeat).toBeLessThanOrEqual(0.62);
        expect(p.skills!.wallPass).toBeGreaterThanOrEqual(0.42);
        expect(p.skills!.wallPass).toBeLessThanOrEqual(0.58);
      } else {
        expect(p.skills!.dribbleBeat).toBeGreaterThanOrEqual(0.32);
        expect(p.skills!.dribbleBeat).toBeLessThanOrEqual(0.46);
        expect(p.skills!.wallPass).toBeGreaterThanOrEqual(0.32);
        expect(p.skills!.wallPass).toBeLessThanOrEqual(0.46);
      }
      expect(getSkillLevel(p.skills!.dribbleBeat)).toBeGreaterThanOrEqual(1);
      expect(getSkillLevel(p.skills!.dribbleBeat)).toBeLessThanOrEqual(5);
    }

    // Battle-ready starter formation mastery & pair chemistry baseline
    expect(state.formationMastery['1-2-1']).toBeGreaterThanOrEqual(0.65);
    expect(getPairChem(state.pairChemistry, 'ms_lw_07', 'ms_st_09')).toBeGreaterThanOrEqual(0.40);
    expect(getPairChem(state.pairChemistry, 'ms_cm_08', 'ms_st_09')).toBeGreaterThanOrEqual(0.40);
    expect(getPairChem(state.pairChemistry, 'ms_lw_07', 'ms_cm_08')).toBeGreaterThanOrEqual(0.40);

    // Transfer market listings & newly signed players start from exact 0 skills and 0 pair chemistry
    for (const listing of state.market.listings) {
      expect(listing.skills).toEqual({ dribbleBeat: 0, wallPass: 0 });
    }
    const targetSign = state.market.listings[0];
    const signedRes = signMarketPlayer(state, targetSign.id);
    expect(signedRes.ok).toBe(true);
    const signedPlayer = signedRes.state.roster.find((p) => p.id === targetSign.id)!;
    expect(signedPlayer.skills).toEqual({ dribbleBeat: 0, wallPass: 0 });
    for (const mate of state.roster) {
      expect(getPairChem(signedRes.state.pairChemistry, signedPlayer.id, mate.id)).toBe(0);
    }
    // AI rival clubs keep normal realistic skills
    for (const ai of state.aiClubs) {
      for (const p of ai.roster) {
        if (p.position === 'OUTFIELD') {
          expect(p.skills!.dribbleBeat).toBeGreaterThanOrEqual(0.20);
        }
      }
    }
    // deserializeSeasonState preserves exact 0 skills without overwriting them with defaults!
    const roundTripped = deserializeSeasonState(serializeSeasonState(signedRes.state));
    expect(roundTripped.roster.find((p) => p.id === targetSign.id)!.skills).toEqual({
      dribbleBeat: 0,
      wallPass: 0,
    });

    // Legacy save lacking skills is safely backfilled on deserialize
    const rawNoSkills = JSON.parse(serializeSeasonState(state));
    for (const p of rawNoSkills.roster) delete p.skills;
    const migrated = deserializeSeasonState(JSON.stringify(rawNoSkills));
    for (const p of migrated.roster) {
      const def = getDefaultSkillsForPlayer(p);
      expect(p.skills).toEqual(def);
    }

    // Tactics -> Training recommendation differs distinctly per mentality
    const recAtk = getTacticsTrainingRecommendation('2-1-1', 'ALL_OUT_ATTACK');
    const recDef = getTacticsTrainingRecommendation('3-1', 'PARK_THE_BUS');
    const recBal = getTacticsTrainingRecommendation('1-2-1', 'BALANCED');
    expect(recAtk.preferredSoloMode).toBe('skill');
    expect(recAtk.preferredSkill).toBe('dribbleBeat');
    expect(recDef.recommendedZones.includes('team')).toBe(true);
    expect(recDef.preferredSoloMode).toBe('stat');
    expect(recBal.recommendedZones.includes('pair')).toBe(true);

    // setDefaultFormation syncs activeTactics.formation AND trainingPlan.teamFormation
    state = setDefaultFormation(state, '2-1-1');
    expect(state.activeTactics.formation).toBe('2-1-1');
    expect(state.trainingPlan.teamFormation).toBe('2-1-1');

    // ALL_OUT_ATTACK smart-picks skill: dribbleBeat when assigning an outfielder to 'solo'
    state = setDefaultMentality(state, 'ALL_OUT_ATTACK');
    state = movePlayerToTrainingZone(state, 'ms_mf_10', 'solo', cfg).state;
    expect(state.trainingPlan.soloFocus['ms_mf_10']?.mode).toBe('skill');
    expect(state.trainingPlan.soloFocus['ms_mf_10']?.skillKey).toBe('dribbleBeat');

    // applyTacticsRecommendedTraining updates soloFocus for players already in 'solo'
    state = applyTacticsRecommendedTraining(state, cfg);
    expect(state.trainingPlan.soloFocus['ms_cm_08']?.mode).toBe('skill');
    expect(state.trainingPlan.soloFocus['ms_cm_08']?.skillKey).toBe('dribbleBeat');

    // Executing solo_drill mode='skill' increases skills.dribbleBeat, and pair_chemistry boosts skills.wallPass!
    const beatBefore = state.roster.find((p) => p.id === 'ms_cm_08')!.skills!.dribbleBeat;
    const lwWpBefore = state.roster.find((p) => p.id === 'ms_lw_07')!.skills!.wallPass;
    const stWpBefore = state.roster.find((p) => p.id === 'ms_st_09')!.skills!.wallPass;

    const daily = runDailyTrainingPlan(state, cfg);
    expect(daily.ok).toBe(true);
    const beatAfter = daily.state.roster.find((p) => p.id === 'ms_cm_08')!.skills!.dribbleBeat;
    const lwWpAfter = daily.state.roster.find((p) => p.id === 'ms_lw_07')!.skills!.wallPass;
    const stWpAfter = daily.state.roster.find((p) => p.id === 'ms_st_09')!.skills!.wallPass;
    expect(beatAfter).toBeGreaterThan(beatBefore);
    expect(lwWpAfter).toBeGreaterThan(lwWpBefore);
    expect(stWpAfter).toBeGreaterThan(stWpBefore);

    const soloItem = daily.report.items.find((it) => it.zone === 'solo' && it.playerIds.includes('ms_cm_08'));
    expect(soloItem?.detail?.skillDelta?.key).toBe('dribbleBeat');
    const pairItem = daily.report.items.find((it) => it.zone === 'pair');
    expect(pairItem?.detail?.wallPassDeltas?.length).toBe(2);

    // Direct runTrainingSession solo_drill mode='skill' also works & blocks GK
    const gkSkill = runTrainingSession(state, { venue: 'solo_drill', playerId: 'ms_gk_01', mode: 'skill', skillKey: 'dribbleBeat' }, cfg);
    expect(gkSkill.ok).toBe(false);
    const directSkill = runTrainingSession(state, { venue: 'solo_drill', playerId: 'ms_fw_11', mode: 'skill', skillKey: 'wallPass' }, cfg);
    expect(directSkill.ok).toBe(true);
    expect(directSkill.summary?.soloSkillDelta?.key).toBe('wallPass');
  });
});
