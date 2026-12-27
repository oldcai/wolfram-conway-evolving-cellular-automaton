/**
 * Three Training Venues on the Unified Scenario Simulator (M3, SPEC v2.1 Section 5):
 * 1. solo_drill     (个人专项场): 8s drill; stat growth gated by canApplyGrowth() OR playstyle nudge
 * 2. pair_chemistry (双人配合场): 3x 8s reps of 2v2 + GK; pure-outcome assisted-goal chemistry growth
 * 3. team_scrimmage (全队合练场): 15s 5v5 scrimmage; diminishing formationMastery gain
 *
 * Cleanly supports BOTH TrainingConfig.fitnessCostEnabled = true (with >= 0.60 floor)
 * and false (slot + max-1-drill/player/week guards without fitness deduction).
 * Includes zero-slot previewTrainingSession() with recorded frames for live UI preview playback.
 */

import { clamp } from '../engine/ball';
import type { BrainRegistryOverrides } from '../engine/brains/registry';
import { runScenario } from '../engine/simulator';
import {
  type FormationId,
  type GkStats,
  type MatchEvent,
  type MatchFrame,
  type MatchResult,
  type MatchState,
  type OutfieldStats,
  type Player,
  type PlayerId,
  type PlaystyleZ,
  type Scenario,
  type TrainingConfig,
  getPairChem,
  pairChemKey,
} from '../engine/types';
import {
  ClubRng,
  type ClubSeasonState,
  GK_STAT_KEYS,
  OUTFIELD_STAT_KEYS,
  applyGrowthStat,
  canApplyGrowth,
  generatePlayer,
  getAvailableGrowthHeadroom,
} from './generator';

export type TrainingVenueId = 'solo_drill' | 'pair_chemistry' | 'team_scrimmage';
export type SoloFocusMode = 'stat' | 'style';

export const VENUE_FITNESS_COST: Record<TrainingVenueId, number> = {
  solo_drill: 0.10,
  pair_chemistry: 0.12,
  team_scrimmage: 0.08,
};

export const MIN_FITNESS_FLOOR = 0.60;
export const WEEKLY_REST_RECOVERY = 0.12;
export const SOLO_STAT_BASE_GAIN = 2;
export const SOLO_STAT_BONUS_GAIN = 1;
export const SOLO_STYLE_NUDGE = 0.12;
export const PAIR_CHEM_PER_ASSISTED_GOAL = 0.04;
export const PAIR_CHEM_MAX_SESSION_GAIN = 0.12;
export const PAIR_CHEM_TEAMWORK_NUDGE = 0.08;
export const TEAM_SCRIMMAGE_MASTERY_RATE = 0.18;

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  weeklySlots: 2,
  fitnessCostEnabled: true,
};

export function getPairChemistryLevel(value: number): 1 | 2 | 3 | 4 | 5 {
  const c = clamp(value, 0, 1);
  return Math.min(5, Math.max(1, Math.floor(c * 5) + 1)) as 1 | 2 | 3 | 4 | 5;
}

export interface SoloDrillRequest {
  venue: 'solo_drill';
  drillId?: string;
  playerId: PlayerId;
  mode: SoloFocusMode;
  targetStats?: readonly string[]; // 1..2 stat keys for stat mode
  styleAxis?: keyof PlaystyleZ;    // 1 axis for style mode (outfield only)
  styleDirection?: 1 | -1;
}

export interface PairChemistryRequest {
  venue: 'pair_chemistry';
  drillId?: string;
  playerAId: PlayerId;
  playerBId: PlayerId;
  nudgeTeamwork?: boolean; // optional consent toggle (协同倾向微调)
}

export interface TeamScrimmageRequest {
  venue: 'team_scrimmage';
  drillId?: string;
  playerIds: readonly PlayerId[]; // exact 5 players (1 GK + 4 Outfield)
  formation: FormationId;
}

export type TrainingRequest = SoloDrillRequest | PairChemistryRequest | TeamScrimmageRequest;

export interface TrainingEligibility {
  eligible: boolean;
  reason?: string;
  fitnessCost: number;
  participants: PlayerId[];
}

export interface TrainingDeltaSummary {
  venue: TrainingVenueId;
  fitnessCostApplied: number;
  soloStatDeltas?: Record<string, number>;
  soloObjectiveAchieved?: boolean;
  soloStyleDelta?: { axis: keyof PlaystyleZ; from: number; to: number };
  pairKey?: string;
  assistedGoals?: number;
  chemistryBefore?: number;
  chemistryAfter?: number;
  chemistryDelta?: number;
  chemistryLevelAfter?: 1 | 2 | 3 | 4 | 5;
  teamworkNudges?: Array<{ playerId: PlayerId; from: number; to: number }>;
  formation?: FormationId;
  masteryBefore?: number;
  masteryAfter?: number;
  masteryDelta?: number;
}

export interface TrainingPreviewResult {
  eligibility: TrainingEligibility;
  expectedSummary: {
    venue: TrainingVenueId;
    fitnessCost: number;
    expectedGainLabel: string;
    canGrowStats?: Record<string, number>;
    projectedMasteryGain?: number;
    maxChemistryGain?: number;
  };
  /** Zero-slot tactical preview drill recording for live UI playback */
  previewFrames: MatchFrame[];
  previewEvents: MatchEvent[];
  previewResult: MatchResult | null;
}

export interface TrainingExecutionResult {
  ok: boolean;
  error?: string;
  state: ClubSeasonState;
  result: MatchResult | null;
  frames: MatchFrame[];
  events: MatchEvent[];
  summary: TrainingDeltaSummary | null;
}

function getRequestParticipants(req: TrainingRequest): PlayerId[] {
  if (req.venue === 'solo_drill') return [req.playerId];
  if (req.venue === 'pair_chemistry') return [req.playerAId, req.playerBId];
  return [...req.playerIds];
}

function pickDefaultSoloStats(player: Player): string[] {
  const keys = player.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
  const legal = keys.filter((k) => getAvailableGrowthHeadroom(player, k) > 0);
  return legal.slice(0, 2);
}

/**
 * Checks slot, per-player-per-week, fitness floor (when enabled), and venue-specific preconditions
 * BEFORE spending a weekly slot.
 */
export function checkTrainingEligibility(
  state: ClubSeasonState,
  req: TrainingRequest,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG
): TrainingEligibility {
  const fitnessCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST[req.venue] : 0;
  const participants = getRequestParticipants(req);

  if (req.drillId && state.training.settledDrillIds.includes(req.drillId)) {
    return { eligible: false, reason: '该训练已结算，不能重复领取收益', fitnessCost, participants };
  }
  if (state.training.slotsLeft <= 0) {
    return { eligible: false, reason: '本周训练槽位已用完', fitnessCost, participants };
  }

  const uniqueIds = new Set(participants);
  if (uniqueIds.size !== participants.length) {
    return { eligible: false, reason: '参训球员不能重复选择', fitnessCost, participants };
  }

  const players: Player[] = [];
  for (const id of participants) {
    const p = state.roster.find((r) => r.id === id);
    if (!p) {
      return { eligible: false, reason: `找不到球员: ${id}`, fitnessCost, participants };
    }
    if (state.training.participantsThisWeek.includes(id)) {
      return { eligible: false, reason: `${p.name} 本周已参训，每名球员每周最多 1 次`, fitnessCost, participants };
    }
    if (config.fitnessCostEnabled && p.preMatchFitness - fitnessCost < MIN_FITNESS_FLOOR - 1e-9) {
      return {
        eligible: false,
        reason: `${p.name} 赛前状态过低 (${Math.round(p.preMatchFitness * 100)}%)，训练后不能低于 60%`,
        fitnessCost,
        participants,
      };
    }
    players.push(p);
  }

  if (req.venue === 'solo_drill') {
    const p = players[0];
    if (req.mode === 'style') {
      if (p.position !== 'OUTFIELD') {
        return { eligible: false, reason: '门将不支持外场球风倾向微调', fitnessCost, participants };
      }
      if (!req.styleAxis || (req.styleDirection !== 1 && req.styleDirection !== -1)) {
        return { eligible: false, reason: '请选择有效的球风维度与调整方向', fitnessCost, participants };
      }
    } else {
      const candidates = req.targetStats && req.targetStats.length > 0
        ? req.targetStats.slice(0, 2)
        : pickDefaultSoloStats(p);
      const hasHeadroom = candidates.some((k) => canApplyGrowth(p, k, 1));
      if (!hasHeadroom) {
        return {
          eligible: false,
          reason: `${p.name} 所选属性已达成长上限或偏科约束，无法继续加点`,
          fitnessCost,
          participants,
        };
      }
    }
  } else if (req.venue === 'pair_chemistry') {
    if (players.length !== 2 || players.some((p) => p.position !== 'OUTFIELD')) {
      return { eligible: false, reason: '双人配合场需要 2 名外场球员', fitnessCost, participants };
    }
  } else if (req.venue === 'team_scrimmage') {
    const gks = players.filter((p) => p.position === 'GK').length;
    if (players.length !== 5 || gks !== 1) {
      return { eligible: false, reason: '全队合练场需要 5 名球员（1 门将 + 4 外场）', fitnessCost, participants };
    }
  }

  return { eligible: true, fitnessCost, participants };
}

function makeDummySparringPlayer(
  id: string,
  position: 'GK' | 'OUTFIELD',
  tier: 1 | 2,
  seed: number
): Player {
  const rng = new ClubRng(seed);
  return generatePlayer(rng, {
    id,
    position,
    tier,
    brainSpecies: 'rule_utility',
  });
}

function buildSoloDrillScenario(player: Player, seed: number, recordFrames: boolean): Scenario {
  const rng = new ClubRng(seed ^ 0x5101);
  if (player.position === 'GK') {
    const shooterA = generatePlayer(rng, { id: 'drill_sh_a', position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility', archetypeTag: '抢点射手' });
    const shooterB = generatePlayer(rng, { id: 'drill_sh_b', position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility', archetypeTag: '独狼射手' });
    const dummyAwayGk = makeDummySparringPlayer('drill_d_gk', 'GK', 1, seed + 11);
    return {
      id: `solo_gk_${player.id}`,
      controlledSide: 'HOME',
      durationTicks: 480, // 8s
      objective: 'SAVE_RATE',
      matchConfig: {
        durationTicks: 480,
        stamina: { enabled: false, capErosionEnabled: false },
        recordFrames,
        frameStride: 2,
      },
      homeFormation: '1-2-1',
      awayFormation: '1-2-1',
      homePlayers: [player],
      awayPlayers: [dummyAwayGk, shooterA, shooterB],
      customInit: (state: MatchState) => {
        const gk = state.players[0];
        gk.x = -18.2; gk.y = 0; gk.heading = 0;
        const aGk = state.players[1];
        aGk.x = 18.8; aGk.y = 0; aGk.heading = Math.PI;
        const s1 = state.players[2];
        s1.x = -6.0; s1.y = -2.2; s1.heading = Math.PI;
        const s2 = state.players[3];
        s2.x = -8.0; s2.y = 3.0; s2.heading = Math.PI;
        state.ball.x = -6.6; state.ball.y = -2.2; state.ball.vx = 0; state.ball.vy = 0;
        state.possession.phase = 'CONTROLLED';
        state.possession.ownerId = s1.player.id;
        state.possession.controllingTeam = 'AWAY';
        state.possession.lastTouchTeam = 'AWAY';
        state.possession.lastTouchPlayerId = s1.player.id;
      },
    };
  }

  const dummyHomeGk = makeDummySparringPlayer('drill_h_gk', 'GK', 1, seed + 7);
  const dummyAwayGk = makeDummySparringPlayer('drill_a_gk', 'GK', 1, seed + 13);
  const dummyDef = generatePlayer(rng, { id: 'drill_def', position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility', archetypeTag: '重型中卫' });
  return {
    id: `solo_of_${player.id}`,
    controlledSide: 'HOME',
    durationTicks: 480, // 8s
    objective: 'GOAL_DIFF',
    matchConfig: {
      durationTicks: 480,
      stamina: { enabled: false, capErosionEnabled: false },
      recordFrames,
      frameStride: 2,
    },
    homeFormation: '1-2-1',
    awayFormation: '1-2-1',
    homePlayers: [dummyHomeGk, player],
    awayPlayers: [dummyAwayGk, dummyDef],
    customInit: (state: MatchState) => {
      const hGk = state.players[0];
      hGk.x = -18.5; hGk.y = 0; hGk.heading = 0;
      const att = state.players[1];
      att.x = 5.5; att.y = -0.8; att.heading = 0;
      const aGk = state.players[2];
      aGk.x = 18.2; aGk.y = 0; aGk.heading = Math.PI;
      const def = state.players[3];
      def.x = 11.8; def.y = 2.6; def.heading = Math.PI;
      state.ball.x = 6.1; state.ball.y = -0.8; state.ball.vx = 0; state.ball.vy = 0;
      state.possession.phase = 'CONTROLLED';
      state.possession.ownerId = att.player.id;
      state.possession.controllingTeam = 'HOME';
      state.possession.lastTouchTeam = 'HOME';
      state.possession.lastTouchPlayerId = att.player.id;
    },
  };
}

function buildPairChemistryRepScenario(
  playerA: Player,
  playerB: Player,
  pairChemistry: Readonly<Record<string, number>>,
  repIndex: number,
  seed: number,
  recordFrames: boolean
): Scenario {
  const rng = new ClubRng(seed ^ (repIndex * 4099) ^ 0x2202);
  const hGk = makeDummySparringPlayer(`pair_hgk_${repIndex}`, 'GK', 1, seed + 101 + repIndex);
  const rawAwayGk = makeDummySparringPlayer(`pair_agk_${repIndex}`, 'GK', 1, seed + 202 + repIndex);
  // Reserve sparring GK in 2v2 drill (keeps drills competitive yet scorable within 8s)
  const aGk: Player =
    rawAwayGk.position === 'GK'
      ? {
          ...rawAwayGk,
          stats: { reflex: 48, positioning: 46, rush: 42, distribution: 48, physical: 44, stamina: 50 },
        }
      : rawAwayGk;
  const def1 = generatePlayer(rng, { id: `pair_d1_${repIndex}`, position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility' });
  const def2 = generatePlayer(rng, { id: `pair_d2_${repIndex}`, position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility' });

  const swapRoles = repIndex % 2 === 1;
  const ballCarrier = swapRoles ? playerB : playerA;
  const runner = swapRoles ? playerA : playerB;

  return {
    id: `pair_2v2_${playerA.id}_${playerB.id}_rep${repIndex}`,
    controlledSide: 'HOME',
    durationTicks: 480, // 8s per rep
    objective: 'GOAL_DIFF',
    matchConfig: {
      durationTicks: 480,
      stamina: { enabled: false, capErosionEnabled: false },
      recordFrames,
      frameStride: 2,
    },
    homeFormation: '1-2-1',
    awayFormation: '1-2-1',
    homePlayers: [hGk, ballCarrier, runner],
    awayPlayers: [aGk, def1, def2],
    pairChemistry: { ...pairChemistry },
    customInit: (state: MatchState) => {
      const hg = state.players[0];
      hg.x = -18.5; hg.y = 0; hg.heading = 0;
      const carrier = state.players[1];
      const run = state.players[2];
      const ySign = repIndex === 2 ? -1 : 1;
      // Realistic wide-to-central 2v2+GK give-and-go drill:
      // carrier starts wide with d1 blocking the near-post shot lane; runner cuts into the central box.
      carrier.x = 11.4; carrier.y = -7.0 * ySign; carrier.heading = 0.85 * ySign;
      run.x = 12.2; run.y = 1.6 * ySign; run.heading = 0;
      run.vx = 2.4; run.vy = -0.2 * ySign;

      const ag = state.players[3];
      ag.x = 18.8; ag.y = -1.0 * ySign; ag.heading = Math.PI;
      const d1 = state.players[4];
      const d2 = state.players[5];
      d1.x = 13.6; d1.y = -5.4 * ySign; d1.heading = Math.PI + 0.5 * ySign;
      d2.x = 15.8; d2.y = 5.4 * ySign; d2.heading = Math.PI;

      state.ball.x = carrier.x + 0.58;
      state.ball.y = carrier.y;
      state.ball.vx = 0;
      state.ball.vy = 0;
      state.possession.phase = 'CONTROLLED';
      state.possession.ownerId = carrier.player.id;
      state.possession.controllingTeam = 'HOME';
      state.possession.lastTouchTeam = 'HOME';
      state.possession.lastTouchPlayerId = carrier.player.id;
    },
  };
}

function buildTeamScrimmageScenario(
  teamPlayers: readonly Player[],
  formation: FormationId,
  pairChemistry: Readonly<Record<string, number>>,
  mastery: number,
  seed: number,
  recordFrames: boolean
): Scenario {
  const rng = new ClubRng(seed ^ 0x5505);
  // Put GK at index 0
  const ordered = [
    ...teamPlayers.filter((p) => p.position === 'GK'),
    ...teamPlayers.filter((p) => p.position === 'OUTFIELD'),
  ];
  const oppPlayers: Player[] = [
    makeDummySparringPlayer('scrim_opp_gk', 'GK', 1, seed + 501),
    generatePlayer(rng, { id: 'scrim_opp_1', position: 'OUTFIELD', tier: 1, brainSpecies: 'rule_utility' }),
    generatePlayer(rng, { id: 'scrim_opp_2', position: 'OUTFIELD', tier: 1, brainSpecies: 'cmaes_linear' }),
    generatePlayer(rng, { id: 'scrim_opp_3', position: 'OUTFIELD', tier: 1, brainSpecies: 'sparse_growth_rnn' }),
    generatePlayer(rng, { id: 'scrim_opp_4', position: 'OUTFIELD', tier: 1, brainSpecies: 'nca_local_field' }),
  ];

  return {
    id: `scrim_${formation}_${seed}`,
    controlledSide: 'HOME',
    durationTicks: 900, // 15s
    objective: 'MATCH_RESULT',
    matchConfig: {
      durationTicks: 900,
      stamina: { enabled: false, capErosionEnabled: false },
      recordFrames,
      frameStride: 2,
    },
    homeFormation: formation,
    awayFormation: '1-2-1',
    homePlayers: ordered,
    awayPlayers: oppPlayers,
    homeMastery: mastery,
    awayMastery: 0.5,
    pairChemistry: { ...pairChemistry },
  };
}

/**
 * Pure-outcome assisted-goal detector between pair (idA, idB):
 * Counts GOAL events scored by one and assisted by the other within 3.0s (180 ticks)
 * with zero opposing intercept/tackle/save control in between.
 */
export function countAssistedGoalsBetween(
  events: readonly MatchEvent[],
  idA: PlayerId,
  idB: PlayerId
): number {
  let count = 0;
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (ev.type !== 'GOAL') continue;
    const isPair =
      (ev.actorId === idA && ev.targetId === idB) ||
      (ev.actorId === idB && ev.targetId === idA);
    if (!isPair) continue;

    // Verify no opposing turnover/tackle/save occurred in the 180-tick (3.0s) window before the goal
    let broken = false;
    for (let j = i - 1; j >= 0; j--) {
      const prev = events[j];
      if (ev.tick - prev.tick > 180) break;
      if (
        (prev.type === 'TACKLE' || prev.type === 'INTERCEPT' || prev.type === 'SAVE') &&
        prev.team !== ev.team
      ) {
        broken = true;
        break;
      }
    }
    if (!broken) count++;
  }
  return count;
}

function cloneState(state: ClubSeasonState): ClubSeasonState {
  return {
    ...state,
    settledWeeks: [...state.settledWeeks],
    roster: state.roster.map((p) =>
      p.position === 'GK'
        ? { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap } }
        : { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap }, style: { ...p.style } }
    ),
    bench: [...state.bench],
    pairChemistry: { ...state.pairChemistry },
    formationMastery: { ...state.formationMastery },
    training: {
      slotsLeft: state.training.slotsLeft,
      participantsThisWeek: [...state.training.participantsThisWeek],
      settledDrillIds: [...state.training.settledDrillIds],
    },
    market: {
      ...state.market,
      listings: [...state.market.listings],
      scoutedPlayerIds: [...state.market.scoutedPlayerIds],
    },
  };
}

function executeDrillScenario(
  state: ClubSeasonState,
  req: TrainingRequest,
  overrides: BrainRegistryOverrides = {},
  recordFrames = true
): { result: MatchResult; frames: MatchFrame[]; events: MatchEvent[]; assistedGoals: number } {
  const drillSeed = (state.seed ^ (state.season * 1337) ^ (state.week * 97) ^ (state.training.settledDrillIds.length * 313)) | 0;

  if (req.venue === 'solo_drill') {
    const p = state.roster.find((r) => r.id === req.playerId)!;
    const sc = buildSoloDrillScenario(p, drillSeed, recordFrames);
    const result = runScenario(sc, drillSeed, overrides, false);
    return { result, frames: result.frames, events: result.events, assistedGoals: 0 };
  }

  if (req.venue === 'pair_chemistry') {
    const pA = state.roster.find((r) => r.id === req.playerAId)!;
    const pB = state.roster.find((r) => r.id === req.playerBId)!;
    const allFrames: MatchFrame[] = [];
    const allEvents: MatchEvent[] = [];
    let lastResult: MatchResult | null = null;
    let totalAssisted = 0;

    for (let rep = 0; rep < 3; rep++) {
      const repSeed = (drillSeed + rep * 1009) | 0;
      const sc = buildPairChemistryRepScenario(pA, pB, state.pairChemistry, rep, repSeed, recordFrames);
      const r = runScenario(sc, repSeed, overrides, false);
      const tickOffset = rep * 480;
      for (const f of r.frames) {
        allFrames.push({ ...f, tick: f.tick + tickOffset, activeTick: f.activeTick + tickOffset });
      }
      for (const ev of r.events) {
        allEvents.push({ ...ev, tick: ev.tick + tickOffset, activeTick: ev.activeTick + tickOffset });
      }
      totalAssisted += countAssistedGoalsBetween(r.events, pA.id, pB.id);
      lastResult = r;
    }

    return { result: lastResult!, frames: allFrames, events: allEvents, assistedGoals: totalAssisted };
  }

  // team_scrimmage
  const team = req.playerIds.map((id) => state.roster.find((r) => r.id === id)!);
  const mastery = state.formationMastery[req.formation] ?? 0;
  const sc = buildTeamScrimmageScenario(team, req.formation, state.pairChemistry, mastery, drillSeed, recordFrames);
  const result = runScenario(sc, drillSeed, overrides, false);
  return { result, frames: result.frames, events: result.events, assistedGoals: 0 };
}

/**
 * Zero-slot tactical preview so the UI can show expected gains AND live drill playback
 * before committing a weekly training slot.
 */
export function previewTrainingSession(
  state: ClubSeasonState,
  req: TrainingRequest,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG,
  overrides: BrainRegistryOverrides = {}
): TrainingPreviewResult {
  const eligibility = checkTrainingEligibility(state, req, config);
  const fitnessCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST[req.venue] : 0;

  if (!eligibility.eligible) {
    return {
      eligibility,
      expectedSummary: {
        venue: req.venue,
        fitnessCost,
        expectedGainLabel: eligibility.reason ?? '当前不可训练',
      },
      previewFrames: [],
      previewEvents: [],
      previewResult: null,
    };
  }

  const sim = executeDrillScenario(state, req, overrides, true);

  if (req.venue === 'solo_drill') {
    const p = state.roster.find((r) => r.id === req.playerId)!;
    if (req.mode === 'style') {
      const axis = req.styleAxis!;
      const dir = req.styleDirection!;
      return {
        eligibility,
        expectedSummary: {
          venue: 'solo_drill',
          fitnessCost,
          expectedGainLabel: `球风 ${axis} ${dir > 0 ? '+' : ''}${(dir * SOLO_STYLE_NUDGE).toFixed(2)}`,
        },
        previewFrames: sim.frames,
        previewEvents: sim.events,
        previewResult: sim.result,
      };
    }
    const targetKeys = (req.targetStats && req.targetStats.length > 0 ? req.targetStats : pickDefaultSoloStats(p)).slice(0, 2);
    const canGrowStats: Record<string, number> = {};
    for (const k of targetKeys) {
      canGrowStats[k] = Math.min(SOLO_STAT_BASE_GAIN + SOLO_STAT_BONUS_GAIN, getAvailableGrowthHeadroom(p, k));
    }
    return {
      eligibility,
      expectedSummary: {
        venue: 'solo_drill',
        fitnessCost,
        expectedGainLabel: `专项属性 +${SOLO_STAT_BASE_GAIN}（达标 +${SOLO_STAT_BASE_GAIN + SOLO_STAT_BONUS_GAIN}，受偏科上限约束）`,
        canGrowStats,
      },
      previewFrames: sim.frames,
      previewEvents: sim.events,
      previewResult: sim.result,
    };
  }

  if (req.venue === 'pair_chemistry') {
    return {
      eligibility,
      expectedSummary: {
        venue: 'pair_chemistry',
        fitnessCost,
        expectedGainLabel: `3×8s 2v2+GK：每次助攻进球 +${PAIR_CHEM_PER_ASSISTED_GOAL.toFixed(2)} 默契（上限 +${PAIR_CHEM_MAX_SESSION_GAIN.toFixed(2)}）`,
        maxChemistryGain: PAIR_CHEM_MAX_SESSION_GAIN,
      },
      previewFrames: sim.frames,
      previewEvents: sim.events,
      previewResult: sim.result,
    };
  }

  const curM = state.formationMastery[req.formation] ?? 0;
  const gain = TEAM_SCRIMMAGE_MASTERY_RATE * (1 - curM);
  return {
    eligibility,
    expectedSummary: {
      venue: 'team_scrimmage',
      fitnessCost,
      expectedGainLabel: `${req.formation} 阵型熟练度 +${(gain * 100).toFixed(1)}%`,
      projectedMasteryGain: gain,
    },
    previewFrames: sim.frames,
    previewEvents: sim.events,
    previewResult: sim.result,
  };
}

/**
 * Executes a training session atomically, returning updated state + recorded frames + deltas.
 */
export function runTrainingSession(
  state: ClubSeasonState,
  req: TrainingRequest,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG,
  overrides: BrainRegistryOverrides = {}
): TrainingExecutionResult {
  const eligibility = checkTrainingEligibility(state, req, config);
  if (!eligibility.eligible) {
    return {
      ok: false,
      error: eligibility.reason,
      state,
      result: null,
      frames: [],
      events: [],
      summary: null,
    };
  }

  const next = cloneState(state);
  const sim = executeDrillScenario(next, req, overrides, true);
  const drillId = req.drillId ?? `S${next.season}-W${next.week}-${req.venue}-${next.training.settledDrillIds.length}`;

  // Apply weekly slot & participant tracking
  next.training.slotsLeft = Math.max(0, next.training.slotsLeft - 1);
  next.training.settledDrillIds.push(drillId);
  for (const pid of eligibility.participants) {
    next.training.participantsThisWeek.push(pid);
    if (config.fitnessCostEnabled) {
      const idx = next.roster.findIndex((p) => p.id === pid);
      if (idx >= 0) {
        next.roster[idx] = {
          ...next.roster[idx],
          preMatchFitness: Math.max(MIN_FITNESS_FLOOR, +(next.roster[idx].preMatchFitness - eligibility.fitnessCost).toFixed(4)),
        };
      }
    }
  }

  const summary: TrainingDeltaSummary = {
    venue: req.venue,
    fitnessCostApplied: eligibility.fitnessCost,
  };

  if (req.venue === 'solo_drill') {
    const idx = next.roster.findIndex((p) => p.id === req.playerId);
    let p = next.roster[idx];
    if (req.mode === 'style' && p.position === 'OUTFIELD' && req.styleAxis && req.styleDirection) {
      const axis = req.styleAxis;
      const from = p.style[axis];
      const to = clamp(+(from + req.styleDirection * SOLO_STYLE_NUDGE).toFixed(3), -1, 1);
      p = { ...p, style: { ...p.style, [axis]: to } };
      next.roster[idx] = p;
      summary.soloStyleDelta = { axis, from, to };
    } else {
      const achieved =
        p.position === 'GK'
          ? sim.result.diagnostics.saves > 0 || sim.result.awayScore === 0
          : sim.result.homeScore > 0;
      const totalBudget = SOLO_STAT_BASE_GAIN + (achieved ? SOLO_STAT_BONUS_GAIN : 0);
      const targetKeys = (req.targetStats && req.targetStats.length > 0 ? req.targetStats : pickDefaultSoloStats(p)).slice(0, 2);
      const deltas: Record<string, number> = {};
      let remaining = totalBudget;

      // Split evenly across chosen stats, gated strictly by canApplyGrowth()
      for (let i = 0; i < targetKeys.length && remaining > 0; i++) {
        const key = targetKeys[i];
        const share = i === targetKeys.length - 1 ? remaining : Math.ceil(remaining / (targetKeys.length - i));
        const res = applyGrowthStat(p, key, share);
        if (res.applied > 0) {
          p = res.player;
          deltas[key] = (deltas[key] ?? 0) + res.applied;
          remaining -= res.applied;
        }
      }
      // If first stat was capped and we still have remaining points, try again on other chosen stat(s)
      if (remaining > 0) {
        for (const key of targetKeys) {
          if (remaining <= 0) break;
          const res = applyGrowthStat(p, key, remaining);
          if (res.applied > 0) {
            p = res.player;
            deltas[key] = (deltas[key] ?? 0) + res.applied;
            remaining -= res.applied;
          }
        }
      }

      next.roster[idx] = p;
      summary.soloStatDeltas = deltas;
      summary.soloObjectiveAchieved = achieved;
    }
  } else if (req.venue === 'pair_chemistry') {
    const pk = pairChemKey(req.playerAId, req.playerBId);
    const before = getPairChem(next.pairChemistry, req.playerAId, req.playerBId);
    const delta = Math.min(PAIR_CHEM_MAX_SESSION_GAIN, sim.assistedGoals * PAIR_CHEM_PER_ASSISTED_GOAL);
    const after = clamp(+(before + delta).toFixed(4), 0, 1);
    next.pairChemistry[pk] = after;

    summary.pairKey = pk;
    summary.assistedGoals = sim.assistedGoals;
    summary.chemistryBefore = before;
    summary.chemistryAfter = after;
    summary.chemistryDelta = +(after - before).toFixed(4);
    summary.chemistryLevelAfter = getPairChemistryLevel(after);

    // Optional manager-consent teamwork nudge ONLY when assisted goal occurred & teamwork < 0
    if (req.nudgeTeamwork && sim.assistedGoals > 0) {
      const nudges: Array<{ playerId: PlayerId; from: number; to: number }> = [];
      for (const pid of [req.playerAId, req.playerBId]) {
        const idx = next.roster.findIndex((p) => p.id === pid);
        const pl = next.roster[idx];
        if (pl && pl.position === 'OUTFIELD' && pl.style.teamwork < 0) {
          const from = pl.style.teamwork;
          const to = Math.min(0.0, +(from + PAIR_CHEM_TEAMWORK_NUDGE).toFixed(3));
          next.roster[idx] = { ...pl, style: { ...pl.style, teamwork: to } };
          nudges.push({ playerId: pid, from, to });
        }
      }
      if (nudges.length > 0) summary.teamworkNudges = nudges;
    }
  } else if (req.venue === 'team_scrimmage') {
    const before = next.formationMastery[req.formation] ?? 0;
    const delta = TEAM_SCRIMMAGE_MASTERY_RATE * (1 - before);
    const after = clamp(+(before + delta).toFixed(4), 0, 1);
    next.formationMastery[req.formation] = after;

    summary.formation = req.formation;
    summary.masteryBefore = before;
    summary.masteryAfter = after;
    summary.masteryDelta = +(after - before).toFixed(4);
  }

  return {
    ok: true,
    state: next,
    result: sim.result,
    frames: sim.frames,
    events: sim.events,
    summary,
  };
}
