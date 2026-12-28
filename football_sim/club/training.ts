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
  type MentalityId,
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
  type DailyTrainingPlan,
  type DailyTrainingReport,
  type DailyTrainingZoneItem,
  GK_STAT_KEYS,
  OUTFIELD_STAT_KEYS,
  type PlayerSkillKey,
  type PlayerSkills,
  type SoloPlayerFocus,
  type TrainingZoneId,
  applyGrowthStat,
  canApplyGrowth,
  createDefaultTrainingPlan,
  generatePlayer,
  getAvailableGrowthHeadroom,
  getDefaultSkillsForPlayer,
  getSkillLevel,
} from './generator';

export type {
  DailyTrainingPlan,
  DailyTrainingReport,
  DailyTrainingZoneItem,
  PlayerSkillKey,
  PlayerSkills,
  SoloPlayerFocus,
  TrainingZoneId,
};
export { getSkillLevel };

export const ZONE_CAPS: Readonly<Record<Exclude<TrainingZoneId, 'rest'>, number>> = {
  solo: 2,
  pair: 2,
  team: 5,
};

function zoneToVenue(zone: Exclude<TrainingZoneId, 'rest'>): TrainingVenueId {
  if (zone === 'solo') return 'solo_drill';
  if (zone === 'pair') return 'pair_chemistry';
  return 'team_scrimmage';
}

export type TrainingVenueId = 'solo_drill' | 'pair_chemistry' | 'team_scrimmage';
export type SoloFocusMode = 'stat' | 'style' | 'skill';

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
export const SOLO_SKILL_BASE_GAIN = 0.07;
export const SOLO_SKILL_BONUS_GAIN = 0.05;
export const PAIR_CHEM_PER_ASSISTED_GOAL = 0.04;
export const PAIR_CHEM_MAX_SESSION_GAIN = 0.12;
export const PAIR_CHEM_TEAMWORK_NUDGE = 0.08;
export const PAIR_WALL_PASS_BASE_GAIN = 0.05;
export const PAIR_WALL_PASS_EVENT_BONUS = 0.03;
export const PAIR_WALL_PASS_MAX_SESSION_GAIN = 0.12;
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
  skillKey?: PlayerSkillKey;       // for skill mode (outfield only)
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
  soloSkillDelta?: {
    key: PlayerSkillKey;
    from: number;
    to: number;
    levelAfter: 1 | 2 | 3 | 4 | 5;
    eventsTriggered?: number;
  };
  pairKey?: string;
  assistedGoals?: number;
  wallPassesCompleted?: number;
  wallPassDeltas?: Array<{
    playerId: PlayerId;
    from: number;
    to: number;
    levelAfter: 1 | 2 | 3 | 4 | 5;
  }>;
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
    } else if (req.mode === 'skill') {
      if (p.position !== 'OUTFIELD') {
        return { eligible: false, reason: '门将不支持外场过人/二过一特技训练', fitnessCost, participants };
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

function buildSkillDrillScenario(
  player: Player,
  skillKey: PlayerSkillKey,
  seed: number,
  recordFrames: boolean
): Scenario {
  const rng = new ClubRng(seed ^ (skillKey === 'dribbleBeat' ? 0x6101 : 0x6202));
  const hGk = makeDummySparringPlayer('skill_h_gk', 'GK', 1, seed + 17);
  const rawAwayGk = makeDummySparringPlayer('skill_a_gk', 'GK', 1, seed + 29);
  const aGk: Player =
    rawAwayGk.position === 'GK'
      ? {
          ...rawAwayGk,
          stats: { reflex: 50, positioning: 48, rush: 44, distribution: 48, physical: 46, stamina: 50 },
        }
      : rawAwayGk;
  const def = generatePlayer(rng, {
    id: 'skill_def',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'rule_utility',
    archetypeTag: '重型中卫',
  });

  if (skillKey === 'wallPass') {
    const rawMate = generatePlayer(rng, {
      id: 'skill_wall_mate',
      position: 'OUTFIELD',
      tier: 1,
      brainSpecies: 'rule_utility',
      archetypeTag: '节拍中场',
    });
    const wallMate: Player = {
      ...rawMate,
      skills: { dribbleBeat: 0.35, wallPass: Math.max(0.65, rawMate.skills?.wallPass ?? 0.5) },
    };
    return {
      id: `solo_skill_wall_${player.id}`,
      controlledSide: 'HOME',
      durationTicks: 480,
      objective: 'GOAL_DIFF',
      matchConfig: {
        durationTicks: 480,
        stamina: { enabled: false, capErosionEnabled: false },
        recordFrames,
        frameStride: 2,
      },
      homeFormation: '1-2-1',
      awayFormation: '1-2-1',
      homePlayers: [hGk, player, wallMate],
      awayPlayers: [aGk, def],
      customInit: (state: MatchState) => {
        state.players[0].x = -18.5; state.players[0].y = 0; state.players[0].heading = 0;
        const att = state.players[1];
        const mate = state.players[2];
        att.x = 6.5; att.y = -2.8; att.heading = 0.25;
        mate.x = 10.4; mate.y = 2.4; mate.heading = Math.PI * 0.1;
        state.players[3].x = 18.4; state.players[3].y = 0; state.players[3].heading = Math.PI;
        state.players[4].x = 10.8; state.players[4].y = -1.6; state.players[4].heading = Math.PI;
        state.ball.x = att.x + 0.58; state.ball.y = att.y; state.ball.vx = 0; state.ball.vy = 0;
        state.possession.phase = 'CONTROLLED';
        state.possession.ownerId = att.player.id;
        state.possession.controllingTeam = 'HOME';
        state.possession.lastTouchTeam = 'HOME';
        state.possession.lastTouchPlayerId = att.player.id;
      },
    };
  }

  // dribbleBeat: crisp 1v1 facing frontal blocker + reserve GK
  return {
    id: `solo_skill_beat_${player.id}`,
    controlledSide: 'HOME',
    durationTicks: 480,
    objective: 'GOAL_DIFF',
    matchConfig: {
      durationTicks: 480,
      stamina: { enabled: false, capErosionEnabled: false },
      recordFrames,
      frameStride: 2,
    },
    homeFormation: '1-2-1',
    awayFormation: '1-2-1',
    homePlayers: [hGk, player],
    awayPlayers: [aGk, def],
    customInit: (state: MatchState) => {
      state.players[0].x = -18.5; state.players[0].y = 0; state.players[0].heading = 0;
      const att = state.players[1];
      att.x = 6.5; att.y = 0; att.heading = 0;
      state.players[2].x = 18.4; state.players[2].y = 0; state.players[2].heading = Math.PI;
      state.players[3].x = 10.5; state.players[3].y = 0.25; state.players[3].heading = Math.PI;
      state.ball.x = att.x + 0.58; state.ball.y = att.y; state.ball.vx = 0; state.ball.vy = 0;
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

function cloneTrainingPlan(plan: DailyTrainingPlan): DailyTrainingPlan {
  const soloFocus: Record<PlayerId, SoloPlayerFocus> = {};
  for (const [k, v] of Object.entries(plan.soloFocus)) {
    soloFocus[k] = { ...v };
  }
  const zoneOrder: Record<TrainingZoneId, PlayerId[]> | undefined = plan.zoneOrder
    ? {
        rest: [...(plan.zoneOrder.rest ?? [])],
        solo: [...(plan.zoneOrder.solo ?? [])],
        pair: [...(plan.zoneOrder.pair ?? [])],
        team: [...(plan.zoneOrder.team ?? [])],
      }
    : undefined;
  return {
    assignments: { ...plan.assignments },
    zoneOrder,
    soloFocus,
    pairNudgeTeamwork: plan.pairNudgeTeamwork,
    teamFormation: plan.teamFormation,
    inheritedFromWeek: plan.inheritedFromWeek,
    autoRestedNotes: [...plan.autoRestedNotes],
  };
}

function cloneState(state: ClubSeasonState): ClubSeasonState {
  return {
    ...state,
    settledWeeks: [...state.settledWeeks],
    trainingPlan: state.trainingPlan
      ? cloneTrainingPlan(state.trainingPlan)
      : createDefaultTrainingPlan(state.roster, state.activeTactics.formation, null),
    lastTrainingReport: state.lastTrainingReport
      ? {
          ...state.lastTrainingReport,
          items: state.lastTrainingReport.items.map((item) => ({
            ...item,
            playerIds: [...item.playerIds],
            detail: item.detail ? { ...item.detail } : undefined,
          })),
          highlights: [...state.lastTrainingReport.highlights],
        }
      : null,
    trainingSettledWeek: state.trainingSettledWeek ?? null,
    roster: state.roster.map((p) =>
      p.position === 'GK'
        ? { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap }, skills: p.skills ? { ...p.skills } : undefined }
        : { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap }, style: { ...p.style }, skills: p.skills ? { ...p.skills } : undefined }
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
    const sc =
      req.mode === 'skill' && p.position === 'OUTFIELD'
        ? buildSkillDrillScenario(p, req.skillKey ?? 'dribbleBeat', drillSeed, recordFrames)
        : buildSoloDrillScenario(p, drillSeed, recordFrames);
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
    } else if (req.mode === 'skill' && p.position === 'OUTFIELD') {
      const skillKey: PlayerSkillKey = req.skillKey ?? 'dribbleBeat';
      const targetEventType = skillKey === 'dribbleBeat' ? 'DRIBBLE_BEAT' : 'WALL_PASS';
      const eventsTriggered = sim.events.filter((e) => e.type === targetEventType && e.team === 'HOME').length;
      const achieved = eventsTriggered > 0 || sim.result.homeScore > 0;
      const curSkills: PlayerSkills = p.skills ? { ...p.skills } : getDefaultSkillsForPlayer(p);
      const from = curSkills[skillKey];
      const gain = SOLO_SKILL_BASE_GAIN + (achieved ? SOLO_SKILL_BONUS_GAIN : 0);
      const to = clamp(+(from + gain).toFixed(4), 0, 1);
      p = { ...p, skills: { ...curSkills, [skillKey]: to } };
      next.roster[idx] = p;
      summary.soloObjectiveAchieved = achieved;
      summary.soloSkillDelta = {
        key: skillKey,
        from,
        to,
        levelAfter: getSkillLevel(to),
        eventsTriggered,
      };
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

    const wallPassesCompleted = sim.events.filter((e) => e.type === 'WALL_PASS' && e.team === 'HOME').length;
    const wpGain = Math.min(
      PAIR_WALL_PASS_MAX_SESSION_GAIN,
      PAIR_WALL_PASS_BASE_GAIN + (wallPassesCompleted + sim.assistedGoals) * PAIR_WALL_PASS_EVENT_BONUS
    );
    const wallPassDeltas: NonNullable<TrainingDeltaSummary['wallPassDeltas']> = [];
    for (const pid of [req.playerAId, req.playerBId]) {
      const idx = next.roster.findIndex((p) => p.id === pid);
      const pl = next.roster[idx];
      if (!pl || pl.position !== 'OUTFIELD') continue;
      const curSkills: PlayerSkills = pl.skills ? { ...pl.skills } : getDefaultSkillsForPlayer(pl);
      const wpFrom = curSkills.wallPass;
      const wpTo = clamp(+(wpFrom + wpGain).toFixed(4), 0, 1);
      next.roster[idx] = { ...pl, skills: { ...curSkills, wallPass: wpTo } };
      wallPassDeltas.push({ playerId: pid, from: wpFrom, to: wpTo, levelAfter: getSkillLevel(wpTo) });
    }
    summary.wallPassesCompleted = wallPassesCompleted;
    summary.wallPassDeltas = wallPassDeltas;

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

// =============================================================================
// Persistent Spatial Drag-and-Drop Daily Training Plan API
// =============================================================================

export interface TacticsTrainingRecommendation {
  headline: string;
  reason: string;
  recommendedZones: TrainingZoneId[];
  preferredSoloMode: SoloFocusMode;
  preferredSkill?: PlayerSkillKey;
  preferredStat?: string;
}

/**
 * Returns mentality- and formation-aligned training guidance linking 阵容战术 → 训练场.
 */
export function getTacticsTrainingRecommendation(
  formation: FormationId,
  mentality: MentalityId
): TacticsTrainingRecommendation {
  if (mentality === 'ALL_OUT_ATTACK') {
    return {
      headline: '个人专项（1v1 变向过人）+ 双人配合（撞墙二过一）',
      reason: '疯狗进攻依赖爆点单挑撕开防线，并用撞墙二过一打穿肋部。',
      recommendedZones: ['solo', 'pair'],
      preferredSoloMode: 'skill',
      preferredSkill: 'dribbleBeat',
    };
  }
  if (mentality === 'PARK_THE_BUS') {
    return {
      headline: `全队合练（${formation} 防线纪律）+ 个人专项（对抗/体能）`,
      reason: `铁桶防御需要保持 ${formation} 阵型紧凑度，并强化对抗与耐力。`,
      recommendedZones: ['team', 'solo'],
      preferredSoloMode: 'stat',
      preferredStat: 'power',
    };
  }
  return {
    headline: '双人配合（二过一与默契）+ 个人专项（均衡补强）',
    reason: `攻守兼备强调 ${formation} 团队联动与关键位技术打磨。`,
    recommendedZones: ['pair', 'solo'],
    preferredSoloMode: 'skill',
    preferredSkill: 'wallPass',
  };
}

function buildSmartSoloFocus(state: ClubSeasonState, player: Player): SoloPlayerFocus {
  if (player.position === 'GK') {
    const defaults = pickDefaultSoloStats(player);
    return { mode: 'stat', targetStat: defaults[0] ?? GK_STAT_KEYS[0] };
  }
  const rec = getTacticsTrainingRecommendation(
    state.activeTactics.formation,
    state.defaultMentality ?? 'BALANCED'
  );
  if (rec.preferredSoloMode === 'skill') {
    return { mode: 'skill', skillKey: rec.preferredSkill ?? 'dribbleBeat' };
  }
  const preferred = rec.preferredStat && canApplyGrowth(player, rec.preferredStat, 1)
    ? rec.preferredStat
    : pickDefaultSoloStats(player)[0] ?? OUTFIELD_STAT_KEYS[0];
  return { mode: 'stat', targetStat: preferred };
}

/**
 * One-click helper syncing trainingPlan.teamFormation and solo focus with current tactics
 * without overwriting player zone placements.
 */
export function applyTacticsRecommendedTraining(
  state: ClubSeasonState,
  _config: TrainingConfig = DEFAULT_TRAINING_CONFIG
): ClubSeasonState {
  const next = cloneState(state);
  next.trainingPlan.teamFormation = next.activeTactics.formation;
  for (const p of next.roster) {
    if (next.trainingPlan.assignments[p.id] === 'solo') {
      next.trainingPlan.soloFocus[p.id] = buildSmartSoloFocus(next, p);
    }
  }
  next.trainingPlan.inheritedFromWeek = null;
  return next;
}

export type TrainingSlotStatus =
  | 'ACTIVE'           // fit AND within the first N eligible slots -> trains today
  | 'LOW_FITNESS'      // assigned, but too tired -> stays in zone, rests +12% today
  | 'OVER_CAP'         // fit, queued past zone cap (or extra GK in team) -> stays in zone, rests +12% today
  | 'WAITING_PARTNER'  // in 'pair' (or 'team' w/ 1 fit), waiting on partner -> stays in zone, rests +12% today
  | 'REST';            // explicitly in 'rest' -> rests +12% today

export interface DailyTrainingPlanEvaluation {
  playerStatus: Record<PlayerId, TrainingSlotStatus>;
  playerReasons: Record<PlayerId, string | undefined>;
  zoneOrder: Record<TrainingZoneId, PlayerId[]>;
  activePlayersByZone: {
    solo: Player[];
    pair: Player[];
    team: Player[];
  };
  restingPlayers: Player[];
}

const ALL_ZONES: readonly TrainingZoneId[] = ['rest', 'solo', 'pair', 'team'];

/**
 * Ensures a clean, deduplicated per-zone order matching assignments and current roster.
 */
export function ensureZoneOrder(state: ClubSeasonState): Record<TrainingZoneId, PlayerId[]> {
  const assignments = state.trainingPlan?.assignments ?? {};
  const existing = state.trainingPlan?.zoneOrder;
  const rosterById = new Map(state.roster.map((p) => [p.id, p]));
  const seen = new Set<PlayerId>();
  const order: Record<TrainingZoneId, PlayerId[]> = {
    rest: [],
    solo: [],
    pair: [],
    team: [],
  };

  // Preserve saved ordering first
  if (existing) {
    for (const z of ALL_ZONES) {
      const list = existing[z] ?? [];
      for (const pid of list) {
        if (seen.has(pid) || !rosterById.has(pid)) continue;
        const assigned: TrainingZoneId = assignments[pid] ?? 'rest';
        if (assigned === z) {
          order[z].push(pid);
          seen.add(pid);
        }
      }
    }
  }

  // Append any remaining roster players missing from zoneOrder
  for (const p of state.roster) {
    if (seen.has(p.id)) continue;
    const assigned: TrainingZoneId = assignments[p.id] ?? 'rest';
    order[assigned].push(p.id);
    seen.add(p.id);
  }
  return order;
}

/**
 * Pure, single-source-of-truth evaluator for the persistent DailyTrainingPlan.
 * Determines which players are ACTIVE today (first N fit players per zone) vs
 * resting automatically in-place (LOW_FITNESS / OVER_CAP / WAITING_PARTNER / REST).
 */
export function evaluateDailyTrainingPlan(
  state: ClubSeasonState,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG
): DailyTrainingPlanEvaluation {
  const zoneOrder = ensureZoneOrder(state);
  const rosterById = new Map(state.roster.map((p) => [p.id, p]));
  const playerStatus: Record<PlayerId, TrainingSlotStatus> = {};
  const playerReasons: Record<PlayerId, string | undefined> = {};

  // REST zone
  for (const pid of zoneOrder.rest) {
    playerStatus[pid] = 'REST';
  }

  // SOLO zone (first 2 fit players train)
  const soloActive: Player[] = [];
  const soloCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.solo_drill : 0;
  for (const pid of zoneOrder.solo) {
    const p = rosterById.get(pid);
    if (!p) continue;
    if (config.fitnessCostEnabled && p.preMatchFitness - soloCost < MIN_FITNESS_FLOOR - 1e-9) {
      playerStatus[pid] = 'LOW_FITNESS';
      playerReasons[pid] = `体能 ${Math.round(p.preMatchFitness * 100)}%，自动轮休恢复`;
    } else if (soloActive.length < ZONE_CAPS.solo) {
      playerStatus[pid] = 'ACTIVE';
      soloActive.push(p);
    } else {
      playerStatus[pid] = 'OVER_CAP';
      playerReasons[pid] = `排队候补（专项上限 ${ZONE_CAPS.solo} 人），今日轮休`;
    }
  }

  // PAIR zone (first 2 fit outfielders train; 1 fit outfielder waits for partner)
  const pairEligible: Player[] = [];
  const pairCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.pair_chemistry : 0;
  for (const pid of zoneOrder.pair) {
    const p = rosterById.get(pid);
    if (!p) continue;
    if (p.position !== 'OUTFIELD') {
      playerStatus[pid] = 'OVER_CAP';
      playerReasons[pid] = '双人配合场仅限外场球员';
    } else if (config.fitnessCostEnabled && p.preMatchFitness - pairCost < MIN_FITNESS_FLOOR - 1e-9) {
      playerStatus[pid] = 'LOW_FITNESS';
      playerReasons[pid] = `体能 ${Math.round(p.preMatchFitness * 100)}%，自动轮休恢复`;
    } else if (pairEligible.length < ZONE_CAPS.pair) {
      pairEligible.push(p);
    } else {
      playerStatus[pid] = 'OVER_CAP';
      playerReasons[pid] = `排队候补（双人场上限 ${ZONE_CAPS.pair} 人），今日轮休`;
    }
  }
  const pairActive: Player[] = [];
  if (pairEligible.length === 2) {
    for (const p of pairEligible) {
      playerStatus[p.id] = 'ACTIVE';
      pairActive.push(p);
    }
  } else if (pairEligible.length === 1) {
    const soloInPair = pairEligible[0];
    playerStatus[soloInPair.id] = 'WAITING_PARTNER';
    playerReasons[soloInPair.id] = '等待搭档恢复或就位，今日自动轮休';
  }

  // TEAM zone (first 5 fit players: max 1 GK + up to 4 outfielders; needs >= 2 fit to run)
  const teamEligible: Player[] = [];
  let teamGkChosen = false;
  let teamOfCount = 0;
  const teamCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.team_scrimmage : 0;
  for (const pid of zoneOrder.team) {
    const p = rosterById.get(pid);
    if (!p) continue;
    if (config.fitnessCostEnabled && p.preMatchFitness - teamCost < MIN_FITNESS_FLOOR - 1e-9) {
      playerStatus[pid] = 'LOW_FITNESS';
      playerReasons[pid] = `体能 ${Math.round(p.preMatchFitness * 100)}%，自动轮休恢复`;
    } else if (p.position === 'GK') {
      if (!teamGkChosen && teamEligible.length < ZONE_CAPS.team) {
        teamGkChosen = true;
        teamEligible.push(p);
      } else {
        playerStatus[pid] = 'OVER_CAP';
        playerReasons[pid] = '合练门将上限 1 人，今日轮休';
      }
    } else {
      if (teamOfCount < 4 && teamEligible.length < ZONE_CAPS.team) {
        teamOfCount++;
        teamEligible.push(p);
      } else {
        playerStatus[pid] = 'OVER_CAP';
        playerReasons[pid] = `排队候补（合练上限 ${ZONE_CAPS.team} 人），今日轮休`;
      }
    }
  }
  const teamActive: Player[] = [];
  if (teamEligible.length >= 2) {
    for (const p of teamEligible) {
      playerStatus[p.id] = 'ACTIVE';
      teamActive.push(p);
    }
  } else if (teamEligible.length === 1) {
    const loner = teamEligible[0];
    playerStatus[loner.id] = 'WAITING_PARTNER';
    playerReasons[loner.id] = '合练需至少 2 名体能达标球员，今日自动轮休';
  }

  // Defensive fallback for any unassigned roster player
  for (const p of state.roster) {
    if (!playerStatus[p.id]) playerStatus[p.id] = 'REST';
  }

  const restingPlayers = state.roster.filter((p) => playerStatus[p.id] !== 'ACTIVE');

  return {
    playerStatus,
    playerReasons,
    zoneOrder,
    activePlayersByZone: {
      solo: soloActive,
      pair: pairActive,
      team: teamActive,
    },
    restingPlayers,
  };
}

/**
 * Returns all roster players currently assigned to a training zone in priority zoneOrder.
 */
export function getPlayersInTrainingZone(
  state: ClubSeasonState,
  zone: TrainingZoneId
): Player[] {
  const order = ensureZoneOrder(state);
  const byId = new Map(state.roster.map((p) => [p.id, p]));
  return order[zone].map((id) => byId.get(id)).filter((p): p is Player => Boolean(p));
}

export interface MoveZoneResult {
  ok: boolean;
  reason?: string;
  state: ClubSeasonState;
  evictedPlayerId?: PlayerId;
}

/**
 * Moves a roster player into exactly one training zone ('rest' | 'solo' | 'pair' | 'team').
 * - Rejects GK into 'pair'
 * - Allows low-fitness players to stay/be placed in any zone (auto-resting in place!)
 * - Appends to zoneOrder WITHOUT evicting existing occupants (first N fit train automatically!)
 * - Clears inheritedFromWeek marker once the manager modifies the plan
 */
export function movePlayerToTrainingZone(
  state: ClubSeasonState,
  playerId: PlayerId,
  targetZone: TrainingZoneId,
  _config: TrainingConfig = DEFAULT_TRAINING_CONFIG
): MoveZoneResult {
  const player = state.roster.find((p) => p.id === playerId);
  if (!player) {
    return { ok: false, reason: `找不到球员: ${playerId}`, state };
  }

  const currentZone: TrainingZoneId = state.trainingPlan.assignments[playerId] ?? 'rest';
  if (currentZone === targetZone) {
    return { ok: true, state };
  }

  if (targetZone === 'pair' && player.position === 'GK') {
    return { ok: false, reason: '双人配合场仅限外场球员', state };
  }

  const next = cloneState(state);
  const order = ensureZoneOrder(next);

  // Remove from previous zone list and append to target zone list (NO eviction!)
  for (const z of ALL_ZONES) {
    order[z] = order[z].filter((id) => id !== playerId);
  }
  order[targetZone].push(playerId);

  for (const p of next.roster) {
    if (!next.trainingPlan.assignments[p.id]) {
      next.trainingPlan.assignments[p.id] = 'rest';
    }
  }
  next.trainingPlan.assignments[playerId] = targetZone;
  next.trainingPlan.zoneOrder = order;
  if (targetZone === 'solo' && !next.trainingPlan.soloFocus[playerId]) {
    next.trainingPlan.soloFocus[playerId] = buildSmartSoloFocus(next, player);
  }
  next.trainingPlan.inheritedFromWeek = null;

  return { ok: true, state: next };
}

/**
 * Convenience helper moving the active starting 5 (from activeTactics) into the 'team' zone.
 * Low-fitness starters stay in 'team' and auto-rest in place via evaluateDailyTrainingPlan().
 */
export function assignStartersToTeamZone(
  state: ClubSeasonState,
  _config: TrainingConfig = DEFAULT_TRAINING_CONFIG
): { ok: boolean; reason?: string; state: ClubSeasonState; skippedLowFitness: PlayerId[] } {
  const next = cloneState(state);
  const order = ensureZoneOrder(next);
  const lineupMap = next.activeTactics.lineup as Record<string, PlayerId>;
  const starterIds: PlayerId[] = [];
  for (const pid of Object.values(lineupMap)) {
    if (next.roster.some((p) => p.id === pid) && !starterIds.includes(pid)) {
      starterIds.push(pid);
    }
  }

  // Move any previous 'team' occupants back to 'rest'
  for (const pid of order.team) {
    if (!starterIds.includes(pid)) {
      next.trainingPlan.assignments[pid] = 'rest';
      if (!order.rest.includes(pid)) order.rest.push(pid);
    }
  }
  // Remove starters from their old zones and place them into 'team' in lineup order
  for (const z of ALL_ZONES) {
    if (z === 'team') continue;
    order[z] = order[z].filter((id) => !starterIds.includes(id));
  }
  order.team = [...starterIds];
  for (const sid of starterIds) {
    next.trainingPlan.assignments[sid] = 'team';
  }

  next.trainingPlan.zoneOrder = order;
  next.trainingPlan.teamFormation = next.activeTactics.formation;
  next.trainingPlan.inheritedFromWeek = null;

  return { ok: true, state: next, skippedLowFitness: [] };
}

/**
 * Updates the solo drill focus (stat or style axis) for a player cleanly.
 */
export function setSoloPlayerFocus(
  state: ClubSeasonState,
  playerId: PlayerId,
  focus: SoloPlayerFocus
): { ok: boolean; reason?: string; state: ClubSeasonState } {
  const player = state.roster.find((p) => p.id === playerId);
  if (!player) {
    return { ok: false, reason: `找不到球员: ${playerId}`, state };
  }
  if (focus.mode === 'style' && player.position === 'GK') {
    return { ok: false, reason: '门将不支持外场球风倾向微调', state };
  }
  if (focus.mode === 'skill' && player.position === 'GK') {
    return { ok: false, reason: '门将不支持外场过人/二过一特技训练', state };
  }
  const next = cloneState(state);
  next.trainingPlan.soloFocus[playerId] = { ...focus };
  next.trainingPlan.inheritedFromWeek = null;
  return { ok: true, state: next };
}

/**
 * Toggles optional teamwork nudge consent for the pair chemistry zone.
 */
export function setPairNudgeTeamwork(state: ClubSeasonState, enabled: boolean): ClubSeasonState {
  const next = cloneState(state);
  next.trainingPlan.pairNudgeTeamwork = enabled;
  next.trainingPlan.inheritedFromWeek = null;
  return next;
}

/**
 * Changes the formation practiced in the 5v5 team scrimmage zone.
 */
export function setTeamTrainingFormation(state: ClubSeasonState, formation: FormationId): ClubSeasonState {
  const next = cloneState(state);
  next.trainingPlan.teamFormation = formation;
  next.trainingPlan.inheritedFromWeek = null;
  return next;
}

export interface DailyTrainingExecutionResult {
  ok: boolean;
  alreadyExecuted: boolean;
  state: ClubSeasonState;
  report: DailyTrainingReport;
  pairPreviewFrames: MatchFrame[];
  teamPreviewFrames: MatchFrame[];
  soloPreviewFrames: Record<PlayerId, MatchFrame[]>;
}

/**
 * Executes ALL populated zones in the persistent DailyTrainingPlan atomically in one click.
 * - Idempotent per (season, week) via trainingSettledWeek guard
 * - Does NOT wipe trainingPlan.assignments so Day 2+ inherits automatically
 * - Auto-pads 'team' zone up to 5 players with sparring teammates when 2..4 players assigned
 * - Recovers +WEEKLY_REST_RECOVERY fitness for 'rest' players when fitnessCostEnabled = true
 */
export function runDailyTrainingPlan(
  state: ClubSeasonState,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG,
  brainOverrides: BrainRegistryOverrides = {}
): DailyTrainingExecutionResult {
  if (
    state.trainingSettledWeek === state.week &&
    state.lastTrainingReport &&
    state.lastTrainingReport.season === state.season
  ) {
    return {
      ok: true,
      alreadyExecuted: true,
      state,
      report: state.lastTrainingReport,
      pairPreviewFrames: [],
      teamPreviewFrames: [],
      soloPreviewFrames: {},
    };
  }

  const next = cloneState(state);
  const plan = next.trainingPlan;
  const items: DailyTrainingZoneItem[] = [];
  const highlights: string[] = [];
  let pairPreviewFrames: MatchFrame[] = [];
  let teamPreviewFrames: MatchFrame[] = [];
  const soloPreviewFrames: Record<PlayerId, MatchFrame[]> = {};

  const activeParticipantIds = new Set<PlayerId>();
  const baseSeed = (next.seed ^ (next.season * 1999) ^ (next.week * 131)) | 0;

  const findRosterPlayer = (id: PlayerId) => next.roster.find((p) => p.id === id);
  const updateFitness = (id: PlayerId, cost: number) => {
    if (!config.fitnessCostEnabled || cost <= 0) return;
    const idx = next.roster.findIndex((p) => p.id === id);
    if (idx >= 0) {
      next.roster[idx] = {
        ...next.roster[idx],
        preMatchFitness: Math.max(MIN_FITNESS_FLOOR, +(next.roster[idx].preMatchFitness - cost).toFixed(4)),
      };
    }
  };

  // Ensure every roster player has a zone entry and compute single-source-of-truth evaluation
  for (const p of next.roster) {
    if (!plan.assignments[p.id]) plan.assignments[p.id] = 'rest';
  }
  const evaluation = evaluateDailyTrainingPlan(next, config);
  plan.zoneOrder = evaluation.zoneOrder;

  // 1) PAIR zone (2v2 + GK) — strictly active pair from evaluator
  const pairPlayers = evaluation.activePlayersByZone.pair;
  if (pairPlayers.length === 2) {
    const [pA, pB] = pairPlayers;
    const fitnessCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.pair_chemistry : 0;
    const sim = executeDrillScenario(
      next,
      {
        venue: 'pair_chemistry',
        playerAId: pA.id,
        playerBId: pB.id,
        nudgeTeamwork: plan.pairNudgeTeamwork,
      },
      brainOverrides,
      true
    );
    pairPreviewFrames = sim.frames;

    const pk = pairChemKey(pA.id, pB.id);
    const before = getPairChem(next.pairChemistry, pA.id, pB.id);
    const delta = Math.min(PAIR_CHEM_MAX_SESSION_GAIN, sim.assistedGoals * PAIR_CHEM_PER_ASSISTED_GOAL);
    const after = clamp(+(before + delta).toFixed(4), 0, 1);
    next.pairChemistry[pk] = after;
    const levelAfter = getPairChemistryLevel(after);

    const teamworkNudges: Array<{ playerId: PlayerId; from: number; to: number }> = [];
    if (plan.pairNudgeTeamwork && sim.assistedGoals > 0) {
      for (const pid of [pA.id, pB.id]) {
        const idx = next.roster.findIndex((p) => p.id === pid);
        const pl = next.roster[idx];
        if (pl && pl.position === 'OUTFIELD' && pl.style.teamwork < 0) {
          const from = pl.style.teamwork;
          const to = Math.min(0.0, +(from + PAIR_CHEM_TEAMWORK_NUDGE).toFixed(3));
          next.roster[idx] = { ...pl, style: { ...pl.style, teamwork: to } };
          teamworkNudges.push({ playerId: pid, from, to });
        }
      }
    }

    updateFitness(pA.id, fitnessCost);
    updateFitness(pB.id, fitnessCost);
    activeParticipantIds.add(pA.id);
    activeParticipantIds.add(pB.id);

    const wallPassesCompleted = sim.events.filter((e) => e.type === 'WALL_PASS' && e.team === 'HOME').length;
    const wpGain = Math.min(
      PAIR_WALL_PASS_MAX_SESSION_GAIN,
      PAIR_WALL_PASS_BASE_GAIN + (wallPassesCompleted + sim.assistedGoals) * PAIR_WALL_PASS_EVENT_BONUS
    );
    const wallPassDeltas: NonNullable<DailyTrainingZoneItem['detail']>['wallPassDeltas'] = [];
    for (const pid of [pA.id, pB.id]) {
      const idx = next.roster.findIndex((p) => p.id === pid);
      const pl = next.roster[idx];
      if (!pl || pl.position !== 'OUTFIELD') continue;
      const curSkills: PlayerSkills = pl.skills ? { ...pl.skills } : getDefaultSkillsForPlayer(pl);
      const wpFrom = curSkills.wallPass;
      const wpTo = clamp(+(wpFrom + wpGain).toFixed(4), 0, 1);
      next.roster[idx] = { ...pl, skills: { ...curSkills, wallPass: wpTo } };
      wallPassDeltas.push({ playerId: pid, from: wpFrom, to: wpTo, levelAfter: getSkillLevel(wpTo) });
    }

    const chemStr = delta > 0 ? `默契 +${delta.toFixed(2)}（Lv.${levelAfter}）` : `无助攻进球（默契 Lv.${levelAfter}）`;
    const wpStr = `撞墙 +${(wpGain * 100).toFixed(0)}%${wallPassesCompleted > 0 ? `（完成 ${wallPassesCompleted} 次）` : ''}`;
    const summary = `${pA.name} × ${pB.name}：${sim.assistedGoals} 次助攻进球，${chemStr} · ${wpStr}`;
    highlights.push(`双人配合 · ${summary}`);
    items.push({
      zone: 'pair',
      playerIds: [pA.id, pB.id],
      summary,
      fitnessCostApplied: fitnessCost,
      detail: {
        pairKey: pk,
        assistedGoals: sim.assistedGoals,
        wallPassesCompleted,
        wallPassDeltas,
        chemistryBefore: before,
        chemistryAfter: after,
        chemistryDelta: +(after - before).toFixed(4),
        chemistryLevelAfter: levelAfter,
        teamworkNudges: teamworkNudges.length > 0 ? teamworkNudges : undefined,
      },
    });
  } else if (evaluation.zoneOrder.pair.length > 0) {
    const waitingNames = evaluation.zoneOrder.pair
      .map((id) => findRosterPlayer(id)?.name ?? id)
      .join('、');
    items.push({
      zone: 'pair',
      playerIds: [...evaluation.zoneOrder.pair],
      summary: `双人配合场今日轮休（${waitingNames} 留区待恢复/补位）`,
      fitnessCostApplied: 0,
      detail: { skippedReason: '需要 2 名体能达标的外场球员才可开练' },
    });
  }

  // 2) SOLO zone — strictly active solo players from evaluator (first 2 fit)
  const soloPlayers = evaluation.activePlayersByZone.solo;
  for (const sp of soloPlayers) {
    const focus = plan.soloFocus[sp.id] ?? { mode: 'stat' };
    const fitnessCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.solo_drill : 0;

    const soloSeed = (baseSeed ^ 0x5101 ^ sp.id.length * 97) | 0;
    const isSkillMode = focus.mode === 'skill' && sp.position === 'OUTFIELD';
    const skillKey: PlayerSkillKey = focus.skillKey ?? 'dribbleBeat';
    const sc = isSkillMode
      ? buildSkillDrillScenario(sp, skillKey, soloSeed, true)
      : buildSoloDrillScenario(sp, soloSeed, true);
    const simResult = runScenario(sc, soloSeed, brainOverrides, false);
    soloPreviewFrames[sp.id] = simResult.frames;

    const idx = next.roster.findIndex((p) => p.id === sp.id);
    let updated = next.roster[idx];

    if (focus.mode === 'style' && updated.position === 'OUTFIELD' && focus.styleAxis && focus.styleDirection) {
      const axis = focus.styleAxis;
      const from = updated.style[axis];
      const to = clamp(+(from + focus.styleDirection * SOLO_STYLE_NUDGE).toFixed(3), -1, 1);
      updated = { ...updated, style: { ...updated.style, [axis]: to } };
      next.roster[idx] = updated;
      updateFitness(sp.id, fitnessCost);
      activeParticipantIds.add(sp.id);

      const summary = `${sp.name} 球风 ${axis} ${from.toFixed(2)} → ${to.toFixed(2)}`;
      highlights.push(`个人专项 · ${summary}`);
      items.push({
        zone: 'solo',
        playerIds: [sp.id],
        summary,
        fitnessCostApplied: fitnessCost,
        detail: { styleDelta: { axis, from, to } },
      });
    } else if (isSkillMode && updated.position === 'OUTFIELD') {
      const targetEventType = skillKey === 'dribbleBeat' ? 'DRIBBLE_BEAT' : 'WALL_PASS';
      const eventsTriggered = simResult.events.filter((e) => e.type === targetEventType && e.team === 'HOME').length;
      const achieved = eventsTriggered > 0 || simResult.homeScore > 0;
      const curSkills: PlayerSkills = updated.skills ? { ...updated.skills } : getDefaultSkillsForPlayer(updated);
      const from = curSkills[skillKey];
      const gain = SOLO_SKILL_BASE_GAIN + (achieved ? SOLO_SKILL_BONUS_GAIN : 0);
      const to = clamp(+(from + gain).toFixed(4), 0, 1);
      const levelAfter = getSkillLevel(to);
      updated = { ...updated, skills: { ...curSkills, [skillKey]: to } };
      next.roster[idx] = updated;
      updateFitness(sp.id, fitnessCost);
      activeParticipantIds.add(sp.id);

      const label = skillKey === 'dribbleBeat' ? '变向过人' : '撞墙二过一';
      const summary = `${sp.name} ${label} +${Math.round((to - from) * 100)}%（Lv.${levelAfter}）${achieved ? '（达标奖励）' : ''}`;
      highlights.push(`个人专项 · ${summary}`);
      items.push({
        zone: 'solo',
        playerIds: [sp.id],
        summary,
        fitnessCostApplied: fitnessCost,
        detail: {
          objectiveAchieved: achieved,
          skillDelta: { key: skillKey, from, to, levelAfter, eventsTriggered },
        },
      });
    } else {
      const achieved =
        updated.position === 'GK'
          ? simResult.diagnostics.saves > 0 || simResult.awayScore === 0
          : simResult.homeScore > 0;
      const totalBudget = SOLO_STAT_BASE_GAIN + (achieved ? SOLO_STAT_BONUS_GAIN : 0);
      const targetKeys = focus.targetStat && canApplyGrowth(updated, focus.targetStat, 1)
        ? [focus.targetStat]
        : pickDefaultSoloStats(updated);
      const statDeltas: Record<string, number> = {};
      let remaining = totalBudget;

      for (let i = 0; i < targetKeys.length && remaining > 0; i++) {
        const key = targetKeys[i];
        const share = i === targetKeys.length - 1 ? remaining : Math.ceil(remaining / (targetKeys.length - i));
        const res = applyGrowthStat(updated, key, share);
        if (res.applied > 0) {
          updated = res.player;
          statDeltas[key] = (statDeltas[key] ?? 0) + res.applied;
          remaining -= res.applied;
        }
      }
      if (remaining > 0) {
        const fallbackKeys = pickDefaultSoloStats(updated);
        for (const key of fallbackKeys) {
          if (remaining <= 0) break;
          const res = applyGrowthStat(updated, key, remaining);
          if (res.applied > 0) {
            updated = res.player;
            statDeltas[key] = (statDeltas[key] ?? 0) + res.applied;
            remaining -= res.applied;
          }
        }
      }

      next.roster[idx] = updated;
      updateFitness(sp.id, fitnessCost);
      activeParticipantIds.add(sp.id);

      const deltaParts = Object.entries(statDeltas).map(([k, v]) => `${k} +${v}`);
      const summary = deltaParts.length > 0
        ? `${sp.name} ${deltaParts.join('、')}${achieved ? '（达标奖励）' : ''}`
        : `${sp.name} 已达成长/偏科上限（维持状态）`;
      highlights.push(`个人专项 · ${summary}`);
      items.push({
        zone: 'solo',
        playerIds: [sp.id],
        summary,
        fitnessCostApplied: fitnessCost,
        detail: { statDeltas, objectiveAchieved: achieved },
      });
    }
  }

  // 3) TEAM zone — strictly active team players from evaluator (max 1 GK + 4 OF, >= 2 fit)
  const eligibleTeam = evaluation.activePlayersByZone.team;
  if (eligibleTeam.length >= 2) {
    const fitnessCost = config.fitnessCostEnabled ? VENUE_FITNESS_COST.team_scrimmage : 0;
    const lineupPlayers: Player[] = [...eligibleTeam];
    let padSeq = 1;
    if (!lineupPlayers.some((p) => p.position === 'GK')) {
      lineupPlayers.unshift(makeDummySparringPlayer(`scrim_pad_gk_${padSeq++}`, 'GK', 1, baseSeed + 801));
    }
    while (lineupPlayers.length < 5) {
      lineupPlayers.push(makeDummySparringPlayer(`scrim_pad_of_${padSeq++}`, 'OUTFIELD', 1, baseSeed + 810 + padSeq));
    }
    const final5 = [
      lineupPlayers.find((p) => p.position === 'GK')!,
      ...lineupPlayers.filter((p) => p.position === 'OUTFIELD').slice(0, 4),
    ];
    const formation = plan.teamFormation;
    const before = next.formationMastery[formation] ?? 0;
    const teamSeed = (baseSeed ^ 0x5505) | 0;
    const sc = buildTeamScrimmageScenario(final5, formation, next.pairChemistry, before, teamSeed, true);
    const simResult = runScenario(sc, teamSeed, brainOverrides, false);
    teamPreviewFrames = simResult.frames;

    const delta = TEAM_SCRIMMAGE_MASTERY_RATE * (1 - before);
    const after = clamp(+(before + delta).toFixed(4), 0, 1);
    next.formationMastery[formation] = after;

    for (const p of eligibleTeam) {
      updateFitness(p.id, fitnessCost);
      activeParticipantIds.add(p.id);
    }

    const padNote = eligibleTeam.length < 5 ? `（含 ${5 - eligibleTeam.length} 名陪练）` : '';
    const summary = `${formation} 阵型熟练度 +${(delta * 100).toFixed(1)}%（现 ${(after * 100).toFixed(1)}%）${padNote}`;
    highlights.push(`全队合练 · ${summary}`);
    items.push({
      zone: 'team',
      playerIds: eligibleTeam.map((p) => p.id),
      summary,
      fitnessCostApplied: fitnessCost,
      detail: {
        formation,
        masteryBefore: before,
        masteryAfter: after,
        masteryDelta: +(after - before).toFixed(4),
      },
    });
  } else if (evaluation.zoneOrder.team.length > 0) {
    items.push({
      zone: 'team',
      playerIds: [...evaluation.zoneOrder.team],
      summary: `全队合练场今日轮休（体能达标人数不足 2 人）`,
      fitnessCostApplied: 0,
      detail: { skippedReason: '至少需要 2 名体能达标球员才可开练' },
    });
  }

  // 4) REST zone recovery (once/week when fitnessCostEnabled = true)
  const restedPlayers = next.roster.filter((p) => !activeParticipantIds.has(p.id));
  const recoveredIds: PlayerId[] = [];
  if (config.fitnessCostEnabled) {
    for (const rp of restedPlayers) {
      const idx = next.roster.findIndex((p) => p.id === rp.id);
      if (idx >= 0 && next.roster[idx].preMatchFitness < 1.0) {
        next.roster[idx] = {
          ...next.roster[idx],
          preMatchFitness: Math.min(1.0, +(next.roster[idx].preMatchFitness + WEEKLY_REST_RECOVERY).toFixed(4)),
        };
        recoveredIds.push(rp.id);
      }
    }
  }
  items.push({
    zone: 'rest',
    playerIds: restedPlayers.map((p) => p.id),
    summary:
      config.fitnessCostEnabled && recoveredIds.length > 0
        ? `${recoveredIds.length} 名轮休球员恢复 +${Math.round(WEEKLY_REST_RECOVERY * 100)}% 体能`
        : `${restedPlayers.length} 名球员轮休待命`,
    fitnessCostApplied: 0,
    detail: { recoveredPlayers: recoveredIds },
  });

  // Update weekly tracking (KEEP trainingPlan.assignments INTACT for Day 2+ inheritance!)
  next.training.participantsThisWeek = [...activeParticipantIds];
  next.training.slotsLeft = 0;
  next.training.settledDrillIds.push(`DAILY-S${next.season}-W${next.week}`);
  next.trainingSettledWeek = next.week;

  const report: DailyTrainingReport = {
    season: next.season,
    week: next.week,
    executedAtSeed: baseSeed,
    items,
    highlights: highlights.length > 0 ? highlights : ['全员轮休蓄力，准备迎战'],
    totalActivePlayers: activeParticipantIds.size,
    totalRestedPlayers: restedPlayers.length,
  };
  next.lastTrainingReport = report;

  // Guard against any stale reference
  void findRosterPlayer;

  return {
    ok: true,
    alreadyExecuted: false,
    state: next,
    report,
    pairPreviewFrames,
    teamPreviewFrames,
    soloPreviewFrames,
  };
}

export interface ReconcileOptions {
  /** If defined, sets trainingPlan.inheritedFromWeek to this value */
  markInheritedFromWeek?: number | null;
  /** If true, keeps existing inheritedFromWeek value untouched */
  keepInherited?: boolean;
  /** If true (default), auto-rests players below fitness floor when config.fitnessCostEnabled is true */
  checkFitness?: boolean;
}

/**
 * Reconciles the persistent DailyTrainingPlan for a new week or roster mutation:
 * - Preserves EVERY surviving roster player's exact zone AND priority order (NEVER evicts low-fitness or over-cap!)
 * - Removes sold/retired players, places brand-new signings in 'rest'
 * - Defensively moves GK out of 'pair' if ever corrupted
 * - Populates informational autoRestedNotes for players resting in-place (LOW_FITNESS / WAITING_PARTNER)
 */
export function reconcileTrainingPlanForNextWeek(
  state: ClubSeasonState,
  config: TrainingConfig = DEFAULT_TRAINING_CONFIG,
  options: ReconcileOptions = {}
): ClubSeasonState {
  const next = cloneState(state);
  const prev = next.trainingPlan;
  const rosterById = new Map(next.roster.map((p) => [p.id, p]));
  const nextAssignments: Record<PlayerId, TrainingZoneId> = {};
  const nextSoloFocus: Record<PlayerId, SoloPlayerFocus> = {};

  // Carry over surviving players verbatim; new players start in 'rest'
  for (const p of next.roster) {
    let prevZone = prev.assignments[p.id] ?? 'rest';
    if (p.position === 'GK' && prevZone === 'pair') prevZone = 'rest';
    nextAssignments[p.id] = prevZone;
    if (prev.soloFocus[p.id]) {
      nextSoloFocus[p.id] = { ...prev.soloFocus[p.id] };
    }
  }

  // Drop focus entries for players no longer on roster
  for (const pid of Object.keys(nextSoloFocus)) {
    if (!rosterById.has(pid)) delete nextSoloFocus[pid];
  }

  next.trainingPlan = {
    assignments: nextAssignments,
    zoneOrder: prev.zoneOrder,
    soloFocus: nextSoloFocus,
    pairNudgeTeamwork: prev.pairNudgeTeamwork,
    teamFormation: prev.teamFormation,
    inheritedFromWeek: options.keepInherited
      ? prev.inheritedFromWeek
      : options.markInheritedFromWeek !== undefined
        ? options.markInheritedFromWeek
        : prev.inheritedFromWeek,
    autoRestedNotes: [],
  };

  // Rebuild clean zoneOrder preserving exact surviving priority order
  const cleanOrder = ensureZoneOrder(next);
  next.trainingPlan.zoneOrder = cleanOrder;

  // Informational notes only — NEVER evict players out of their assigned zone!
  const shouldCheckFitness = options.checkFitness !== false && config.fitnessCostEnabled;
  if (shouldCheckFitness) {
    const evalRes = evaluateDailyTrainingPlan(next, config);
    const notes: string[] = [];
    for (const p of next.roster) {
      const st = evalRes.playerStatus[p.id];
      if (st === 'LOW_FITNESS') {
        notes.push(`${p.name} 体能 ${Math.round(p.preMatchFitness * 100)}%，已留区自动轮休恢复（下轮达标自动参训）`);
      } else if (st === 'WAITING_PARTNER') {
        notes.push(`${p.name} 留区等待搭档恢复，本轮自动轮休`);
      }
    }
    next.trainingPlan.autoRestedNotes = notes;
  } else if (options.keepInherited) {
    next.trainingPlan.autoRestedNotes = [...prev.autoRestedNotes];
  }

  return next;
}
