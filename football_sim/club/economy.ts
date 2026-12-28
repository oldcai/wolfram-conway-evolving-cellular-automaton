/**
 * Club Economy, Transfer Market, Trial Scrimmage, Aging/Retirement,
 * Academy Rescue, Solvency Bailout & JSON Persistence (M4, SPEC v2.1 Section 7).
 */

import { clamp } from '../engine/ball';
import type { BrainRegistryOverrides } from '../engine/brains/registry';
import { runScenario } from '../engine/simulator';
import { FORMATION_TEMPLATES } from '../engine/tactics';
import {
  type FormationId,
  type FormationSelection,
  type MatchConfig,
  type MatchResult,
  type MentalityId,
  type Player,
  type PlayerId,
  type Scenario,
  type SeasonState,
  type TrainingConfig,
  getPairChem,
  pairChemKey,
} from '../engine/types';
import {
  ClubRng,
  type ClubSeasonState,
  USER_CLUB_ID,
  applyGrowthStat,
  buildMarketPool,
  computeSaleValue,
  computeWeeklyWage,
  createDefaultTrainingPlan,
  deriveClubMonogram,
  generateAcademyRescuePlayer,
  generateDoubleRoundRobinSchedule,
  getDefaultSkillsForPlayer,
  getPlayerOverall,
} from './generator';
import {
  DEFAULT_TRAINING_CONFIG,
  WEEKLY_REST_RECOVERY,
  reconcileTrainingPlanForNextWeek,
} from './training';

export const LEAGUE_ROUNDS_PER_SEASON = 14;
export const MIN_SQUAD_SIZE = 5;
export const MIN_GK_COUNT = 1;
export const MIN_OUTFIELD_COUNT = 4;

export const SPONSOR_INCOME: Record<1 | 2 | 3, number> = {
  3: 100,
  2: 150,
  1: 220,
};

export const MATCH_PRIZES: Record<1 | 2 | 3, { win: number; draw: number; loss: number }> = {
  3: { win: 500, draw: 250, loss: 120 },
  2: { win: 750, draw: 375, loss: 180 },
  1: { win: 1100, draw: 550, loss: 260 },
};

export const GOAL_BONUS_PER_GOAL = 30;
export const GOAL_BONUS_CAP = 4;
export const SEASON_RANK_BONUS: Record<number, number> = {
  1: 1200,
  2: 700,
  3: 350,
};

export const MARKET_LISTING_COUNT = 5;
export const MARKET_FREEZE_FEE = 50;
export const MARKET_TRIAL_FEE = 80;
export const MARKET_REROLL_BASE = 100;
export const MARKET_REROLL_STEP = 50;

export function getMarketRerollFee(rerollsUsed: number): number {
  return MARKET_REROLL_BASE + MARKET_REROLL_STEP * Math.max(0, rerollsUsed);
}

export function getWeekId(season: number, week: number): string {
  return `S${season}-W${week}`;
}

export function getSortedStandings(state: SeasonState): SeasonState['standings'] {
  return [...state.standings].sort((a, b) => {
    if (b.pts !== a.pts) return b.pts - a.pts;
    const gdA = a.gf - a.ga;
    const gdB = b.gf - b.ga;
    if (gdB !== gdA) return gdB - gdA;
    if (b.gf !== a.gf) return b.gf - a.gf;
    return a.teamId < b.teamId ? -1 : a.teamId > b.teamId ? 1 : 0;
  });
}

function cloneFullState(state: ClubSeasonState): ClubSeasonState {
  const clonedFocus: ClubSeasonState['trainingPlan']['soloFocus'] = {};
  if (state.trainingPlan?.soloFocus) {
    for (const [k, v] of Object.entries(state.trainingPlan.soloFocus)) {
      clonedFocus[k] = { ...v };
    }
  }
  return {
    ...state,
    settledWeeks: [...state.settledWeeks],
    trainingPlan: state.trainingPlan
      ? {
          assignments: { ...state.trainingPlan.assignments },
          zoneOrder: state.trainingPlan.zoneOrder
            ? {
                rest: [...(state.trainingPlan.zoneOrder.rest ?? [])],
                solo: [...(state.trainingPlan.zoneOrder.solo ?? [])],
                pair: [...(state.trainingPlan.zoneOrder.pair ?? [])],
                team: [...(state.trainingPlan.zoneOrder.team ?? [])],
              }
            : undefined,
          soloFocus: clonedFocus,
          pairNudgeTeamwork: state.trainingPlan.pairNudgeTeamwork,
          teamFormation: state.trainingPlan.teamFormation,
          inheritedFromWeek: state.trainingPlan.inheritedFromWeek,
          autoRestedNotes: [...state.trainingPlan.autoRestedNotes],
        }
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
    activeTactics: {
      formation: state.activeTactics.formation,
      lineup: { ...state.activeTactics.lineup },
    } as FormationSelection,
    bench: [...state.bench],
    pairChemistry: { ...state.pairChemistry },
    formationMastery: { ...state.formationMastery },
    market: {
      ...state.market,
      listings: state.market.listings.map((p) =>
        p.position === 'GK'
          ? { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap } }
          : { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap }, style: { ...p.style } }
      ),
      scoutedPlayerIds: [...state.market.scoutedPlayerIds],
    },
    training: {
      slotsLeft: state.training.slotsLeft,
      participantsThisWeek: [...state.training.participantsThisWeek],
      settledDrillIds: [...state.training.settledDrillIds],
    },
    fixtures: state.fixtures.map((f) => ({ ...f, score: f.score ? [f.score[0], f.score[1]] : undefined })),
    standings: state.standings.map((s) => ({ ...s })),
    aiClubs: state.aiClubs.map((c) => ({
      ...c,
      roster: c.roster.map((p) =>
        p.position === 'GK'
          ? { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap } }
          : { ...p, stats: { ...p.stats }, potentialCap: { ...p.potentialCap }, style: { ...p.style } }
      ),
    })),
  };
}

/**
 * Extracts the ordered 5 starters [GK, ...4 Outfield] from activeTactics.
 */
export function getActiveStarters(state: SeasonState): Player[] {
  const tpl = FORMATION_TEMPLATES[state.activeTactics.formation];
  const lineupMap = state.activeTactics.lineup as Record<string, PlayerId>;
  const picked: Player[] = [];
  const used = new Set<PlayerId>();

  for (const role of tpl.roles) {
    const pid = lineupMap[role];
    const pl = state.roster.find((p) => p.id === pid);
    if (pl && !used.has(pl.id)) {
      picked.push(pl);
      used.add(pl.id);
    }
  }
  // Defensive backfill if lineup had any stale ID
  if (!picked.some((p) => p.position === 'GK')) {
    const gk = state.roster.find((p) => p.position === 'GK' && !used.has(p.id));
    if (gk) { picked.unshift(gk); used.add(gk.id); }
  }
  for (const p of state.roster) {
    if (picked.length >= 5) break;
    if (!used.has(p.id) && p.position === 'OUTFIELD') {
      picked.push(p);
      used.add(p.id);
    }
  }
  return picked;
}

function getAiStarters(club: SeasonState['aiClubs'][number]): Player[] {
  const gk = club.roster.find((p) => p.position === 'GK')!;
  const outfield = club.roster.filter((p) => p.position === 'OUTFIELD').slice(0, 4);
  return [gk, ...outfield];
}

/**
 * Repairs activeTactics.lineup and bench so starting 5 always has 1 GK + 4 valid roster Outfielders.
 */
export function repairLineupAndBench(state: ClubSeasonState): void {
  const tpl = FORMATION_TEMPLATES[state.activeTactics.formation];
  const lineupMap = { ...(state.activeTactics.lineup as Record<string, PlayerId>) };
  const used = new Set<PlayerId>();

  const gkRole = 'GK';
  let gk = state.roster.find((p) => p.id === lineupMap[gkRole] && p.position === 'GK');
  if (!gk) gk = state.roster.find((p) => p.position === 'GK');
  if (gk) {
    lineupMap[gkRole] = gk.id;
    used.add(gk.id);
  }

  for (const role of tpl.roles) {
    if (role === 'GK') continue;
    let pl = state.roster.find((p) => p.id === lineupMap[role] && p.position === 'OUTFIELD' && !used.has(p.id));
    if (!pl) pl = state.roster.find((p) => p.position === 'OUTFIELD' && !used.has(p.id));
    if (pl) {
      lineupMap[role] = pl.id;
      used.add(pl.id);
    }
  }

  state.activeTactics = {
    formation: state.activeTactics.formation,
    lineup: lineupMap,
  } as FormationSelection;
  state.bench = state.roster.filter((p) => !used.has(p.id)).map((p) => p.id);
}

/**
 * Ensures the club ALWAYS has >= 5 players with >= 1 GK and >= 4 Outfielders via free non-sellable Academy Rescue.
 */
export function ensureMinimumSquad(state: ClubSeasonState): Player[] {
  const rescued: Player[] = [];
  let rescueSeq = state.roster.filter((p) => p.academyRescue).length + 1;

  while (state.roster.filter((p) => p.position === 'GK').length < MIN_GK_COUNT) {
    const youthGk = generateAcademyRescuePlayer('GK', state.season, rescueSeq++, state.seed);
    state.roster.push(youthGk);
    rescued.push(youthGk);
  }
  while (state.roster.filter((p) => p.position === 'OUTFIELD').length < MIN_OUTFIELD_COUNT) {
    const youthOf = generateAcademyRescuePlayer('OUTFIELD', state.season, rescueSeq++, state.seed);
    state.roster.push(youthOf);
    rescued.push(youthOf);
  }
  while (state.roster.length < MIN_SQUAD_SIZE) {
    const youth = generateAcademyRescuePlayer('OUTFIELD', state.season, rescueSeq++, state.seed);
    state.roster.push(youth);
    rescued.push(youth);
  }
  repairLineupAndBench(state);
  return rescued;
}

function hasSellableSurplus(state: SeasonState): boolean {
  const gks = state.roster.filter((p) => p.position === 'GK').length;
  const ofs = state.roster.filter((p) => p.position === 'OUTFIELD').length;
  return state.roster.some((p) => {
    if (p.academyRescue || state.roster.length <= MIN_SQUAD_SIZE) return false;
    if (p.position === 'GK') return gks > MIN_GK_COUNT;
    return ofs > MIN_OUTFIELD_COUNT;
  });
}

/**
 * Emergency solvency bailout: prevents negative-cash soft-locks when club cannot sell surplus.
 */
export function triggerEmergencyBailoutIfNeeded(state: ClubSeasonState, forceIfNegative = false): boolean {
  if (state.coins >= 0) return false;
  if (!forceIfNegative && hasSellableSurplus(state)) return false;

  state.coins = 0;
  state.bailoutsUsedThisSeason++;
  const userStanding = state.standings.find((s) => s.teamId === USER_CLUB_ID);
  if (userStanding && userStanding.pts > 0) {
    userStanding.pts = Math.max(0, userStanding.pts - 1);
  }
  return true;
}

export interface EconomyActionResult<T = undefined> {
  ok: boolean;
  error?: string;
  state: ClubSeasonState;
  data?: T;
}

function collectUsedLeagueNames(state: SeasonState): Set<string> {
  const used = new Set<string>();
  for (const p of state.roster) used.add(p.name);
  for (const c of state.aiClubs) {
    for (const p of c.roster) used.add(p.name);
  }
  return used;
}

export function rerollMarket(state: ClubSeasonState): EconomyActionResult<{ fee: number }> {
  const fee = getMarketRerollFee(state.market.rerollsUsed);
  if (state.coins < fee) {
    return { ok: false, error: `资金不足，刷新转会市场需要 ¥${fee}`, state };
  }
  const next = cloneFullState(state);
  next.coins -= fee;
  next.market.rerollsUsed++;
  const frozen = next.market.frozenPlayerId
    ? next.market.listings.find((p) => p.id === next.market.frozenPlayerId) ?? null
    : null;
  const rng = new ClubRng(next.seed ^ (next.season * 9973) ^ (next.week * 331) ^ (next.market.rerollsUsed * 7919));
  next.market.listings = buildMarketPool(
    rng,
    next.season,
    next.week,
    next.division,
    MARKET_LISTING_COUNT,
    frozen,
    collectUsedLeagueNames(next)
  );
  return { ok: true, state: next, data: { fee } };
}

export function toggleFreezeMarketPlayer(
  state: ClubSeasonState,
  playerId: PlayerId
): EconomyActionResult<{ frozen: boolean; fee: number }> {
  const listing = state.market.listings.find((p) => p.id === playerId);
  if (!listing) {
    return { ok: false, error: '市场列表中找不到该球员', state };
  }
  const next = cloneFullState(state);
  if (next.market.frozenPlayerId === playerId) {
    next.market.frozenPlayerId = null;
    return { ok: true, state: next, data: { frozen: false, fee: 0 } };
  }
  if (next.coins < MARKET_FREEZE_FEE) {
    return { ok: false, error: `资金不足，锁定球员需要 ¥${MARKET_FREEZE_FEE}`, state };
  }
  next.coins -= MARKET_FREEZE_FEE;
  next.market.frozenPlayerId = playerId;
  return { ok: true, state: next, data: { frozen: true, fee: MARKET_FREEZE_FEE } };
}

export interface TrialScrimmageReport {
  player: Player;
  result: MatchResult;
  frames: MatchResult['frames'];
  statsSummary: {
    goals: number;
    assists: number;
    shots: number;
    passesAttempted: number;
    passesCompleted: number;
    interceptions: number;
  };
  fee: number;
}

export function getRivalMentality(formation: FormationId): MentalityId {
  if (formation === '3-1') return 'PARK_THE_BUS';
  if (formation === '2-1-1') return 'ALL_OUT_ATTACK';
  return 'BALANCED';
}

export function setDefaultMentality(state: ClubSeasonState, mentality: MentalityId): ClubSeasonState {
  const next = cloneFullState(state);
  next.defaultMentality = mentality;
  return next;
}

/**
 * Updates the club's default formation (remapping current starters cleanly to the new roles)
 * AND syncs trainingPlan.teamFormation so 阵容战术 and 全队合练场 stay linked.
 */
export function setDefaultFormation(state: ClubSeasonState, formation: FormationId): ClubSeasonState {
  const next = cloneFullState(state);
  const currentStarters = getActiveStarters(next);
  const tpl = FORMATION_TEMPLATES[formation];
  const lineup: Record<string, PlayerId> = {};

  const gk = currentStarters.find((p) => p.position === 'GK') ?? next.roster.find((p) => p.position === 'GK');
  if (gk) lineup['GK'] = gk.id;

  const outfieldStarters = currentStarters.filter((p) => p.position === 'OUTFIELD');
  const outfieldRoles = tpl.roles.filter((r) => r !== 'GK');
  for (let i = 0; i < outfieldRoles.length; i++) {
    if (outfieldStarters[i]) lineup[outfieldRoles[i]] = outfieldStarters[i].id;
  }

  next.activeTactics = {
    formation,
    lineup,
  } as FormationSelection;
  next.trainingPlan.teamFormation = formation;
  repairLineupAndBench(next);
  return next;
}

/**
 * Runs a real 15s Trial Scrimmage on the unified Scenario runner so the manager scouts by eye
 * before signing. Reveals exact scouted traits without mutating squad fitness/chemistry.
 */
export function runTrialScrimmage(
  state: ClubSeasonState,
  targetPlayerId: PlayerId,
  options: { freeTrial?: boolean; overrides?: BrainRegistryOverrides } = {}
): EconomyActionResult<TrialScrimmageReport> {
  const fee = options.freeTrial ? 0 : MARKET_TRIAL_FEE;
  const idx = state.market.listings.findIndex((p) => p.id === targetPlayerId);
  if (idx < 0) {
    return { ok: false, error: '市场列表中找不到该试训球员', state };
  }
  if (state.coins < fee) {
    return { ok: false, error: `资金不足，试训考察需要 ¥${fee}`, state };
  }

  const next = cloneFullState(state);
  next.coins -= fee;
  const target: Player = { ...next.market.listings[idx], scouted: true };
  next.market.listings[idx] = target;
  if (!next.market.scoutedPlayerIds.includes(targetPlayerId)) {
    next.market.scoutedPlayerIds.push(targetPlayerId);
  }

  // Slot trial player into user's starting 5 (replacing matching position) vs rival club 0
  const starters = getActiveStarters(next);
  const homePlayers = [...starters];
  if (target.position === 'GK') {
    homePlayers[0] = target;
  } else {
    homePlayers[homePlayers.length - 1] = target;
  }
  const rival = next.aiClubs[next.week % next.aiClubs.length];
  const awayPlayers = getAiStarters(rival);
  const trialSeed = (next.seed ^ (next.season * 4421) ^ (next.week * 197) ^ idx * 613) | 0;

  const sc: Scenario = {
    id: `trial_${target.id}`,
    controlledSide: 'HOME',
    durationTicks: 900, // 15s
    objective: 'MATCH_RESULT',
    matchConfig: {
      durationTicks: 900,
      stamina: { enabled: false, capErosionEnabled: false },
      recordFrames: true,
      frameStride: 2,
    },
    homeFormation: next.activeTactics.formation,
    awayFormation: rival.formation,
    homeMentality: next.defaultMentality ?? 'BALANCED',
    awayMentality: getRivalMentality(rival.formation),
    homePlayers,
    awayPlayers,
    homeMastery: next.formationMastery[next.activeTactics.formation] ?? 0.5,
    awayMastery: 0.5,
    pairChemistry: { ...next.pairChemistry },
  };

  const result = runScenario(sc, trialSeed, options.overrides ?? {}, false);
  const rt = result.finalState.players.find((p) => p.player.id === target.id);

  return {
    ok: true,
    state: next,
    data: {
      player: target,
      result,
      frames: result.frames,
      statsSummary: {
        goals: rt?.goals ?? 0,
        assists: rt?.assists ?? 0,
        shots: rt?.shots ?? 0,
        passesAttempted: rt?.passesAttempted ?? 0,
        passesCompleted: rt?.passesCompleted ?? 0,
        interceptions: rt?.interceptions ?? 0,
      },
      fee,
    },
  };
}

export function signMarketPlayer(
  state: ClubSeasonState,
  playerId: PlayerId
): EconomyActionResult<{ player: Player; cost: number }> {
  if (state.coins < 0) {
    return { ok: false, error: '当前处于赤字状态，禁止引援', state };
  }
  const idx = state.market.listings.findIndex((p) => p.id === playerId);
  if (idx < 0) {
    return { ok: false, error: '市场列表中找不到该球员', state };
  }
  const player = state.market.listings[idx];
  if (state.coins < player.contractValue) {
    return { ok: false, error: `资金不足，签约需要 ¥${player.contractValue}`, state };
  }

  const next = cloneFullState(state);
  const signed = next.market.listings.splice(idx, 1)[0];
  signed.preMatchFitness = 1.0;
  // New transfer signings start untrained (0 skills & 0 pair chemistry with squad)
  signed.skills = { dribbleBeat: 0, wallPass: 0 };
  next.coins -= signed.contractValue;
  next.roster.push(signed);
  next.bench.push(signed.id);
  // Zero mid-week wage-dodge: signing mid-week incurs that week's wage immediately
  next.weeklyWageLiability += signed.weeklyWage;
  if (next.market.frozenPlayerId === playerId) {
    next.market.frozenPlayerId = null;
  }
  const reconciled = reconcileTrainingPlanForNextWeek(next, DEFAULT_TRAINING_CONFIG, {
    keepInherited: true,
    checkFitness: false,
  });

  return { ok: true, state: reconciled, data: { player: signed, cost: signed.contractValue } };
}

export function sellRosterPlayer(
  state: ClubSeasonState,
  playerId: PlayerId
): EconomyActionResult<{ player: Player; saleValue: number }> {
  const idx = state.roster.findIndex((p) => p.id === playerId);
  if (idx < 0) {
    return { ok: false, error: '阵容中找不到该球员', state };
  }
  const target = state.roster[idx];
  if (target.academyRescue) {
    return { ok: false, error: '青训应急球员不可出售', state };
  }
  if (state.roster.length <= MIN_SQUAD_SIZE) {
    return { ok: false, error: `阵容至少保留 ${MIN_SQUAD_SIZE} 名球员，无法出售`, state };
  }
  const gkCount = state.roster.filter((p) => p.position === 'GK').length;
  const ofCount = state.roster.filter((p) => p.position === 'OUTFIELD').length;
  if (target.position === 'GK' && gkCount <= MIN_GK_COUNT) {
    return { ok: false, error: '至少需要保留 1 名门将，无法出售', state };
  }
  if (target.position === 'OUTFIELD' && ofCount <= MIN_OUTFIELD_COUNT) {
    return { ok: false, error: `至少需要保留 ${MIN_OUTFIELD_COUNT} 名外场球员，无法出售`, state };
  }

  const next = cloneFullState(state);
  const removed = next.roster.splice(idx, 1)[0];
  const saleValue = computeSaleValue(removed);
  next.coins += saleValue;
  // NOTE: weeklyWageLiability is NOT reduced before settlement (owed for current week!)
  repairLineupAndBench(next);
  const reconciled = reconcileTrainingPlanForNextWeek(next, DEFAULT_TRAINING_CONFIG, {
    keepInherited: true,
    checkFitness: false,
  });

  return { ok: true, state: reconciled, data: { player: removed, saleValue } };
}

/**
 * Runs the user's current week league fixture on the unified 60Hz Scenario simulator.
 */
export function runUserLeagueMatch(
  state: ClubSeasonState,
  matchConfig?: Partial<MatchConfig>,
  overrides: BrainRegistryOverrides = {},
  trainingConfig: TrainingConfig = DEFAULT_TRAINING_CONFIG
): { fixture: SeasonState['fixtures'][number]; result: MatchResult; userIsHome: boolean } | null {
  const fixture = state.fixtures.find(
    (f) => f.week === state.week && !f.played && (f.homeTeamId === USER_CLUB_ID || f.awayTeamId === USER_CLUB_ID)
  );
  if (!fixture) return null;

  const userIsHome = fixture.homeTeamId === USER_CLUB_ID;
  const rivalId = userIsHome ? fixture.awayTeamId : fixture.homeTeamId;
  const rival = state.aiClubs.find((c) => c.teamId === rivalId)!;

  const userStarters = getActiveStarters(state);
  const rivalStarters = getAiStarters(rival);
  const durationTicks = matchConfig?.durationTicks ?? 7200;

  const cfg: MatchConfig = {
    durationTicks,
    stamina: matchConfig?.stamina ?? { enabled: true, capErosionEnabled: true },
    recordFrames: matchConfig?.recordFrames ?? true,
    frameStride: matchConfig?.frameStride ?? 2,
  };

  const userMentality: MentalityId = state.defaultMentality ?? 'BALANCED';
  const rivalMentality: MentalityId = getRivalMentality(rival.formation);

  const sc: Scenario = {
    id: `league_S${state.season}_W${state.week}_${fixture.homeTeamId}_vs_${fixture.awayTeamId}`,
    controlledSide: userIsHome ? 'HOME' : 'AWAY',
    durationTicks,
    objective: 'MATCH_RESULT',
    matchConfig: cfg,
    homeFormation: userIsHome ? state.activeTactics.formation : rival.formation,
    awayFormation: userIsHome ? rival.formation : state.activeTactics.formation,
    homeMentality: userIsHome ? userMentality : rivalMentality,
    awayMentality: userIsHome ? rivalMentality : userMentality,
    homePlayers: userIsHome ? userStarters : rivalStarters,
    awayPlayers: userIsHome ? rivalStarters : userStarters,
    homeMastery: userIsHome ? state.formationMastery[state.activeTactics.formation] : 0.55,
    awayMastery: userIsHome ? 0.55 : state.formationMastery[state.activeTactics.formation],
    pairChemistry: { ...state.pairChemistry },
  };

  const seed = (state.seed ^ (state.season * 10007) ^ (state.week * 617)) | 0;
  const result = runScenario(sc, seed, overrides, trainingConfig.fitnessCostEnabled);
  return { fixture, result, userIsHome };
}

export interface WeekSettlementSummary {
  weekId: string;
  userScore: [number, number]; // [userGF, userGA]
  outcome: 'WIN' | 'DRAW' | 'LOSS';
  sponsorIncome: number;
  prizeIncome: number;
  goalBonus: number;
  wagesPaid: number;
  netCashChange: number;
  bailoutTriggered: boolean;
  chemistryGains: Record<string, number>;
  advancedToOffseason: boolean;
}

export interface SettleWeekResult {
  alreadySettled: boolean;
  state: ClubSeasonState;
  summary: WeekSettlementSummary | null;
}

/**
 * Idempotent weekly match settlement & advancement.
 * Calling twice for the same (season, week) is a strict no-op (never pays/charges twice!).
 */
export function settleWeekAndAdvance(
  state: ClubSeasonState,
  userMatch?: { userGF: number; userGA: number; matchResult?: MatchResult; userIsHome?: boolean } | null,
  trainingConfig: TrainingConfig = DEFAULT_TRAINING_CONFIG
): SettleWeekResult {
  const weekId = getWeekId(state.season, state.week);
  if (state.lastSettledWeekId === weekId || state.settledWeeks.includes(weekId)) {
    return { alreadySettled: true, state, summary: null };
  }
  if (state.phase === 'OFFSEASON') {
    return { alreadySettled: true, state, summary: null };
  }

  const next = cloneFullState(state);
  const rng = new ClubRng(next.seed ^ (next.season * 7717) ^ (next.week * 991));

  let userGF = 0;
  let userGA = 0;
  let userPlayed = false;

  const addStanding = (teamId: string, gf: number, ga: number) => {
    const s = next.standings.find((x) => x.teamId === teamId);
    if (!s) return;
    s.played++;
    s.gf += gf;
    s.ga += ga;
    if (gf > ga) s.pts += 3;
    else if (gf === ga) s.pts += 1;
  };

  for (const fx of next.fixtures) {
    if (fx.week !== next.week || fx.played) continue;
    const isUser = fx.homeTeamId === USER_CLUB_ID || fx.awayTeamId === USER_CLUB_ID;
    if (isUser) {
      const userHome = fx.homeTeamId === USER_CLUB_ID;
      if (userMatch) {
        userGF = Math.max(0, Math.floor(userMatch.userGF));
        userGA = Math.max(0, Math.floor(userMatch.userGA));
      } else {
        // Default forfeit / auto loss if none supplied (e.g. stress test)
        userGF = 0;
        userGA = 3;
      }
      fx.score = userHome ? [userGF, userGA] : [userGA, userGF];
      fx.played = true;
      addStanding(fx.homeTeamId, fx.score[0], fx.score[1]);
      addStanding(fx.awayTeamId, fx.score[1], fx.score[0]);
      userPlayed = true;
    } else {
      // Fast deterministic AI-vs-AI scoreline weighted by squad overall
      const homeClub = next.aiClubs.find((c) => c.teamId === fx.homeTeamId);
      const awayClub = next.aiClubs.find((c) => c.teamId === fx.awayTeamId);
      const hOvr = homeClub ? homeClub.roster.reduce((a, p) => a + getPlayerOverall(p), 0) / homeClub.roster.length : 55;
      const aOvr = awayClub ? awayClub.roster.reduce((a, p) => a + getPlayerOverall(p), 0) / awayClub.roster.length : 55;
      const edge = (hOvr - aOvr) / 18;
      const hg = clamp(Math.round(rng.float(0.6, 3.6) + edge), 0, 6);
      const ag = clamp(Math.round(rng.float(0.5, 3.4) - edge), 0, 6);
      fx.score = [hg, ag];
      fx.played = true;
      addStanding(fx.homeTeamId, hg, ag);
      addStanding(fx.awayTeamId, ag, hg);
    }
  }

  // Compute match & sponsor income - owed weekly wages
  const outcome: 'WIN' | 'DRAW' | 'LOSS' = userGF > userGA ? 'WIN' : userGF === userGA ? 'DRAW' : 'LOSS';
  const sponsorIncome = SPONSOR_INCOME[next.division];
  const prizes = MATCH_PRIZES[next.division];
  const prizeIncome = userPlayed ? (outcome === 'WIN' ? prizes.win : outcome === 'DRAW' ? prizes.draw : prizes.loss) : 0;
  const goalBonus = userPlayed ? Math.min(GOAL_BONUS_CAP, userGF) * GOAL_BONUS_PER_GOAL : 0;
  const wagesPaid = next.weeklyWageLiability;
  const netCashChange = sponsorIncome + prizeIncome + goalBonus - wagesPaid;
  next.coins += netCashChange;

  // Emergency bailout if negative & cannot sell any surplus players
  const bailoutTriggered = triggerEmergencyBailoutIfNeeded(next, false);

  // Organic pair chemistry gains for starters playing together (+0.02 + 0.03 per assisted goal, cap +0.08)
  const chemistryGains: Record<string, number> = {};
  if (userPlayed) {
    const starterOutfield = getActiveStarters(next).filter((p) => p.position === 'OUTFIELD');
    const assistBonus = new Map<string, number>();
    if (userMatch?.matchResult) {
      for (const ev of userMatch.matchResult.events) {
        if (ev.type === 'GOAL' && ev.actorId && ev.targetId) {
          const pk = pairChemKey(ev.actorId, ev.targetId);
          assistBonus.set(pk, (assistBonus.get(pk) ?? 0) + 0.03);
        }
      }
    }
    for (let i = 0; i < starterOutfield.length; i++) {
      for (let j = i + 1; j < starterOutfield.length; j++) {
        const a = starterOutfield[i].id;
        const b = starterOutfield[j].id;
        const pk = pairChemKey(a, b);
        const gain = Math.min(0.08, 0.02 + (assistBonus.get(pk) ?? 0));
        const before = getPairChem(next.pairChemistry, a, b);
        const after = clamp(+(before + gain).toFixed(4), 0, 1);
        next.pairChemistry[pk] = after;
        chemistryGains[pk] = +(after - before).toFixed(4);
      }
    }
  }

  // Non-training participants recover +0.12 preMatchFitness once/week
  // (Skip if runDailyTrainingPlan already applied rest recovery for this week!)
  const alreadyRecoveredByDailyPlan = next.trainingSettledWeek === next.week;
  if (!alreadyRecoveredByDailyPlan) {
    const restedSet = new Set(next.training.participantsThisWeek);
    for (let i = 0; i < next.roster.length; i++) {
      const p = next.roster[i];
      if (!restedSet.has(p.id)) {
        next.roster[i] = {
          ...p,
          preMatchFitness: Math.min(1.0, +(p.preMatchFitness + WEEKLY_REST_RECOVERY).toFixed(4)),
        };
      }
    }
  }

  // Record idempotency guards BEFORE advancing week
  const prevWeek = next.week;
  if (userPlayed) {
    next.matchesCompleted = (next.matchesCompleted ?? 0) + 1;
  }
  next.lastSettledWeekId = weekId;
  next.settledWeeks.push(weekId);

  // Reset weekly state & recompute wage liability for next week
  next.training = {
    slotsLeft: trainingConfig.weeklySlots,
    participantsThisWeek: [],
    settledDrillIds: [],
  };
  next.trainingSettledWeek = null;
  next.weeklyWageLiability = next.roster.reduce((sum, p) => sum + p.weeklyWage, 0);

  let advancedToOffseason = false;
  let finalState = next;
  if (next.week >= LEAGUE_ROUNDS_PER_SEASON) {
    next.phase = 'OFFSEASON';
    advancedToOffseason = true;
  } else {
    next.week++;
    next.phase = 'PREPARATION';
    const frozen = next.market.frozenPlayerId
      ? next.market.listings.find((p) => p.id === next.market.frozenPlayerId) ?? null
      : null;
    next.market = {
      listings: buildMarketPool(
        rng,
        next.season,
        next.week,
        next.division,
        MARKET_LISTING_COUNT,
        frozen,
        collectUsedLeagueNames(next)
      ),
      frozenPlayerId: frozen ? frozen.id : null,
      rerollsUsed: 0,
      scoutedPlayerIds: next.market.scoutedPlayerIds,
    };
    finalState = reconcileTrainingPlanForNextWeek(next, trainingConfig, {
      markInheritedFromWeek: prevWeek,
      checkFitness: true,
    });
  }

  return {
    alreadySettled: false,
    state: finalState,
    summary: {
      weekId,
      userScore: [userGF, userGA],
      outcome,
      sponsorIncome,
      prizeIncome,
      goalBonus,
      wagesPaid,
      netCashChange,
      bailoutTriggered,
      chemistryGains,
      advancedToOffseason,
    },
  };
}

export interface OffseasonSummary {
  previousSeason: number;
  finalRank: number;
  rankBonus: number;
  previousDivision: 1 | 2 | 3;
  newDivision: 1 | 2 | 3;
  promoted: boolean;
  relegated: boolean;
  retiredPlayers: Player[];
  rescuedPlayers: Player[];
  agedPlayersCount: number;
  youthGrownIds: PlayerId[];
  bailoutTriggered: boolean;
}

/**
 * Atomic offseason transition: rank bonus, promotion/relegation, aging, retirement,
 * Academy Rescue, emergency solvency guarantee, new 14-round double round-robin schedule.
 */
export function advanceOffseason(
  state: ClubSeasonState,
  trainingConfig: TrainingConfig = DEFAULT_TRAINING_CONFIG
): { state: ClubSeasonState; summary: OffseasonSummary } {
  const next = cloneFullState(state);
  const rng = new ClubRng(next.seed ^ (next.season * 31337) ^ 0x0ff5);

  const sorted = getSortedStandings(next);
  const finalRank = sorted.findIndex((s) => s.teamId === USER_CLUB_ID) + 1;
  const rankBonus = SEASON_RANK_BONUS[finalRank] ?? 0;
  next.coins += rankBonus;

  const previousDivision = next.division;
  let newDivision: 1 | 2 | 3 = previousDivision;
  let promoted = false;
  let relegated = false;
  if (finalRank <= 2 && previousDivision > 1) {
    newDivision = (previousDivision - 1) as 1 | 2 | 3;
    promoted = true;
  } else if (finalRank >= sorted.length - 1 && previousDivision < 3) {
    newDivision = (previousDivision + 1) as 1 | 2 | 3;
    relegated = true;
  }
  next.division = newDivision;

  // Age, youth growth (18..23), veteran decline (30+), and retirement
  const retiredPlayers: Player[] = [];
  const survivors: Player[] = [];
  const youthGrownIds: PlayerId[] = [];

  for (const p of next.roster) {
    let aged: Player = { ...p, age: p.age + 1, preMatchFitness: 1.0 };

    if (aged.age >= aged.retirementAge) {
      retiredPlayers.push(aged);
      continue;
    }

    // Youth passive growth (+1 via canApplyGrowth)
    if (aged.age >= 18 && aged.age <= 23) {
      const keys = aged.position === 'GK'
        ? (['reflex', 'positioning', 'rush', 'distribution', 'physical', 'stamina'] as const)
        : (['pace', 'stamina', 'agility', 'control', 'power', 'accuracy'] as const);
      const start = rng.int(0, keys.length - 1);
      for (let k = 0; k < keys.length; k++) {
        const key = keys[(start + k) % keys.length];
        const res = applyGrowthStat(aged, key, 1);
        if (res.applied > 0) {
          aged = res.player;
          youthGrownIds.push(aged.id);
          break;
        }
      }
    }

    // Veteran decline (30+)
    if (aged.age >= 30) {
      const d1 = rng.int(2, 3);
      const d2 = rng.int(2, 3);
      if (aged.position === 'GK') {
        const rDrop = Math.min(d1, aged.stats.rush - 20);
        const sDrop = Math.min(d2, aged.stats.stamina - 20);
        aged = {
          ...aged,
          stats: {
            ...aged.stats,
            rush: aged.stats.rush - rDrop,
            stamina: aged.stats.stamina - sDrop,
          },
          careerDecline: aged.careerDecline + rDrop + sDrop,
        };
      } else {
        const pDrop = Math.min(d1, aged.stats.pace - 20);
        const sDrop = Math.min(d2, aged.stats.stamina - 20);
        aged = {
          ...aged,
          stats: {
            ...aged.stats,
            pace: aged.stats.pace - pDrop,
            stamina: aged.stats.stamina - sDrop,
          },
          careerDecline: aged.careerDecline + pDrop + sDrop,
        };
      }
    }

    // Revalue non-rescue contracts cleanly for new season
    if (!aged.academyRescue) {
      const ovrFactor = clamp(getPlayerOverall(aged) / 60, 0.7, 1.5);
      const ageFactor = aged.age >= 31 ? 0.85 : aged.age <= 23 ? 1.08 : 1.0;
      const newVal = Math.max(250, Math.round(aged.contractValue * (0.94 + 0.08 * ovrFactor) * ageFactor));
      aged = {
        ...aged,
        contractValue: newVal,
        weeklyWage: computeWeeklyWage(newVal),
      };
    }

    survivors.push(aged);
  }

  next.roster = survivors;
  const rescuedPlayers = ensureMinimumSquad(next);
  const bailoutTriggered = triggerEmergencyBailoutIfNeeded(next, true);

  const previousSeason = next.season;
  next.season++;
  next.week = 1;
  next.phase = 'PREPARATION';
  next.bailoutsUsedThisSeason = 0;

  const allTeamIds = [USER_CLUB_ID, ...next.aiClubs.map((c) => c.teamId)];
  next.fixtures = generateDoubleRoundRobinSchedule(allTeamIds);
  next.standings = [
    { teamId: USER_CLUB_ID, name: next.clubName, pts: 0, gf: 0, ga: 0, played: 0 },
    ...next.aiClubs.map((c) => ({ teamId: c.teamId, name: c.name, pts: 0, gf: 0, ga: 0, played: 0 })),
  ];
  next.training = {
    slotsLeft: trainingConfig.weeklySlots,
    participantsThisWeek: [],
    settledDrillIds: [],
  };
  next.trainingSettledWeek = null;
  next.lastTrainingReport = null;
  next.weeklyWageLiability = next.roster.reduce((sum, p) => sum + p.weeklyWage, 0);

  const frozen = next.market.frozenPlayerId
    ? next.market.listings.find((p) => p.id === next.market.frozenPlayerId) ?? null
    : null;
  next.market = {
    listings: buildMarketPool(
      rng,
      next.season,
      1,
      next.division,
      MARKET_LISTING_COUNT,
      frozen,
      collectUsedLeagueNames(next)
    ),
    frozenPlayerId: frozen ? frozen.id : null,
    rerollsUsed: 0,
    scoutedPlayerIds: next.market.scoutedPlayerIds,
  };

  const reconciled = reconcileTrainingPlanForNextWeek(next, trainingConfig, {
    markInheritedFromWeek: null,
    checkFitness: true,
  });

  return {
    state: reconciled,
    summary: {
      previousSeason,
      finalRank,
      rankBonus,
      previousDivision,
      newDivision,
      promoted,
      relegated,
      retiredPlayers,
      rescuedPlayers,
      agedPlayersCount: survivors.length,
      youthGrownIds,
      bailoutTriggered,
    },
  };
}

/**
 * Clean JSON serializer for localStorage persistence.
 */
export function serializeSeasonState(state: SeasonState | ClubSeasonState): string {
  return JSON.stringify(state);
}

/**
 * Validated JSON deserializer for localStorage persistence.
 */
export function deserializeSeasonState(json: string): ClubSeasonState {
  const parsed = JSON.parse(json) as Partial<ClubSeasonState>;
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Invalid season save payload: expected object');
  }
  if (parsed.schemaVersion !== 1) {
    throw new Error(`Unsupported save schemaVersion: ${String(parsed.schemaVersion)}`);
  }
  if (!Array.isArray(parsed.roster) || !Array.isArray(parsed.fixtures) || !Array.isArray(parsed.standings)) {
    throw new Error('Invalid season save payload: missing roster/fixtures/standings');
  }
  if (!parsed.activeTactics || !parsed.pairChemistry || !parsed.formationMastery || !parsed.market || !parsed.training) {
    throw new Error('Invalid season save payload: missing core state slices');
  }
  const settledWeeks = Array.isArray(parsed.settledWeeks)
    ? [...parsed.settledWeeks]
    : parsed.lastSettledWeekId
      ? [parsed.lastSettledWeekId]
      : [];
  const hasValidPlan =
    parsed.trainingPlan &&
    typeof parsed.trainingPlan === 'object' &&
    parsed.trainingPlan.assignments &&
    typeof parsed.trainingPlan.assignments === 'object';
  const trainingPlan = hasValidPlan
    ? {
        assignments: { ...parsed.trainingPlan!.assignments },
        zoneOrder: parsed.trainingPlan!.zoneOrder
          ? {
              rest: Array.isArray(parsed.trainingPlan!.zoneOrder.rest) ? [...parsed.trainingPlan!.zoneOrder.rest] : [],
              solo: Array.isArray(parsed.trainingPlan!.zoneOrder.solo) ? [...parsed.trainingPlan!.zoneOrder.solo] : [],
              pair: Array.isArray(parsed.trainingPlan!.zoneOrder.pair) ? [...parsed.trainingPlan!.zoneOrder.pair] : [],
              team: Array.isArray(parsed.trainingPlan!.zoneOrder.team) ? [...parsed.trainingPlan!.zoneOrder.team] : [],
            }
          : undefined,
        soloFocus: parsed.trainingPlan!.soloFocus ? { ...parsed.trainingPlan!.soloFocus } : {},
        pairNudgeTeamwork: Boolean(parsed.trainingPlan!.pairNudgeTeamwork),
        teamFormation: parsed.trainingPlan!.teamFormation ?? parsed.activeTactics.formation,
        inheritedFromWeek:
          typeof parsed.trainingPlan!.inheritedFromWeek === 'number'
            ? parsed.trainingPlan!.inheritedFromWeek
            : null,
        autoRestedNotes: Array.isArray(parsed.trainingPlan!.autoRestedNotes)
          ? [...parsed.trainingPlan!.autoRestedNotes]
          : [],
      }
    : createDefaultTrainingPlan(parsed.roster, parsed.activeTactics.formation, null);

function ensurePlayerSkills(player: Player): Player {
  const s = player.skills;
  if (s && Number.isFinite(s.dribbleBeat) && Number.isFinite(s.wallPass)) {
    return {
      ...player,
      skills: {
        dribbleBeat: clamp(s.dribbleBeat, 0, 1),
        wallPass: clamp(s.wallPass, 0, 1),
      },
    };
  }
  return {
    ...player,
    skills: getDefaultSkillsForPlayer(player),
  };
}

  const state: ClubSeasonState = {
    ...(parsed as ClubSeasonState),
    roster: parsed.roster.map(ensurePlayerSkills),
    aiClubs: Array.isArray(parsed.aiClubs)
      ? parsed.aiClubs.map((c) => ({ ...c, roster: c.roster.map(ensurePlayerSkills) }))
      : [],
    market: {
      ...parsed.market,
      listings: Array.isArray(parsed.market.listings) ? parsed.market.listings.map(ensurePlayerSkills) : [],
    },
    settledWeeks,
    bailoutsUsedThisSeason: typeof parsed.bailoutsUsedThisSeason === 'number' ? parsed.bailoutsUsedThisSeason : 0,
    clubMonogram:
      typeof parsed.clubMonogram === 'string' && parsed.clubMonogram.trim().length > 0
        ? parsed.clubMonogram
        : deriveClubMonogram(typeof parsed.clubName === 'string' ? parsed.clubName : 'FC'),
    clubRenamed: Boolean(parsed.clubRenamed),
    renamePromptDismissed: Boolean(parsed.renamePromptDismissed),
    matchesCompleted: typeof parsed.matchesCompleted === 'number' ? parsed.matchesCompleted : 0,
    defaultMentality:
      parsed.defaultMentality === 'PARK_THE_BUS' ||
      parsed.defaultMentality === 'BALANCED' ||
      parsed.defaultMentality === 'ALL_OUT_ATTACK'
        ? parsed.defaultMentality
        : 'BALANCED',
    trainingPlan,
    lastTrainingReport: parsed.lastTrainingReport ?? null,
    trainingSettledWeek: typeof parsed.trainingSettledWeek === 'number' ? parsed.trainingSettledWeek : null,
  };
  return reconcileTrainingPlanForNextWeek(state, DEFAULT_TRAINING_CONFIG, {
    keepInherited: true,
    checkFitness: false,
  });
}

// =============================================================================
// Post-Match 1–2 Club Rename Onboarding API
// =============================================================================

/**
 * Returns true if the manager should be gently prompted to rename their starter club
 * (only after matches 1–2, and never after renaming or dismissing).
 */
export function shouldPromptClubRename(state: ClubSeasonState): boolean {
  const matches = state.matchesCompleted ?? 0;
  return !state.clubRenamed && !state.renamePromptDismissed && matches >= 1 && matches <= 2;
}

/**
 * Renames the user's club (2–16 chars after trimming), updates crest monogram and league standings row,
 * and marks rename onboarding complete.
 */
export function renameUserClub(
  state: ClubSeasonState,
  newName: string
): EconomyActionResult<{ clubName: string; clubMonogram: string }> {
  const trimmed = newName.trim();
  if (trimmed.length < 2 || trimmed.length > 16) {
    return {
      ok: false,
      error: '俱乐部名称长度需为 2–16 个字符',
      state,
    };
  }
  const next = cloneFullState(state);
  const monogram = deriveClubMonogram(trimmed);
  next.clubName = trimmed;
  next.clubMonogram = monogram;
  next.clubRenamed = true;
  next.renamePromptDismissed = true;
  const userStanding = next.standings.find((s) => s.teamId === USER_CLUB_ID);
  if (userStanding) userStanding.name = trimmed;
  return {
    ok: true,
    state: next,
    data: { clubName: trimmed, clubMonogram: monogram },
  };
}

/**
 * Dismisses the club rename onboarding prompt without changing the club name.
 */
export function dismissClubRenamePrompt(state: ClubSeasonState): ClubSeasonState {
  const next = cloneFullState(state);
  next.renamePromptDismissed = true;
  return next;
}
