/**
 * Shared client/server protocol for the Global Async Online Ladder (Cloudflare Worker + LeagueLadderDO).
 * Imported by both `worker/` and `web/app.ts` to guarantee schema & 60Hz replay parity.
 */

import type {
  BrainSpeciesId,
  FormationId,
  MentalityId,
  Player,
  Scenario,
} from '../engine/types';

export interface LadderClubSnapshot {
  clubId: string;
  clubName: string;
  clubMonogram: string;
  formation: FormationId;
  mentality: MentalityId;
  /** Exact 5 starting players: index 0 = GK, indices 1..4 = Outfield */
  starters: Player[];
  pairChemistry: Record<string, number>;
  formationMastery: Partial<Record<FormationId, number>>;
}

export interface LadderClubRow {
  clubId: string;
  clubName: string;
  clubMonogram: string;
  isBot: boolean;
  elo: number;
  played: number;
  wins: number;
  draws: number;
  losses: number;
  goalsFor: number;
  goalsAgainst: number;
  formation: FormationId;
  mentality: MentalityId;
  primarySpecies: BrainSpeciesId;
  speciesBreakdown: Record<BrainSpeciesId, number>;
  updatedAt: string;
}

export interface GlobalSpeciesRow {
  species: BrainSpeciesId;
  matches: number;
  wins: number;
  draws: number;
  losses: number;
  goalsFor: number;
  goalsAgainst: number;
  avgElo: number;
}

export interface LadderMatchRecord {
  matchId: string;
  matchSeed: number;
  homeClubId: string;
  homeClubName: string;
  homeMonogram: string;
  awayClubId: string;
  awayClubName: string;
  awayMonogram: string;
  homeScore: number;
  awayScore: number;
  homeEloDelta: number;
  awayEloDelta: number;
  staminaEnabled: boolean;
  playedAt: string;
}

export interface SyncClubRequest {
  clubSecret: string;
  snapshot: LadderClubSnapshot;
}

export interface SyncClubResponse {
  ok: true;
  club: LadderClubRow;
  rank: number;
  totalClubs: number;
}

export interface StandingsResponse {
  ok: true;
  clubs: LadderClubRow[];
  speciesLeaderboard: GlobalSpeciesRow[];
  recentMatches: LadderMatchRecord[];
  totalMatches: number;
  totalHumanClubs: number;
}

export interface ChallengeRequest {
  challengerClubId: string;
  clubSecret: string;
  opponentClubId?: string;
  staminaEnabled?: boolean;
  /** If provided, auto-syncs the challenger's latest lineup before simulating the match */
  snapshot?: LadderClubSnapshot;
}

export interface ChallengeResponse {
  ok: true;
  match: LadderMatchRecord;
  homeSnapshot: LadderClubSnapshot;
  awaySnapshot: LadderClubSnapshot;
  challengerSide: 'HOME' | 'AWAY';
  eloBefore: number;
  eloAfter: number;
  eloDelta: number;
  newRank: number;
  staminaEnabled: boolean;
  authoritative: {
    homeScore: number;
    awayScore: number;
    homeShots: number;
    awayShots: number;
  };
}

export interface LadderClubDetailResponse {
  ok: true;
  club: LadderClubRow;
  snapshot: LadderClubSnapshot;
  rank: number;
}

export interface LadderErrorResponse {
  ok: false;
  error: string;
}

export const LADDER_MATCH_DURATION_TICKS = 7200;

/**
 * Canonical Scenario builder shared identically between Cloudflare Worker (`LeagueLadderDO`)
 * and browser replay (`web/app.ts`) for 100% bit-for-bit deterministic replay parity.
 */
export function buildLadderMatchScenario(
  homeSnapshot: LadderClubSnapshot,
  awaySnapshot: LadderClubSnapshot,
  staminaEnabled: boolean,
  recordFrames = false
): Scenario {
  // Clone players with namespaced IDs on collision so two clubs with identical local IDs never collide
  const homeIds = new Set(homeSnapshot.starters.map((p) => p.id));
  const homePlayers = homeSnapshot.starters.map((p) => ({ ...p }));
  const awayIdMap = new Map<string, string>();
  const awayPlayers = awaySnapshot.starters.map((p, idx) => {
    const needsPrefix = homeIds.has(p.id);
    const id = needsPrefix ? `away_${idx}_${p.id}` : p.id;
    awayIdMap.set(p.id, id);
    return { ...p, id };
  });

  const mergedChem: Record<string, number> = {};
  for (const [k, v] of Object.entries(homeSnapshot.pairChemistry)) {
    mergedChem[k] = v;
  }
  for (const [k, v] of Object.entries(awaySnapshot.pairChemistry)) {
    const parts = k.split('|');
    if (parts.length !== 2) continue;
    const a = awayIdMap.get(parts[0]) ?? parts[0];
    const b = awayIdMap.get(parts[1]) ?? parts[1];
    const remappedKey = a < b ? `${a}|${b}` : `${b}|${a}`;
    mergedChem[remappedKey] = v;
  }

  return {
    id: `ladder_${homeSnapshot.clubId}_vs_${awaySnapshot.clubId}`,
    controlledSide: 'HOME',
    durationTicks: LADDER_MATCH_DURATION_TICKS,
    objective: 'MATCH_RESULT',
    matchConfig: {
      durationTicks: LADDER_MATCH_DURATION_TICKS,
      stamina: {
        enabled: staminaEnabled,
        capErosionEnabled: staminaEnabled,
      },
      recordFrames,
    },
    homeFormation: homeSnapshot.formation,
    awayFormation: awaySnapshot.formation,
    homeMentality: homeSnapshot.mentality,
    awayMentality: awaySnapshot.mentality,
    homePlayers,
    awayPlayers,
    homeMastery: homeSnapshot.formationMastery[homeSnapshot.formation] ?? 0.55,
    awayMastery: awaySnapshot.formationMastery[awaySnapshot.formation] ?? 0.55,
    pairChemistry: mergedChem,
  };
}
