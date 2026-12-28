/**
 * LeagueLadderDO — Authoritative Global Async 5v5 Ladder Durable Object (SQLite-backed).
 * - Persists clubs, match history, and global AI-species telemetry in Cloudflare DO SQLite
 * - Seeds 8 distinct NPC ladder clubs (1120..1280 Elo across all 4 AI schools) on first boot
 * - Validates & anti-cheat clamps incoming club snapshots + enforces clubSecret ownership
 * - Runs the exact shared 60Hz deterministic `runScenario()` engine (~37ms) so the browser
 *   replays the identical match bit-for-bit from `{ matchSeed, homeSnapshot, awaySnapshot }`
 */

import {
  ClubRng,
  GK_STAT_KEYS,
  OUTFIELD_STAT_KEYS,
  PHASE1_SPECIES,
  STAT_MAX,
  STAT_MIN,
  deriveClubMonogram,
  generatePlayer,
  getDefaultSkillsForPlayer,
} from '../club/generator';
import { clamp } from '../engine/ball';
import { runScenario } from '../engine/simulator';
import type {
  BrainSpeciesId,
  FormationId,
  GkPlayer,
  GkStats,
  LinearBrainWeights,
  MentalityId,
  OutfieldPlayer,
  OutfieldStats,
  Player,
} from '../engine/types';
import weightsBundle from '../training/weights_default.json';
import type { CfDurableObjectState, CfSqlStorage, WorkerEnv } from './cf_types';
import {
  type ChallengeRequest,
  type ChallengeResponse,
  type GlobalSpeciesRow,
  type LadderClubDetailResponse,
  type LadderClubRow,
  type LadderClubSnapshot,
  type LadderErrorResponse,
  type LadderMatchRecord,
  type StandingsResponse,
  type SyncClubRequest,
  type SyncClubResponse,
  buildLadderMatchScenario,
} from './protocol';

const DEFAULT_LINEAR_WEIGHTS: LinearBrainWeights = (
  weightsBundle as { weights: LinearBrainWeights }
).weights;

export const MAX_STAT_SUM = 428; // Tier 4 ceiling (410) + max career growth (18)
export const INITIAL_HUMAN_ELO = 1200;
export const ELO_K_FACTOR = 28;

const VALID_FORMATIONS: readonly FormationId[] = ['1-2-1', '2-2', '2-1-1', '3-1'];
const VALID_MENTALITIES: readonly MentalityId[] = ['PARK_THE_BUS', 'BALANCED', 'ALL_OUT_ATTACK'];
const VALID_SPECIES: readonly BrainSpeciesId[] = [
  'rule_utility',
  'cmaes_linear',
  'sparse_growth_rnn',
  'nca_local_field',
];
const ALL_SPECIES_KEYS: readonly BrainSpeciesId[] = [
  'rule_utility',
  'cmaes_linear',
  'cmaes_mlp',
  'sparse_growth_rnn',
  'nca_local_field',
];

export interface EloUpdateResult {
  homeNew: number;
  awayNew: number;
  homeDelta: number;
  awayDelta: number;
}

export function computeEloUpdate(
  homeElo: number,
  awayElo: number,
  homeScore: number,
  awayScore: number,
  kFactor = ELO_K_FACTOR
): EloUpdateResult {
  const expectedHome = 1 / (1 + Math.pow(10, (awayElo - homeElo) / 400));
  const actualHome = homeScore > awayScore ? 1 : homeScore === awayScore ? 0.5 : 0;
  const homeDelta = Math.round(kFactor * (actualHome - expectedHome));
  const awayDelta = -homeDelta;
  return {
    homeNew: Math.max(400, homeElo + homeDelta),
    awayNew: Math.max(400, awayElo + awayDelta),
    homeDelta,
    awayDelta,
  };
}

export async function hashSecret(secret: string): Promise<string> {
  const bytes = new TextEncoder().encode(`dd-fc-ladder-v1:${secret}`);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  const arr = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < arr.length; i++) {
    hex += arr[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function emptySpeciesBreakdown(): Record<BrainSpeciesId, number> {
  return {
    rule_utility: 0,
    cmaes_linear: 0,
    cmaes_mlp: 0,
    sparse_growth_rnn: 0,
    nca_local_field: 0,
  };
}

export function computeSpeciesSummary(starters: readonly Player[]): {
  primarySpecies: BrainSpeciesId;
  speciesBreakdown: Record<BrainSpeciesId, number>;
} {
  const breakdown = emptySpeciesBreakdown();
  for (let i = 0; i < starters.length; i++) {
    const sp = starters[i].brainSpecies;
    if (sp in breakdown) breakdown[sp]++;
  }
  let primary: BrainSpeciesId = 'cmaes_linear';
  let bestCount = -1;
  for (const sp of PHASE1_SPECIES) {
    if (breakdown[sp] > bestCount) {
      bestCount = breakdown[sp];
      primary = sp;
    }
  }
  return { primarySpecies: primary, speciesBreakdown: breakdown };
}

function clampAndCapSixStats(
  raw: Record<string, unknown> | undefined,
  keys: readonly string[],
  maxSum = MAX_STAT_SUM
): Record<string, number> {
  const vals: number[] = [];
  for (let i = 0; i < keys.length; i++) {
    const v = Number(raw?.[keys[i]]);
    vals.push(Math.round(clamp(Number.isFinite(v) ? v : 55, STAT_MIN, STAT_MAX)));
  }

  let sum = 0;
  for (let i = 0; i < vals.length; i++) sum += vals[i];

  if (sum > maxSum) {
    // Proportionally scale surplus above STAT_MIN down until sum <= maxSum
    const minTotal = STAT_MIN * keys.length;
    const targetSurplus = Math.max(0, maxSum - minTotal);
    const actualSurplus = Math.max(1, sum - minTotal);
    const ratio = targetSurplus / actualSurplus;
    for (let i = 0; i < vals.length; i++) {
      vals[i] = Math.round(clamp(STAT_MIN + (vals[i] - STAT_MIN) * ratio, STAT_MIN, STAT_MAX));
    }
    // Trim any rounding residue deterministically from the highest stats
    sum = vals.reduce((a, b) => a + b, 0);
    while (sum > maxSum) {
      let bestIdx = 0;
      for (let i = 1; i < vals.length; i++) {
        if (vals[i] > vals[bestIdx]) bestIdx = i;
      }
      if (vals[bestIdx] <= STAT_MIN) break;
      vals[bestIdx]--;
      sum--;
    }
  }

  const out: Record<string, number> = {};
  for (let i = 0; i < keys.length; i++) {
    out[keys[i]] = vals[i];
  }
  return out;
}

function sanitizeId(raw: unknown, fallback: string): string {
  const s = typeof raw === 'string' ? raw.trim().replace(/[^a-zA-Z0-9_-]/g, '') : '';
  return s.length >= 2 && s.length <= 64 ? s : fallback;
}

function sanitizeClubName(raw: unknown): string {
  const cleaned = typeof raw === 'string' ? raw.trim().replace(/\s+/g, ' ') : '';
  if (cleaned.length < 2) return '星火联 FC';
  return cleaned.slice(0, 16);
}

function sanitizeMonogram(raw: unknown, clubName: string): string {
  const cleaned = typeof raw === 'string' ? raw.trim().toUpperCase().replace(/[^A-Z0-9]/g, '') : '';
  if (cleaned.length >= 2) return cleaned.slice(0, 2);
  return deriveClubMonogram(clubName);
}

function sanitizeSpecies(raw: unknown): BrainSpeciesId {
  if (typeof raw === 'string' && (VALID_SPECIES as readonly string[]).includes(raw)) {
    return raw as BrainSpeciesId;
  }
  return 'cmaes_linear';
}

function sanitizeFormation(raw: unknown): FormationId {
  if (typeof raw === 'string' && (VALID_FORMATIONS as readonly string[]).includes(raw)) {
    return raw as FormationId;
  }
  return '1-2-1';
}

function sanitizeMentality(raw: unknown): MentalityId {
  if (typeof raw === 'string' && (VALID_MENTALITIES as readonly string[]).includes(raw)) {
    return raw as MentalityId;
  }
  return 'BALANCED';
}

function sanitizePlayer(raw: unknown, idx: number, expectedPos: 'GK' | 'OUTFIELD'): Player {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const id = sanitizeId(obj.id, `p_${expectedPos.toLowerCase()}_${idx}`);
  const nameRaw = typeof obj.name === 'string' ? obj.name.trim() : '';
  const name = nameRaw.length > 0 ? nameRaw.slice(0, 16) : `球员${idx + 1}`;
  const age = Math.round(clamp(Number(obj.age) || 23, 17, 38));
  const tierRaw = Number(obj.tier);
  const tier = (tierRaw === 1 || tierRaw === 2 || tierRaw === 3 || tierRaw === 4 ? tierRaw : 2) as 1 | 2 | 3 | 4;
  const archetypeTag =
    typeof obj.archetypeTag === 'string' && obj.archetypeTag.trim().length > 0
      ? obj.archetypeTag.trim().slice(0, 16)
      : expectedPos === 'GK'
        ? '门线反应王'
        : '全能中场';
  const brainSpecies = sanitizeSpecies(obj.brainSpecies);
  const preMatchFitness = clamp(Number.isFinite(Number(obj.preMatchFitness)) ? Number(obj.preMatchFitness) : 1.0, 0.6, 1.0);

  const rawSkills = (obj.skills && typeof obj.skills === 'object' ? obj.skills : undefined) as
    | Record<string, unknown>
    | undefined;
  const fallbackSkills = getDefaultSkillsForPlayer({ position: expectedPos, archetypeTag });
  const dribbleBeat = clamp(
    Number.isFinite(Number(rawSkills?.dribbleBeat)) ? Number(rawSkills?.dribbleBeat) : fallbackSkills.dribbleBeat,
    0,
    1
  );
  const wallPass = clamp(
    Number.isFinite(Number(rawSkills?.wallPass)) ? Number(rawSkills?.wallPass) : fallbackSkills.wallPass,
    0,
    1
  );

  const base = {
    id,
    name,
    age,
    retirementAge: 35,
    tier,
    initialBudget: 360,
    archetypeTag,
    brainSpecies,
    skills: { dribbleBeat, wallPass },
    careerGrowthUsed: Math.round(clamp(Number(obj.careerGrowthUsed) || 0, 0, 18)),
    careerDecline: Math.max(0, Number(obj.careerDecline) || 0),
    preMatchFitness,
    contractValue: Math.round(clamp(Number(obj.contractValue) || 900, 100, 20000)),
    weeklyWage: Math.round(clamp(Number(obj.weeklyWage) || 50, 10, 2000)),
    academyRescue: Boolean(obj.academyRescue),
    scouted: true,
  };

  if (expectedPos === 'GK') {
    const stats = clampAndCapSixStats(
      obj.stats as Record<string, unknown> | undefined,
      GK_STAT_KEYS as readonly string[]
    ) as unknown as GkStats;
    const gk: GkPlayer = {
      ...base,
      position: 'GK',
      stats,
      potentialCap: { ...stats },
    };
    return gk;
  }

  const stats = clampAndCapSixStats(
    obj.stats as Record<string, unknown> | undefined,
    OUTFIELD_STAT_KEYS as readonly string[]
  ) as unknown as OutfieldStats;
  const rawStyle = (obj.style && typeof obj.style === 'object' ? obj.style : {}) as Record<string, unknown>;
  const ofPlayer: OutfieldPlayer = {
    ...base,
    position: 'OUTFIELD',
    stats,
    potentialCap: { ...stats },
    style: {
      verticality: clamp(Number(rawStyle.verticality) || 0, -1, 1),
      teamwork: clamp(Number(rawStyle.teamwork) || 0, -1, 1),
      aggression: clamp(Number(rawStyle.aggression) || 0, -1, 1),
      forwardRuns: clamp(Number(rawStyle.forwardRuns) || 0, -1, 1),
    },
  };
  return ofPlayer;
}

/**
 * Validates and anti-cheat clamps an untrusted client `LadderClubSnapshot`.
 * Enforces exact 1 GK (index 0) + 4 Outfield (indices 1..4), stat bounds [20..95],
 * max 6-axis stat sum <= 428, playstyle [-1..1], skills [0..1], chemistry [0..1].
 */
export function sanitizeAndValidateSnapshot(
  raw: unknown
): { ok: true; snapshot: LadderClubSnapshot } | { ok: false; error: string } {
  if (!raw || typeof raw !== 'object') {
    return { ok: false, error: '无效的球队快照数据' };
  }
  const obj = raw as Record<string, unknown>;
  const clubId = sanitizeId(obj.clubId, '');
  if (!clubId) {
    return { ok: false, error: '无效的 clubId（需 2–64 位字母数字/下划线）' };
  }
  const clubName = sanitizeClubName(obj.clubName);
  const clubMonogram = sanitizeMonogram(obj.clubMonogram, clubName);
  const formation = sanitizeFormation(obj.formation);
  const mentality = sanitizeMentality(obj.mentality);

  if (!Array.isArray(obj.starters) || obj.starters.length !== 5) {
    return { ok: false, error: '首发名单必须正好包含 5 名球员（1 门将 + 4 外场）' };
  }

  const gks: unknown[] = [];
  const outfielders: unknown[] = [];
  for (let i = 0; i < obj.starters.length; i++) {
    const p = obj.starters[i] as Record<string, unknown> | null;
    if (p && p.position === 'GK') gks.push(p);
    else outfielders.push(p);
  }
  if (gks.length !== 1 || outfielders.length !== 4) {
    return { ok: false, error: '首发名单必须正好包含 1 名门将和 4 名外场球员' };
  }

  const starters: Player[] = [
    sanitizePlayer(gks[0], 0, 'GK'),
    ...outfielders.map((p, i) => sanitizePlayer(p, i + 1, 'OUTFIELD')),
  ];

  // Deduplicate starter IDs if malformed client repeated an ID
  const seenIds = new Set<string>();
  for (let i = 0; i < starters.length; i++) {
    if (seenIds.has(starters[i].id)) {
      starters[i] = { ...starters[i], id: `${starters[i].id}_${i}` };
    }
    seenIds.add(starters[i].id);
  }

  const pairChemistry: Record<string, number> = {};
  if (obj.pairChemistry && typeof obj.pairChemistry === 'object') {
    const entries = Object.entries(obj.pairChemistry as Record<string, unknown>);
    for (let i = 0; i < entries.length && i < 32; i++) {
      const [k, v] = entries[i];
      if (typeof k === 'string' && k.includes('|') && k.length <= 130) {
        const num = Number(v);
        if (Number.isFinite(num)) {
          pairChemistry[k] = clamp(num, 0, 1);
        }
      }
    }
  }

  const formationMastery: Partial<Record<FormationId, number>> = {};
  if (obj.formationMastery && typeof obj.formationMastery === 'object') {
    const fm = obj.formationMastery as Record<string, unknown>;
    for (const f of VALID_FORMATIONS) {
      const num = Number(fm[f]);
      if (Number.isFinite(num)) {
        formationMastery[f] = clamp(num, 0, 1);
      }
    }
  }

  return {
    ok: true,
    snapshot: {
      clubId,
      clubName,
      clubMonogram,
      formation,
      mentality,
      starters,
      pairChemistry,
      formationMastery,
    },
  };
}

interface BotSeedSpec {
  clubId: string;
  clubName: string;
  clubMonogram: string;
  formation: FormationId;
  mentality: MentalityId;
  elo: number;
  tier: 1 | 2 | 3;
  species: [BrainSpeciesId, BrainSpeciesId, BrainSpeciesId, BrainSpeciesId, BrainSpeciesId];
  seed: number;
}

const NPC_LADDER_SEEDS: readonly BotSeedSpec[] = [
  {
    clubId: 'bot_xinghe_rnn',
    clubName: '星河脉冲 FC',
    clubMonogram: 'XH',
    formation: '2-1-1',
    mentality: 'ALL_OUT_ATTACK',
    elo: 1280,
    tier: 3,
    species: ['rule_utility', 'sparse_growth_rnn', 'sparse_growth_rnn', 'sparse_growth_rnn', 'sparse_growth_rnn'],
    seed: 9101,
  },
  {
    clubId: 'bot_chiyan_cma',
    clubName: '赤焰演化竞技',
    clubMonogram: 'CY',
    formation: '1-2-1',
    mentality: 'BALANCED',
    elo: 1255,
    tier: 3,
    species: ['cmaes_linear', 'cmaes_linear', 'cmaes_linear', 'cmaes_linear', 'cmaes_linear'],
    seed: 9102,
  },
  {
    clubId: 'bot_xuantie_bus',
    clubName: '玄铁堡垒联',
    clubMonogram: 'XT',
    formation: '3-1',
    mentality: 'PARK_THE_BUS',
    elo: 1230,
    tier: 2,
    species: ['rule_utility', 'cmaes_linear', 'rule_utility', 'cmaes_linear', 'sparse_growth_rnn'],
    seed: 9103,
  },
  {
    clubId: 'bot_canglan_mix',
    clubName: '沧澜混合学院',
    clubMonogram: 'CL',
    formation: '2-2',
    mentality: 'BALANCED',
    elo: 1205,
    tier: 2,
    species: ['rule_utility', 'cmaes_linear', 'sparse_growth_rnn', 'nca_local_field', 'cmaes_linear'],
    seed: 9104,
  },
  {
    clubId: 'bot_lingfeng_rule',
    clubName: '凌风学院派',
    clubMonogram: 'LF',
    formation: '1-2-1',
    mentality: 'BALANCED',
    elo: 1185,
    tier: 2,
    species: ['rule_utility', 'rule_utility', 'rule_utility', 'rule_utility', 'rule_utility'],
    seed: 9105,
  },
  {
    clubId: 'bot_yuansheng_nca',
    clubName: '元胞波动联队',
    clubMonogram: 'YB',
    formation: '2-2',
    mentality: 'BALANCED',
    elo: 1165,
    tier: 2,
    species: ['nca_local_field', 'nca_local_field', 'nca_local_field', 'nca_local_field', 'nca_local_field'],
    seed: 9106,
  },
  {
    clubId: 'bot_kuanglang_atk',
    clubName: '狂浪快攻队',
    clubMonogram: 'KL',
    formation: '2-1-1',
    mentality: 'ALL_OUT_ATTACK',
    elo: 1140,
    tier: 1,
    species: ['rule_utility', 'nca_local_field', 'sparse_growth_rnn', 'cmaes_linear', 'sparse_growth_rnn'],
    seed: 9107,
  },
  {
    clubId: 'bot_qingshan_youth',
    clubName: '青山青训营',
    clubMonogram: 'QS',
    formation: '3-1',
    mentality: 'PARK_THE_BUS',
    elo: 1120,
    tier: 1,
    species: ['rule_utility', 'nca_local_field', 'rule_utility', 'nca_local_field', 'cmaes_linear'],
    seed: 9108,
  },
];

function buildNpcSnapshot(spec: BotSeedSpec): LadderClubSnapshot {
  const rng = new ClubRng(spec.seed);
  const usedNames = new Set<string>();
  const starters: Player[] = [
    generatePlayer(rng, {
      id: `${spec.clubId}_gk`,
      position: 'GK',
      tier: spec.tier,
      brainSpecies: spec.species[0],
      usedNames,
      scouted: true,
    }),
    generatePlayer(rng, {
      id: `${spec.clubId}_p1`,
      position: 'OUTFIELD',
      tier: spec.tier,
      brainSpecies: spec.species[1],
      usedNames,
      scouted: true,
    }),
    generatePlayer(rng, {
      id: `${spec.clubId}_p2`,
      position: 'OUTFIELD',
      tier: spec.tier,
      brainSpecies: spec.species[2],
      usedNames,
      scouted: true,
    }),
    generatePlayer(rng, {
      id: `${spec.clubId}_p3`,
      position: 'OUTFIELD',
      tier: spec.tier,
      brainSpecies: spec.species[3],
      usedNames,
      scouted: true,
    }),
    generatePlayer(rng, {
      id: `${spec.clubId}_p4`,
      position: 'OUTFIELD',
      tier: spec.tier,
      brainSpecies: spec.species[4],
      usedNames,
      scouted: true,
    }),
  ];

  const a = starters[2].id;
  const b = starters[4].id;
  const pairKey = a < b ? `${a}|${b}` : `${b}|${a}`;

  return {
    clubId: spec.clubId,
    clubName: spec.clubName,
    clubMonogram: spec.clubMonogram,
    formation: spec.formation,
    mentality: spec.mentality,
    starters,
    pairChemistry: { [pairKey]: 0.35 + (spec.tier - 1) * 0.15 },
    formationMastery: { [spec.formation]: 0.55 + (spec.tier - 1) * 0.12 },
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
    },
  });
}

interface DbClubRow {
  club_id: string;
  secret_hash: string;
  club_name: string;
  club_monogram: string;
  is_bot: number;
  elo: number;
  played: number;
  wins: number;
  draws: number;
  losses: number;
  goals_for: number;
  goals_against: number;
  formation: string;
  mentality: string;
  primary_species: string;
  snapshot_json: string;
  updated_at: string;
}

interface DbMatchRow {
  match_id: string;
  match_seed: number;
  home_club_id: string;
  away_club_id: string;
  home_name: string;
  away_name: string;
  home_mono: string;
  away_mono: string;
  home_score: number;
  away_score: number;
  home_elo_delta: number;
  away_elo_delta: number;
  stamina_enabled: number;
  played_at: string;
}

interface DbSpeciesRow {
  species: string;
  matches: number;
  wins: number;
  draws: number;
  losses: number;
  goals_for: number;
  goals_against: number;
}

export class LeagueLadderDO {
  private readonly sql: CfSqlStorage;
  private initialized = false;

  constructor(ctx: CfDurableObjectState, _env?: WorkerEnv) {
    this.sql = ctx.storage.sql;
  }

  private ensureInitialized(): void {
    if (this.initialized) return;

    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS clubs (
        club_id TEXT PRIMARY KEY,
        secret_hash TEXT NOT NULL,
        club_name TEXT NOT NULL,
        club_monogram TEXT NOT NULL,
        is_bot INTEGER NOT NULL DEFAULT 0,
        elo INTEGER NOT NULL DEFAULT 1200,
        played INTEGER NOT NULL DEFAULT 0,
        wins INTEGER NOT NULL DEFAULT 0,
        draws INTEGER NOT NULL DEFAULT 0,
        losses INTEGER NOT NULL DEFAULT 0,
        goals_for INTEGER NOT NULL DEFAULT 0,
        goals_against INTEGER NOT NULL DEFAULT 0,
        formation TEXT NOT NULL DEFAULT '1-2-1',
        mentality TEXT NOT NULL DEFAULT 'BALANCED',
        primary_species TEXT NOT NULL DEFAULT 'cmaes_linear',
        snapshot_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
    `);

    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        match_seed INTEGER NOT NULL,
        home_club_id TEXT NOT NULL,
        away_club_id TEXT NOT NULL,
        home_name TEXT NOT NULL,
        away_name TEXT NOT NULL,
        home_mono TEXT NOT NULL,
        away_mono TEXT NOT NULL,
        home_score INTEGER NOT NULL,
        away_score INTEGER NOT NULL,
        home_elo_delta INTEGER NOT NULL,
        away_elo_delta INTEGER NOT NULL,
        stamina_enabled INTEGER NOT NULL DEFAULT 1,
        played_at TEXT NOT NULL
      );
    `);

    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS species_stats (
        species TEXT PRIMARY KEY,
        matches INTEGER NOT NULL DEFAULT 0,
        wins INTEGER NOT NULL DEFAULT 0,
        draws INTEGER NOT NULL DEFAULT 0,
        losses INTEGER NOT NULL DEFAULT 0,
        goals_for INTEGER NOT NULL DEFAULT 0,
        goals_against INTEGER NOT NULL DEFAULT 0
      );
    `);

    // Ensure all 4 active species rows exist in species_stats
    for (const sp of VALID_SPECIES) {
      this.sql.exec(
        `INSERT OR IGNORE INTO species_stats (species, matches, wins, draws, losses, goals_for, goals_against) VALUES (?, 0, 0, 0, 0, 0, 0)`,
        sp
      );
    }

    // Seed 8 distinct NPC ladder clubs on first boot if clubs table is empty
    const cntRows = this.sql.exec<{ cnt: number }>(`SELECT COUNT(*) AS cnt FROM clubs`).toArray();
    const clubCount = Number(cntRows[0]?.cnt ?? 0);
    if (clubCount === 0) {
      const now = new Date().toISOString();
      for (const spec of NPC_LADDER_SEEDS) {
        const snap = buildNpcSnapshot(spec);
        const { primarySpecies } = computeSpeciesSummary(snap.starters);
        this.sql.exec(
          `INSERT INTO clubs (
            club_id, secret_hash, club_name, club_monogram, is_bot, elo,
            played, wins, draws, losses, goals_for, goals_against,
            formation, mentality, primary_species, snapshot_json, updated_at
          ) VALUES (?, ?, ?, ?, 1, ?, 0, 0, 0, 0, 0, 0, ?, ?, ?, ?, ?)`,
          spec.clubId,
          `BOT_LOCKED_${spec.clubId}`,
          snap.clubName,
          snap.clubMonogram,
          spec.elo,
          snap.formation,
          snap.mentality,
          primarySpecies,
          JSON.stringify(snap),
          now
        );
      }
    }

    this.initialized = true;
  }

  private mapClubRow(row: DbClubRow): LadderClubRow {
    let breakdown = emptySpeciesBreakdown();
    try {
      const snap = JSON.parse(row.snapshot_json) as LadderClubSnapshot;
      if (snap && Array.isArray(snap.starters)) {
        breakdown = computeSpeciesSummary(snap.starters).speciesBreakdown;
      }
    } catch {
      // keep default empty breakdown
    }
    return {
      clubId: row.club_id,
      clubName: row.club_name,
      clubMonogram: row.club_monogram,
      isBot: Boolean(row.is_bot),
      elo: Number(row.elo),
      played: Number(row.played),
      wins: Number(row.wins),
      draws: Number(row.draws),
      losses: Number(row.losses),
      goalsFor: Number(row.goals_for),
      goalsAgainst: Number(row.goals_against),
      formation: sanitizeFormation(row.formation),
      mentality: sanitizeMentality(row.mentality),
      primarySpecies: sanitizeSpecies(row.primary_species),
      speciesBreakdown: breakdown,
      updatedAt: row.updated_at,
    };
  }

  private getOrderedClubs(): DbClubRow[] {
    return this.sql
      .exec<DbClubRow>(
        `SELECT * FROM clubs ORDER BY elo DESC, (goals_for - goals_against) DESC, wins DESC, club_id ASC`
      )
      .toArray();
  }

  private getClubRank(clubId: string, ordered?: DbClubRow[]): number {
    const list = ordered ?? this.getOrderedClubs();
    const idx = list.findIndex((c) => c.club_id === clubId);
    return idx >= 0 ? idx + 1 : list.length + 1;
  }

  private async upsertClubSnapshot(
    clubSecret: string,
    rawSnapshot: unknown
  ): Promise<
    | { ok: true; club: LadderClubRow; snapshot: LadderClubSnapshot; rank: number; totalClubs: number }
    | { ok: false; status: number; error: string }
  > {
    if (typeof clubSecret !== 'string' || clubSecret.trim().length < 6 || clubSecret.length > 128) {
      return { ok: false, status: 400, error: '无效的俱乐部密钥（clubSecret 需 6–128 位）' };
    }
    const validated = sanitizeAndValidateSnapshot(rawSnapshot);
    if (!validated.ok) {
      return { ok: false, status: 400, error: validated.error };
    }
    const snap = validated.snapshot;
    const secretHash = await hashSecret(clubSecret.trim());
    const now = new Date().toISOString();
    const { primarySpecies } = computeSpeciesSummary(snap.starters);

    const existingRows = this.sql
      .exec<DbClubRow>(`SELECT * FROM clubs WHERE club_id = ?`, snap.clubId)
      .toArray();
    const existing = existingRows[0];

    if (existing) {
      if (existing.is_bot === 1) {
        return { ok: false, status: 403, error: '不能覆盖官方天梯守关球队' };
      }
      if (existing.secret_hash !== secretHash) {
        return { ok: false, status: 403, error: '俱乐部密钥不匹配，无权修改该球队阵容' };
      }
      this.sql.exec(
        `UPDATE clubs
         SET club_name = ?, club_monogram = ?, formation = ?, mentality = ?,
             primary_species = ?, snapshot_json = ?, updated_at = ?
         WHERE club_id = ?`,
        snap.clubName,
        snap.clubMonogram,
        snap.formation,
        snap.mentality,
        primarySpecies,
        JSON.stringify(snap),
        now,
        snap.clubId
      );
    } else {
      this.sql.exec(
        `INSERT INTO clubs (
          club_id, secret_hash, club_name, club_monogram, is_bot, elo,
          played, wins, draws, losses, goals_for, goals_against,
          formation, mentality, primary_species, snapshot_json, updated_at
        ) VALUES (?, ?, ?, ?, 0, ?, 0, 0, 0, 0, 0, 0, ?, ?, ?, ?, ?)`,
        snap.clubId,
        secretHash,
        snap.clubName,
        snap.clubMonogram,
        INITIAL_HUMAN_ELO,
        snap.formation,
        snap.mentality,
        primarySpecies,
        JSON.stringify(snap),
        now
      );
    }

    const ordered = this.getOrderedClubs();
    const row = ordered.find((c) => c.club_id === snap.clubId)!;
    const rank = this.getClubRank(snap.clubId, ordered);
    return {
      ok: true,
      club: this.mapClubRow(row),
      snapshot: snap,
      rank,
      totalClubs: ordered.length,
    };
  }

  private handleStandings(): Response {
    const ordered = this.getOrderedClubs();
    const clubs = ordered.map((r) => this.mapClubRow(r));
    const totalHumanClubs = clubs.filter((c) => !c.isBot).length;

    // Aggregate average Elo per primary species across registered clubs
    const eloSums: Record<BrainSpeciesId, { sum: number; count: number }> = {
      rule_utility: { sum: 0, count: 0 },
      cmaes_linear: { sum: 0, count: 0 },
      cmaes_mlp: { sum: 0, count: 0 },
      sparse_growth_rnn: { sum: 0, count: 0 },
      nca_local_field: { sum: 0, count: 0 },
    };
    for (const c of clubs) {
      for (const sp of ALL_SPECIES_KEYS) {
        const w = c.speciesBreakdown[sp] ?? 0;
        if (w > 0) {
          eloSums[sp].sum += c.elo * w;
          eloSums[sp].count += w;
        }
      }
    }

    const spRows = this.sql.exec<DbSpeciesRow>(`SELECT * FROM species_stats`).toArray();
    const spMap = new Map<string, DbSpeciesRow>();
    for (const r of spRows) spMap.set(r.species, r);

    const speciesLeaderboard: GlobalSpeciesRow[] = VALID_SPECIES.map((sp) => {
      const r = spMap.get(sp);
      const eloBucket = eloSums[sp];
      return {
        species: sp,
        matches: Number(r?.matches ?? 0),
        wins: Number(r?.wins ?? 0),
        draws: Number(r?.draws ?? 0),
        losses: Number(r?.losses ?? 0),
        goalsFor: Number(r?.goals_for ?? 0),
        goalsAgainst: Number(r?.goals_against ?? 0),
        avgElo: eloBucket.count > 0 ? Math.round(eloBucket.sum / eloBucket.count) : INITIAL_HUMAN_ELO,
      };
    }).sort((a, b) => b.avgElo - a.avgElo || b.wins - a.wins);

    const matchRows = this.sql
      .exec<DbMatchRow>(`SELECT * FROM matches ORDER BY played_at DESC, match_id DESC LIMIT 20`)
      .toArray();
    const recentMatches: LadderMatchRecord[] = matchRows.map((m) => ({
      matchId: m.match_id,
      matchSeed: Number(m.match_seed),
      homeClubId: m.home_club_id,
      homeClubName: m.home_name,
      homeMonogram: m.home_mono,
      awayClubId: m.away_club_id,
      awayClubName: m.away_name,
      awayMonogram: m.away_mono,
      homeScore: Number(m.home_score),
      awayScore: Number(m.away_score),
      homeEloDelta: Number(m.home_elo_delta),
      awayEloDelta: Number(m.away_elo_delta),
      staminaEnabled: Boolean(m.stamina_enabled),
      playedAt: m.played_at,
    }));

    const totalMatchesRow = this.sql.exec<{ cnt: number }>(`SELECT COUNT(*) AS cnt FROM matches`).toArray();
    const totalMatches = Number(totalMatchesRow[0]?.cnt ?? 0);

    const payload: StandingsResponse = {
      ok: true,
      clubs,
      speciesLeaderboard,
      recentMatches,
      totalMatches,
      totalHumanClubs,
    };
    return jsonResponse(payload, 200);
  }

  private handleClubDetail(clubId: string): Response {
    const cleanId = sanitizeId(clubId, '');
    if (!cleanId) {
      return jsonResponse({ ok: false, error: '无效的 clubId' } as LadderErrorResponse, 400);
    }
    const ordered = this.getOrderedClubs();
    const idx = ordered.findIndex((c) => c.club_id === cleanId);
    if (idx < 0) {
      return jsonResponse({ ok: false, error: '未找到该球队' } as LadderErrorResponse, 404);
    }
    const row = ordered[idx];
    const snapshot = JSON.parse(row.snapshot_json) as LadderClubSnapshot;
    const payload: LadderClubDetailResponse = {
      ok: true,
      club: this.mapClubRow(row),
      snapshot,
      rank: idx + 1,
    };
    return jsonResponse(payload, 200);
  }

  private async handleSync(request: Request): Promise<Response> {
    let body: SyncClubRequest;
    try {
      body = (await request.json()) as SyncClubRequest;
    } catch {
      return jsonResponse({ ok: false, error: 'JSON 解析失败' } as LadderErrorResponse, 400);
    }

    const res = await this.upsertClubSnapshot(body?.clubSecret, body?.snapshot);
    if (!res.ok) {
      return jsonResponse({ ok: false, error: res.error } as LadderErrorResponse, res.status);
    }

    const payload: SyncClubResponse = {
      ok: true,
      club: res.club,
      rank: res.rank,
      totalClubs: res.totalClubs,
    };
    return jsonResponse(payload, 200);
  }

  private async handleChallenge(request: Request): Promise<Response> {
    let body: ChallengeRequest;
    try {
      body = (await request.json()) as ChallengeRequest;
    } catch {
      return jsonResponse({ ok: false, error: 'JSON 解析失败' } as LadderErrorResponse, 400);
    }

    const challengerClubId = sanitizeId(body?.challengerClubId, '');
    if (!challengerClubId) {
      return jsonResponse({ ok: false, error: '缺少有效的 challengerClubId' } as LadderErrorResponse, 400);
    }
    if (typeof body?.clubSecret !== 'string' || body.clubSecret.trim().length < 6) {
      return jsonResponse({ ok: false, error: '缺少有效的 clubSecret' } as LadderErrorResponse, 400);
    }

    // Auto-sync challenger snapshot if included in challenge request
    if (body.snapshot) {
      const snapWithId = { ...body.snapshot, clubId: challengerClubId };
      const syncRes = await this.upsertClubSnapshot(body.clubSecret, snapWithId);
      if (!syncRes.ok) {
        return jsonResponse({ ok: false, error: syncRes.error } as LadderErrorResponse, syncRes.status);
      }
    }

    const secretHash = await hashSecret(body.clubSecret.trim());
    const challengerRow = this.sql
      .exec<DbClubRow>(`SELECT * FROM clubs WHERE club_id = ?`, challengerClubId)
      .toArray()[0];

    if (!challengerRow) {
      return jsonResponse({ ok: false, error: '挑战方球队尚未同步到天梯，请先同步阵容' } as LadderErrorResponse, 404);
    }
    if (challengerRow.is_bot === 1 || challengerRow.secret_hash !== secretHash) {
      return jsonResponse({ ok: false, error: '俱乐部密钥验证失败' } as LadderErrorResponse, 403);
    }

    // Select opponent (explicit opponentClubId OR closest-Elo matchmaking)
    let opponentRow: DbClubRow | undefined;
    if (body.opponentClubId) {
      const oppId = sanitizeId(body.opponentClubId, '');
      if (oppId === challengerClubId) {
        return jsonResponse({ ok: false, error: '不能挑战自己的球队' } as LadderErrorResponse, 400);
      }
      opponentRow = this.sql.exec<DbClubRow>(`SELECT * FROM clubs WHERE club_id = ?`, oppId).toArray()[0];
      if (!opponentRow) {
        return jsonResponse({ ok: false, error: '目标对手不存在' } as LadderErrorResponse, 404);
      }
    } else {
      const others = this.sql
        .exec<DbClubRow>(
          `SELECT * FROM clubs WHERE club_id != ? ORDER BY ABS(elo - ?) ASC, played ASC LIMIT 3`,
          challengerClubId,
          challengerRow.elo
        )
        .toArray();
      if (others.length === 0) {
        return jsonResponse({ ok: false, error: '天梯中暂无可匹配对手' } as LadderErrorResponse, 404);
      }
      const pickIdx = (challengerRow.played + Math.floor(Date.now() / 1000)) % others.length;
      opponentRow = others[pickIdx];
    }

    const challengerSnap = JSON.parse(challengerRow.snapshot_json) as LadderClubSnapshot;
    const opponentSnap = JSON.parse(opponentRow.snapshot_json) as LadderClubSnapshot;
    const staminaEnabled = body.staminaEnabled !== undefined ? Boolean(body.staminaEnabled) : true;

    // Generate cryptographically mixed 31-bit deterministic matchSeed
    const seedBuf = new Uint32Array(1);
    crypto.getRandomValues(seedBuf);
    const matchSeed = ((seedBuf[0] & 0x7fffffff) || 1);

    const challengerSide: 'HOME' | 'AWAY' = (matchSeed & 1) === 0 ? 'HOME' : 'AWAY';
    const homeRow = challengerSide === 'HOME' ? challengerRow : opponentRow;
    const awayRow = challengerSide === 'HOME' ? opponentRow : challengerRow;
    const homeSnap = challengerSide === 'HOME' ? challengerSnap : opponentSnap;
    const awaySnap = challengerSide === 'HOME' ? opponentSnap : challengerSnap;

    // Authoritative 60Hz deterministic simulation on Cloudflare Edge!
    const scenario = buildLadderMatchScenario(homeSnap, awaySnap, staminaEnabled, false);
    const simResult = runScenario(scenario, matchSeed, { cmaesLinearWeights: DEFAULT_LINEAR_WEIGHTS }, false);

    let homeShots = 0;
    let awayShots = 0;
    for (const p of simResult.finalState.players) {
      if (p.team === 'HOME') homeShots += p.shots;
      else awayShots += p.shots;
    }

    const homeScore = simResult.homeScore;
    const awayScore = simResult.awayScore;
    const eloUpdate = computeEloUpdate(homeRow.elo, awayRow.elo, homeScore, awayScore);

    const now = new Date().toISOString();
    const matchId = `m_${Date.now().toString(36)}_${(matchSeed >>> 0).toString(36)}`;

    const homeWin = homeScore > awayScore ? 1 : 0;
    const homeDraw = homeScore === awayScore ? 1 : 0;
    const homeLoss = homeScore < awayScore ? 1 : 0;
    const awayWin = awayScore > homeScore ? 1 : 0;
    const awayDraw = homeDraw;
    const awayLoss = homeWin;

    // Persist clubs, matches, and species_stats atomically in DO SQLite
    this.sql.exec(
      `UPDATE clubs
       SET elo = ?, played = played + 1, wins = wins + ?, draws = draws + ?, losses = losses + ?,
           goals_for = goals_for + ?, goals_against = goals_against + ?, updated_at = ?
       WHERE club_id = ?`,
      eloUpdate.homeNew,
      homeWin,
      homeDraw,
      homeLoss,
      homeScore,
      awayScore,
      now,
      homeRow.club_id
    );

    this.sql.exec(
      `UPDATE clubs
       SET elo = ?, played = played + 1, wins = wins + ?, draws = draws + ?, losses = losses + ?,
           goals_for = goals_for + ?, goals_against = goals_against + ?, updated_at = ?
       WHERE club_id = ?`,
      eloUpdate.awayNew,
      awayWin,
      awayDraw,
      awayLoss,
      awayScore,
      homeScore,
      now,
      awayRow.club_id
    );

    this.sql.exec(
      `INSERT INTO matches (
        match_id, match_seed, home_club_id, away_club_id,
        home_name, away_name, home_mono, away_mono,
        home_score, away_score, home_elo_delta, away_elo_delta,
        stamina_enabled, played_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      matchId,
      matchSeed,
      homeRow.club_id,
      awayRow.club_id,
      homeSnap.clubName,
      awaySnap.clubName,
      homeSnap.clubMonogram,
      awaySnap.clubMonogram,
      homeScore,
      awayScore,
      eloUpdate.homeDelta,
      eloUpdate.awayDelta,
      staminaEnabled ? 1 : 0,
      now
    );

    // Update global species_stats (deduplicated per team-match)
    const homeSpeciesSet = new Set(homeSnap.starters.map((p) => sanitizeSpecies(p.brainSpecies)));
    for (const sp of homeSpeciesSet) {
      this.sql.exec(
        `UPDATE species_stats
         SET matches = matches + 1, wins = wins + ?, draws = draws + ?, losses = losses + ?,
             goals_for = goals_for + ?, goals_against = goals_against + ?
         WHERE species = ?`,
        homeWin,
        homeDraw,
        homeLoss,
        homeScore,
        awayScore,
        sp
      );
    }
    const awaySpeciesSet = new Set(awaySnap.starters.map((p) => sanitizeSpecies(p.brainSpecies)));
    for (const sp of awaySpeciesSet) {
      this.sql.exec(
        `UPDATE species_stats
         SET matches = matches + 1, wins = wins + ?, draws = draws + ?, losses = losses + ?,
             goals_for = goals_for + ?, goals_against = goals_against + ?
         WHERE species = ?`,
        awayWin,
        awayDraw,
        awayLoss,
        awayScore,
        homeScore,
        sp
      );
    }

    const newRank = this.getClubRank(challengerClubId);
    const eloBefore = challengerRow.elo;
    const eloAfter = challengerSide === 'HOME' ? eloUpdate.homeNew : eloUpdate.awayNew;
    const eloDelta = challengerSide === 'HOME' ? eloUpdate.homeDelta : eloUpdate.awayDelta;

    const matchRecord: LadderMatchRecord = {
      matchId,
      matchSeed,
      homeClubId: homeRow.club_id,
      homeClubName: homeSnap.clubName,
      homeMonogram: homeSnap.clubMonogram,
      awayClubId: awayRow.club_id,
      awayClubName: awaySnap.clubName,
      awayMonogram: awaySnap.clubMonogram,
      homeScore,
      awayScore,
      homeEloDelta: eloUpdate.homeDelta,
      awayEloDelta: eloUpdate.awayDelta,
      staminaEnabled,
      playedAt: now,
    };

    const payload: ChallengeResponse = {
      ok: true,
      match: matchRecord,
      homeSnapshot: homeSnap,
      awaySnapshot: awaySnap,
      challengerSide,
      eloBefore,
      eloAfter,
      eloDelta,
      newRank,
      staminaEnabled,
      authoritative: {
        homeScore,
        awayScore,
        homeShots,
        awayShots,
      },
    };
    return jsonResponse(payload, 200);
  }

  async fetch(request: Request): Promise<Response> {
    this.ensureInitialized();
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method.toUpperCase();

    if (method === 'GET' && path === '/api/ladder/standings') {
      return this.handleStandings();
    }
    if (method === 'POST' && path === '/api/ladder/sync') {
      return this.handleSync(request);
    }
    if (method === 'POST' && path === '/api/ladder/challenge') {
      return this.handleChallenge(request);
    }
    if (method === 'GET' && path.startsWith('/api/ladder/club/')) {
      const clubId = decodeURIComponent(path.slice('/api/ladder/club/'.length));
      return this.handleClubDetail(clubId);
    }

    return jsonResponse({ ok: false, error: `Not found: ${method} ${path}` } as LadderErrorResponse, 404);
  }
}
