/**
 * Asymmetric Zero-Sum Player Generator & Career Invariant Guards (M2/M3, SPEC v2.1 Section 3).
 *
 * Enforces:
 * - Fixed tier budgets across 6 axes (range 20..95) with guaranteed real peaks & flaws
 * - Zero hexagon warriors at generation AND across the entire career via canApplyGrowth()
 * - Pluggable AI Algorithm School traits (rule_utility, cmaes_linear, sparse_growth_rnn, nca_local_field)
 * - Deterministic starter club (晨星联 FC, 8-player mixed-species squad) + 7 distinct AI rival clubs
 */

import type {
  BrainSpeciesId,
  FormationId,
  FormationSelection,
  GkPlayer,
  GkStats,
  OutfieldPlayer,
  OutfieldStats,
  Player,
  PlayerId,
  PlaystyleZ,
  SeasonState,
} from '../engine/types';
import { clamp } from '../engine/ball';
import { pairChemKey } from '../engine/types';

export const STAT_MIN = 20;
export const STAT_MAX = 95;
export const CAREER_GROWTH_MAX = 18;
export const MIN_CAREER_SPREAD = 35;
export const HIGH_STAT_THRESHOLD = 80;
export const MAX_HIGH_STATS = 2;

export const OUTFIELD_STAT_KEYS: readonly (keyof OutfieldStats)[] = [
  'pace',
  'stamina',
  'agility',
  'control',
  'power',
  'accuracy',
];

export const GK_STAT_KEYS: readonly (keyof GkStats)[] = [
  'reflex',
  'positioning',
  'rush',
  'distribution',
  'physical',
  'stamina',
];

export const PHASE1_SPECIES: readonly BrainSpeciesId[] = [
  'rule_utility',
  'cmaes_linear',
  'sparse_growth_rnn',
  'nca_local_field',
];

export const SPECIES_LABELS: Record<BrainSpeciesId, string> = {
  rule_utility: '学院规则',
  cmaes_linear: '演化 CMA',
  cmaes_mlp: '深度演化',
  sparse_growth_rnn: '生长 RNN',
  nca_local_field: '元胞 NCA',
};

export interface TierSpec {
  label: string;
  budget: number;
  flawCeiling: number;
  minPeak: number;
  valueMin: number;
  valueMax: number;
}

/**
 * Fixed 6-axis tier budgets with guaranteed flaws & peaks (no hexagon warriors).
 */
export const TIER_CONFIG: Record<1 | 2 | 3 | 4, TierSpec> = {
  1: { label: '新秀', budget: 340, flawCeiling: 42, minPeak: 72, valueMin: 350, valueMax: 700 },
  2: { label: '主力', budget: 360, flawCeiling: 42, minPeak: 76, valueMin: 750, valueMax: 1350 },
  3: { label: '精英', budget: 380, flawCeiling: 42, minPeak: 80, valueMin: 1450, valueMax: 2400 },
  4: { label: '巨星', budget: 410, flawCeiling: 48, minPeak: 85, valueMin: 2500, valueMax: 4200 },
};

/**
 * Extended SeasonState carrying explicit settledWeeks array for idempotent advancement
 * while remaining 100% structurally compatible with engine/types.ts SeasonState.
 */
export interface ClubSeasonState extends SeasonState {
  settledWeeks: string[];
  bailoutsUsedThisSeason: number;
}

export const STARTER_SHIRT_NUMBERS: Readonly<Record<PlayerId, number>> = {
  ms_gk_01: 1,
  ms_cb_04: 4,
  ms_lw_07: 7,
  ms_cm_08: 8,
  ms_st_09: 9,
  ms_gk_12: 12,
  ms_mf_10: 10,
  ms_fw_11: 11,
};

/**
 * Deterministic seeded PRNG (SplitMix32-style) for club generation & economy.
 */
export class ClubRng {
  private state: number;

  constructor(seed: number) {
    this.state = seed | 0;
  }

  nextUint32(): number {
    this.state = (this.state + 0x9e3779b9) | 0;
    let z = this.state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) >>> 0;
  }

  next(): number {
    return (this.nextUint32() + 0.5) / 4294967296;
  }

  int(min: number, max: number): number {
    if (max <= min) return min;
    return min + (this.nextUint32() % (max - min + 1));
  }

  float(min: number, max: number): number {
    return min + this.next() * (max - min);
  }

  pick<T>(items: readonly T[]): T {
    return items[this.nextUint32() % items.length];
  }
}

interface OutfieldArchetype {
  tag: string;
  /** Weight template summing to ~1 (peaks high, flaws low) */
  profile: Record<keyof OutfieldStats, number>;
  peaks: ReadonlyArray<keyof OutfieldStats>;
  flaws: ReadonlyArray<keyof OutfieldStats>;
  styleBase: PlaystyleZ;
}

const OUTFIELD_ARCHETYPES: readonly OutfieldArchetype[] = [
  {
    tag: '爆发边锋',
    profile: { pace: 1.55, agility: 1.40, control: 1.15, accuracy: 0.90, stamina: 0.62, power: 0.38 },
    peaks: ['pace', 'agility'],
    flaws: ['power', 'stamina'],
    styleBase: { verticality: 0.45, teamwork: 0.15, aggression: 0.10, forwardRuns: 0.60 },
  },
  {
    tag: '独狼射手',
    profile: { accuracy: 1.55, power: 1.38, pace: 1.05, control: 0.95, agility: 0.65, stamina: 0.42 },
    peaks: ['accuracy', 'power'],
    flaws: ['stamina', 'agility'],
    styleBase: { verticality: 0.30, teamwork: -0.65, aggression: -0.10, forwardRuns: 0.72 },
  },
  {
    tag: '节拍中场',
    profile: { control: 1.50, accuracy: 1.42, stamina: 1.05, agility: 0.95, pace: 0.64, power: 0.44 },
    peaks: ['control', 'accuracy'],
    flaws: ['power', 'pace'],
    styleBase: { verticality: 0.25, teamwork: 0.70, aggression: 0.05, forwardRuns: -0.25 },
  },
  {
    tag: '重型中卫',
    profile: { power: 1.58, stamina: 1.32, agility: 0.85, pace: 0.85, control: 0.80, accuracy: 0.60 },
    peaks: ['power', 'stamina'],
    flaws: ['accuracy', 'agility'],
    styleBase: { verticality: 0.20, teamwork: 0.35, aggression: 0.62, forwardRuns: -0.68 },
  },
  {
    tag: '永动机',
    profile: { stamina: 1.60, pace: 1.36, agility: 1.05, control: 0.88, power: 0.65, accuracy: 0.46 },
    peaks: ['stamina', 'pace'],
    flaws: ['accuracy', 'power'],
    styleBase: { verticality: 0.10, teamwork: 0.45, aggression: 0.72, forwardRuns: 0.30 },
  },
  {
    tag: '抢点射手',
    profile: { accuracy: 1.52, pace: 1.34, agility: 1.02, power: 0.92, control: 0.76, stamina: 0.44 },
    peaks: ['accuracy', 'pace'],
    flaws: ['stamina', 'control'],
    styleBase: { verticality: 0.15, teamwork: -0.40, aggression: 0.15, forwardRuns: 0.82 },
  },
  {
    tag: '魔术盘带',
    profile: { control: 1.56, agility: 1.44, pace: 1.08, accuracy: 0.88, stamina: 0.60, power: 0.44 },
    peaks: ['control', 'agility'],
    flaws: ['power', 'stamina'],
    styleBase: { verticality: -0.20, teamwork: -0.35, aggression: -0.25, forwardRuns: 0.35 },
  },
  {
    tag: '铁血拦截',
    profile: { power: 1.48, agility: 1.34, stamina: 1.12, pace: 0.92, control: 0.66, accuracy: 0.48 },
    peaks: ['power', 'agility'],
    flaws: ['accuracy', 'control'],
    styleBase: { verticality: -0.15, teamwork: 0.40, aggression: 0.78, forwardRuns: -0.50 },
  },
];

interface GkArchetype {
  tag: string;
  profile: Record<keyof GkStats, number>;
  peaks: ReadonlyArray<keyof GkStats>;
  flaws: ReadonlyArray<keyof GkStats>;
}

const GK_ARCHETYPES: readonly GkArchetype[] = [
  {
    tag: '门线反应',
    profile: { reflex: 1.56, positioning: 1.40, physical: 1.05, stamina: 0.92, rush: 0.60, distribution: 0.47 },
    peaks: ['reflex', 'positioning'],
    flaws: ['distribution', 'rush'],
  },
  {
    tag: '清道夫门将',
    profile: { rush: 1.54, distribution: 1.42, reflex: 1.06, stamina: 0.90, positioning: 0.64, physical: 0.44 },
    peaks: ['rush', 'distribution'],
    flaws: ['physical', 'positioning'],
  },
  {
    tag: '铁塔门神',
    profile: { physical: 1.56, positioning: 1.38, reflex: 1.08, stamina: 0.92, distribution: 0.60, rush: 0.46 },
    peaks: ['physical', 'positioning'],
    flaws: ['rush', 'distribution'],
  },
  {
    tag: '手抛发动机',
    profile: { distribution: 1.55, reflex: 1.38, positioning: 1.02, rush: 0.92, stamina: 0.65, physical: 0.48 },
    peaks: ['distribution', 'reflex'],
    flaws: ['physical', 'stamina'],
  },
];

const SURNAMES = ['陈', '林', '赵', '周', '陆', '吴', '顾', '许', '沈', '宋', '唐', '韩', '冯', '邓', '曹', '彭', '萧', '谢', '罗', '高', '梁', '郭', '杨', '马', '何', '孙'];
const GIVEN_NAMES = ['羽', '远', '明', '铁', '守', '然', '驰', '稳', '锋', '霖', '昊', '翔', '凯', '辰', '航', '骏', '杰', '岳', '川', '昂', '毅', '晨', '睿', '拓', '澈', '铭'];

export function getSpeciesLabel(species: BrainSpeciesId): string {
  return SPECIES_LABELS[species];
}

export function getPlayerStatSum(player: Player): number {
  const keys = player.position === 'GK' ? GK_STAT_KEYS : OUTFIELD_STAT_KEYS;
  const stats = player.stats as unknown as Record<string, number>;
  let sum = 0;
  for (let i = 0; i < keys.length; i++) sum += stats[keys[i]];
  return sum;
}

export function getPlayerStatValues(player: Player): number[] {
  const keys = player.position === 'GK' ? GK_STAT_KEYS : OUTFIELD_STAT_KEYS;
  const stats = player.stats as unknown as Record<string, number>;
  return keys.map((k) => stats[k]);
}

export function getPlayerOverall(player: Player): number {
  const vals = getPlayerStatValues(player);
  return Math.round(vals.reduce((a, b) => a + b, 0) / vals.length);
}

export function computeWeeklyWage(contractValue: number): number {
  return Math.round(contractValue * 0.06);
}

export function computeSaleValue(player: Player): number {
  if (player.academyRescue) return 0;
  return Math.floor(player.contractValue * 0.65);
}

/**
 * Generates an exact-sum 6-axis stat array enforcing:
 * - range [20, 95]
 * - real peak >= tier.minPeak
 * - real flaw <= tier.flawCeiling
 * - spread >= 35 (target >= 38 for growth headroom)
 * - at most 2 stats >= 80
 */
function buildAsymmetricStats<K extends string>(
  keys: readonly K[],
  profile: Record<K, number>,
  peaks: readonly K[],
  flaws: readonly K[],
  tier: 1 | 2 | 3 | 4,
  rng: ClubRng
): Record<K, number> {
  const spec = TIER_CONFIG[tier];
  const budget = spec.budget;
  const raw: Record<string, number> = {};

  // Compute noisy weights while keeping peaks high & flaws low
  let weightSum = 0;
  for (const k of keys) {
    let w = profile[k] * rng.float(0.92, 1.08);
    if (peaks.includes(k)) w = Math.max(w, profile[k] * 1.02);
    if (flaws.includes(k)) w = Math.min(w, profile[k] * 0.92);
    raw[k] = w;
    weightSum += w;
  }

  const out: Record<string, number> = {};
  for (const k of keys) {
    out[k] = Math.round(clamp((raw[k] / weightSum) * budget, STAT_MIN, STAT_MAX));
  }

  const primaryPeak = peaks[0];
  const primaryFlaw = flaws[0];

  // Guarantee primary flaw respects ceiling
  const targetFlaw = Math.min(spec.flawCeiling - rng.int(2, 8), STAT_MIN + rng.int(6, 18));
  out[primaryFlaw] = clamp(targetFlaw, STAT_MIN, spec.flawCeiling);

  // Guarantee primary peak meets tier peak floor
  const targetPeak = Math.max(spec.minPeak, rng.int(spec.minPeak, Math.min(STAT_MAX, spec.minPeak + 10)));
  out[primaryPeak] = clamp(targetPeak, spec.minPeak, STAT_MAX);

  // Enforce max 2 stats >= HIGH_STAT_THRESHOLD
  const enforceHighCap = () => {
    const highKeys = keys.filter((k) => out[k] >= HIGH_STAT_THRESHOLD).sort((a, b) => out[b] - out[a]);
    for (let i = MAX_HIGH_STATS; i < highKeys.length; i++) {
      out[highKeys[i]] = HIGH_STAT_THRESHOLD - 1;
    }
  };
  enforceHighCap();

  // Rebalance exact sum to budget while preserving flaw/peak/spread/high-cap invariants
  const nonExtremeOrder = [...keys].sort((a, b) => {
    if (a === primaryPeak) return 1;
    if (b === primaryPeak) return -1;
    if (a === primaryFlaw) return 1;
    if (b === primaryFlaw) return -1;
    return out[a] - out[b];
  });

  const canBumpUp = (k: K): boolean => {
    const cap = k === primaryFlaw ? spec.flawCeiling : STAT_MAX;
    if (out[k] >= cap) return false;
    const highCount = keys.filter((x) => out[x] >= HIGH_STAT_THRESHOLD).length;
    if (out[k] === HIGH_STAT_THRESHOLD - 1 && highCount >= MAX_HIGH_STATS) return false;
    return true;
  };

  const canBumpDown = (k: K): boolean => {
    const floor = k === primaryPeak ? spec.minPeak : STAT_MIN;
    return out[k] > floor;
  };

  let currentSum = keys.reduce((s, k) => s + out[k], 0);
  let guard = 0;
  while (currentSum !== budget && guard < 1000) {
    guard++;
    const diff = budget - currentSum;
    if (diff > 0) {
      // Pick eligible non-extreme stat with room (prefer mid stats first, then peaks)
      let picked: K | null = null;
      for (const k of nonExtremeOrder) {
        if (k === primaryFlaw) continue;
        if (canBumpUp(k)) {
          picked = k;
          break;
        }
      }
      if (!picked && canBumpUp(primaryFlaw)) picked = primaryFlaw;
      if (!picked) break;
      out[picked]++;
      currentSum++;
    } else {
      // Reduce from non-peak stats down to floor
      let picked: K | null = null;
      const desc = [...nonExtremeOrder].reverse();
      for (const k of desc) {
        if (k === primaryPeak) continue;
        if (canBumpDown(k)) {
          picked = k;
          break;
        }
      }
      if (!picked && canBumpDown(primaryPeak)) picked = primaryPeak;
      if (!picked) break;
      out[picked]--;
      currentSum--;
    }
  }

  // Final spread guarantee (>= MIN_CAREER_SPREAD + 3 = 38 when possible)
  const targetSpread = MIN_CAREER_SPREAD + 3;
  let spreadGuard = 0;
  while (spreadGuard < 100) {
    spreadGuard++;
    const vals = keys.map((k) => out[k]);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    if (maxV - minV >= targetSpread) break;
    const minKey = keys.find((k) => out[k] === minV)!;
    const maxKey = keys.find((k) => out[k] === maxV)!;
    if (out[minKey] > STAT_MIN && out[maxKey] < STAT_MAX) {
      out[minKey]--;
      out[maxKey]++;
    } else {
      break;
    }
  }

  // Final flaw ceiling safety check
  if (Math.min(...keys.map((k) => out[k])) > spec.flawCeiling) {
    const excess = out[primaryFlaw] - spec.flawCeiling;
    out[primaryFlaw] = spec.flawCeiling;
    let rem = excess;
    for (const k of [primaryPeak, ...keys]) {
      if (rem <= 0) break;
      if (k === primaryFlaw) continue;
      while (rem > 0 && canBumpUp(k)) {
        out[k]++;
        rem--;
      }
    }
  }

  return out as Record<K, number>;
}

/**
 * Generates potentialCap >= initialStat so every player has meaningful but bounded growth headroom.
 */
function buildPotentialCap<K extends string>(
  keys: readonly K[],
  stats: Record<K, number>,
  tier: 1 | 2 | 3 | 4,
  rng: ClubRng
): Record<K, number> {
  const spec = TIER_CONFIG[tier];
  const cap: Record<string, number> = {};
  for (const k of keys) {
    const v = stats[k];
    const headroom = v <= spec.flawCeiling ? rng.int(4, 10) : rng.int(6, 14);
    cap[k] = clamp(v + headroom, v, STAT_MAX);
  }
  return cap as Record<K, number>;
}

export interface GeneratePlayerOptions {
  id: PlayerId;
  name?: string;
  position: 'OUTFIELD' | 'GK';
  tier: 1 | 2 | 3 | 4;
  brainSpecies?: BrainSpeciesId;
  archetypeTag?: string;
  age?: number;
  scouted?: boolean;
  academyRescue?: boolean;
  styleOverride?: Partial<PlaystyleZ>;
}

export function generatePlayer(rng: ClubRng, opts: GeneratePlayerOptions): Player {
  const tier = opts.tier;
  const spec = TIER_CONFIG[tier];
  const species = opts.brainSpecies ?? rng.pick(PHASE1_SPECIES);
  const age = opts.age ?? rng.int(18, 30);
  const retirementAge = rng.int(34, 36);
  const name = opts.name ?? `${rng.pick(SURNAMES)}${rng.pick(GIVEN_NAMES)}`;
  const academyRescue = Boolean(opts.academyRescue);
  const contractValue = academyRescue ? 0 : rng.int(spec.valueMin, spec.valueMax);
  const weeklyWage = academyRescue ? 15 : computeWeeklyWage(contractValue);

  if (opts.position === 'GK') {
    const arch =
      (opts.archetypeTag ? GK_ARCHETYPES.find((a) => a.tag === opts.archetypeTag) : undefined) ??
      rng.pick(GK_ARCHETYPES);
    const stats = buildAsymmetricStats(GK_STAT_KEYS, arch.profile, arch.peaks, arch.flaws, tier, rng);
    const potentialCap = buildPotentialCap(GK_STAT_KEYS, stats, tier, rng);
    return {
      id: opts.id,
      name,
      age,
      retirementAge,
      tier,
      initialBudget: spec.budget,
      archetypeTag: arch.tag,
      brainSpecies: species,
      careerGrowthUsed: 0,
      careerDecline: 0,
      preMatchFitness: 1.0,
      contractValue,
      weeklyWage,
      academyRescue,
      scouted: opts.scouted ?? true,
      position: 'GK',
      stats,
      potentialCap,
    };
  }

  const arch =
    (opts.archetypeTag ? OUTFIELD_ARCHETYPES.find((a) => a.tag === opts.archetypeTag) : undefined) ??
    rng.pick(OUTFIELD_ARCHETYPES);
  const stats = buildAsymmetricStats(OUTFIELD_STAT_KEYS, arch.profile, arch.peaks, arch.flaws, tier, rng);
  const potentialCap = buildPotentialCap(OUTFIELD_STAT_KEYS, stats, tier, rng);
  const style: PlaystyleZ = {
    verticality: clamp(arch.styleBase.verticality + rng.float(-0.15, 0.15), -1, 1),
    teamwork: clamp(arch.styleBase.teamwork + rng.float(-0.15, 0.15), -1, 1),
    aggression: clamp(arch.styleBase.aggression + rng.float(-0.15, 0.15), -1, 1),
    forwardRuns: clamp(arch.styleBase.forwardRuns + rng.float(-0.15, 0.15), -1, 1),
    ...opts.styleOverride,
  };

  return {
    id: opts.id,
    name,
    age,
    retirementAge,
    tier,
    initialBudget: spec.budget,
    archetypeTag: arch.tag,
    brainSpecies: species,
    careerGrowthUsed: 0,
    careerDecline: 0,
    preMatchFitness: 1.0,
    contractValue,
    weeklyWage,
    academyRescue,
    scouted: opts.scouted ?? true,
    position: 'OUTFIELD',
    stats,
    potentialCap,
    style,
  };
}

/**
 * Generates a free non-sellable Academy Rescue youth player (anti-soft-lock guarantee).
 */
export function generateAcademyRescuePlayer(
  position: 'GK' | 'OUTFIELD',
  season: number,
  index: number,
  seed: number
): Player {
  const rng = new ClubRng(seed ^ (season * 7919) ^ (index * 104729) ^ (position === 'GK' ? 17 : 31));
  return generatePlayer(rng, {
    id: `rescue_s${season}_${position.toLowerCase()}_${index}`,
    position,
    tier: 1,
    age: rng.int(18, 20),
    scouted: true,
    academyRescue: true,
  });
}

/**
 * Career-Wide "No Hexagon Warrior" Invariant Guard (SPEC v2.1 Section 3.1).
 * Checked on EVERY positive stat change (solo drills, youth aging growth).
 */
export function canApplyGrowth(player: Player, statKey: string, delta: number): boolean {
  if (!Number.isFinite(delta) || delta <= 0 || Math.floor(delta) !== delta) return false;
  const keys = player.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
  if (!keys.includes(statKey)) return false;

  const stats = player.stats as unknown as Record<string, number>;
  const caps = player.potentialCap as unknown as Record<string, number>;
  const spec = TIER_CONFIG[player.tier];

  // 1. Lifetime career growth cap (aging decline NEVER refunds quota)
  if (player.careerGrowthUsed + delta > CAREER_GROWTH_MAX) return false;

  // 2. Per-stat upper bound [20..min(95, potentialCap)]
  const curVal = stats[statKey];
  const nextVal = curVal + delta;
  const maxAllowed = Math.min(STAT_MAX, caps[statKey]);
  if (nextVal > maxAllowed || nextVal < STAT_MIN) return false;

  // Construct hypothetical post-growth stats vector
  const nextVals = keys.map((k) => (k === statKey ? nextVal : stats[k]));
  const nextMin = Math.min(...nextVals);
  const nextMax = Math.max(...nextVals);

  // 3. Flaw ceiling invariant (cannot erase player's signature flaw)
  if (nextMin > spec.flawCeiling) return false;

  // 4. Peak cap invariant (at most 2 stats >= 80)
  let highCount = 0;
  for (let i = 0; i < nextVals.length; i++) {
    if (nextVals[i] >= HIGH_STAT_THRESHOLD) highCount++;
  }
  if (highCount > MAX_HIGH_STATS) return false;

  // 5. Spread invariant (ages < 30 must keep max - min >= 35)
  if (player.age < 30 && nextMax - nextMin < MIN_CAREER_SPREAD) return false;

  return true;
}

/**
 * Returns max legal positive integer growth on a given stat right now.
 */
export function getAvailableGrowthHeadroom(player: Player, statKey: string): number {
  let maxLegal = 0;
  for (let d = 1; d <= CAREER_GROWTH_MAX; d++) {
    if (canApplyGrowth(player, statKey, d)) maxLegal = d;
    else break;
  }
  return maxLegal;
}

/**
 * Applies the largest legal positive stat increase up to requested delta (0 if blocked).
 */
export function applyGrowthStat(
  player: Player,
  statKey: string,
  delta: number
): { applied: number; player: Player } {
  const maxLegal = getAvailableGrowthHeadroom(player, statKey);
  const applied = Math.min(Math.max(0, Math.floor(delta)), maxLegal);
  if (applied <= 0) return { applied: 0, player };

  if (player.position === 'GK') {
    const k = statKey as keyof GkStats;
    return {
      applied,
      player: {
        ...player,
        stats: { ...player.stats, [k]: player.stats[k] + applied },
        careerGrowthUsed: player.careerGrowthUsed + applied,
      },
    };
  }
  const k = statKey as keyof OutfieldStats;
  return {
    applied,
    player: {
      ...player,
      stats: { ...player.stats, [k]: player.stats[k] + applied },
      careerGrowthUsed: player.careerGrowthUsed + applied,
    },
  };
}

export interface AsymmetryViolation {
  code: string;
  message: string;
}

/**
 * Validates all career-wide asymmetry & accounting invariants for a player.
 */
export function validatePlayerAsymmetry(player: Player): AsymmetryViolation[] {
  const violations: AsymmetryViolation[] = [];
  const spec = TIER_CONFIG[player.tier];
  const vals = getPlayerStatValues(player);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const sumV = vals.reduce((a, b) => a + b, 0);

  for (const v of vals) {
    if (v < STAT_MIN || v > STAT_MAX) {
      violations.push({ code: 'STAT_BOUNDS', message: `Stat ${v} outside [${STAT_MIN}, ${STAT_MAX}]` });
    }
  }
  if (player.careerGrowthUsed < 0 || player.careerGrowthUsed > CAREER_GROWTH_MAX) {
    violations.push({ code: 'GROWTH_CAP', message: `careerGrowthUsed=${player.careerGrowthUsed} exceeds ${CAREER_GROWTH_MAX}` });
  }
  if (minV > spec.flawCeiling) {
    violations.push({ code: 'FLAW_CEILING', message: `min stat ${minV} exceeds flawCeiling ${spec.flawCeiling}` });
  }
  const highCount = vals.filter((v) => v >= HIGH_STAT_THRESHOLD).length;
  if (highCount > MAX_HIGH_STATS) {
    violations.push({ code: 'HIGH_CAP', message: `${highCount} stats >= ${HIGH_STAT_THRESHOLD} (max ${MAX_HIGH_STATS})` });
  }
  if (player.age < 30 && maxV - minV < MIN_CAREER_SPREAD) {
    violations.push({ code: 'SPREAD', message: `spread ${maxV - minV} < ${MIN_CAREER_SPREAD}` });
  }
  const expectedSum = player.initialBudget + player.careerGrowthUsed - player.careerDecline;
  if (sumV !== expectedSum) {
    violations.push({ code: 'ACCOUNTING', message: `stat sum ${sumV} !== expected ${expectedSum}` });
  }
  return violations;
}

/**
 * Pure circle-method double round-robin scheduler (N even teams -> 2*(N-1) rounds).
 * For 8 teams: 14 rounds, 4 fixtures/round = 56 total fixtures.
 */
export function generateDoubleRoundRobinSchedule(
  teamIds: readonly string[]
): Array<{ week: number; homeTeamId: string; awayTeamId: string; played: boolean }> {
  const n = teamIds.length;
  if (n < 2 || n % 2 !== 0) {
    throw new Error(`Double round-robin requires an even number of teams >= 2, got ${n}`);
  }
  const list = [...teamIds];
  const half = n / 2;
  const firstLeg: Array<{ week: number; homeTeamId: string; awayTeamId: string; played: boolean }> = [];

  for (let round = 0; round < n - 1; round++) {
    const week = round + 1;
    for (let i = 0; i < half; i++) {
      const a = list[i];
      const b = list[n - 1 - i];
      const swap = (round + i) % 2 === 1;
      firstLeg.push({
        week,
        homeTeamId: swap ? b : a,
        awayTeamId: swap ? a : b,
        played: false,
      });
    }
    // Rotate all except index 0
    const last = list.pop()!;
    list.splice(1, 0, last);
  }

  const secondLeg = firstLeg.map((f) => ({
    week: f.week + (n - 1),
    homeTeamId: f.awayTeamId,
    awayTeamId: f.homeTeamId,
    played: false,
  }));

  return [...firstLeg, ...secondLeg];
}

const RIVAL_CLUB_SPECS: ReadonlyArray<{
  teamId: string;
  name: string;
  formation: FormationId;
  speciesMix: readonly BrainSpeciesId[];
  tier: 1 | 2;
}> = [
  { teamId: 'ai_iron', name: '铁锤竞技', formation: '3-1', speciesMix: ['rule_utility', 'sparse_growth_rnn', 'rule_utility', 'cmaes_linear', 'cmaes_linear'], tier: 1 },
  { teamId: 'ai_whale', name: '蓝鲸联队', formation: '2-2', speciesMix: ['cmaes_linear', 'cmaes_linear', 'nca_local_field', 'rule_utility', 'nca_local_field'], tier: 1 },
  { teamId: 'ai_spark', name: '星火城', formation: '2-1-1', speciesMix: ['nca_local_field', 'sparse_growth_rnn', 'cmaes_linear', 'nca_local_field', 'cmaes_linear'], tier: 1 },
  { teamId: 'ai_wind', name: '赤风体育', formation: '1-2-1', speciesMix: ['sparse_growth_rnn', 'cmaes_linear', 'sparse_growth_rnn', 'rule_utility', 'nca_local_field'], tier: 1 },
  { teamId: 'ai_wolf', name: '灰狼竞技', formation: '2-1-1', speciesMix: ['rule_utility', 'rule_utility', 'sparse_growth_rnn', 'sparse_growth_rnn', 'cmaes_linear'], tier: 1 },
  { teamId: 'ai_wing', name: '银翼俱乐部', formation: '2-2', speciesMix: ['nca_local_field', 'rule_utility', 'nca_local_field', 'cmaes_linear', 'sparse_growth_rnn'], tier: 1 },
  { teamId: 'ai_nova', name: '绿茵新星', formation: '1-2-1', speciesMix: ['cmaes_linear', 'sparse_growth_rnn', 'rule_utility', 'nca_local_field', 'rule_utility'], tier: 1 },
];

export const USER_CLUB_ID = 'club_morningstar';

export function buildMarketPool(
  rng: ClubRng,
  season: number,
  week: number,
  division: 1 | 2 | 3,
  count = 5,
  frozenPlayer: Player | null = null
): Player[] {
  const listings: Player[] = [];
  if (frozenPlayer) listings.push(frozenPlayer);

  // Ensure market offers diverse species and at least 1 GK if generating full pool
  const slotsNeeded = Math.max(0, count - listings.length);
  const baseTier: 1 | 2 | 3 | 4 = division === 3 ? 1 : division === 2 ? 2 : 3;

  for (let i = 0; i < slotsNeeded; i++) {
    const position: 'GK' | 'OUTFIELD' = i === slotsNeeded - 1 && !listings.some((p) => p.position === 'GK') ? 'GK' : 'OUTFIELD';
    const roll = rng.next();
    const tier: 1 | 2 | 3 | 4 =
      roll > 0.85 && baseTier < 4 ? ((baseTier + 1) as 1 | 2 | 3 | 4) : baseTier;
    const species = PHASE1_SPECIES[(i + week + season) % PHASE1_SPECIES.length];
    listings.push(
      generatePlayer(rng, {
        id: `mkt_s${season}_w${week}_${rng.int(100, 999)}_${i}`,
        position,
        tier,
        brainSpecies: species,
        scouted: false,
      })
    );
  }
  return listings;
}

/**
 * Creates the canonical starter club `晨星联 FC` (8 players: 5 starters + 3 bench across all 4 species)
 * plus 7 distinct AI rival clubs and a full 14-round double round-robin schedule.
 */
export function createStarterClub(seed = 2026): ClubSeasonState {
  const rng = new ClubRng(seed);

  // 5 starters matching exact roster & species showcase
  const gk01 = generatePlayer(rng, {
    id: 'ms_gk_01',
    name: '陈守',
    position: 'GK',
    tier: 1,
    brainSpecies: 'rule_utility',
    archetypeTag: '门线反应',
    age: 24,
  });
  const cb04 = generatePlayer(rng, {
    id: 'ms_cb_04',
    name: '赵铁',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'sparse_growth_rnn',
    archetypeTag: '重型中卫',
    age: 25,
  });
  const lw07 = generatePlayer(rng, {
    id: 'ms_lw_07',
    name: '林羽',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'cmaes_linear',
    archetypeTag: '爆发边锋',
    age: 21,
  });
  const cm08 = generatePlayer(rng, {
    id: 'ms_cm_08',
    name: '周明',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'cmaes_linear',
    archetypeTag: '节拍中场',
    age: 23,
  });
  const st09 = generatePlayer(rng, {
    id: 'ms_st_09',
    name: '陆远',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'nca_local_field',
    archetypeTag: '独狼射手',
    age: 22,
  });

  // 3 bench players spanning species + backup GK
  const gk12 = generatePlayer(rng, {
    id: 'ms_gk_12',
    name: '吴稳',
    position: 'GK',
    tier: 1,
    brainSpecies: 'rule_utility',
    archetypeTag: '铁塔门神',
    age: 20,
  });
  const mf10 = generatePlayer(rng, {
    id: 'ms_mf_10',
    name: '顾然',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'nca_local_field',
    archetypeTag: '永动机',
    age: 20,
  });
  const fw11 = generatePlayer(rng, {
    id: 'ms_fw_11',
    name: '许驰',
    position: 'OUTFIELD',
    tier: 1,
    brainSpecies: 'sparse_growth_rnn',
    archetypeTag: '抢点射手',
    age: 19,
  });

  const roster: Player[] = [gk01, cb04, lw07, cm08, st09, gk12, mf10, fw11];
  const activeTactics: FormationSelection = {
    formation: '1-2-1',
    lineup: {
      GK: gk01.id,
      CB: cb04.id,
      LW: lw07.id,
      RW: cm08.id,
      ST: st09.id,
    },
  };
  const bench: PlayerId[] = [gk12.id, mf10.id, fw11.id];

  // Build 7 distinct AI rival clubs with 8 players each (1–2 GK + outfielders) & mixed species
  const aiClubs = RIVAL_CLUB_SPECS.map((spec, idx) => {
    const clubRng = new ClubRng(seed + (idx + 1) * 3571);
    const r: Player[] = [
      generatePlayer(clubRng, {
        id: `${spec.teamId}_gk1`,
        position: 'GK',
        tier: spec.tier,
        brainSpecies: spec.speciesMix[0],
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_of1`,
        position: 'OUTFIELD',
        tier: spec.tier,
        brainSpecies: spec.speciesMix[1],
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_of2`,
        position: 'OUTFIELD',
        tier: spec.tier,
        brainSpecies: spec.speciesMix[2],
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_of3`,
        position: 'OUTFIELD',
        tier: spec.tier,
        brainSpecies: spec.speciesMix[3],
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_of4`,
        position: 'OUTFIELD',
        tier: spec.tier,
        brainSpecies: spec.speciesMix[4],
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_gk2`,
        position: 'GK',
        tier: 1,
        brainSpecies: clubRng.pick(PHASE1_SPECIES),
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_b1`,
        position: 'OUTFIELD',
        tier: 1,
        brainSpecies: clubRng.pick(PHASE1_SPECIES),
      }),
      generatePlayer(clubRng, {
        id: `${spec.teamId}_b2`,
        position: 'OUTFIELD',
        tier: 1,
        brainSpecies: clubRng.pick(PHASE1_SPECIES),
      }),
    ];
    return {
      teamId: spec.teamId,
      name: spec.name,
      seed: seed + (idx + 1) * 3571,
      formation: spec.formation,
      roster: r,
    };
  });

  const allTeamIds = [USER_CLUB_ID, ...aiClubs.map((c) => c.teamId)];
  const fixtures = generateDoubleRoundRobinSchedule(allTeamIds);
  const standings = [
    { teamId: USER_CLUB_ID, name: '晨星联 FC', pts: 0, gf: 0, ga: 0, played: 0 },
    ...aiClubs.map((c) => ({ teamId: c.teamId, name: c.name, pts: 0, gf: 0, ga: 0, played: 0 })),
  ];

  const pairChemistry: Record<string, number> = {
    [pairChemKey(lw07.id, st09.id)]: 0.22,
    [pairChemKey(cm08.id, st09.id)]: 0.18,
    [pairChemKey(lw07.id, cm08.id)]: 0.15,
  };

  const weeklyWageLiability = roster.reduce((sum, p) => sum + p.weeklyWage, 0);

  return {
    schemaVersion: 1,
    seed,
    clubName: '晨星联 FC',
    division: 3,
    season: 1,
    week: 1,
    phase: 'PREPARATION',
    coins: 2000,
    weeklyWageLiability,
    lastSettledWeekId: null,
    settledWeeks: [],
    bailoutsUsedThisSeason: 0,
    roster,
    activeTactics,
    bench,
    pairChemistry,
    formationMastery: {
      '1-2-1': 0.35,
      '2-2': 0.15,
      '2-1-1': 0.15,
      '3-1': 0.15,
    },
    market: {
      listings: buildMarketPool(rng, 1, 1, 3, 5, null),
      frozenPlayerId: null,
      rerollsUsed: 0,
      scoutedPlayerIds: [],
    },
    training: {
      slotsLeft: 2,
      participantsThisWeek: [],
      settledDrillIds: [],
    },
    fixtures,
    standings,
    aiClubs,
  };
}
