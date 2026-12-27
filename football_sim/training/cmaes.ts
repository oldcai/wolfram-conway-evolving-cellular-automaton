/**
 * Offline Full CMA-ES (d = 67) for Action-Grouped Sparse Linear Utility Brain (SPEC v2.1 Section 6.1–6.2):
 * - Zero external dependencies (exact symmetric Jacobi eigendecomposition for full covariance C)
 * - Warm-started from handcrafted Exp A (`DEFAULT_HANDCRAFTED_WEIGHTS`)
 * - Stage 1: Outcome-only micro-situations (`1v0`, `2v1` forced pass, `trailing-by-1` late)
 * - Stage 2: Full-match zero-sum outcome-only fitness against 4-bucket opponent pool with CRN mirrored fixtures
 *
 * Run standalone: `bun run training/cmaes.ts`
 */

import {
  DEFAULT_HANDCRAFTED_WEIGHTS,
  flattenBrainWeights,
  unflattenBrainWeights,
} from '../engine/brains/utility';
import { runScenario } from '../engine/simulator';
import type {
  BrainSpeciesId,
  FormationId,
  GkPlayer,
  LinearBrainWeights,
  MatchConfig,
  OutfieldPlayer,
  Player,
  Scenario,
} from '../engine/types';

// ---------- Deterministic local PRNG for CMA-ES sampling ----------
class SeededRng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0 || 1;
  }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) | 0;
    let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  randn(): number {
    const u1 = Math.max(1e-12, this.next());
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

// ---------- Exact Jacobi Eigendecomposition for Symmetric d x d Matrix ----------
function jacobiEigenSymmetric(A: Float64Array, n: number, maxSweeps = 35): { evals: Float64Array; evecs: Float64Array } {
  const M = new Float64Array(A);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1.0;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = M[p * n + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-12) continue;

        const app = M[p * n + p];
        const aqq = M[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[p * n + p] = app - t * apq;
        M[q * n + q] = aqq + t * apq;
        M[p * n + q] = 0;
        M[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = M[r * n + p];
          const arq = M[r * n + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          M[r * n + p] = nrp;
          M[p * n + r] = nrp;
          M[r * n + q] = nrq;
          M[q * n + r] = nrq;
        }
        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-10) break;
  }

  const evals = new Float64Array(n);
  for (let i = 0; i < n; i++) evals[i] = Math.max(1e-10, M[i * n + i]);
  return { evals, evecs: V };
}

// ---------- Full CMA-ES (Hansen) ----------
export class FullCmaEs {
  readonly dim: number;
  readonly lambda: number;
  readonly mu: number;
  readonly weights: Float64Array;
  readonly muEff: number;
  readonly cc: number;
  readonly cs: number;
  readonly c1: number;
  readonly cmu: number;
  readonly damps: number;
  readonly chiN: number;

  mean: Float64Array;
  sigma: number;
  pc: Float64Array;
  ps: Float64Array;
  C: Float64Array;
  B: Float64Array;
  D: Float64Array;
  invSqrtC: Float64Array;
  gen = 0;
  private eigenInterval: number;
  private lastEigenGen = -1;
  private rng: SeededRng;

  constructor(initialMean: readonly number[], initialSigma = 0.22, popSize?: number, seed = 2026) {
    const n = initialMean.length;
    this.dim = n;
    this.lambda = popSize ?? Math.max(12, 4 + Math.floor(3 * Math.log(n)));
    this.mu = Math.floor(this.lambda / 2);
    this.rng = new SeededRng(seed);

    this.weights = new Float64Array(this.mu);
    let wSum = 0;
    for (let i = 0; i < this.mu; i++) {
      this.weights[i] = Math.log(this.mu + 0.5) - Math.log(i + 1);
      wSum += this.weights[i];
    }
    let wSqSum = 0;
    for (let i = 0; i < this.mu; i++) {
      this.weights[i] /= wSum;
      wSqSum += this.weights[i] * this.weights[i];
    }
    this.muEff = 1 / wSqSum;

    this.cc = (4 + this.muEff / n) / (n + 4 + (2 * this.muEff) / n);
    this.cs = (this.muEff + 2) / (n + this.muEff + 5);
    this.c1 = 2 / ((n + 1.3) * (n + 1.3) + this.muEff);
    this.cmu = Math.min(1 - this.c1, (2 * (this.muEff - 2 + 1 / this.muEff)) / ((n + 2) * (n + 2) + this.muEff));
    this.damps = 1 + 2 * Math.max(0, Math.sqrt((this.muEff - 1) / (n + 1)) - 1) + this.cs;
    this.chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

    this.mean = Float64Array.from(initialMean);
    this.sigma = initialSigma;
    this.pc = new Float64Array(n);
    this.ps = new Float64Array(n);
    this.C = new Float64Array(n * n);
    this.B = new Float64Array(n * n);
    this.D = new Float64Array(n);
    this.invSqrtC = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      this.C[i * n + i] = 1.0;
      this.B[i * n + i] = 1.0;
      this.invSqrtC[i * n + i] = 1.0;
      this.D[i] = 1.0;
    }
    this.eigenInterval = Math.max(1, Math.floor(1 / ((this.c1 + this.cmu) * n * 10)));
  }

  private updateEigen(): void {
    if (this.gen - this.lastEigenGen < this.eigenInterval) return;
    this.lastEigenGen = this.gen;
    const n = this.dim;
    // Enforce exact symmetry
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const avg = 0.5 * (this.C[i * n + j] + this.C[j * n + i]);
        this.C[i * n + j] = avg;
        this.C[j * n + i] = avg;
      }
    }
    const { evals, evecs } = jacobiEigenSymmetric(this.C, n);
    this.B = evecs;
    for (let i = 0; i < n; i++) this.D[i] = Math.sqrt(evals[i]);

    // invSqrtC = B * diag(1/D) * B^T
    this.invSqrtC.fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) {
          sum += (this.B[i * n + k] * this.B[j * n + k]) / this.D[k];
        }
        this.invSqrtC[i * n + j] = sum;
        this.invSqrtC[j * n + i] = sum;
      }
    }
  }

  ask(): Float64Array[] {
    this.updateEigen();
    const n = this.dim;
    const pop: Float64Array[] = [];
    const half = Math.floor(this.lambda / 2);

    // Antithetic sampling pairs (z, -z) for variance reduction!
    for (let k = 0; k < this.lambda; k++) {
      const z = new Float64Array(n);
      if (k < half * 2 && k % 2 === 1) {
        // Mirror previous candidate around mean
        const prev = pop[k - 1];
        const x = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          let val = Math.max(-6.0, Math.min(6.0, 2 * this.mean[i] - prev[i]));
          if (i === 54) val = Math.max(0.35, Math.min(2.0, val));
          x[i] = val;
        }
        pop.push(x);
        continue;
      }
      for (let i = 0; i < n; i++) z[i] = this.rng.randn() * this.D[i];
      const x = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += this.B[i * n + j] * z[j];
        let val = Math.max(-6.0, Math.min(6.0, this.mean[i] + this.sigma * s));
        // Enforce positive polarity floor on urgency weight (index 54) so trailing late never becomes passive
        if (i === 54) val = Math.max(0.35, Math.min(2.0, val));
        x[i] = val;
      }
      pop.push(x);
    }
    return pop;
  }

  tell(candidates: readonly Float64Array[], fitnesses: readonly number[]): void {
    const n = this.dim;
    const order = Array.from({ length: candidates.length }, (_, i) => i).sort((a, b) => fitnesses[b] - fitnesses[a]);

    const oldMean = new Float64Array(this.mean);
    this.mean.fill(0);
    for (let k = 0; k < this.mu; k++) {
      const c = candidates[order[k]];
      const w = this.weights[k];
      for (let i = 0; i < n; i++) this.mean[i] += w * c[i];
    }

    const diff = new Float64Array(n);
    for (let i = 0; i < n; i++) diff[i] = (this.mean[i] - oldMean[i]) / this.sigma;

    // ps = (1 - cs)*ps + sqrt(cs*(2-cs)*muEff) * invSqrtC * diff
    const csCoef = Math.sqrt(this.cs * (2 - this.cs) * this.muEff);
    let psNormSq = 0;
    for (let i = 0; i < n; i++) {
      let invDiff = 0;
      for (let j = 0; j < n; j++) invDiff += this.invSqrtC[i * n + j] * diff[j];
      this.ps[i] = (1 - this.cs) * this.ps[i] + csCoef * invDiff;
      psNormSq += this.ps[i] * this.ps[i];
    }
    const psNorm = Math.sqrt(psNormSq);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - this.cs, 2 * (this.gen + 1))) / this.chiN < 1.4 + 2 / (n + 1) ? 1 : 0;

    // pc update
    const ccCoef = hsig * Math.sqrt(this.cc * (2 - this.cc) * this.muEff);
    for (let i = 0; i < n; i++) {
      this.pc[i] = (1 - this.cc) * this.pc[i] + ccCoef * diff[i];
    }

    // Covariance C update
    const c1a = this.c1 * (1 - (1 - hsig * hsig) * this.cc * (2 - this.cc));
    const decay = 1 - c1a - this.cmu;
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        let rankMu = 0;
        for (let k = 0; k < this.mu; k++) {
          const c = candidates[order[k]];
          const yi = (c[i] - oldMean[i]) / this.sigma;
          const yj = (c[j] - oldMean[j]) / this.sigma;
          rankMu += this.weights[k] * yi * yj;
        }
        const val = decay * this.C[i * n + j] + this.c1 * this.pc[i] * this.pc[j] + this.cmu * rankMu;
        this.C[i * n + j] = val;
        this.C[j * n + i] = val;
      }
    }

    // Step size sigma update
    this.sigma *= Math.exp((this.cs / this.damps) * (psNorm / this.chiN - 1));
    this.sigma = Math.max(0.015, Math.min(1.5, this.sigma));
    this.gen++;
  }
}

// ---------- Asymmetric Training Squads & Scenarios ----------
export function buildAsymmetricSquad(prefix: string, species: BrainSpeciesId, variant: number): Player[] {
  const gkStats: GkPlayer['stats'] =
    variant % 2 === 0
      ? { reflex: 74, positioning: 68, rush: 44, distribution: 58, physical: 60, stamina: 56 }
      : { reflex: 62, positioning: 60, rush: 72, distribution: 72, physical: 52, stamina: 42 };
  const gk: GkPlayer = {
    id: `${prefix}_gk`, name: `${prefix}_GK`, age: 25, retirementAge: 35, tier: 2, initialBudget: 360,
    archetypeTag: '门将', brainSpecies: species, careerGrowthUsed: 0, careerDecline: 0,
    preMatchFitness: 1.0, contractValue: 900, weeklyWage: 54, academyRescue: false, scouted: true,
    position: 'GK', stats: gkStats, potentialCap: { ...gkStats },
  };

  const templates: Array<{ s: OutfieldPlayer['stats']; z: OutfieldPlayer['style'] }> = [
    // Heavy Destroyer CB
    { s: { pace: 56, stamina: 78, agility: 58, control: 54, power: 86, accuracy: 48 }, z: { verticality: -0.2, teamwork: 0.2, aggression: 0.5, forwardRuns: -0.6 } },
    // Glass-Cannon Speed Winger
    { s: { pace: 90, stamina: 36, agility: 84, control: 72, power: 44, accuracy: 54 }, z: { verticality: 0.5, teamwork: 0.3, aggression: 0.1, forwardRuns: 0.6 } },
    // Tempo Playmaker
    { s: { pace: 52, stamina: 66, agility: 74, control: 88, power: 48, accuracy: 88 }, z: { verticality: 0.3, teamwork: 0.7, aggression: -0.2, forwardRuns: -0.2 } },
    // Power Poacher ST
    { s: { pace: 76, stamina: 42, agility: 64, control: 68, power: 90, accuracy: 82 }, z: { verticality: 0.2, teamwork: -0.4, aggression: 0.2, forwardRuns: 0.8 } },
  ];

  // Rotate slightly per variant for realistic asymmetric squad diversity
  const outfields: OutfieldPlayer[] = templates.map((t, idx) => {
    const shift = ((variant + idx) % 3) - 1;
    const stats: OutfieldPlayer['stats'] = {
      pace: Math.max(25, Math.min(94, t.s.pace + shift * 3)),
      stamina: Math.max(25, Math.min(94, t.s.stamina - shift * 3)),
      agility: t.s.agility,
      control: t.s.control,
      power: t.s.power,
      accuracy: t.s.accuracy,
    };
    return {
      id: `${prefix}_p${idx + 1}`,
      name: `${prefix}_P${idx + 1}`,
      age: 23,
      retirementAge: 35,
      tier: 2,
      initialBudget: 330,
      archetypeTag: '球员',
      brainSpecies: species,
      careerGrowthUsed: 0,
      careerDecline: 0,
      preMatchFitness: 1.0,
      contractValue: 1000,
      weeklyWage: 60,
      academyRescue: false,
      scouted: true,
      position: 'OUTFIELD',
      stats,
      potentialCap: { ...stats },
      style: { ...t.z },
    };
  });

  return [gk, ...outfields];
}

const FORMATIONS: readonly FormationId[] = ['1-2-1', '2-2', '2-1-1', '3-1'];

function makeMicroScenarios(candWeights: LinearBrainWeights, seedBase: number): number {
  let score = 0;

  // Micro 1: 1v0 breakaway finish vs fixed GK (8s = 480 ticks)
  for (let rep = 0; rep < 2; rep++) {
    const sc: Scenario = {
      id: `m1v0_${rep}`, controlledSide: 'HOME', durationTicks: 480, objective: 'GOAL_DIFF',
      matchConfig: { durationTicks: 480, stamina: { enabled: false, capErosionEnabled: false } },
      homeFormation: '1-2-1', awayFormation: '1-2-1',
      homePlayers: [buildAsymmetricSquad('H', 'cmaes_linear', rep)[4]],
      awayPlayers: [buildAsymmetricSquad('A', 'rule_utility', rep)[0]],
      customInit: (st) => {
        st.players[0].x = 4.0; st.players[0].y = rep === 0 ? -2.0 : 2.0;
        st.players[1].x = 18.4; st.players[1].y = 0;
        st.ball.x = 4.5; st.ball.y = st.players[0].y;
        st.possession.phase = 'CONTROLLED';
        st.possession.ownerId = st.players[0].player.id;
        st.possession.controllingTeam = 'HOME';
      },
    };
    const r = runScenario(sc, seedBase + rep, { cmaesLinearWeights: candWeights });
    score += r.homeScore > 0 ? 1.0 : 0.0;
  }

  // Micro 2: 2v1 forced pass vs fixed defender + GK (8s = 480 ticks)
  for (let rep = 0; rep < 2; rep++) {
    const hTeam = buildAsymmetricSquad('H', 'cmaes_linear', rep);
    const aTeam = buildAsymmetricSquad('A', 'rule_utility', rep);
    const side = rep === 0 ? -1 : 1;
    const sc: Scenario = {
      id: `m2v1_${rep}`, controlledSide: 'HOME', durationTicks: 480, objective: 'GOAL_DIFF',
      matchConfig: { durationTicks: 480, stamina: { enabled: false, capErosionEnabled: false } },
      homeFormation: '1-2-1', awayFormation: '1-2-1',
      homePlayers: [hTeam[2], hTeam[4]],
      awayPlayers: [aTeam[0], aTeam[1]],
      customInit: (st) => {
        st.players[0].x = 5.0; st.players[0].y = side * 5.0;
        st.players[1].x = 8.0; st.players[1].y = -side * 4.0;
        st.players[2].x = 18.4; st.players[2].y = side * 0.8;
        st.players[3].x = 8.5; st.players[3].y = side * 4.5; // blocks solo dribble!
        st.ball.x = 5.5; st.ball.y = side * 5.0;
        st.possession.phase = 'CONTROLLED';
        st.possession.ownerId = st.players[0].player.id;
        st.possession.controllingTeam = 'HOME';
      },
    };
    const r = runScenario(sc, seedBase + 10 + rep, { cmaesLinearWeights: candWeights });
    score += r.homeScore > 0 ? 1.0 : 0.0;
  }

  // Micro 3: Trailing-by-1 with 20s left (1200 ticks)
  const scTrail: Scenario = {
    id: 'mTrail', controlledSide: 'HOME', durationTicks: 1200, objective: 'GOAL_DIFF',
    matchConfig: { durationTicks: 1200, stamina: { enabled: true, capErosionEnabled: false } },
    homeFormation: '2-1-1', awayFormation: '3-1',
    homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', 0),
    awayPlayers: buildAsymmetricSquad('A', 'rule_utility', 1),
    customInit: (st) => {
      st.away.score = 1;
      st.players[0].x = -18.5; st.players[0].y = 0;
      st.players[1].x = -5; st.players[1].y = -4;
      st.players[2].x = -5; st.players[2].y = 4;
      st.players[3].x = 2; st.players[3].y = 0;
      st.players[4].x = 9; st.players[4].y = 0;
      st.ball.x = 2.5; st.ball.y = 0;
      st.possession.phase = 'CONTROLLED';
      st.possession.ownerId = st.players[3].player.id;
      st.possession.controllingTeam = 'HOME';
    },
  };
  const rt = runScenario(scTrail, seedBase + 20, { cmaesLinearWeights: candWeights });
  const gd = rt.homeScore - (rt.awayScore - 1);
  score += Math.tanh(gd);

  return score / 5.0; // normalized ~[-0.2, 1.0]
}

interface OpponentSpec {
  species: BrainSpeciesId;
  weights?: LinearBrainWeights;
  formation: FormationId;
}

function evalMirroredMatch(
  candWeights: LinearBrainWeights,
  opp: OpponentSpec,
  candFormation: FormationId,
  variant: number,
  seed: number,
  durationTicks: number,
  useGdTieHelper: boolean
): number {
  const matchConfig: MatchConfig = {
    durationTicks,
    stamina: { enabled: true, capErosionEnabled: true },
  };
  // Game 1: Candidate as HOME vs Opponent as AWAY
  const scH: Scenario = {
    id: 'tr_h', controlledSide: 'HOME', durationTicks, objective: 'MATCH_RESULT', matchConfig,
    homeFormation: candFormation, awayFormation: opp.formation,
    homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', variant),
    awayPlayers: buildAsymmetricSquad('A', opp.species, variant + 1),
  };
  const rH = runScenario(scH, seed, {
    cmaesLinearWeights: candWeights,
    ruleUtilityWeights: opp.weights ?? DEFAULT_HANDCRAFTED_WEIGHTS,
  });

  // Game 2 (mirrored): Candidate as AWAY vs Opponent as HOME (swapped rosters & sides)
  const scA: Scenario = {
    id: 'tr_a', controlledSide: 'AWAY', durationTicks, objective: 'MATCH_RESULT', matchConfig,
    homeFormation: opp.formation, awayFormation: candFormation,
    homePlayers: buildAsymmetricSquad('H', opp.species, variant + 1),
    awayPlayers: buildAsymmetricSquad('A', 'cmaes_linear', variant),
  };
  const rA = runScenario(scA, seed, {
    cmaesLinearWeights: candWeights,
    ruleUtilityWeights: opp.weights ?? DEFAULT_HANDCRAFTED_WEIGHTS,
  });

  const scoreOne = (own: number, their: number): number => {
    const u = own > their ? 1 : own < their ? -1 : 0;
    return useGdTieHelper ? u + 0.1 * Math.tanh((own - their) / 2) : u;
  };
  return 0.5 * (scoreOne(rH.homeScore, rH.awayScore) + scoreOne(rA.awayScore, rA.homeScore));
}

export interface CmaEsTrainingOptions {
  popSize?: number;
  stage1Gens?: number;
  stage2Gens?: number;
  scenariosPerGen?: number; // mirrored pairs per candidate (2x matches)
  matchTicks?: number;
  seed?: number;
  verbose?: boolean;
}

export interface CmaEsTrainingReport {
  bestWeights: LinearBrainWeights;
  bestFitness: number;
  totalMatchesSimulated: number;
  elapsedSeconds: number;
  history: Array<{ gen: number; stage: 1 | 2; bestFit: number; meanFit: number; sigma: number }>;
}

export function runOfflineCmaEs(opts: CmaEsTrainingOptions = {}): CmaEsTrainingReport {
  const popSize = opts.popSize ?? 16;
  const stage1Gens = opts.stage1Gens ?? 8;
  const stage2Gens = opts.stage2Gens ?? 32;
  const scenariosPerGen = opts.scenariosPerGen ?? 4; // 8 mirrored matches/cand
  const matchTicks = opts.matchTicks ?? 3600; // 60s fast half-match during search
  const seed = opts.seed ?? 2026;
  const verbose = opts.verbose ?? true;

  const t0 = performance.now();
  const initVec = flattenBrainWeights(DEFAULT_HANDCRAFTED_WEIGHTS);
  const cma = new FullCmaEs(initVec, 0.20, popSize, seed);
  const history: CmaEsTrainingReport['history'] = [];

  // Historical elites archive (for 4-bucket opponent pool)
  const eliteArchive: LinearBrainWeights[] = [DEFAULT_HANDCRAFTED_WEIGHTS];
  let bestWeights: LinearBrainWeights = DEFAULT_HANDCRAFTED_WEIGHTS;
  let bestOverallScore = -1e9;
  let totalMatches = 0;

  // Stage 1: Micro-Situations (outcome-only)
  for (let g = 0; g < stage1Gens; g++) {
    const cands = cma.ask();
    const fits = new Array<number>(cands.length);
    const seedBase = seed * 100 + g * 37;
    for (let i = 0; i < cands.length; i++) {
      const w = unflattenBrainWeights(Array.from(cands[i]));
      fits[i] = makeMicroScenarios(w, seedBase);
      totalMatches += 5;
    }
    cma.tell(cands, fits);
    const bestF = Math.max(...fits);
    const meanF = fits.reduce((a, b) => a + b, 0) / fits.length;
    history.push({ gen: g, stage: 1, bestFit: bestF, meanFit: meanF, sigma: cma.sigma });
    if (verbose && (g % 4 === 0 || g === stage1Gens - 1)) {
      console.log(`[Stage 1 Gen ${g + 1}/${stage1Gens}] best=${bestF.toFixed(3)} mean=${meanF.toFixed(3)} sigma=${cma.sigma.toFixed(3)}`);
    }
  }

  // Stage 2: Full 5v5 Zero-Sum Outcome-Only Evolution vs 4-Bucket Opponent Pool
  for (let g = 0; g < stage2Gens; g++) {
    const cands = cma.ask();
    const candWeightsList = cands.map((c) => unflattenBrainWeights(Array.from(c)));
    const fits = new Array<number>(cands.length);
    const useGdHelper = g < Math.floor(stage2Gens * 0.6);

    // Construct shared CRN test sheet for this generation (4-bucket opponent pool!)
    const testSheet: Array<{ opp: OpponentSpec; candForm: FormationId; variant: number; seed: number }> = [];
    for (let s = 0; s < scenariosPerGen; s++) {
      const bucket = s % 4;
      let opp: OpponentSpec;
      if (bucket === 0) {
        // Bucket 1: Fixed handcrafted Exp A across formations
        opp = { species: 'rule_utility', weights: DEFAULT_HANDCRAFTED_WEIGHTS, formation: FORMATIONS[(g + s) % 4] };
      } else if (bucket === 1) {
        // Bucket 2: Historical elite archive
        const el = eliteArchive[(g + s) % eliteArchive.length];
        opp = { species: 'rule_utility', weights: el, formation: FORMATIONS[(g + s + 1) % 4] };
      } else if (bucket === 2) {
        // Bucket 3: Current population peer (mean of prev gen)
        const peer = unflattenBrainWeights(Array.from(cma.mean));
        opp = { species: 'rule_utility', weights: peer, formation: FORMATIONS[(g + s + 2) % 4] };
      } else {
        // Bucket 4: Cross-algorithm species rival (sparse_growth_rnn or nca_local_field)
        opp = {
          species: (g + s) % 2 === 0 ? 'sparse_growth_rnn' : 'nca_local_field',
          formation: FORMATIONS[(g + s + 3) % 4],
        };
      }
      testSheet.push({
        opp,
        candForm: FORMATIONS[(g + s) % 4],
        variant: (g + s) % 4,
        seed: 50000 + g * 100 + s * 7,
      });
    }

    for (let i = 0; i < candWeightsList.length; i++) {
      let sum = 0;
      for (let s = 0; s < testSheet.length; s++) {
        const ts = testSheet[s];
        sum += evalMirroredMatch(candWeightsList[i], ts.opp, ts.candForm, ts.variant, ts.seed, matchTicks, useGdHelper);
        totalMatches += 2;
      }
      fits[i] = sum / testSheet.length;
    }

    cma.tell(cands, fits);
    let bestIdx = 0;
    for (let i = 1; i < fits.length; i++) if (fits[i] > fits[bestIdx]) bestIdx = i;
    const bestF = fits[bestIdx];
    const meanF = fits.reduce((a, b) => a + b, 0) / fits.length;
    history.push({ gen: stage1Gens + g, stage: 2, bestFit: bestF, meanFit: meanF, sigma: cma.sigma });

    if (g % 5 === 4) {
      eliteArchive.push(candWeightsList[bestIdx]);
      if (eliteArchive.length > 6) eliteArchive.shift();
    }

    // Periodic incumbent promotion check on clean full-length matches (every 8 gens + final gen)
    if (g % 8 === 7 || g === stage2Gens - 1) {
      const candidateMean = unflattenBrainWeights(Array.from(cma.mean));
      const candidateBest = candWeightsList[bestIdx];
      for (const cand of [candidateMean, candidateBest]) {
        let promSum = 0;
        const nProm = 12;
        for (let p = 0; p < nProm; p++) {
          const opp: OpponentSpec = {
            species: p % 4 === 3 ? 'sparse_growth_rnn' : 'rule_utility',
            weights: DEFAULT_HANDCRAFTED_WEIGHTS,
            formation: FORMATIONS[p % 4],
          };
          promSum += evalMirroredMatch(cand, opp, FORMATIONS[(p + 1) % 4], p % 4, 90000 + p * 13, 7200, false);
          totalMatches += 2;
        }
        const promScore = promSum / nProm;
        if (promScore > bestOverallScore) {
          bestOverallScore = promScore;
          bestWeights = cand;
        }
      }
    }

    if (verbose && (g % 4 === 0 || g === stage2Gens - 1)) {
      const elapsed = (performance.now() - t0) / 1000;
      console.log(
        `[Stage 2 Gen ${g + 1}/${stage2Gens}] best=${bestF.toFixed(3)} mean=${meanF.toFixed(3)} sigma=${cma.sigma.toFixed(3)} | promBest=${bestOverallScore.toFixed(3)} | ${elapsed.toFixed(1)}s`
      );
    }
  }

  return {
    bestWeights,
    bestFitness: bestOverallScore,
    totalMatchesSimulated: totalMatches,
    elapsedSeconds: (performance.now() - t0) / 1000,
    history,
  };
}
