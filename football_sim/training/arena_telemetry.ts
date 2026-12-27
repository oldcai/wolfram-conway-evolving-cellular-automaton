/**
 * Cross-Algorithm Round-Robin Arena & Telemetry Aggregator (SPEC v2.1 Section 6.4):
 * Compares all 4 Phase-1 species (`cmaes_linear`, `rule_utility`, `sparse_growth_rnn`, `nca_local_field`)
 * on mirrored full 7,200-tick 5v5 matches under identical 60 Hz physics.
 *
 * Run: `bun run training/arena_telemetry.ts`
 */

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DEFAULT_HANDCRAFTED_WEIGHTS } from '../engine/brains/utility';
import { runScenario } from '../engine/simulator';
import type {
  BrainSpeciesId,
  FormationId,
  LinearBrainWeights,
  MatchConfig,
  Scenario,
  SpeciesTelemetry,
} from '../engine/types';
import { buildAsymmetricSquad } from './cmaes';

export const PHASE1_SPECIES: readonly BrainSpeciesId[] = [
  'cmaes_linear',
  'rule_utility',
  'sparse_growth_rnn',
  'nca_local_field',
];

const FORMATIONS: readonly FormationId[] = ['1-2-1', '2-2', '2-1-1', '3-1'];

export interface PairMatchupSummary {
  speciesA: BrainSpeciesId;
  speciesB: BrainSpeciesId;
  matches: number;
  winsA: number;
  draws: number;
  winsB: number;
  goalsA: number;
  goalsB: number;
}

export interface ArenaReport {
  generatedAt: string;
  matchesPerPair: number;
  totalMatches: number;
  staminaEnabled: boolean;
  standings: Array<{
    species: BrainSpeciesId;
    elo: number;
    matchesPlayed: number;
    wins: number;
    draws: number;
    losses: number;
    winRatePct: number;
    goalsPer90: number;
    assistsPer90: number;
    passCompletionPct: number;
    shotConversionPct: number;
    keyPassesPer90: number;
    interceptionsPer90: number;
    turnoversPer90: number;
    cornerDwellPct: number;
    meanAnchorDevMeters: number;
    avgComputeMsPerTick: number;
    p95ComputeMsPerTick: number;
    paramCount: number;
  }>;
  pairMatchups: PairMatchupSummary[];
  mixedSquadShowcase: {
    matches: number;
    avgGoals: number;
    deadlocks: number;
    nans: number;
  };
}

export function loadDefaultWeights(): LinearBrainWeights {
  const p = join(import.meta.dir, 'weights_default.json');
  if (existsSync(p)) {
    const parsed = JSON.parse(readFileSync(p, 'utf-8'));
    if (parsed.weights) return parsed.weights as LinearBrainWeights;
  }
  return DEFAULT_HANDCRAFTED_WEIGHTS;
}

export function runCrossAlgorithmArena(
  cmaesWeights: LinearBrainWeights,
  mirroredPairsPerMatchup = 12, // 12 mirrored pairs = 24 full matches per species pair
  staminaEnabled = true
): ArenaReport {
  const agg = {} as Record<BrainSpeciesId, SpeciesTelemetry & { computeSamples: number[] }>;
  for (const sp of PHASE1_SPECIES) {
    agg[sp] = {
      species: sp,
      matchesPlayed: 0,
      wins: 0,
      draws: 0,
      losses: 0,
      elo: 1500,
      goals: 0,
      assists: 0,
      shots: 0,
      shotsOnTarget: 0,
      passesAttempted: 0,
      passesCompleted: 0,
      keyPasses: 0,
      interceptions: 0,
      turnovers: 0,
      cornerDwellTicks: 0,
      totalActiveTicks: 0,
      sumAnchorDevMeters: 0,
      avgComputeMsPerTick: 0,
      p95ComputeMsPerTick: 0,
      paramCount: 0,
      computeSamples: [],
    };
  }

  const pairMatchups: PairMatchupSummary[] = [];
  const matchConfig: MatchConfig = {
    durationTicks: 7200,
    stamina: { enabled: staminaEnabled, capErosionEnabled: staminaEnabled },
  };
  const overrides = {
    cmaesLinearWeights: cmaesWeights,
    ruleUtilityWeights: DEFAULT_HANDCRAFTED_WEIGHTS,
  };

  let totalMatches = 0;
  let pairIdx = 0;

  for (let i = 0; i < PHASE1_SPECIES.length; i++) {
    for (let j = i + 1; j < PHASE1_SPECIES.length; j++) {
      const spA = PHASE1_SPECIES[i];
      const spB = PHASE1_SPECIES[j];
      pairIdx++;
      const summary: PairMatchupSummary = {
        speciesA: spA,
        speciesB: spB,
        matches: mirroredPairsPerMatchup * 2,
        winsA: 0,
        draws: 0,
        winsB: 0,
        goalsA: 0,
        goalsB: 0,
      };

      for (let m = 0; m < mirroredPairsPerMatchup; m++) {
        const f1 = FORMATIONS[m % 4];
        const f2 = FORMATIONS[(m + 1) % 4];
        const seed = 910000 + pairIdx * 1000 + m * 19;

        const legs: Array<[BrainSpeciesId, BrainSpeciesId]> = [
          [spA, spB],
          [spB, spA],
        ];
        for (let leg = 0; leg < 2; leg++) {
          const [hSp, aSp] = legs[leg];
          const sc: Scenario = {
            id: `arena_${hSp}_${aSp}_${m}`,
            controlledSide: 'HOME',
            durationTicks: 7200,
            objective: 'MATCH_RESULT',
            matchConfig,
            homeFormation: f1,
            awayFormation: f2,
            homePlayers: buildAsymmetricSquad('H', hSp, m % 4),
            awayPlayers: buildAsymmetricSquad('A', aSp, (m + 1) % 4),
          };
          const r = runScenario(sc, seed, overrides);
          totalMatches++;

          const gA = hSp === spA ? r.homeScore : r.awayScore;
          const gB = hSp === spA ? r.awayScore : r.homeScore;
          summary.goalsA += gA;
          summary.goalsB += gB;
          if (gA > gB) summary.winsA++;
          else if (gB > gA) summary.winsB++;
          else summary.draws++;

          // Accumulate per-species telemetry & Elo update (K = 16)
          const sA = gA > gB ? 1.0 : gA < gB ? 0.0 : 0.5;
          const expA = 1 / (1 + Math.pow(10, (agg[spB].elo - agg[spA].elo) / 400));
          agg[spA].elo += 16 * (sA - expA);
          agg[spB].elo += 16 * ((1 - sA) - (1 - expA));

          for (const sp of [spA, spB]) {
            const st = r.speciesTelemetry[sp];
            const dst = agg[sp];
            dst.matchesPlayed += st.matchesPlayed;
            dst.wins += st.wins;
            dst.draws += st.draws;
            dst.losses += st.losses;
            dst.goals += st.goals;
            dst.assists += st.assists;
            dst.shots += st.shots;
            dst.shotsOnTarget += st.shotsOnTarget;
            dst.passesAttempted += st.passesAttempted;
            dst.passesCompleted += st.passesCompleted;
            dst.keyPasses += st.keyPasses;
            dst.interceptions += st.interceptions;
            dst.turnovers += st.turnovers;
            dst.cornerDwellTicks += st.cornerDwellTicks;
            dst.totalActiveTicks += st.totalActiveTicks;
            dst.sumAnchorDevMeters += st.sumAnchorDevMeters;
            dst.paramCount = st.paramCount || dst.paramCount;
            const rawTimes = r.finalState.speciesComputeTimesMs[sp];
            for (let k = 0; k < rawTimes.length && dst.computeSamples.length < 20000; k += 8) {
              dst.computeSamples.push(rawTimes[k]);
            }
          }
        }
      }
      pairMatchups.push(summary);
    }
  }

  // Mixed-species 5v5 showcase (10 matches where every squad mixes all 4 species!)
  let mixGoals = 0, mixDeadlocks = 0, mixNans = 0;
  for (let m = 0; m < 10; m++) {
    const hP = buildAsymmetricSquad('H', 'cmaes_linear', m % 4);
    const aP = buildAsymmetricSquad('A', 'rule_utility', (m + 1) % 4);
    hP[0].brainSpecies = 'rule_utility';
    hP[1].brainSpecies = 'sparse_growth_rnn';
    hP[2].brainSpecies = 'cmaes_linear';
    hP[3].brainSpecies = 'nca_local_field';
    hP[4].brainSpecies = 'cmaes_linear';
    aP[0].brainSpecies = 'cmaes_linear';
    aP[1].brainSpecies = 'nca_local_field';
    aP[2].brainSpecies = 'sparse_growth_rnn';
    aP[3].brainSpecies = 'rule_utility';
    aP[4].brainSpecies = 'nca_local_field';

    const r = runScenario({
      id: `mixed_${m}`, controlledSide: 'HOME', durationTicks: 7200, objective: 'MATCH_RESULT', matchConfig,
      homeFormation: FORMATIONS[m % 4], awayFormation: FORMATIONS[(m + 2) % 4],
      homePlayers: hP, awayPlayers: aP,
    }, 990000 + m, overrides);
    mixGoals += r.homeScore + r.awayScore;
    if (r.diagnostics.deadlockDetected) mixDeadlocks++;
    if (r.diagnostics.nanDetected) mixNans++;
  }

  const standings = PHASE1_SPECIES.map((sp) => {
    const d = agg[sp];
    const mp = Math.max(1, d.matchesPlayed);
    const sorted = [...d.computeSamples].sort((a, b) => a - b);
    const avgMs = sorted.length > 0 ? sorted.reduce((a, b) => a + b, 0) / sorted.length : 0;
    const p95Ms = sorted.length > 0 ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] : 0;
    return {
      species: sp,
      elo: Number(d.elo.toFixed(1)),
      matchesPlayed: d.matchesPlayed,
      wins: d.wins,
      draws: d.draws,
      losses: d.losses,
      winRatePct: Number(((d.wins / mp) * 100).toFixed(1)),
      goalsPer90: Number((d.goals / mp).toFixed(2)),
      assistsPer90: Number((d.assists / mp).toFixed(2)),
      passCompletionPct: Number(((d.passesCompleted / Math.max(1, d.passesAttempted)) * 100).toFixed(1)),
      shotConversionPct: Number(((d.goals / Math.max(1, d.shotsOnTarget)) * 100).toFixed(1)),
      keyPassesPer90: Number((d.keyPasses / mp).toFixed(2)),
      interceptionsPer90: Number((d.interceptions / mp).toFixed(2)),
      turnoversPer90: Number((d.turnovers / mp).toFixed(2)),
      cornerDwellPct: Number(((d.cornerDwellTicks / Math.max(1, d.totalActiveTicks)) * 100).toFixed(3)),
      meanAnchorDevMeters: Number((d.sumAnchorDevMeters / Math.max(1, d.totalActiveTicks)).toFixed(2)),
      avgComputeMsPerTick: Number(avgMs.toFixed(4)),
      p95ComputeMsPerTick: Number(p95Ms.toFixed(4)),
      paramCount: d.paramCount,
    };
  }).sort((a, b) => b.elo - a.elo);

  return {
    generatedAt: new Date().toISOString(),
    matchesPerPair: mirroredPairsPerMatchup * 2,
    totalMatches,
    staminaEnabled,
    standings,
    pairMatchups,
    mixedSquadShowcase: {
      matches: 10,
      avgGoals: Number((mixGoals / 10).toFixed(2)),
      deadlocks: mixDeadlocks,
      nans: mixNans,
    },
  };
}

if (import.meta.main) {
  const weights = loadDefaultWeights();
  console.log('=== Running Cross-Algorithm Round-Robin Arena (4 species × 24 mirrored full matches/pair = 144 matches) ===');
  const t0 = performance.now();
  const report = runCrossAlgorithmArena(weights, 12, true);
  const sec = (performance.now() - t0) / 1000;
  console.log(`Done in ${sec.toFixed(2)}s!`);
  console.table(report.standings);
  console.log('Pair Matchups:', JSON.stringify(report.pairMatchups, null, 2));
  console.log('Mixed Squad Showcase:', JSON.stringify(report.mixedSquadShowcase));
  const outPath = join(import.meta.dir, 'arena_report.json');
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf-8');
  console.log(`[Saved] ${outPath}`);
}
