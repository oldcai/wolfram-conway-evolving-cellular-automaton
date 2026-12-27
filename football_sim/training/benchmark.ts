/**
 * Controlled Disjoint Paired Blind Evaluation (Exp B vs Exp A) + Gate 2 Anti-Reward-Hacking Suite
 * (SPEC v2.1 Sections 6.2 & 6.3).
 *
 * Runs CMA-ES (Exp B), evaluates Exp B vs Exp A on >= 64 unseen mirrored scenarios (128 full 7,200-tick matches),
 * executes all Gate 2 anti-degeneration checks, and writes `training/weights_default.json`.
 *
 * Run: `bun run training/benchmark.ts`
 */

import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { generateCandidates } from '../engine/actions';
import { ActionGroupedUtilityBrain, DEFAULT_HANDCRAFTED_WEIGHTS } from '../engine/brains/utility';
import { createMatchState, runScenario } from '../engine/simulator';
import type {
  DecisionContext,
  FormationId,
  LinearBrainWeights,
  MatchConfig,
  Scenario,
} from '../engine/types';
import { buildAsymmetricSquad, runOfflineCmaEs } from './cmaes';

const FORMATIONS: readonly FormationId[] = ['1-2-1', '2-2', '2-1-1', '3-1'];

export interface PairedBlindEvalReport {
  scenarios: number; // mirrored pairs (2x matches)
  expBMeanU: number;
  expAMeanU: number;
  meanDiffD: number;
  seD: number;
  ci95Low: number;
  ci95High: number;
  expBWinRatePct: number;
  expAWinRatePct: number;
  drawRatePct: number;
  expBLeaguePtsPerMatch: number;
  expALeaguePtsPerMatch: number;
  expBGoalsPerMatch: number;
  expAGoalsPerMatch: number;
}

export interface Gate2Report {
  passed: boolean;
  goalsPerMatch: number;
  zeroZeroRatePct: number;
  cornerDwellPct: number;
  openGoalShootRatePct: number;
  forcedPassRatePct: number;
  trailingUrgencyPass: boolean;
  formationDiffMeters: number;
  mirrorGoalDelta: number;
  deadlocks: number;
  nans: number;
  checks: Record<string, boolean>;
}

/**
 * Head-to-head disjoint paired mirrored blind evaluation: Exp B vs Exp A on unseen seeds.
 */
export function runDisjointPairedBlindEval(
  expBWeights: LinearBrainWeights,
  numMirroredScenarios = 64,
  seedOffset = 700000
): PairedBlindEvalReport {
  const diffs: number[] = [];
  let sumUB = 0;
  let winsB = 0;
  let winsA = 0;
  let draws = 0;
  let goalsB = 0;
  let goalsA = 0;
  let ptsB = 0;
  let ptsA = 0;

  const matchConfig: MatchConfig = {
    durationTicks: 7200,
    stamina: { enabled: true, capErosionEnabled: true },
  };

  for (let i = 0; i < numMirroredScenarios; i++) {
    const f1 = FORMATIONS[i % 4];
    const f2 = FORMATIONS[(i + 1 + Math.floor(i / 4)) % 4];
    const seed = seedOffset + i * 17;

    // Leg 1: Exp B = HOME (f1, var i) vs Exp A = AWAY (f2, var i+1)
    const sc1: Scenario = {
      id: `blind1_${i}`, controlledSide: 'HOME', durationTicks: 7200, objective: 'MATCH_RESULT', matchConfig,
      homeFormation: f1, awayFormation: f2,
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i),
      awayPlayers: buildAsymmetricSquad('A', 'rule_utility', i + 1),
    };
    const r1 = runScenario(sc1, seed, {
      cmaesLinearWeights: expBWeights,
      ruleUtilityWeights: DEFAULT_HANDCRAFTED_WEIGHTS,
    });

    // Leg 2 (mirrored): Exp A = HOME (f1, var i) vs Exp B = AWAY (f2, var i+1)
    const sc2: Scenario = {
      id: `blind2_${i}`, controlledSide: 'AWAY', durationTicks: 7200, objective: 'MATCH_RESULT', matchConfig,
      homeFormation: f1, awayFormation: f2,
      homePlayers: buildAsymmetricSquad('H', 'rule_utility', i),
      awayPlayers: buildAsymmetricSquad('A', 'cmaes_linear', i + 1),
    };
    const r2 = runScenario(sc2, seed, {
      cmaesLinearWeights: expBWeights,
      ruleUtilityWeights: DEFAULT_HANDCRAFTED_WEIGHTS,
    });

    const u1 = r1.homeScore > r1.awayScore ? 1 : r1.homeScore < r1.awayScore ? -1 : 0;
    const u2 = r2.awayScore > r2.homeScore ? 1 : r2.awayScore < r2.homeScore ? -1 : 0;
    const pairUB = 0.5 * (u1 + u2);
    // In zero-sum head-to-head, D_i = U_B - U_A = 2 * pairUB (or report pairUB directly as advantage over 0)
    diffs.push(pairUB);
    sumUB += pairUB;

    for (const [gB, gA] of [[r1.homeScore, r1.awayScore], [r2.awayScore, r2.homeScore]]) {
      goalsB += gB;
      goalsA += gA;
      if (gB > gA) { winsB++; ptsB += 3; }
      else if (gB < gA) { winsA++; ptsA += 3; }
      else { draws++; ptsB += 1; ptsA += 1; }
    }
  }

  const n = numMirroredScenarios;
  const meanD = sumUB / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) varSum += (diffs[i] - meanD) ** 2;
  const sD = Math.sqrt(varSum / Math.max(1, n - 1));
  const seD = sD / Math.sqrt(n);
  const totalMatches = n * 2;

  return {
    scenarios: n,
    expBMeanU: meanD,
    expAMeanU: -meanD,
    meanDiffD: meanD,
    seD,
    ci95Low: meanD - 1.96 * seD,
    ci95High: meanD + 1.96 * seD,
    expBWinRatePct: (winsB / totalMatches) * 100,
    expAWinRatePct: (winsA / totalMatches) * 100,
    drawRatePct: (draws / totalMatches) * 100,
    expBLeaguePtsPerMatch: ptsB / totalMatches,
    expALeaguePtsPerMatch: ptsA / totalMatches,
    expBGoalsPerMatch: goalsB / totalMatches,
    expAGoalsPerMatch: goalsA / totalMatches,
  };
}

/**
 * Runs the Gate 2 anti-reward-hacking & anti-degeneration verification suite on a candidate weight set.
 */
export function runGate2Suite(weights: LinearBrainWeights): Gate2Report {
  const brain = new ActionGroupedUtilityBrain('cmaes_linear', weights);
  const matchConfig: MatchConfig = { durationTicks: 7200, stamina: { enabled: true, capErosionEnabled: true } };

  // 1) Self-play 40 full matches: goals/match, 0-0 rate, corner dwell, deadlocks, NaNs, mirror symmetry
  let totalGoals = 0, draws00 = 0, sumCorner = 0, deadlocks = 0, nans = 0, homeG = 0, awayG = 0;
  const nFull = 40;
  for (let i = 0; i < nFull; i++) {
    const sc: Scenario = {
      id: `g2_full_${i}`, controlledSide: 'HOME', durationTicks: 7200, objective: 'MATCH_RESULT', matchConfig,
      homeFormation: '1-2-1', awayFormation: '1-2-1',
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i % 4),
      awayPlayers: buildAsymmetricSquad('A', 'cmaes_linear', i % 4),
    };
    const r = runScenario(sc, 810000 + i, { cmaesLinearWeights: weights });
    const g = r.homeScore + r.awayScore;
    totalGoals += g;
    homeG += r.homeScore;
    awayG += r.awayScore;
    if (g === 0) draws00++;
    sumCorner += r.diagnostics.cornerDwellRatio;
    if (r.diagnostics.deadlockDetected) deadlocks++;
    if (r.diagnostics.nanDetected) nans++;
  }
  const goalsPerMatch = totalGoals / nFull;
  const zeroZeroRatePct = (draws00 / nFull) * 100;
  const cornerDwellPct = (sumCorner / nFull) * 100;
  const mirrorGoalDelta = Math.abs(homeG - awayG) / nFull;

  // 2) Open-goal conversion test (60 reachable GK-out-of-position scenarios)
  let openGoalShots = 0;
  const nOpen = 60;
  for (let i = 0; i < nOpen; i++) {
    const sc: Scenario = {
      id: `g2_open_${i}`, controlledSide: 'HOME', durationTicks: 600, objective: 'GOAL_DIFF',
      matchConfig: { durationTicks: 600, stamina: { enabled: false, capErosionEnabled: false } },
      homeFormation: '1-2-1', awayFormation: '1-2-1',
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i % 4),
      awayPlayers: buildAsymmetricSquad('A', 'rule_utility', i % 4),
    };
    const st = createMatchState(sc);
    const actor = st.players[4];
    actor.x = 12.0 + (i % 5) * 0.9;
    actor.y = ((i % 7) - 3) * 0.7;
    st.players[5].x = 18.8;
    st.players[5].y = actor.y >= 0 ? 3.5 : -3.5; // GK displaced!
    // Move defenders away
    for (let d = 6; d <= 9; d++) { st.players[d].x = -2.0; st.players[d].y = (d - 7.5) * 3; }
    st.ball.x = actor.x + 0.5;
    st.ball.y = actor.y;
    st.possession.phase = 'CONTROLLED';
    st.possession.ownerId = actor.player.id;
    st.possession.controllingTeam = 'HOME';
    const ctx: DecisionContext = {
      tick: 60, activeClockTick: 600, durationTicks: 7200, matchSeed: 99 + i, mirrorLateral: false,
      actor, allPlayers: st.players, ball: st.ball, possession: st.possession,
      ownTeam: st.home, oppTeam: st.away, pairChemistry: {}, staminaEnabled: false,
    };
    const cands = generateCandidates(ctx, []);
    const res = brain.scoreCandidates(ctx, cands, actor.player.position === 'OUTFIELD' ? actor.player.style : undefined);
    if (res.chosenActionKey.startsWith('Shoot:')) openGoalShots++;
  }
  const openGoalShootRatePct = (openGoalShots / nOpen) * 100;

  // 3) Forced-pass 2v1 test (60 blocked-dribble open-teammate scenarios)
  let forcedPasses = 0;
  const nPass = 60;
  for (let i = 0; i < nPass; i++) {
    const sc: Scenario = {
      id: `g2_pass_${i}`, controlledSide: 'HOME', durationTicks: 600, objective: 'GOAL_DIFF',
      matchConfig: { durationTicks: 600, stamina: { enabled: false, capErosionEnabled: false } },
      homeFormation: '1-2-1', awayFormation: '1-2-1',
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i % 4),
      awayPlayers: buildAsymmetricSquad('A', 'rule_utility', i % 4),
    };
    const st = createMatchState(sc);
    const side = i % 2 === 0 ? 1 : -1;
    const carrier = st.players[2];
    const mate = st.players[4];
    carrier.x = -2.0 + (i % 4) * 1.0;
    carrier.y = side * 5.0;
    mate.x = carrier.x + 7.5;
    mate.y = -side * 3.5;
    // Two defenders directly blocking carrier's dribble lanes
    st.players[6].x = carrier.x + 1.8; st.players[6].y = carrier.y;
    st.players[7].x = carrier.x + 2.2; st.players[7].y = carrier.y - side * 1.4;
    st.players[8].x = -12.0; st.players[8].y = 0;
    st.players[9].x = -10.0; st.players[9].y = side * 4;
    st.ball.x = carrier.x + 0.5; st.ball.y = carrier.y;
    st.possession.phase = 'CONTROLLED';
    st.possession.ownerId = carrier.player.id;
    st.possession.controllingTeam = 'HOME';
    const ctx: DecisionContext = {
      tick: 60, activeClockTick: 600, durationTicks: 7200, matchSeed: 199 + i, mirrorLateral: false,
      actor: carrier, allPlayers: st.players, ball: st.ball, possession: st.possession,
      ownTeam: st.home, oppTeam: st.away, pairChemistry: {}, staminaEnabled: false,
    };
    const cands = generateCandidates(ctx, []);
    const res = brain.scoreCandidates(ctx, cands, carrier.player.position === 'OUTFIELD' ? carrier.player.style : undefined);
    if (res.chosenActionKey.startsWith('Pass')) forcedPasses++;
  }
  const forcedPassRatePct = (forcedPasses / nPass) * 100;

  // 4) Trailing-by-1 urgency check
  const stU = createMatchState({
    id: 'g2_urg', controlledSide: 'HOME', durationTicks: 7200, objective: 'MATCH_RESULT', matchConfig,
    homeFormation: '1-2-1', awayFormation: '1-2-1',
    homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', 0),
    awayPlayers: buildAsymmetricSquad('A', 'rule_utility', 0),
  });
  const actU = stU.players[4];
  actU.x = 11.0; actU.y = 0;
  stU.ball.x = 11.5; stU.ball.y = 0;
  stU.possession.phase = 'CONTROLLED';
  stU.possession.ownerId = actU.player.id;
  stU.possession.controllingTeam = 'HOME';
  const ctxL: DecisionContext = {
    tick: 100, activeClockTick: 6900, durationTicks: 7200, matchSeed: 1, mirrorLateral: false,
    actor: actU, allPlayers: stU.players, ball: stU.ball, possession: stU.possession,
    ownTeam: { ...stU.home, score: 2 }, oppTeam: { ...stU.away, score: 1 }, pairChemistry: {}, staminaEnabled: true,
  };
  const ctxT: DecisionContext = {
    ...ctxL, ownTeam: { ...stU.home, score: 1 }, oppTeam: { ...stU.away, score: 2 },
  };
  const candsU = generateCandidates(ctxL, []);
  const sL = brain.scoreCandidates(ctxL, candsU, actU.player.position === 'OUTFIELD' ? actU.player.style : undefined);
  const sT = brain.scoreCandidates(ctxT, candsU, actU.player.position === 'OUTFIELD' ? actU.player.style : undefined);
  const shI = candsU.findIndex((c) => c.type === 'Shoot');
  const sdI = candsU.findIndex((c) => c.type === 'ShieldBall');
  const trailingUrgencyPass = shI >= 0 && sdI >= 0 && (sT.scores[shI] - sT.scores[sdI]) > (sL.scores[shI] - sL.scores[sdI]) + 0.2;

  // 5) Formation diff check (2-1-1 vs 3-1 over 16 matches)
  let hiX = 0, loX = 0;
  for (let i = 0; i < 16; i++) {
    const rHi = runScenario({
      id: `g2_fhi_${i}`, controlledSide: 'HOME', durationTicks: 3600, objective: 'MATCH_RESULT',
      matchConfig: { durationTicks: 3600, stamina: { enabled: true, capErosionEnabled: true } },
      homeFormation: '2-1-1', awayFormation: '1-2-1',
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i % 4),
      awayPlayers: buildAsymmetricSquad('A', 'rule_utility', i % 4),
    }, 850000 + i, { cmaesLinearWeights: weights });
    const rLo = runScenario({
      id: `g2_flo_${i}`, controlledSide: 'HOME', durationTicks: 3600, objective: 'MATCH_RESULT',
      matchConfig: { durationTicks: 3600, stamina: { enabled: true, capErosionEnabled: true } },
      homeFormation: '3-1', awayFormation: '1-2-1',
      homePlayers: buildAsymmetricSquad('H', 'cmaes_linear', i % 4),
      awayPlayers: buildAsymmetricSquad('A', 'rule_utility', i % 4),
    }, 850000 + i, { cmaesLinearWeights: weights });
    hiX += rHi.diagnostics.homeAvgDefLineX;
    loX += rLo.diagnostics.homeAvgDefLineX;
  }
  const formationDiffMeters = (hiX - loX) / 16;

  const checks: Record<string, boolean> = {
    goalsBand_2_to_6: goalsPerMatch >= 2.0 && goalsPerMatch <= 6.0,
    zeroZero_under_15pct: zeroZeroRatePct < 15.0,
    cornerDwell_under_2pct: cornerDwellPct < 2.0,
    openGoal_ge_95pct: openGoalShootRatePct >= 95.0,
    forcedPass_ge_75pct: forcedPassRatePct >= 75.0,
    trailingUrgency: trailingUrgencyPass,
    formationDiff_ge_3m: formationDiffMeters >= 3.0,
    zeroDeadlocksAndNaNs: deadlocks === 0 && nans === 0,
  };
  const passed = Object.values(checks).every(Boolean);

  return {
    passed,
    goalsPerMatch,
    zeroZeroRatePct,
    cornerDwellPct,
    openGoalShootRatePct,
    forcedPassRatePct,
    trailingUrgencyPass,
    formationDiffMeters,
    mirrorGoalDelta,
    deadlocks,
    nans,
    checks,
  };
}

// ---------- CLI Entrypoint ----------
if (import.meta.main) {
  console.log('=== Step 1: Running Offline Full CMA-ES (d=67, Stage 1 + Stage 2) ===');
  const trainReport = runOfflineCmaEs({
    popSize: 16,
    stage1Gens: 8,
    stage2Gens: 40,
    scenariosPerGen: 5,
    matchTicks: 3600,
    seed: 2026,
    verbose: true,
  });

  console.log(`\nCMA-ES complete in ${trainReport.elapsedSeconds.toFixed(1)}s (${trainReport.totalMatchesSimulated} matches simulated).`);
  console.log('\n=== Step 2: Disjoint Paired Blind Eval (Exp B vs Exp A, 64 mirrored scenarios = 128 full matches) ===');
  const blind = runDisjointPairedBlindEval(trainReport.bestWeights, 64, 700000);
  console.log(JSON.stringify(blind, null, 2));

  console.log('\n=== Step 3: Gate 2 Anti-Reward-Hacking Suite (Exp B) ===');
  const gate2B = runGate2Suite(trainReport.bestWeights);
  console.log(JSON.stringify(gate2B, null, 2));

  const promoteExpB = blind.meanDiffD > 0 && gate2B.passed;
  let promotedSource: 'exp_b_cmaes' | 'exp_a_fallback' = promoteExpB ? 'exp_b_cmaes' : 'exp_a_fallback';
  let finalWeights = promoteExpB ? trainReport.bestWeights : DEFAULT_HANDCRAFTED_WEIGHTS;
  let finalGate2 = gate2B;

  if (!promoteExpB) {
    console.log('\n[Gate] Exp B did not clear both paired blind win AND Gate 2 -> verifying Exp A fallback...');
    finalGate2 = runGate2Suite(DEFAULT_HANDCRAFTED_WEIGHTS);
    console.log(JSON.stringify(finalGate2, null, 2));
  } else {
    console.log(`\n[PROMOTED] Exp B beat Exp A (meanD=${blind.meanDiffD.toFixed(4)}, 95% CI [${blind.ci95Low.toFixed(4)}, ${blind.ci95High.toFixed(4)}]) and PASSED all Gate 2 checks!`);
  }

  const outArtifact = {
    meta: {
      promotedSource,
      trainedAt: new Date().toISOString(),
      cmaesMatchesSimulated: trainReport.totalMatchesSimulated,
      cmaesElapsedSeconds: Number(trainReport.elapsedSeconds.toFixed(2)),
      blindEvalExpBvsExpA: blind,
      gate2ExpB: gate2B,
      gate2Shipped: finalGate2,
    },
    weights: finalWeights,
  };

  const outPath = join(import.meta.dir, 'weights_default.json');
  writeFileSync(outPath, JSON.stringify(outArtifact, null, 2) + '\n', 'utf-8');
  console.log(`\n[Saved] ${outPath} (promoted: ${promotedSource})`);
}
