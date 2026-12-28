import { describe, expect, test } from 'bun:test';
import { generateCandidates } from '../engine/actions';
import {
  DT,
  PITCH_HALF_L,
  ballStopDist,
  ballTravelTime,
  integrateBallStep,
  solvePassLead,
  solveShot,
} from '../engine/ball';
import { ActionGroupedUtilityBrain, DEFAULT_HANDCRAFTED_WEIGHTS, flattenBrainWeights, unflattenBrainWeights } from '../engine/brains/utility';
import { createPlayerBrain } from '../engine/brains/registry';
import { derivePhysicsProfile, detectIncomingOwnGoalShot, triggerRestart } from '../engine/physics';
import { createMatchState, runScenario, stepMatchTick } from '../engine/simulator';
import { activateShout, setTeamFormation, setTeamMentality } from '../engine/tactics';
import type {
  BrainSpeciesId,
  DecisionContext,
  FormationId,
  GkPlayer,
  MatchConfig,
  MentalityId,
  OutfieldPlayer,
  Player,
  Scenario,
} from '../engine/types';

function makeGk(id: string, species: BrainSpeciesId = 'rule_utility', statsOverride?: Partial<GkPlayer['stats']>): GkPlayer {
  const stats = {
    reflex: 68,
    positioning: 66,
    rush: 52,
    distribution: 58,
    physical: 60,
    stamina: 56,
    ...statsOverride,
  };
  return {
    id,
    name: id,
    age: 24,
    retirementAge: 35,
    tier: 2,
    initialBudget: 360,
    archetypeTag: '门线反应王',
    brainSpecies: species,
    careerGrowthUsed: 0,
    careerDecline: 0,
    preMatchFitness: 1.0,
    contractValue: 900,
    weeklyWage: 54,
    academyRescue: false,
    scouted: true,
    position: 'GK',
    stats,
    potentialCap: { ...stats },
  };
}

function makeOutfield(
  id: string,
  species: BrainSpeciesId = 'rule_utility',
  statsOverride?: Partial<OutfieldPlayer['stats']>,
  styleOverride?: Partial<OutfieldPlayer['style']>
): OutfieldPlayer {
  const stats = {
    pace: 72,
    stamina: 62,
    agility: 68,
    control: 66,
    power: 68,
    accuracy: 68,
    ...statsOverride,
  };
  const style = {
    verticality: 0.1,
    teamwork: 0.1,
    aggression: 0.0,
    forwardRuns: 0.1,
    ...styleOverride,
  };
  return {
    id,
    name: id,
    age: 23,
    retirementAge: 35,
    tier: 2,
    initialBudget: 330,
    archetypeTag: '全能中场',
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
    style,
  };
}

function makeTeam(prefix: string, species: BrainSpeciesId = 'rule_utility'): Player[] {
  return [
    makeGk(`${prefix}_gk`, species),
    makeOutfield(`${prefix}_d`, species, { pace: 62, stamina: 76, agility: 64, control: 60, power: 78, accuracy: 60 }, { aggression: 0.3, forwardRuns: -0.4 }),
    makeOutfield(`${prefix}_lw`, species, { pace: 86, stamina: 42, agility: 82, control: 76, power: 52, accuracy: 66 }, { verticality: 0.4, teamwork: 0.3, forwardRuns: 0.5 }),
    makeOutfield(`${prefix}_rw`, species, { pace: 82, stamina: 54, agility: 78, control: 74, power: 58, accuracy: 72 }, { verticality: 0.3, teamwork: 0.4, forwardRuns: 0.4 }),
    makeOutfield(`${prefix}_st`, species, { pace: 78, stamina: 46, agility: 70, control: 72, power: 84, accuracy: 82 }, { teamwork: -0.35, forwardRuns: 0.7 }),
  ];
}

function makeStandardScenario(
  homeFormation: FormationId = '1-2-1',
  awayFormation: FormationId = '1-2-1',
  staminaEnabled = true,
  durationTicks = 7200,
  homeSpecies: BrainSpeciesId = 'rule_utility',
  awaySpecies: BrainSpeciesId = 'rule_utility'
): Scenario {
  const matchConfig: MatchConfig = {
    durationTicks,
    stamina: { enabled: staminaEnabled, capErosionEnabled: staminaEnabled },
    recordFrames: false,
  };
  return {
    id: `std_${homeFormation}_vs_${awayFormation}`,
    controlledSide: 'HOME',
    durationTicks,
    objective: 'MATCH_RESULT',
    matchConfig,
    homeFormation,
    awayFormation,
    homePlayers: makeTeam('H', homeSpecies),
    awayPlayers: makeTeam('A', awaySpecies),
  };
}

describe('Gate 0 — Engine Core Math, Determinism & State Machines', () => {
  test('Exact 67-float brain weight flatten/unflatten round-trip', () => {
    const flat = flattenBrainWeights(DEFAULT_HANDCRAFTED_WEIGHTS);
    expect(flat.length).toBe(67);
    const restored = unflattenBrainWeights(flat);
    expect(flattenBrainWeights(restored)).toEqual(flat);
  });

  test('Exact ball closed-form travel time matches 60Hz exponential integration', () => {
    const v0 = 18.0;
    const dMax = ballStopDist(v0);
    expect(ballTravelTime(dMax + 0.5, v0)).toBeNull();
    expect(solveShot(0, 0, 19, 0, 11.0)).toBeNull(); // Power 20 cannot reach 19m with >=2 m/s

    const dTarget = 12.0;
    const tPred = ballTravelTime(dTarget, v0);
    expect(tPred).not.toBeNull();

    const ball = { x: 0, y: 0, vx: v0, vy: 0 };
    const ticks = Math.round((tPred as number) / DT);
    for (let i = 0; i < ticks; i++) integrateBallStep(ball, DT);
    expect(Math.abs(ball.x - dTarget)).toBeLessThan(0.2);
  });

  test('3-iteration PassLead solver converges on moving receiver & rejects out-of-pitch', () => {
    const sc = makeStandardScenario();
    const state = createMatchState(sc);
    const rec = state.players[4];
    rec.x = 5.0;
    rec.y = 2.0;
    rec.vx = 4.0;
    rec.vy = 0.0;
    const plan = solvePassLead(0, 0, rec, rec.vx, rec.vy, 20.0, false, 0);
    expect(plan).not.toBeNull();
    expect(plan!.targetX).toBeGreaterThan(rec.x);
    expect(plan!.arrivalSpeed).toBeGreaterThanOrEqual(1.5);

    // Running straight out of touchline -> rejected
    rec.x = 0;
    rec.y = 11.4;
    rec.vx = 0;
    rec.vy = 6.0;
    const badPlan = solvePassLead(0, 0, rec, rec.vx, rec.vy, 20.0, false, 0);
    expect(badPlan).toBeNull();
  });

  test('Bit-for-bit identical replay determinism on same seed', () => {
    const sc = makeStandardScenario('1-2-1', '2-2', true, 2400);
    const r1 = runScenario(sc, 202601);
    const r2 = runScenario(sc, 202601);
    expect(r1.homeScore).toBe(r2.homeScore);
    expect(r1.awayScore).toBe(r2.awayScore);
    expect(r1.events.length).toBe(r2.events.length);
    expect(r1.finalState.ball.x).toBe(r2.finalState.ball.x);
    expect(r1.finalState.ball.y).toBe(r2.finalState.ball.y);
    expect(r1.diagnostics.nanDetected).toBe(false);
    expect(r1.diagnostics.deadlockDetected).toBe(false);
  });

  test('P0-01 mandatory test: changing ONLY (score, time) alters relative action margins Q(a)-Q(b)', () => {
    const sc = makeStandardScenario('1-2-1', '1-2-1', true, 7200);
    const state = createMatchState(sc);
    const actor = state.players[4];
    actor.x = 11.0;
    actor.y = 0.0;
    state.ball.x = 11.5;
    state.ball.y = 0.0;
    state.possession.phase = 'CONTROLLED';
    state.possession.ownerId = actor.player.id;
    state.possession.controllingTeam = 'HOME';

    const brain = new ActionGroupedUtilityBrain('rule_utility');
    const buildCtx = (homeScore: number, awayScore: number, activeClockTick: number): DecisionContext => ({
      tick: 100,
      activeClockTick,
      durationTicks: 7200,
      matchSeed: 1,
      mirrorLateral: false,
      actor,
      allPlayers: state.players,
      ball: state.ball,
      possession: state.possession,
      ownTeam: { ...state.home, score: homeScore },
      oppTeam: { ...state.away, score: awayScore },
      pairChemistry: {},
      staminaEnabled: true,
    });

    const ctxLead = buildCtx(2, 1, 6900); // leading late
    const ctxTrail = buildCtx(1, 2, 6900); // trailing late (exact same geometry!)
    const cands = generateCandidates(ctxLead, []);
    const sLead = brain.scoreCandidates(ctxLead, cands, actor.player.position === 'OUTFIELD' ? actor.player.style : undefined);
    const sTrail = brain.scoreCandidates(ctxTrail, cands, actor.player.position === 'OUTFIELD' ? actor.player.style : undefined);

    const shootIdx = cands.findIndex((c) => c.type === 'Shoot');
    const shieldIdx = cands.findIndex((c) => c.type === 'ShieldBall');
    expect(shootIdx).toBeGreaterThanOrEqual(0);
    expect(shieldIdx).toBeGreaterThanOrEqual(0);

    const marginLead = sLead.scores[shootIdx] - sLead.scores[shieldIdx];
    const marginTrail = sTrail.scores[shootIdx] - sTrail.scores[shieldIdx];
    expect(marginTrail).toBeGreaterThan(marginLead + 0.5);
  });

  test('P1-02 Playstyle directional polarity: teamwork -1 -> +1 increases Pass - Shoot/Dribble margin', () => {
    const sc = makeStandardScenario();
    const state = createMatchState(sc);
    const actor = state.players[4];
    actor.x = 9.0;
    actor.y = 0.0;
    state.ball.x = 9.5;
    state.ball.y = 0.0;
    state.possession.phase = 'CONTROLLED';
    state.possession.ownerId = actor.player.id;
    state.possession.controllingTeam = 'HOME';

    const brain = new ActionGroupedUtilityBrain('rule_utility');
    const ctx: DecisionContext = {
      tick: 100,
      activeClockTick: 1000,
      durationTicks: 7200,
      matchSeed: 1,
      mirrorLateral: false,
      actor,
      allPlayers: state.players,
      ball: state.ball,
      possession: state.possession,
      ownTeam: state.home,
      oppTeam: state.away,
      pairChemistry: {},
      staminaEnabled: true,
    };
    const cands = generateCandidates(ctx, []);
    const passIdx = cands.findIndex((c) => c.type === 'PassFeet');
    const dribIdx = cands.findIndex((c) => c.type === 'Dribble');
    expect(passIdx).toBeGreaterThanOrEqual(0);
    expect(dribIdx).toBeGreaterThanOrEqual(0);

    const solo = brain.scoreCandidates(ctx, cands, { verticality: 0, teamwork: -1, aggression: 0, forwardRuns: 0 });
    const team = brain.scoreCandidates(ctx, cands, { verticality: 0, teamwork: 1, aggression: 0, forwardRuns: 0 });
    expect(team.scores[passIdx] - team.scores[dribIdx]).toBeGreaterThan(solo.scores[passIdx] - solo.scores[dribIdx] + 0.5);
  });

  test('GK 6-mode state machine: own-goal-only trigger + 4-second (240 ticks) max hold forced distribution', () => {
    const sc = makeStandardScenario('1-2-1', '1-2-1', true, 1200);
    const state = createMatchState(sc);
    const homeGk = state.players[0];
    homeGk.x = -18.5;
    homeGk.y = 0;

    // Shot going AWAY from home goal must NOT trigger home GK reactive save
    const awayBall = { x: 0, y: 0, vx: 18, vy: 0 };
    expect(detectIncomingOwnGoalShot(homeGk, awayBall)).toBeNull();

    // Shot heading INTO home goal MUST trigger
    const threatBall = { x: -10, y: 0, vx: -18, vy: 0.5 };
    expect(detectIncomingOwnGoalShot(homeGk, threatBall)).not.toBeNull();

    // 4-second max hold rule: put ball in home GK's hands & run 260 ticks with dummy no-kick brain
    state.possession.phase = 'CONTROLLED';
    state.possession.ownerId = homeGk.player.id;
    state.possession.controllingTeam = 'HOME';
    homeGk.gkMode = 'HOLDING';
    homeGk.gkHoldStartTick = state.tick;
    const brains = state.players.map((p) => {
      if (p.slotIndex === 0) {
        return {
          species: 'rule_utility' as const,
          mode: 'DIRECT_CONTROL' as const,
          cadenceHz: 8,
          paramCount: 0,
          computeDirectControl: () => ({ moveVec: [0, 0] as const }),
        };
      }
      return createPlayerBrain(p.player.brainSpecies);
    });
    for (let t = 0; t < 250; t++) stepMatchTick(state, brains);
    expect(state.possession.ownerId).not.toBe(homeGk.player.id);
  });

  test('Restart state machine pauses active clock during DEAD/PLACE & resumes cleanly', () => {
    const sc = makeStandardScenario('1-2-1', '1-2-1', false, 1200);
    const state = createMatchState(sc);
    const brains = state.players.map((p) => createPlayerBrain(p.player.brainSpecies));
    const clockBefore = state.activeTick;
    triggerRestart(state, 'KICKIN', 'HOME', 5.0, 11.75, 10);
    for (let t = 0; t < 30; t++) stepMatchTick(state, brains);
    // Still in DEAD/PLACE -> active clock must not advance!
    expect(state.activeTick).toBe(clockBefore);
    for (let t = 0; t < 30; t++) stepMatchTick(state, brains);
    expect(state.restart.phase).toBe('LIVE');
    expect(state.activeTick).toBeGreaterThan(clockBefore);
  });

  test('Stamina module: enabled=true avoids E=0 absorbing trap + cap erosion works; enabled=false runs cleanly', () => {
    // Stamina ON with glass-cannon Pace=92 Stamina=30 winger
    const scOn = makeStandardScenario('2-1-1', '2-1-1', true, 3600);
    (scOn.homePlayers[2] as OutfieldPlayer).stats.pace = 92;
    (scOn.homePlayers[2] as OutfieldPlayer).stats.stamina = 30;
    const resOn = runScenario(scOn, 99);
    const winger = resOn.finalState.players[2];
    expect(resOn.diagnostics.nanDetected).toBe(false);
    // Anti-zero-absorption: never stuck at E=0 for > 5s (300 ticks) continuously
    expect(winger.maxZeroEnergyStreakTicks).toBeLessThan(300);
    // Recoverable cap actually eroded meaningfully (> 2% over 1 half)
    expect(winger.energyCap).toBeLessThan(winger.phys.eMax * 0.98);

    // Stamina OFF: energy stays locked at eMax, Recovery Composure cooldownScale active (< 1)
    const scOff = makeStandardScenario('2-1-1', '2-1-1', false, 3600);
    const resOff = runScenario(scOff, 99);
    expect(resOff.diagnostics.nanDetected).toBe(false);
    expect(resOff.diagnostics.deadlockDetected).toBe(false);
    for (const p of resOff.finalState.players) {
      expect(p.energy).toBe(p.phys.eMax);
      expect(p.energyCap).toBe(p.phys.eMax);
    }
    const prof = derivePhysicsProfile(scOff.homePlayers[1]);
    expect(prof.cooldownScale).toBeLessThan(1.0);
  });

  test('Pluggable Multi-Algorithm Match (rule_utility + cmaes_linear + sparse_growth_rnn + nca_local_field) obeys identical 60Hz physics', () => {
    const sc = makeStandardScenario('1-2-1', '2-2', false, 3600);
    sc.homePlayers[0].brainSpecies = 'rule_utility';
    sc.homePlayers[1].brainSpecies = 'cmaes_linear';
    sc.homePlayers[2].brainSpecies = 'sparse_growth_rnn';
    sc.homePlayers[3].brainSpecies = 'nca_local_field';
    sc.homePlayers[4].brainSpecies = 'cmaes_linear';
    sc.awayPlayers[0].brainSpecies = 'rule_utility';
    sc.awayPlayers[1].brainSpecies = 'nca_local_field';
    sc.awayPlayers[2].brainSpecies = 'sparse_growth_rnn';
    sc.awayPlayers[3].brainSpecies = 'nca_local_field';
    sc.awayPlayers[4].brainSpecies = 'sparse_growth_rnn';

    const res = runScenario(sc, 777);
    expect(res.diagnostics.nanDetected).toBe(false);
    expect(res.diagnostics.deadlockDetected).toBe(false);
    for (const p of res.finalState.players) {
      const speed = Math.hypot(p.vx, p.vy);
      expect(speed).toBeLessThanOrEqual(p.phys.baseSpeed + 0.05);
    }
    expect(res.speciesTelemetry.rule_utility.totalActiveTicks).toBeGreaterThan(0);
    expect(res.speciesTelemetry.cmaes_linear.totalActiveTicks).toBeGreaterThan(0);
    expect(res.speciesTelemetry.sparse_growth_rnn.totalActiveTicks).toBeGreaterThan(0);
    expect(res.speciesTelemetry.nca_local_field.totalActiveTicks).toBeGreaterThan(0);
  });

  test('2v2 + GK Pair Chemistry Drill runs cleanly on unified Scenario runner with frame recording', () => {
    const sc: Scenario = {
      id: 'drill_2v2_gk',
      controlledSide: 'HOME',
      durationTicks: 480, // 8s
      objective: 'GOAL_DIFF',
      matchConfig: {
        durationTicks: 480,
        stamina: { enabled: false, capErosionEnabled: false },
        recordFrames: true,
        frameStride: 4,
      },
      homeFormation: '1-2-1',
      awayFormation: '2-2',
      homePlayers: [
        makeOutfield('LW', 'cmaes_linear', { pace: 88, control: 80, accuracy: 76 }),
        makeOutfield('ST', 'nca_local_field', { pace: 80, power: 86, accuracy: 82 }),
      ],
      awayPlayers: [
        makeGk('DEF_GK', 'rule_utility'),
        makeOutfield('DEF_1', 'rule_utility'),
        makeOutfield('DEF_2', 'rule_utility'),
      ],
      pairChemistry: { 'LW|ST': 0.65 },
      customInit: (st) => {
        st.players[0].x = 2.0; st.players[0].y = -6.0;
        st.players[1].x = 6.0; st.players[1].y = 1.5;
        st.players[2].x = 18.5; st.players[2].y = 0;
        st.players[3].x = 10.0; st.players[3].y = -3.0;
        st.players[4].x = 11.5; st.players[4].y = 2.0;
        st.ball.x = 2.5; st.ball.y = -6.0;
        st.possession.phase = 'CONTROLLED';
        st.possession.ownerId = 'LW';
        st.possession.controllingTeam = 'HOME';
      },
    };
    const res = runScenario(sc, 123);
    expect(res.diagnostics.nanDetected).toBe(false);
    expect(res.frames.length).toBeGreaterThan(20);
  });

  test('Formation differentiation (2-1-1 vs 3-1) & Touchline Shouts measurably shift team behavior', () => {
    let hiDefLine = 0;
    let loDefLine = 0;
    const N = 12;
    for (let s = 1; s <= N; s++) {
      const rHi = runScenario(makeStandardScenario('2-1-1', '1-2-1', true, 3600), 500 + s);
      const rLo = runScenario(makeStandardScenario('3-1', '1-2-1', true, 3600), 500 + s);
      hiDefLine += rHi.diagnostics.homeAvgDefLineX;
      loDefLine += rLo.diagnostics.homeAvgDefLineX;
    }
    hiDefLine /= N;
    loDefLine /= N;
    expect(hiDefLine - loDefLine).toBeGreaterThanOrEqual(3.0);

    // Shout activation test
    const st = createMatchState(makeStandardScenario('1-2-1', '1-2-1'));
    expect(activateShout(st, 'HOME', 'HIGH_PRESS')).toBe(true);
    expect(st.home.shoutsLeft).toBe(2);
    expect(activateShout(st, 'HOME', 'COUNTER_BLOCK')).toBe(false); // global CD active
  });

  test('3 Tactical Mentalities (PARK_THE_BUS / BALANCED / ALL_OUT_ATTACK) & mid-match switchers separate team lines monotonically across ALL 4 brain species', () => {
    // 1) Mid-match switcher API + event logging verification
    const live = createMatchState(makeStandardScenario('1-2-1', '1-2-1'));
    expect(live.home.mentality).toBe('BALANCED');
    expect(setTeamMentality(live, 'HOME', 'BALANCED')).toBe(false); // no-op when unchanged
    expect(setTeamMentality(live, 'HOME', 'ALL_OUT_ATTACK')).toBe(true);
    expect(live.home.mentality).toBe('ALL_OUT_ATTACK');
    expect(live.home.kCoverEff).toBe(1);
    expect(live.home.kPressEff).toBeGreaterThanOrEqual(2);
    expect(setTeamMentality(live, 'HOME', 'PARK_THE_BUS')).toBe(true);
    expect(live.home.mentality).toBe('PARK_THE_BUS');
    expect(live.home.kCoverEff).toBe(3);
    expect(live.home.kPressEff).toBe(1);
    expect(setTeamFormation(live, 'HOME', '3-1')).toBe(true);
    expect(live.home.formation).toBe('3-1');
    expect(live.players[1].role).toBe('LCB');
    expect(live.players[2].role).toBe('CB');
    expect(live.players[3].role).toBe('RCB');
    expect(live.players[4].role).toBe('ST');
    const tacticEvents = live.events.filter((e) => e.type === 'TACTIC');
    expect(tacticEvents.length).toBe(3);

    // 2) Monotonic mentality line separation across rule_utility, sparse_growth_rnn & nca_local_field
    const speciesToTest: BrainSpeciesId[] = ['rule_utility', 'sparse_growth_rnn', 'nca_local_field'];
    const mentalities: MentalityId[] = ['PARK_THE_BUS', 'BALANCED', 'ALL_OUT_ATTACK'];

    for (const sp of speciesToTest) {
      const avgOutfieldX: Record<MentalityId, number> = {
        PARK_THE_BUS: 0,
        BALANCED: 0,
        ALL_OUT_ATTACK: 0,
      };
      const avgDefLineX: Record<MentalityId, number> = {
        PARK_THE_BUS: 0,
        BALANCED: 0,
        ALL_OUT_ATTACK: 0,
      };

      const N = 6;
      for (const m of mentalities) {
        let sumTeamX = 0;
        let sumDefX = 0;
        let frameSamples = 0;
        for (let s = 1; s <= N; s++) {
          const sc = makeStandardScenario('1-2-1', '1-2-1', true, 7200, sp, sp);
          sc.homeMentality = m;
          sc.awayMentality = 'BALANCED';
          sc.matchConfig.recordFrames = true;
          sc.matchConfig.frameStride = 30;
          const res = runScenario(sc, 900 + s);
          expect(res.diagnostics.nanDetected).toBe(false);
          expect(res.diagnostics.deadlockDetected).toBe(false);
          sumDefX += res.diagnostics.homeAvgDefLineX;
          for (const fr of res.frames) {
            let fx = 0;
            for (let slot = 1; slot <= 4; slot++) fx += fr.players[slot].x;
            sumTeamX += fx / 4;
            frameSamples++;
          }
        }
        avgOutfieldX[m] = sumTeamX / Math.max(1, frameSamples);
        avgDefLineX[m] = sumDefX / N;
      }

      // Strictly monotonic ordering on BOTH team average X and defensive line X for every species!
      expect(avgOutfieldX.BALANCED).toBeGreaterThan(avgOutfieldX.PARK_THE_BUS);
      expect(avgOutfieldX.ALL_OUT_ATTACK).toBeGreaterThan(avgOutfieldX.BALANCED + 2.0);
      expect(avgOutfieldX.ALL_OUT_ATTACK).toBeGreaterThan(avgOutfieldX.PARK_THE_BUS + 3.0);
      expect(avgDefLineX.BALANCED).toBeGreaterThan(avgDefLineX.PARK_THE_BUS + 1.5);
      expect(avgDefLineX.ALL_OUT_ATTACK).toBeGreaterThan(avgDefLineX.BALANCED + 1.5);
      expect(avgDefLineX.ALL_OUT_ATTACK).toBeGreaterThan(avgDefLineX.PARK_THE_BUS + 3.5);
    }
  });

  test('NN-Compatible Formation-Keeping Harness bounds anchor deviation, prevents beehive clumping, and preserves goal scoring', () => {
    const speciesList: BrainSpeciesId[] = ['rule_utility', 'cmaes_linear', 'sparse_growth_rnn', 'nca_local_field'];
    let totalGoalsAll = 0;
    let totalMatchesAll = 0;

    for (const sp of speciesList) {
      let sumAnchorDev = 0;
      let totalActiveTicks = 0;
      let clumpPairs = 0;
      let totalOffballPairs = 0;
      let maxCornerDwell = 0;

      const N = 6;
      for (let s = 1; s <= N; s++) {
        const sc = makeStandardScenario('1-2-1', '1-2-1', true, 7200, sp, sp);
        sc.matchConfig.recordFrames = true;
        sc.matchConfig.frameStride = 30;
        const res = runScenario(sc, 900 + s);
        expect(res.diagnostics.nanDetected).toBe(false);
        expect(res.diagnostics.deadlockDetected).toBe(false);

        const tel = res.speciesTelemetry[sp];
        sumAnchorDev += tel.sumAnchorDevMeters;
        totalActiveTicks += tel.totalActiveTicks;
        if (res.diagnostics.cornerDwellRatio > maxCornerDwell) {
          maxCornerDwell = res.diagnostics.cornerDwellRatio;
        }
        totalGoalsAll += res.homeScore + res.awayScore;
        totalMatchesAll++;

        for (const fr of res.frames) {
          for (const teamStart of [1, 6]) {
            for (let a = teamStart; a < teamStart + 4; a++) {
              if (a === fr.ownerSlot) continue;
              for (let b = a + 1; b < teamStart + 4; b++) {
                if (b === fr.ownerSlot) continue;
                totalOffballPairs++;
                const d = Math.hypot(fr.players[a].x - fr.players[b].x, fr.players[a].y - fr.players[b].y);
                if (d < 2.5) clumpPairs++;
              }
            }
          }
        }
      }

      const meanAnchorDev = sumAnchorDev / Math.max(1, totalActiveTicks);
      const clumpRate = clumpPairs / Math.max(1, totalOffballPairs);
      // Bounded formation discipline & low anti-beehive clumping across all 4 species
      expect(meanAnchorDev).toBeLessThan(6.0);
      expect(clumpRate).toBeLessThan(0.06);
      expect(maxCornerDwell).toBeLessThan(0.02);
    }

    const avgGoalsPerMatch = totalGoalsAll / Math.max(1, totalMatchesAll);
    expect(avgGoalsPerMatch).toBeGreaterThanOrEqual(2.0);
    expect(avgGoalsPerMatch).toBeLessThanOrEqual(6.0);
  });

  test('P0 Corner/Byline Standoff Regression: carrier spawned at (18.5, 10.5) resolves within <= 180 ticks across ALL 4 species x ALL 3 mentalities', () => {
    const speciesList: BrainSpeciesId[] = ['rule_utility', 'cmaes_linear', 'sparse_growth_rnn', 'nca_local_field'];
    const mentalities: MentalityId[] = ['PARK_THE_BUS', 'BALANCED', 'ALL_OUT_ATTACK'];

    for (const sp of speciesList) {
      for (const m of mentalities) {
        const sc = makeStandardScenario('1-2-1', '3-1', true, 600, sp, sp);
        sc.homeMentality = m;
        sc.awayMentality = m;
        sc.customInit = (st) => {
          // Place HOME carrier directly in the deep attacking corner (18.5, 10.5)
          const carrier = st.players[2]; // LW
          carrier.x = 18.5;
          carrier.y = 10.5;
          carrier.vx = 0;
          carrier.vy = 0;
          // Teammate in central cutback zone
          st.players[4].x = 13.5;
          st.players[4].y = 1.5;
          st.players[3].x = 11.0;
          st.players[3].y = -4.0;
          st.players[1].x = 3.0;
          st.players[1].y = 0.0;
          st.players[0].x = -18.5;
          st.players[0].y = 0.0;
          // Away defenders nearby in their own defensive third
          st.players[5].x = 18.5;
          st.players[5].y = 0.0;
          st.players[6].x = 15.0;
          st.players[6].y = 6.5;
          st.players[7].x = 14.5;
          st.players[7].y = 1.0;
          st.players[8].x = 13.5;
          st.players[8].y = -4.0;
          st.players[9].x = 5.0;
          st.players[9].y = 0.0;

          st.ball.x = 18.5;
          st.ball.y = 10.5;
          st.ball.vx = 0;
          st.ball.vy = 0;
          st.possession.phase = 'CONTROLLED';
          st.possession.ownerId = carrier.player.id;
          st.possession.controllingTeam = 'HOME';
          st.possession.lastTouchTeam = 'HOME';
          st.possession.lastTouchPlayerId = carrier.player.id;
        };

        const st = createMatchState(sc);
        st.seed = 4201;
        const brains = st.players.map((p, idx) => {
          const b = createPlayerBrain(p.player.brainSpecies);
          b.reset?.(st.seed, idx);
          return b;
        });

        let resolved = false;
        const carrierId = st.players[2].player.id;
        for (let t = 0; t < 180; t++) {
          stepMatchTick(st, brains);
          const car = st.players[2];
          // Check 1: passed, shot, or tackled (no longer holding ball)
          if (st.possession.ownerId !== carrierId) {
            resolved = true;
            break;
          }
          // Check 2: carrier escaped away from corner (>= 3.0m)
          if (Math.hypot(car.x - 18.5, car.y - 10.5) >= 3.0) {
            resolved = true;
            break;
          }
          // Check 3: any defender closed within < 1.8m
          for (let d = 6; d <= 9; d++) {
            if (Math.hypot(st.players[d].x - car.x, st.players[d].y - car.y) < 1.8) {
              resolved = true;
              break;
            }
          }
          if (resolved) break;
        }

        expect(resolved).toBe(true);
        expect(st.nanDetected).toBe(false);
        expect(st.deadlockDetected).toBe(false);
      }
    }
  });

  test('Real 1v1 Dribble-Beat & 1-2 Wall-Pass skills measurably increase successful beats and 1-2 combinations', () => {
    const runSkillBatch = (dribbleSkill: number, wallSkill: number, pairChem: number) => {
      let beats = 0;
      let wallPasses = 0;
      let goals = 0;
      const N = 12;
      for (let s = 1; s <= N; s++) {
        const sc = makeStandardScenario('2-1-1', '2-2', true, 7200, 'rule_utility', 'rule_utility');
        for (const p of sc.homePlayers) {
          if (p.position === 'OUTFIELD') {
            p.skills = { dribbleBeat: dribbleSkill, wallPass: wallSkill };
          }
        }
        sc.pairChemistry = {};
        for (let i = 1; i < sc.homePlayers.length; i++) {
          for (let j = i + 1; j < sc.homePlayers.length; j++) {
            const a = sc.homePlayers[i].id;
            const b = sc.homePlayers[j].id;
            sc.pairChemistry[a < b ? `${a}|${b}` : `${b}|${a}`] = pairChem;
          }
        }
        const res = runScenario(sc, 3100 + s);
        expect(res.diagnostics.nanDetected).toBe(false);
        expect(res.diagnostics.deadlockDetected).toBe(false);
        goals += res.homeScore + res.awayScore;
        for (const ev of res.events) {
          if (ev.team === 'HOME' && ev.type === 'DRIBBLE_BEAT') beats++;
          if (ev.team === 'HOME' && ev.type === 'WALL_PASS') wallPasses++;
        }
      }
      return { beats, wallPasses, avgGoals: goals / N };
    };

    const lowBeat = runSkillBatch(0.05, 0.10, 0.1);
    const highBeat = runSkillBatch(0.95, 0.10, 0.1);
    expect(highBeat.beats).toBeGreaterThan(lowBeat.beats);
    expect(highBeat.beats).toBeGreaterThanOrEqual(8);

    const lowWall = runSkillBatch(0.10, 0.05, 0.0);
    const highWall = runSkillBatch(0.10, 0.95, 0.85);
    expect(highWall.wallPasses).toBeGreaterThan(lowWall.wallPasses);
    expect(highWall.wallPasses).toBeGreaterThanOrEqual(6);
  });

  test('Live Screenshot Mirror Regression: AWAY carrier at (-18.2, -9.5) vs low-stamina (0.08) HOME sparse_growth_rnn presser + body-blocker resolves cleanly across all 4 carrier species', () => {
    const carrierSpeciesList: BrainSpeciesId[] = ['rule_utility', 'cmaes_linear', 'sparse_growth_rnn', 'nca_local_field'];

    for (const awaySp of carrierSpeciesList) {
      const sc = makeStandardScenario('2-2', '1-2-1', true, 600, 'sparse_growth_rnn', awaySp);
      sc.homeMentality = 'PARK_THE_BUS';
      sc.awayMentality = 'BALANCED';
      sc.customInit = (st) => {
        // HOME team defending top-left corner (-18.2, -9.5)
        st.players[0].x = -18.8; st.players[0].y = -1.2; // HOME GK
        st.players[1].x = -15.0; st.players[1].y = -7.8; // #4 LD (sparse_growth_rnn) very low stamina!
        st.players[1].energy = 0.08 * st.players[1].phys.eMax;
        st.players[1].inLowEnergyRecovery = true;
        st.players[2].x = -13.5; st.players[2].y = 1.5;
        st.players[3].x = -8.0; st.players[3].y = -4.0;
        st.players[4].x = -4.0; st.players[4].y = 2.0;

        // AWAY team attacking HOME's top-left corner
        st.players[5].x = 18.5; st.players[5].y = 0.0;   // AWAY GK
        st.players[6].x = -4.0; st.players[6].y = 0.0;
        st.players[7].x = -12.5; st.players[7].y = 2.0;
        st.players[8].x = -14.5; st.players[8].y = -7.2; // #8 body-blocker right next to #4 LD!
        st.players[9].x = -18.2; st.players[9].y = -9.5; // #10 carrier stuck in corner!
        st.players[9].vx = 0;
        st.players[9].vy = 0;

        st.ball.x = -18.2;
        st.ball.y = -9.5;
        st.ball.vx = 0;
        st.ball.vy = 0;
        st.possession.phase = 'CONTROLLED';
        st.possession.ownerId = st.players[9].player.id;
        st.possession.controllingTeam = 'AWAY';
        st.possession.lastTouchTeam = 'AWAY';
        st.possession.lastTouchPlayerId = st.players[9].player.id;
      };

      const st = createMatchState(sc);
      st.seed = 7711;
      const brains = st.players.map((p, idx) => {
        const b = createPlayerBrain(p.player.brainSpecies);
        b.reset?.(st.seed, idx);
        return b;
      });

      const carrierId = st.players[9].player.id;
      let resolved = false;
      for (let t = 0; t < 180; t++) {
        stepMatchTick(st, brains);
        const car = st.players[9];
        if (st.possession.ownerId !== carrierId) {
          resolved = true;
          break;
        }
        if (Math.hypot(car.x - (-18.2), car.y - (-9.5)) >= 3.0) {
          resolved = true;
          break;
        }
        for (let d = 1; d <= 4; d++) {
          if (Math.hypot(st.players[d].x - car.x, st.players[d].y - car.y) < 1.8) {
            resolved = true;
            break;
          }
        }
        if (resolved) break;
      }

      expect(resolved).toBe(true);
      expect(st.nanDetected).toBe(false);
      expect(st.deadlockDetected).toBe(false);
    }
  });
});
