/**
 * Unified 60Hz Deterministic Football Scenario Simulator (SPEC v2.1 Sections 1.3, 4, 5, 6):
 * - Runs full 5v5 matches, 2v2+GK pair drills, solo drills, scouting trials, and micro-situations
 * - Snapshot-isolated 10-step fixed tick loop (zero mid-tick recursion or Home/Away order bias)
 * - Supports mixed-algorithm teams (ACTION_SCORING + DIRECT_CONTROL on the same pitch)
 * - Aggregates per-species Cross-Algorithm Arena telemetry & anti-degeneration diagnostics
 */

import { type RunReservation, generateCandidates } from './actions';
import {
  DT,
  GOAL_HALF_W,
  PITCH_HALF_L,
  PITCH_HALF_W,
  clamp,
  dist2,
  solvePassFeet,
} from './ball';
import { type BrainRegistryOverrides, createPlayerBrain } from './brains/registry';
import {
  applyDirectControlToPlayer,
  applyHalftimeStaminaRecovery,
  attemptDribbleBeat,
  computeSeekVelocity,
  derivePhysicsProfile,
  executeKick,
  executeRestartKick,
  findFrontalBlocker,
  fromTeamLocal,
  getPlayerSkill,
  initiateWallPass,
  placePlayersForRestart,
  resolveSoftPlayerCollisions,
  stepBallAndPhysicsEvents,
  stepPlayerMovement,
  toTeamLocal,
  triggerRestart,
  tryExecuteWallPassReturn,
  updateGkStateMachine,
  updatePlayerStamina,
} from './physics';
import { RandomEventType, hashToUnitFloat } from './prng';
import { FORMATION_TEMPLATES, MENTALITY_CONFIG, applyFormationKeepingHarness, updateTacticsForMatch } from './tactics';
import {
  type BrainSpeciesId,
  type CandidateAction,
  type DecisionContext,
  type IPlayerBrain,
  type MatchResult,
  type MatchState,
  type Player,
  type PlayerRuntime,
  type Scenario,
  type SpeciesTelemetry,
  type TeamId,
  getPairChem,
} from './types';

const ALL_SPECIES: readonly BrainSpeciesId[] = [
  'rule_utility',
  'cmaes_linear',
  'cmaes_mlp',
  'sparse_growth_rnn',
  'nca_local_field',
];

function buildPlayerRuntime(
  player: Player,
  slotIndex: number,
  team: TeamId,
  role: PlayerRuntime['role'],
  fitnessCostEnabled: boolean
): PlayerRuntime {
  const phys = derivePhysicsProfile(player);
  const startCap = fitnessCostEnabled ? player.preMatchFitness * phys.eMax : phys.eMax;
  return {
    slotIndex,
    team,
    role,
    player,
    phys,
    x: 0,
    y: 0,
    vx: 0,
    vy: 0,
    heading: team === 'HOME' ? 0 : Math.PI,
    energy: startCap,
    energyCap: startCap,
    inLowEnergyRecovery: false,
    tackleCooldownUntil: 0,
    staggerUntil: 0,
    stumbleUntil: 0,
    newOwnerProtectUntil: 0,
    recaptureLockUntil: 0,
    shieldActive: false,
    shieldStartTick: 0,
    shieldCooldownUntil: 0,
    carrierHoldTicks: 0,
    carrierStallTicks: 0,
    wrongFootedUntil: 0,
    dribbleBurstUntil: 0,
    dribbleBurstDirX: 0,
    dribbleBurstDirY: 0,
    beatCooldownUntil: 0,
    wallPassState: null,
    pendingPass: null,
    gkMode: 'POSITION',
    gkModeUntilTick: 0,
    gkLastReactedFlightId: -1,
    gkHoldStartTick: 0,
    gkDiveTargetX: 0,
    gkDiveTargetY: 0,
    decisionAcc: 60, // evaluate immediately on tick 0
    commitment: null,
    directOutput: null,
    anchorX: 0,
    anchorY: 0,
    isCoverOwner: false,
    isPrimaryPresser: false,
    pressAllowed: false,
    markedOppSlot: -1,
    forcedAction: 'NONE',
    forcedTargetX: 0,
    forcedTargetY: 0,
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
    activeTicks: 0,
    sumAnchorDev: 0,
    zeroEnergyStreakTicks: 0,
    maxZeroEnergyStreakTicks: 0,
    dribbleBeatsAttempted: 0,
    dribbleBeatsWon: 0,
    wallPassesCompleted: 0,
  };
}

export function createMatchState(scenario: Scenario, fitnessCostEnabled = false): MatchState {
  const homeTpl = FORMATION_TEMPLATES[scenario.homeFormation];
  const awayTpl = FORMATION_TEMPLATES[scenario.awayFormation];
  const players: PlayerRuntime[] = [];

  for (let i = 0; i < scenario.homePlayers.length; i++) {
    const p = scenario.homePlayers[i];
    const role = p.position === 'GK' ? 'GK' : (homeTpl.roles[i] ?? 'ST');
    players.push(buildPlayerRuntime(p, i, 'HOME', role, fitnessCostEnabled));
  }
  for (let i = 0; i < scenario.awayPlayers.length; i++) {
    const p = scenario.awayPlayers[i];
    const role = p.position === 'GK' ? 'GK' : (awayTpl.roles[i] ?? 'ST');
    players.push(buildPlayerRuntime(p, 5 + i, 'AWAY', role, fitnessCostEnabled));
  }

  const speciesComputeTimesMs: Record<BrainSpeciesId, number[]> = {
    rule_utility: [],
    cmaes_linear: [],
    cmaes_mlp: [],
    sparse_growth_rnn: [],
    nca_local_field: [],
  };

  const state: MatchState = {
    seed: 1,
    config: {
      ...scenario.matchConfig,
      durationTicks: scenario.durationTicks,
      halfTicks: scenario.matchConfig.halfTicks ?? Math.floor(scenario.durationTicks / 2),
    },
    tick: 0,
    activeTick: 0,
    half: 1,
    finished: false,
    ball: { x: 0, y: 0, vx: 0, vy: 0 },
    possession: {
      phase: 'LOOSE',
      ownerId: null,
      controllingTeam: 'HOME',
      lastTouchTeam: null,
      lastTouchPlayerId: null,
      prevTouchPlayerId: null,
      prevTouchTeam: null,
      prevTouchTick: -999,
      intendedReceiverId: null,
      flightId: 0,
      kickLockPlayerId: null,
      kickLockUntilTick: -1,
    },
    restart: {
      phase: 'LIVE',
      type: null,
      team: null,
      spotX: 0,
      spotY: 0,
      takerSlot: 1,
      untilTick: 0,
    },
    home: {
      team: 'HOME',
      formation: scenario.homeFormation,
      mentality: scenario.homeMentality ?? 'BALANCED',
      mastery: scenario.homeMastery ?? 0.85,
      phase: 'ATTACK',
      pendingPhase: null,
      anchorDriftX: 0,
      anchorDriftY: 0,
      shoutsLeft: 3,
      activeShout: null,
      shoutCooldownUntil: 0,
      subsUsed: 0,
      subbedOutIds: [],
      score: 0,
      kPressEff: 1,
      kCoverEff: 1,
      freeRadius: MENTALITY_CONFIG[scenario.homeMentality ?? 'BALANCED'].freeRadius,
      tetherStrength: MENTALITY_CONFIG[scenario.homeMentality ?? 'BALANCED'].tetherStrength,
    },
    away: {
      team: 'AWAY',
      formation: scenario.awayFormation,
      mentality: scenario.awayMentality ?? 'BALANCED',
      mastery: scenario.awayMastery ?? 0.85,
      phase: 'DEFEND',
      pendingPhase: null,
      anchorDriftX: 0,
      anchorDriftY: 0,
      shoutsLeft: 3,
      activeShout: null,
      shoutCooldownUntil: 0,
      subsUsed: 0,
      subbedOutIds: [],
      score: 0,
      kPressEff: 1,
      kCoverEff: 1,
      freeRadius: MENTALITY_CONFIG[scenario.awayMentality ?? 'BALANCED'].freeRadius,
      tetherStrength: MENTALITY_CONFIG[scenario.awayMentality ?? 'BALANCED'].tetherStrength,
    },
    players,
    pairChemistry: { ...(scenario.pairChemistry ?? {}) },
    events: [],
    frames: [],
    looseBallTicks: 0,
    stoppedLooseBallTicks: 0,
    maxStoppedLooseStreak: 0,
    currentStoppedLooseStreak: 0,
    deadlockDetected: false,
    nanDetected: false,
    speciesComputeTimesMs,
  };

  // Initial tactical anchors & kickoff layout
  updateTacticsForMatch(state, true);
  if (scenario.customInit) {
    scenario.customInit(state);
    updateTacticsForMatch(state, true);
  } else {
    triggerRestart(state, 'KICKOFF', 'HOME', 0, 0, 1);
    placePlayersForRestart(state);
    state.restart.phase = 'RESTART_KICK';
    executeRestartKick(state);
  }

  return state;
}

/**
 * Snapshot shallow-copy of player positions/velocities so all decisions in a tick
 * read the exact same frozen state (SPEC P1-04).
 */
function snapshotPlayers(players: readonly PlayerRuntime[]): PlayerRuntime[] {
  return players.map((p) => ({ ...p }));
}

export interface StepDiagnosticsTracker {
  homeDefLineSum: number;
  awayDefLineSum: number;
  defLineSamples: number;
  homeWingTouches: number;
  homeTotalTouches: number;
  awayWingTouches: number;
  awayTotalTouches: number;
  homePressDistSum: number;
  homePressSamples: number;
}

export function createDiagTracker(): StepDiagnosticsTracker {
  return {
    homeDefLineSum: 0,
    awayDefLineSum: 0,
    defLineSamples: 0,
    homeWingTouches: 0,
    homeTotalTouches: 0,
    awayWingTouches: 0,
    awayTotalTouches: 0,
    homePressDistSum: 0,
    homePressSamples: 0,
  };
}

/**
 * Executes one 60Hz deterministic simulation tick (exact 10-step order from SPEC 1.3).
 */
export function stepMatchTick(
  state: MatchState,
  brains: readonly IPlayerBrain[],
  diag?: StepDiagnosticsTracker
): void {
  if (state.finished) return;

  const prevControlTeam = state.possession.controllingTeam;
  const prevOwnerId = state.possession.ownerId;

  // Step 2: Advance restart state machine (clock pauses during DEAD / PLACE!)
  if (state.restart.phase === 'DEAD') {
    if (state.tick >= state.restart.untilTick) {
      placePlayersForRestart(state);
      state.restart.phase = 'PLACE';
      state.restart.untilTick = state.tick + 36; // 0.6s non-resettable countdown
    }
    state.tick++;
    maybeRecordFrame(state);
    return;
  }
  if (state.restart.phase === 'PLACE') {
    if (state.tick >= state.restart.untilTick) {
      state.restart.phase = 'RESTART_KICK';
      executeRestartKick(state);
    }
    state.tick++;
    maybeRecordFrame(state);
    return;
  }

  // Active play tick advances clock
  state.activeTick++;

  // Halftime check
  const halfTicks = state.config.halfTicks ?? Math.floor(state.config.durationTicks / 2);
  if (state.half === 1 && state.activeTick === halfTicks && state.config.durationTicks >= 1200) {
    state.half = 2;
    applyHalftimeStaminaRecovery(state.players, state.config.stamina.enabled);
    state.events.push({ tick: state.tick, activeTick: state.activeTick, type: 'HALFTIME' });
    const secondHalfKickoff: TeamId = (state.seed & 1) === 0 ? 'AWAY' : 'HOME';
    triggerRestart(state, 'KICKOFF', secondHalfKickoff, 0, 0, 12);
    state.tick++;
    maybeRecordFrame(state);
    return;
  }

  // Fulltime check
  if (state.activeTick >= state.config.durationTicks) {
    state.finished = true;
    state.events.push({ tick: state.tick, activeTick: state.activeTick, type: 'FULLTIME' });
    maybeRecordFrame(state);
    return;
  }

  // Step 3 & 4: Update Team Tactical Layer at 4Hz (every 15 ticks) or on possession flip
  const possessionChanged =
    state.possession.controllingTeam !== prevControlTeam ||
    state.possession.ownerId !== prevOwnerId;
  if (state.tick % 15 === 0 || possessionChanged) {
    updateTacticsForMatch(state, false);
  }

  // Update GK state machines, carrier stall timers, and instant 1-2 WallPass returns before decision snapshot
  for (let i = 0; i < state.players.length; i++) {
    const pl = state.players[i];
    if (pl.phys.isGk) {
      updateGkStateMachine(state, pl);
    }
    if (pl.wallPassState && state.tick > pl.wallPassState.expiresAtTick) {
      pl.wallPassState = null;
    }
    if (state.possession.phase === 'CONTROLLED' && state.possession.ownerId === pl.player.id) {
      pl.carrierHoldTicks++;
      const [plx, ply] = toTeamLocal(pl.team, pl.x, pl.y);
      const nearCornerOrSlow =
        Math.hypot(pl.vx, pl.vy) < 1.0 || (Math.abs(plx) > 14.5 && Math.abs(ply) > 7.5);
      if (nearCornerOrSlow) pl.carrierStallTicks++;
      else pl.carrierStallTicks = Math.max(0, pl.carrierStallTicks - 2);

      // One-touch Pass 2 return when wall-pass partner receives the ball
      if (pl.wallPassState?.role === 'WALL') {
        tryExecuteWallPassReturn(state, pl);
      } else if (!pl.phys.isGk && (pl.carrierStallTicks >= 120 || pl.carrierHoldTicks >= 210)) {
        // Hard anti-freeze guarantee: after 2.0s stall or 3.5s continuous hold, force clean cutback pass or inward burst
        forceCarrierStallRelease(state, pl);
      }
    } else {
      pl.carrierHoldTicks = 0;
      pl.carrierStallTicks = 0;
    }
  }

  // Step 1: Frozen snapshot for simultaneous decision evaluation
  const playerSnap = snapshotPlayers(state.players);
  const ballSnap = { ...state.ball };
  const posSnap = { ...state.possession };

  const runReservationsHome: RunReservation[] = [];
  const runReservationsAway: RunReservation[] = [];

  // Step 5 & 6: Schedule per-player brain evaluation via exact integer accumulator
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    const brain = brains[i];

    // Check GK 4-second (240 ticks) max hold forced distribution (SPEC P0-08)
    if (p.phys.isGk && p.gkMode === 'HOLDING' && state.tick - p.gkHoldStartTick >= 240) {
      forceGkDistribute(state, p);
      continue;
    }

    // Check PassLead wind-up execution (SPEC P1-12)
    if (p.pendingPass) {
      if (state.possession.ownerId !== p.player.id) {
        p.pendingPass = null;
      } else if (state.tick >= p.pendingPass.executeAtTick) {
        const act = p.pendingPass.action;
        executeKick(
          state,
          p,
          act.targetX,
          act.targetY,
          act.plannedKickSpeed ?? p.phys.kickMax * 0.75,
          act.targetSlot ?? null,
          false,
          true
        );
        p.pendingPass = null;
        p.commitment = null;
        continue;
      } else {
        // Still winding up pass; skip re-decision
        continue;
      }
    }

    // Skip decision if GK is in reactive save/dive/recovering lock
    if (p.phys.isGk && (p.gkMode === 'REACTING' || p.gkMode === 'DIVING' || p.gkMode === 'RECOVERING')) {
      continue;
    }

    // Deterministic Receive / ChaseLooseBall bypasses brain scoring
    if (p.forcedAction !== 'NONE' && posSnap.ownerId !== p.player.id) {
      continue;
    }

    p.decisionAcc += brain.cadenceHz;
    const isMaterialTrigger =
      (posSnap.ownerId === p.player.id && (!p.commitment || p.commitment.action.phase !== 'ON_BALL' && p.commitment.action.phase !== 'GK_ON_BALL')) ||
      (p.commitment !== null && isCommitmentHardAborted(p, state, posSnap));

    if (p.decisionAcc < 60 && !isMaterialTrigger) continue;
    if (p.decisionAcc >= 60) p.decisionAcc -= 60;

    const ctx: DecisionContext = {
      tick: state.tick,
      activeClockTick: state.activeTick,
      durationTicks: state.config.durationTicks,
      matchSeed: state.seed,
      mirrorLateral: Boolean(state.config.mirrorLateral),
      actor: playerSnap[i],
      allPlayers: playerSnap,
      ball: ballSnap,
      possession: posSnap,
      ownTeam: p.team === 'HOME' ? state.home : state.away,
      oppTeam: p.team === 'HOME' ? state.away : state.home,
      pairChemistry: state.pairChemistry,
      staminaEnabled: state.config.stamina.enabled,
    };

    const style = p.player.position === 'OUTFIELD' ? p.player.style : undefined;
    const t0 = performance.now();

    if (brain.mode === 'ACTION_SCORING' && brain.scoreCandidates) {
      const reservations = p.team === 'HOME' ? runReservationsHome : runReservationsAway;
      const candidates = generateCandidates(ctx, reservations);
      const { chosenActionKey, scores } = brain.scoreCandidates(ctx, candidates, style);

      let chosenIdx = 0;
      for (let c = 0; c < candidates.length; c++) {
        if (candidates[c].actionKey === chosenActionKey) {
          chosenIdx = c;
          break;
        }
      }
      const bestCand = candidates[chosenIdx];
      const bestScore = scores[chosenIdx];

      // ActionCommitment physical-tick hysteresis (SPEC P1-03: 21 ticks, +0.10 switch margin)
      let finalAction: CandidateAction = bestCand;
      if (p.commitment) {
        const curIdx = candidates.findIndex((c) => c.actionKey === p.commitment!.actionKey);
        if (curIdx >= 0) {
          const curCand = candidates[curIdx];
          const curScore = scores[curIdx];
          const stillCommitted = state.tick < p.commitment.minimumUntilTick;
          if (stillCommitted && !isCommitmentHardAborted(p, state, posSnap)) {
            finalAction = curCand;
          } else if (bestCand.actionKey !== curCand.actionKey && bestScore <= curScore + 0.10) {
            finalAction = curCand;
          }
        }
      }

      // Reserve off-ball run target so teammates don't stack on same spot
      if (finalAction.type === 'RunIntoSpace') {
        reservations.push({
          x: finalAction.targetX,
          y: finalAction.targetY,
          arrivalTime: finalAction.plannedTravelTime ?? 1.0,
          slotIndex: p.slotIndex,
        });
      }

      const isKickAction =
        finalAction.type === 'Shoot' ||
        finalAction.type === 'PassFeet' ||
        finalAction.type === 'PassLead' ||
        finalAction.type === 'DistributeShort' ||
        finalAction.type === 'DistributeLong' ||
        finalAction.type === 'SweepClear';

      if (isKickAction) {
        p.commitment = null;
        if (
          finalAction.isWallPassInit &&
          finalAction.targetSlot !== undefined &&
          finalAction.wallRunTargetX !== undefined &&
          finalAction.wallRunTargetY !== undefined
        ) {
          const wallMate = state.players[finalAction.targetSlot];
          if (wallMate && wallMate.team === p.team) {
            initiateWallPass(
              state,
              p,
              wallMate,
              finalAction.plannedKickSpeed ?? p.phys.kickMax * 0.78,
              finalAction.wallRunTargetX,
              finalAction.wallRunTargetY
            );
          }
        } else if (finalAction.type === 'PassLead' && finalAction.targetSlot !== undefined) {
          // 15-tick wind-up with pair-chemistry early receiver trigger (SPEC 3.3)
          const rec = state.players[finalAction.targetSlot];
          const chem = rec ? getPairChem(state.pairChemistry, p.player.id, rec.player.id) : 0;
          const delayTicks = Math.round(15 - 12 * chem);
          p.pendingPass = {
            action: finalAction,
            createdAtTick: state.tick,
            executeAtTick: state.tick + 12,
            receiverSlot: finalAction.targetSlot,
            receiverTriggerTick: state.tick + Math.min(11, delayTicks),
          };
        } else {
          // Immediate kick/shot/feet-pass
          const isShot = finalAction.type === 'Shoot';
          const isPass =
            finalAction.type === 'PassFeet' ||
            finalAction.type === 'DistributeShort' ||
            finalAction.type === 'DistributeLong';
          executeKick(
            state,
            p,
            finalAction.targetX,
            finalAction.targetY,
            finalAction.plannedKickSpeed ?? p.phys.kickMax * 0.85,
            finalAction.targetSlot ?? null,
            isShot,
            isPass
          );
        }
      } else if (finalAction.isBeatDefender && finalAction.targetSlot !== undefined) {
        const blocker = state.players[finalAction.targetSlot];
        if (blocker && blocker.team !== p.team) {
          const won = attemptDribbleBeat(state, p, blocker);
          if (won) {
            p.commitment = {
              actionKey: finalAction.actionKey,
              action: finalAction,
              startedAtTick: state.tick,
              minimumUntilTick: state.tick + 24,
              threatThresholdCrossed: false,
            };
          } else {
            p.commitment = null;
          }
        }
      } else {
        const isSame = p.commitment?.actionKey === finalAction.actionKey;
        p.commitment = {
          actionKey: finalAction.actionKey,
          action: finalAction,
          startedAtTick: isSame ? p.commitment!.startedAtTick : state.tick,
          minimumUntilTick: isSame ? p.commitment!.minimumUntilTick : state.tick + 21,
          threatThresholdCrossed: isSame ? p.commitment!.threatThresholdCrossed : false,
        };
      }
    } else if (brain.mode === 'DIRECT_CONTROL' && brain.computeDirectControl) {
      p.directOutput = brain.computeDirectControl(ctx, style);

      // Enable 1v1 Dribble-Beat & 1-2 Wall-Pass maneuvers for DIRECT_CONTROL (sparse_growth_rnn & nca_local_field) carriers
      if (
        posSnap.ownerId === p.player.id &&
        state.possession.ownerId === p.player.id &&
        !p.phys.isGk &&
        p.directOutput &&
        !p.directOutput.kickIntent &&
        state.tick >= p.beatCooldownUntil
      ) {
        const blocker = findFrontalBlocker(p, state.players, 1.3, 2.9);
        if (blocker) {
          const wallSkill = getPlayerSkill(p.player, 'wallPass');
          const beatSkill = getPlayerSkill(p.player, 'dribbleBeat');
          const rollTry = hashToUnitFloat({
            matchSeed: state.seed,
            tick: state.tick,
            actorSlot: p.slotIndex,
            targetSlot: blocker.slotIndex,
            eventType: RandomEventType.DRIBBLE_BEAT,
            drawIndex: 2,
          });
          let didWall = false;
          const pTryWall = 0.08 + 0.30 * wallSkill;
          if (rollTry < pTryWall) {
            const [ax, ay] = toTeamLocal(p.team, p.x, p.y);
            const [bx, by] = toTeamLocal(p.team, blocker.x, blocker.y);
            for (let m = 0; m < state.players.length; m++) {
              const mate = state.players[m];
              if (mate.team !== p.team || mate.slotIndex === p.slotIndex || mate.phys.isGk) continue;
              const dm = dist2(p.x, p.y, mate.x, mate.y);
              if (dm < 3.5 || dm > 10.0) continue;
              const plan = solvePassFeet(state.ball.x, state.ball.y, mate.x, mate.y, p.phys.kickMax, 5.0);
              if (plan) {
                const cutSign = ay >= by ? 1 : -1;
                const [rwx, rwy] = fromTeamLocal(p.team, clamp(Math.max(ax + 4.5, bx + 3.4), -14, 17.2), clamp(ay + cutSign * 1.4, -9.5, 9.5));
                initiateWallPass(state, p, mate, plan.v0, rwx, rwy);
                p.beatCooldownUntil = state.tick + 90;
                didWall = true;
                break;
              }
            }
          }
          const pTryBeat = 0.07 + 0.25 * beatSkill;
          if (!didWall && rollTry >= pTryWall && rollTry < pTryWall + pTryBeat) {
            attemptDribbleBeat(state, p, blocker);
            p.beatCooldownUntil = Math.max(p.beatCooldownUntil, state.tick + 120);
          }
        }
      }
    }

    const elapsedMs = performance.now() - t0;
    const arr = state.speciesComputeTimesMs[brain.species];
    if (arr.length < 4000) arr.push(elapsedMs);
  }

  // Check if any teammate's PassLead wind-up triggered early receiver anticipation run
  for (let i = 0; i < state.players.length; i++) {
    const passer = state.players[i];
    if (passer.pendingPass && state.tick >= passer.pendingPass.receiverTriggerTick) {
      const rec = state.players[passer.pendingPass.receiverSlot];
      if (rec && state.possession.ownerId !== rec.player.id) {
        rec.forcedAction = 'RECEIVE';
        rec.forcedTargetX = passer.pendingPass.action.targetX;
        rec.forcedTargetY = passer.pendingPass.action.targetY;
      }
    }
  }

  // Step 7 & 8: Execute movement & integrate player kinematics simultaneously
  const achievedSpeeds = new Float32Array(state.players.length);
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    const brain = brains[i];
    const isOwner = state.possession.ownerId === p.player.id;

    let desVx = 0;
    let desVy = 0;
    let wantShield = false;
    let isEmergency = false;

    if (p.phys.isGk && p.gkMode === 'DIVING') {
      [desVx, desVy] = computeSeekVelocity(p, p.gkDiveTargetX, p.gkDiveTargetY, 1.0, state.config.stamina.enabled);
      isEmergency = true;
    } else if (p.phys.isGk && (p.gkMode === 'REACTING' || p.gkMode === 'RECOVERING')) {
      desVx = 0;
      desVy = 0;
    } else if (isOwner && state.tick < p.dribbleBurstUntil) {
      // Active 1v1 Dribble-Beat burst past the wrong-footed defender (1.12x speed)
      const burstSpeed = p.phys.baseSpeed * 1.12;
      desVx = p.dribbleBurstDirX * burstSpeed;
      desVy = p.dribbleBurstDirY * burstSpeed;
      isEmergency = true;
    } else if (!isOwner && p.wallPassState?.role === 'PASSER' && state.tick < p.wallPassState.expiresAtTick) {
      // 1-2 Give-and-Go sprint past the defender into open receiving stride
      [desVx, desVy] = computeSeekVelocity(
        p,
        p.wallPassState.runTargetX,
        p.wallPassState.runTargetY,
        1.0,
        state.config.stamina.enabled
      );
      isEmergency = true;
    } else if (p.forcedAction !== 'NONE' && !isOwner) {
      [desVx, desVy] = computeSeekVelocity(p, p.forcedTargetX, p.forcedTargetY, 1.0, state.config.stamina.enabled);
      isEmergency = true;
    } else if (
      !isOwner &&
      !p.phys.isGk &&
      p.isPrimaryPresser &&
      state.possession.controllingTeam !== p.team &&
      state.possession.ownerId !== null
    ) {
      const oppCar = state.players.find((pl) => pl.player.id === state.possession.ownerId);
      const closeToCarrier = oppCar ? dist2(p.x, p.y, oppCar.x, oppCar.y) <= 7.0 : false;
      if (oppCar && oppCar.carrierStallTicks >= 48) {
        // Hard anti-freeze guarantee: primary presser ALWAYS closes down a stalled carrier (> 0.8s)!
        [desVx, desVy] = computeSeekVelocity(p, oppCar.x, oppCar.y, 1.0, state.config.stamina.enabled);
        isEmergency = true;
      } else if (brain.mode === 'DIRECT_CONTROL' && p.directOutput) {
        const res = applyDirectControlToPlayer(state, p, p.directOutput);
        desVx = res.desiredVx;
        desVy = res.desiredVy;
        wantShield = res.wantShield;
        isEmergency = closeToCarrier;
        if (p.directOutput.kickIntent) {
          p.directOutput = { moveVec: p.directOutput.moveVec, shield: p.directOutput.shield };
        }
      } else if (p.commitment) {
        const act = p.commitment.action;
        const speedRatio = act.type === 'Press' ? 1.0 : 0.85;
        isEmergency = act.type === 'Press' || closeToCarrier;
        [desVx, desVy] = computeSeekVelocity(p, act.targetX, act.targetY, speedRatio, state.config.stamina.enabled);
      } else if (oppCar) {
        [desVx, desVy] = computeSeekVelocity(p, oppCar.x, oppCar.y, 0.95, state.config.stamina.enabled);
        isEmergency = true;
      }
    } else if (brain.mode === 'DIRECT_CONTROL' && p.directOutput) {
      const res = applyDirectControlToPlayer(state, p, p.directOutput);
      desVx = res.desiredVx;
      desVy = res.desiredVy;
      wantShield = res.wantShield;
      // Clear one-shot kickIntent after execution
      if (p.directOutput.kickIntent) {
        p.directOutput = { moveVec: p.directOutput.moveVec, shield: p.directOutput.shield };
      }
    } else if (p.commitment) {
      const act = p.commitment.action;
      wantShield = act.type === 'ShieldBall';
      let speedRatio = 0.72;
      if (act.type === 'Press' || act.type === 'RunIntoSpace' || act.type === 'RushOut1v1') {
        speedRatio = 1.0;
        isEmergency = act.type === 'RushOut1v1' || p.isPrimaryPresser;
      } else if (act.type === 'Dribble' || act.type === 'InterceptLane' || act.type === 'CoverDepth') {
        speedRatio = 0.88;
      } else if (act.type === 'HoldAnchor' || act.type === 'RecoverAnchor' || act.type === 'PositionBisect') {
        const dAnc = dist2(p.x, p.y, act.targetX, act.targetY);
        speedRatio = dAnc > 5.0 ? 0.78 : 0.45;
      }
      [desVx, desVy] = computeSeekVelocity(p, act.targetX, act.targetY, speedRatio, state.config.stamina.enabled);
    } else {
      // Gentle default anchor hold
      [desVx, desVy] = computeSeekVelocity(p, p.anchorX, p.anchorY, 0.45, state.config.stamina.enabled);
    }

    // Unified NN-compatible formation-keeping harness (elastic anchor tether + anti-beehive spacing + cover leash)
    [desVx, desVy] = applyFormationKeepingHarness(state, p, desVx, desVy, isOwner);

    achievedSpeeds[i] = stepPlayerMovement(
      p,
      desVx,
      desVy,
      isOwner,
      isEmergency,
      state.config.stamina.enabled,
      state.tick,
      wantShield
    );
  }

  // Soft player-player separation (excluded from stamina active speed!)
  resolveSoftPlayerCollisions(state.players);

  // Step 9: Resolve ball kinematics, earliest-TOI contacts, goals, boundaries, first-touch & tackles
  stepBallAndPhysicsEvents(state);

  // Step 10: Update optional stamina ODE + telemetry
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    if (state.config.stamina.enabled) {
      updatePlayerStamina(p, achievedSpeeds[i], state.config.stamina.capErosionEnabled);
    }
    p.activeTicks++;
    p.sumAnchorDev += dist2(p.x, p.y, p.anchorX, p.anchorY);
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.vx) || !Number.isFinite(p.vy)) {
      state.nanDetected = true;
    }
  }
  if (!Number.isFinite(state.ball.x) || !Number.isFinite(state.ball.y) || !Number.isFinite(state.ball.vx) || !Number.isFinite(state.ball.vy)) {
    state.nanDetected = true;
  }

  // Loose/stopped ball deadlock tracking
  if (state.possession.phase === 'LOOSE') {
    state.looseBallTicks++;
    if (Math.hypot(state.ball.vx, state.ball.vy) < 0.15) {
      state.stoppedLooseBallTicks++;
      state.currentStoppedLooseStreak++;
      if (state.currentStoppedLooseStreak > state.maxStoppedLooseStreak) {
        state.maxStoppedLooseStreak = state.currentStoppedLooseStreak;
      }
      if (state.currentStoppedLooseStreak > 240) {
        state.deadlockDetected = true;
      }
    } else {
      state.currentStoppedLooseStreak = 0;
    }
  } else {
    state.currentStoppedLooseStreak = 0;
  }

  // Formation & touch diagnostics sampling (every 15 ticks)
  if (diag && state.tick % 15 === 0) {
    const homeOutLx: number[] = [];
    const awayOutLx: number[] = [];
    for (let i = 0; i < state.players.length; i++) {
      const p = state.players[i];
      if (p.phys.isGk) continue;
      const [lx] = toTeamLocal(p.team, p.x, p.y);
      if (p.team === 'HOME') {
        homeOutLx.push(lx);
        if (p.isPrimaryPresser) {
          diag.homePressDistSum += dist2(p.x, p.y, state.ball.x, state.ball.y);
          diag.homePressSamples++;
        }
      } else {
        awayOutLx.push(lx);
      }
    }
    if (homeOutLx.length > 0 && awayOutLx.length > 0) {
      homeOutLx.sort((a, b) => a - b);
      awayOutLx.sort((a, b) => a - b);
      const hK = Math.min(2, homeOutLx.length);
      const aK = Math.min(2, awayOutLx.length);
      let hSum = 0;
      let aSum = 0;
      for (let k = 0; k < hK; k++) hSum += homeOutLx[k];
      for (let k = 0; k < aK; k++) aSum += awayOutLx[k];
      diag.homeDefLineSum += hSum / hK;
      diag.awayDefLineSum += aSum / aK;
      diag.defLineSamples++;
    }
    if (state.possession.ownerId) {
      const own = state.players.find((p) => p.player.id === state.possession.ownerId);
      if (own) {
        const isWing = Math.abs(own.y) >= 6.0;
        if (own.team === 'HOME') {
          diag.homeTotalTouches++;
          if (isWing) diag.homeWingTouches++;
        } else {
          diag.awayTotalTouches++;
          if (isWing) diag.awayWingTouches++;
        }
      }
    }
  }

  state.tick++;
  maybeRecordFrame(state);
}

function isCommitmentHardAborted(
  p: PlayerRuntime,
  state: MatchState,
  posSnap: MatchState['possession']
): boolean {
  const c = p.commitment;
  if (!c) return false;
  const isOwner = posSnap.ownerId === p.player.id;
  if (c.action.phase === 'ON_BALL' && !isOwner) return true;
  if (c.action.phase === 'GK_ON_BALL' && !isOwner) return true;
  if (c.action.phase === 'OFF_BALL' && (isOwner || posSnap.controllingTeam !== p.team)) return true;
  if (c.action.phase === 'DEFEND' && (isOwner || posSnap.controllingTeam === p.team)) return true;
  if (c.action.type === 'Press' && !p.pressAllowed) return true;
  if (c.action.type === 'ShieldBall' && !p.shieldActive && state.tick < p.shieldCooldownUntil) return true;
  return false;
}

function forceCarrierStallRelease(state: MatchState, carrier: PlayerRuntime): void {
  if (state.possession.ownerId !== carrier.player.id) return;
  const [ax, ay] = toTeamLocal(carrier.team, carrier.x, carrier.y);

  // 1) Prefer crisp cutback / relief pass to best open outfield teammate
  let bestMate: PlayerRuntime | null = null;
  let bestPlanSpeed = 0;
  let bestScore = -1e9;
  for (let i = 0; i < state.players.length; i++) {
    const mate = state.players[i];
    if (mate.team !== carrier.team || mate.slotIndex === carrier.slotIndex || mate.phys.isGk) continue;
    const plan = solvePassFeet(state.ball.x, state.ball.y, mate.x, mate.y, carrier.phys.kickMax, 5.0);
    if (!plan) continue;
    const [mx, my] = toTeamLocal(carrier.team, mate.x, mate.y);
    let minOpp = 12.0;
    for (let j = 0; j < state.players.length; j++) {
      const o = state.players[j];
      if (o.team !== carrier.team) minOpp = Math.min(minOpp, dist2(mate.x, mate.y, o.x, o.y));
    }
    const centralBonus = mx >= 6.0 && Math.abs(my) < 6.0 ? 3.0 : 0;
    const inwardBonus = (Math.abs(ay) - Math.abs(my)) * 0.45;
    const sc = minOpp * 0.8 + centralBonus + inwardBonus;
    if (sc > bestScore) {
      bestScore = sc;
      bestMate = mate;
      bestPlanSpeed = plan.v0;
    }
  }

  carrier.carrierStallTicks = 0;
  carrier.carrierHoldTicks = 0;

  if (bestMate && bestPlanSpeed > 0) {
    executeKick(state, carrier, bestMate.x, bestMate.y, bestPlanSpeed, bestMate.slotIndex, false, true);
    carrier.commitment = null;
    return;
  }

  // 2) Fallback: decisive inward dribble burst toward opponent penalty spot / central lane
  const targetLx = ax > 12.0 ? 12.0 : clamp(ax + 3.0, -10.0, 14.0);
  const targetLy = ay >= 0 ? Math.max(-2.0, ay - 5.0) : Math.min(2.0, ay + 5.0);
  const [tx, ty] = fromTeamLocal(carrier.team, targetLx, targetLy);
  const dx = tx - carrier.x;
  const dy = ty - carrier.y;
  const d = Math.hypot(dx, dy) || 1;
  carrier.dribbleBurstUntil = state.tick + 24;
  carrier.dribbleBurstDirX = dx / d;
  carrier.dribbleBurstDirY = dy / d;
  carrier.commitment = null;
}

function forceGkDistribute(state: MatchState, gk: PlayerRuntime): void {
  const mates = state.players.filter((p) => p.team === gk.team && !p.phys.isGk);
  let target: PlayerRuntime | null = null;
  let bestD = -1;
  for (let i = 0; i < mates.length; i++) {
    const plan = solvePassFeet(state.ball.x, state.ball.y, mates[i].x, mates[i].y, gk.phys.kickMax, 5.0);
    if (plan) {
      const d = dist2(gk.x, gk.y, mates[i].x, mates[i].y);
      if (d > bestD) {
        bestD = d;
        target = mates[i];
      }
    }
  }
  if (target) {
    const plan = solvePassFeet(state.ball.x, state.ball.y, target.x, target.y, gk.phys.kickMax, 5.2)!;
    executeKick(state, gk, target.x, target.y, plan.v0, target.slotIndex, false, true);
  } else {
    const [cx, cy] = fromTeamLocal(gk.team, 4.0, 0);
    executeKick(state, gk, cx, cy, gk.phys.kickMax * 0.9, null, false, false);
  }
}

function maybeRecordFrame(state: MatchState): void {
  if (!state.config.recordFrames) return;
  const stride = state.config.frameStride ?? 2;
  if (state.tick % stride !== 0 && !state.finished) return;
  const ownerSlot = state.possession.ownerId
    ? state.players.findIndex((p) => p.player.id === state.possession.ownerId)
    : -1;
  state.frames.push({
    tick: state.tick,
    activeTick: state.activeTick,
    ballX: state.ball.x,
    ballY: state.ball.y,
    ballPhase: state.possession.phase,
    ownerSlot,
    homeScore: state.home.score,
    awayScore: state.away.score,
    players: state.players.map((p) => ({
      slot: p.slotIndex,
      x: p.x,
      y: p.y,
      heading: p.heading,
      energyRatio: state.config.stamina.enabled ? p.energy / p.phys.eMax : 1.0,
      action: p.commitment?.action.type ?? (p.forcedAction !== 'NONE' ? p.forcedAction : undefined),
    })),
  });
}

function buildSpeciesTelemetry(state: MatchState, brains: readonly IPlayerBrain[]): Record<BrainSpeciesId, SpeciesTelemetry> {
  const map = {} as Record<BrainSpeciesId, SpeciesTelemetry>;
  for (const sp of ALL_SPECIES) {
    map[sp] = {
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
    };
  }

  const seenTeamSpecies = new Set<string>();
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    const sp = p.player.brainSpecies;
    const t = map[sp];
    t.paramCount = brains[i]?.paramCount ?? t.paramCount;
    t.goals += p.goals;
    t.assists += p.assists;
    t.shots += p.shots;
    t.shotsOnTarget += p.shotsOnTarget;
    t.passesAttempted += p.passesAttempted;
    t.passesCompleted += p.passesCompleted;
    t.keyPasses += p.keyPasses;
    t.interceptions += p.interceptions;
    t.turnovers += p.turnovers;
    t.cornerDwellTicks += p.cornerDwellTicks;
    t.totalActiveTicks += p.activeTicks;
    t.sumAnchorDevMeters += p.sumAnchorDev;

    const tk = `${p.team}:${sp}`;
    if (!seenTeamSpecies.has(tk)) {
      seenTeamSpecies.add(tk);
      t.matchesPlayed++;
      const own = p.team === 'HOME' ? state.home.score : state.away.score;
      const opp = p.team === 'HOME' ? state.away.score : state.home.score;
      if (own > opp) t.wins++;
      else if (own < opp) t.losses++;
      else t.draws++;
    }
  }

  for (const sp of ALL_SPECIES) {
    const times = state.speciesComputeTimesMs[sp];
    if (times.length > 0) {
      let sum = 0;
      for (let i = 0; i < times.length; i++) sum += times[i];
      const sorted = [...times].sort((a, b) => a - b);
      map[sp].avgComputeMsPerTick = sum / times.length;
      map[sp].p95ComputeMsPerTick = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    }
  }
  return map;
}

/**
 * Runs a full Scenario deterministically from tick 0 to durationTicks.
 */
export function runScenario(
  scenario: Scenario,
  seed: number,
  overrides: BrainRegistryOverrides = {},
  fitnessCostEnabled = false
): MatchResult {
  const state = createMatchState(scenario, fitnessCostEnabled);
  state.seed = seed | 0;

  // Re-run kickoff with actual matchSeed (alternating kickoff team by seed parity for exact Home/Away symmetry)
  if (!scenario.customInit) {
    state.events = [];
    state.frames = [];
    const firstKickoff: TeamId = (state.seed & 1) === 0 ? 'HOME' : 'AWAY';
    triggerRestart(state, 'KICKOFF', firstKickoff, 0, 0, 1);
    placePlayersForRestart(state);
    state.restart.phase = 'RESTART_KICK';
    executeRestartKick(state);
  }

  const brains = state.players.map((p, idx) => {
    const b = createPlayerBrain(p.player.brainSpecies, overrides);
    b.reset?.(state.seed, idx);
    return b;
  });

  const diag = createDiagTracker();
  const maxRawTicks = scenario.durationTicks * 3 + 2000;
  while (!state.finished && state.tick < maxRawTicks) {
    stepMatchTick(state, brains, diag);
  }

  let totalShots = 0;
  let shotsOnTarget = 0;
  let passesAttempted = 0;
  let passesCompleted = 0;
  let cornerDwellTicks = 0;
  let totalPlayerTicks = 0;
  for (const p of state.players) {
    totalShots += p.shots;
    shotsOnTarget += p.shotsOnTarget;
    passesAttempted += p.passesAttempted;
    passesCompleted += p.passesCompleted;
    cornerDwellTicks += p.cornerDwellTicks;
    totalPlayerTicks += p.activeTicks;
  }

  let saves = 0;
  let tacklesWon = 0;
  for (const ev of state.events) {
    if (ev.type === 'SAVE') saves++;
    else if (ev.type === 'TACKLE') tacklesWon++;
  }

  return {
    seed: state.seed,
    homeScore: state.home.score,
    awayScore: state.away.score,
    totalTicks: state.tick,
    activeTicks: state.activeTick,
    events: state.events,
    frames: state.frames,
    speciesTelemetry: buildSpeciesTelemetry(state, brains),
    diagnostics: {
      totalShots,
      shotsOnTarget,
      saves,
      passesAttempted,
      passesCompleted,
      tacklesWon,
      cornerDwellRatio: totalPlayerTicks > 0 ? cornerDwellTicks / totalPlayerTicks : 0,
      maxStoppedLooseStreak: state.maxStoppedLooseStreak,
      deadlockDetected: state.deadlockDetected,
      nanDetected: state.nanDetected,
      homeAvgDefLineX: diag.defLineSamples > 0 ? diag.homeDefLineSum / diag.defLineSamples : 0,
      awayAvgDefLineX: diag.defLineSamples > 0 ? diag.awayDefLineSum / diag.defLineSamples : 0,
      homeWingTouchRatio: diag.homeTotalTouches > 0 ? diag.homeWingTouches / diag.homeTotalTouches : 0,
      awayWingTouchRatio: diag.awayTotalTouches > 0 ? diag.awayWingTouches / diag.awayTotalTouches : 0,
      homePressDistAvg: diag.homePressSamples > 0 ? diag.homePressDistSum / diag.homePressSamples : 0,
    },
    finalState: state,
  };
}

// Keep GOAL_HALF_W/PITCH_HALF_L/PITCH_HALF_W imported cleanly if needed by callers
export { DT, GOAL_HALF_W, PITCH_HALF_L, PITCH_HALF_W, clamp };
