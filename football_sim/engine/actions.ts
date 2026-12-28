/**
 * Layer 2 — Candidate Action Generator & Action-Specific Objective Features (SPEC v2.1 Section 4.2):
 * - 13 Outfield actions across 3 mutually exclusive phases (44 action-specific features)
 * - 5 GK actions across 2 mutually exclusive phases (9 action-specific features)
 * - Exact unified PassLead/PassFeet/Shot reachability & kinematic ETA intercept margins
 * - Team-level off-ball run target conflict reservation (<2.0m & <0.6s)
 */

import {
  GOAL_HALF_W,
  PITCH_HALF_L,
  PITCH_HALF_W,
  ballTravelTime,
  clamp,
  computeTrajectoryInterceptMargin,
  dist2,
  estimatePlayerETA,
  solvePassFeet,
  solvePassLead,
  solveShot,
} from './ball';
import {
  computeBeatCutTarget,
  computeCarrierPressure,
  findFrontalBlocker,
  fromTeamLocal,
  getPlayerSkill,
  toTeamLocal,
} from './physics';
import { RandomEventType, hashToGaussian2D } from './prng';
import { computeGkBasePosition, getCoverMaxLocalX } from './tactics';
import {
  type ActionType,
  type CandidateAction,
  type DecisionContext,
  type PlayerRuntime,
  getPairChem,
} from './types';

export interface RunReservation {
  x: number;
  y: number;
  arrivalTime: number;
  slotIndex: number;
}

/**
 * Fixed action risk direction R(a) for score/time urgency interaction (SPEC P0-01).
 */
export const ACTION_RISK_DIRECTION: Record<ActionType, number> = {
  Shoot: 1.0,
  Press: 0.7,
  RunIntoSpace: 0.7,
  PassLead: 0.6,
  Dribble: 0.4,
  PassFeet: 0.0,
  SupportShort: 0.0,
  Mark: 0.0,
  InterceptLane: 0.0,
  HoldAnchor: -0.3,
  RecoverAnchor: -0.3,
  CoverDepth: -0.5,
  ShieldBall: -0.6,
  PositionBisect: -0.4,
  RushOut1v1: 0.7,
  SweepClear: -0.3,
  DistributeShort: -0.2,
  DistributeLong: 0.6,
};

export function computeGameUrgency(ctx: DecisionContext): number {
  const remaining = Math.max(0, ctx.durationTicks - ctx.activeClockTick);
  const ell = clamp(1.0 - remaining / Math.max(1, ctx.durationTicks), 0, 1);
  const goalDeficit = ctx.oppTeam.score - ctx.ownTeam.score;
  return Math.tanh(goalDeficit / 1.5) * ell * ell;
}

function minOppDistAtPoint(
  px: number,
  py: number,
  opponents: readonly PlayerRuntime[],
  excludeGk = false
): number {
  let minD = 12.0;
  for (let i = 0; i < opponents.length; i++) {
    const o = opponents[i];
    if (excludeGk && o.phys.isGk) continue;
    const d = dist2(px, py, o.x, o.y);
    if (d < minD) minD = d;
  }
  return minD;
}

function ownOutfieldBehindTarget(
  targetX: number,
  ownTeam: readonly PlayerRuntime[],
  team: 'HOME' | 'AWAY'
): number {
  const [targetLx] = toTeamLocal(team, targetX, 0);
  let count = 0;
  for (let i = 0; i < ownTeam.length; i++) {
    const p = ownTeam[i];
    if (p.phys.isGk) continue;
    const [plx] = toTeamLocal(team, p.x, p.y);
    if (plx <= targetLx + 0.5) count++;
  }
  return clamp(count / 4.0, 0, 1);
}

/**
 * Generates legal candidate actions & exact action-specific objective features for a player.
 */
export function generateCandidates(
  ctx: DecisionContext,
  runReservations: RunReservation[]
): CandidateAction[] {
  const actor = ctx.actor;
  const isOwner = ctx.possession.ownerId === actor.player.id;

  if (actor.phys.isGk) {
    return generateGkCandidates(ctx, isOwner);
  }

  if (isOwner) {
    return generateOutfieldOnBall(ctx);
  }
  if (ctx.possession.controllingTeam === actor.team) {
    return generateOutfieldOffBallAttack(ctx, runReservations);
  }
  return generateOutfieldDefending(ctx);
}

function generateOutfieldOnBall(ctx: DecisionContext): CandidateAction[] {
  const actor = ctx.actor;
  const team = actor.team;
  const ownPlayers = ctx.allPlayers.filter((p) => p.team === team);
  const oppPlayers = ctx.allPlayers.filter((p) => p.team !== team);
  const oppGk = oppPlayers.find((p) => p.phys.isGk);
  const pressure = computeCarrierPressure(actor, ctx.allPlayers);
  const fatigueFactor = ctx.staminaEnabled
    ? 1.0 + 0.45 * (1.0 - clamp(actor.energy / actor.phys.eMax, 0, 1))
    : 1.0;
  const sigmaTheta = actor.phys.kickScatterBase * (1.0 + 0.55 * pressure) * fatigueFactor;
  const execFeasKick = clamp(1.0 - sigmaTheta / 0.40, 0, 1);
  const [ballLx, ballLy] = toTeamLocal(team, ctx.ball.x, ctx.ball.y);
  const [oppGoalWorldX, oppGoalWorldY] = fromTeamLocal(team, PITCH_HALF_L, 0);

  const candidates: CandidateAction[] = [];

  // 1) Shoot (near & far post) — physically reachable with >= 2.0 m/s arrival speed
  const corners = [
    { key: 'Shoot:near', ly: ballLy >= 0 ? 1.78 : -1.78 },
    { key: 'Shoot:far', ly: ballLy >= 0 ? -1.78 : 1.78 },
  ];
  for (let c = 0; c < corners.length; c++) {
    const [tx, ty] = fromTeamLocal(team, PITCH_HALF_L, corners[c].ly);
    const plan = solveShot(ctx.ball.x, ctx.ball.y, tx, ty, actor.phys.kickMax, 0.96);
    if (!plan) continue;

    const dGoal = dist2(ctx.ball.x, ctx.ball.y, oppGoalWorldX, oppGoalWorldY);
    // Visible goal angle opening
    const [post1X, post1Y] = fromTeamLocal(team, PITCH_HALF_L, -GOAL_HALF_W);
    const [post2X, post2Y] = fromTeamLocal(team, PITCH_HALF_L, GOAL_HALF_W);
    const a1 = Math.atan2(post1Y - ctx.ball.y, post1X - ctx.ball.x);
    const a2 = Math.atan2(post2Y - ctx.ball.y, post2X - ctx.ball.x);
    let openAngle = Math.abs(a2 - a1);
    if (openAngle > Math.PI) openAngle = 2 * Math.PI - openAngle;

    // GK coverage of this target corner
    let gkCoverage = 0;
    if (oppGk) {
      const gkEta = estimatePlayerETA(
        oppGk,
        tx,
        ty,
        ctx.staminaEnabled,
        ctx.tick,
        oppGk.phys.gkHandReach
      );
      const gkTimeBudget = Math.max(0.05, plan.travelTime - oppGk.phys.gkReflexDelay);
      gkCoverage = clamp(1.0 - (gkEta - gkTimeBudget) / 0.55, 0, 1);
    }

    const blockMargin = computeTrajectoryInterceptMargin(
      ctx.ball.x,
      ctx.ball.y,
      tx,
      ty,
      plan.v0,
      oppPlayers,
      ctx.staminaEnabled,
      ctx.tick,
      true
    );

    const shotAngleOpen = clamp(openAngle / 0.65, 0, 1);
    const shotDistNorm = clamp(dGoal / 24.0, 0, 1);

    candidates.push({
      actionKey: corners[c].key,
      type: 'Shoot',
      phase: 'ON_BALL',
      targetX: tx,
      targetY: ty,
      plannedKickSpeed: plan.v0,
      plannedTravelTime: plan.travelTime,
      features: [
        shotAngleOpen,
        shotDistNorm,
        gkCoverage,
        execFeasKick,
        clamp(blockMargin / 1.5, -1, 1),
      ],
    });
  }

  // 2) PassFeet, PassLead & 1-2 WallPass to teammates
  const inDeepCornerByline = ballLx > 13.5 && Math.abs(ballLy) > 5.5;
  const isStalledOrCorner =
    actor.carrierStallTicks > 60 || (Math.abs(ballLx) > 14.5 && Math.abs(ballLy) > 7.5);
  const frontalBlocker = findFrontalBlocker(actor, ctx.allPlayers, 1.3, 5.2);
  const [actorLxCur, actorLyCur] = toTeamLocal(team, actor.x, actor.y);
  const actorWallSkill = getPlayerSkill(actor.player, 'wallPass');

  for (let i = 0; i < ownPlayers.length; i++) {
    const mate = ownPlayers[i];
    if (mate.slotIndex === actor.slotIndex) continue;
    if (mate.phys.isGk && pressure < 0.35 && ballLx > -6.0 && !isStalledOrCorner) continue;

    const chem = getPairChem(ctx.pairChemistry, actor.player.id, mate.player.id);

    // PassFeet
    const feetPlan = solvePassFeet(ctx.ball.x, ctx.ball.y, mate.x, mate.y, actor.phys.kickMax, 4.8);
    if (feetPlan) {
      const [mateLx, mateLy] = toTeamLocal(team, mate.x, mate.y);
      let ballProg = clamp((mateLx - ballLx) / 20.0, -1, 1);

      // Cutback Pass Value: from deep byline/corner into central shooting zone is positive chance creation!
      const isCentralCutback =
        inDeepCornerByline && !mate.phys.isGk && mateLx >= 8.0 && mateLx <= 17.5 && Math.abs(mateLy) < 6.0;
      if (isCentralCutback) {
        const centralQuality = 1.0 - Math.abs(mateLy) / 6.0;
        ballProg = Math.max(ballProg, clamp(0.45 + 0.40 * centralQuality, 0.45, 0.85));
      } else if (isStalledOrCorner && !mate.phys.isGk && Math.abs(mateLy) < Math.abs(ballLy) - 1.0) {
        // Escape pass out of a corner/touchline stall gets positive relief progress
        ballProg = Math.max(ballProg, 0.30);
      }

      const margin = computeTrajectoryInterceptMargin(
        ctx.ball.x,
        ctx.ball.y,
        mate.x,
        mate.y,
        feetPlan.v0,
        oppPlayers,
        ctx.staminaEnabled,
        ctx.tick
      );
      const recSpace = clamp(minOppDistAtPoint(mate.x, mate.y, oppPlayers) / 7.0, 0, 1);
      const coverFrac = ownOutfieldBehindTarget(mate.x, ownPlayers, team);
      const feas = clamp(execFeasKick * (0.7 + 0.3 * mate.phys.controlHat), 0, 1);
      const cutbackBonus = isCentralCutback ? 0.55 : (isStalledOrCorner && !mate.phys.isGk ? 0.35 : 0);

      candidates.push({
        actionKey: `PassFeet:${mate.slotIndex}`,
        type: 'PassFeet',
        phase: 'ON_BALL',
        targetX: mate.x,
        targetY: mate.y,
        targetSlot: mate.slotIndex,
        plannedKickSpeed: feetPlan.v0,
        plannedTravelTime: feetPlan.travelTime,
        ballProgress: ballProg,
        skillBonus: cutbackBonus,
        features: [ballProg, clamp(margin / 1.5, -1, 1), recSpace, feas, coverFrac, chem],
      });

      // 1-2 WallPass candidate when a frontal defender blocks carrier & open outfield wall-mate is within 3.5..10.5m
      const distToMate = dist2(actor.x, actor.y, mate.x, mate.y);
      if (
        frontalBlocker &&
        !mate.phys.isGk &&
        distToMate >= 3.5 &&
        distToMate <= 10.5 &&
        margin > -0.15 &&
        actorLxCur < 15.5
      ) {
        const [blkLx, blkLy] = toTeamLocal(team, frontalBlocker.x, frontalBlocker.y);
        const cutSign = actorLyCur >= blkLy ? 1 : -1;
        const runLx = clamp(Math.max(actorLxCur + 4.8, blkLx + 3.6), -14.0, 17.5);
        const runLy = clamp(actorLyCur + cutSign * 1.4, -9.5, 9.5);
        const [runWorldX, runWorldY] = fromTeamLocal(team, runLx, runLy);
        const runSpace = clamp(minOppDistAtPoint(runWorldX, runWorldY, oppPlayers) / 7.0, 0, 1);
        const mateWallSkill = getPlayerSkill(mate.player, 'wallPass');
        const combinedWall = 0.6 * actorWallSkill + 0.4 * mateWallSkill;
        const wallProg = clamp((runLx - ballLx) / 20.0, 0.15, 1.0);
        const wallBonus = 0.25 + 0.95 * combinedWall + 0.45 * chem + 0.25 * runSpace;

        candidates.push({
          actionKey: `WallPass:${mate.slotIndex}`,
          type: 'PassFeet',
          phase: 'ON_BALL',
          targetX: mate.x,
          targetY: mate.y,
          targetSlot: mate.slotIndex,
          plannedKickSpeed: Math.min(actor.phys.kickMax, feetPlan.v0 * 1.08),
          plannedTravelTime: feetPlan.travelTime,
          ballProgress: wallProg,
          isWallPassInit: true,
          wallRunTargetX: runWorldX,
          wallRunTargetY: runWorldY,
          skillBonus: wallBonus,
          features: [wallProg, clamp(margin / 1.5, -1, 1), Math.max(recSpace, runSpace), feas, coverFrac, chem],
        });
      }
    }

    // PassLead (outfield teammates only, using pair-chemistry velocity estimation)
    if (!mate.phys.isGk) {
      const leadSigma = 0.25 * (1.0 - 0.65 * chem); // explicit m/s (SPEC P1-12)
      const [gx, gy] = hashToGaussian2D({
        matchSeed: ctx.matchSeed,
        tick: ctx.tick,
        actorSlot: actor.slotIndex,
        targetSlot: mate.slotIndex,
        eventType: RandomEventType.PASS_LEAD_NOISE,
        drawIndex: 0,
      }, 2.0);
      const estVx = mate.vx + gx * leadSigma;
      const estVy = mate.vy + (ctx.mirrorLateral ? -gy : gy) * leadSigma;

      // Only attempt PassLead if receiver has meaningful velocity or space ahead
      if (Math.hypot(estVx, estVy) > 1.2) {
        const leadPlan = solvePassLead(
          ctx.ball.x,
          ctx.ball.y,
          mate,
          estVx,
          estVy,
          actor.phys.kickMax,
          ctx.staminaEnabled,
          ctx.tick,
          4.8
        );
        if (leadPlan) {
          const [tLx, tLy] = toTeamLocal(team, leadPlan.targetX, leadPlan.targetY);
          let ballProg = clamp((tLx - ballLx) / 20.0, -1, 1);
          const isLeadCutback =
            inDeepCornerByline && tLx >= 8.0 && tLx <= 17.5 && Math.abs(tLy) < 6.0;
          if (isLeadCutback) {
            ballProg = Math.max(ballProg, clamp(0.45 + 0.40 * (1.0 - Math.abs(tLy) / 6.0), 0.45, 0.85));
          }
          const margin = computeTrajectoryInterceptMargin(
            ctx.ball.x,
            ctx.ball.y,
            leadPlan.targetX,
            leadPlan.targetY,
            leadPlan.v0,
            oppPlayers,
            ctx.staminaEnabled,
            ctx.tick
          );
          const recSpace = clamp(minOppDistAtPoint(leadPlan.targetX, leadPlan.targetY, oppPlayers) / 7.0, 0, 1);
          const coverFrac = ownOutfieldBehindTarget(leadPlan.targetX, ownPlayers, team);
          const feas = clamp(execFeasKick * (0.65 + 0.35 * mate.phys.controlHat), 0, 1);

          candidates.push({
            actionKey: `PassLead:${mate.slotIndex}`,
            type: 'PassLead',
            phase: 'ON_BALL',
            targetX: leadPlan.targetX,
            targetY: leadPlan.targetY,
            targetSlot: mate.slotIndex,
            plannedKickSpeed: leadPlan.v0,
            plannedTravelTime: leadPlan.travelTime,
            ballProgress: ballProg,
            skillBonus: isLeadCutback ? 0.55 : 0,
            features: [ballProg, clamp(margin / 1.5, -1, 1), recSpace, feas, coverFrac, chem],
          });
        }
      }
    }
  }

  // 3) Dribble (goal-directed, cut-inside, flank — plus corner escape & 1v1 BeatDefender!)
  const [actorLx, actorLy] = toTeamLocal(team, actor.x, actor.y);
  const toGoalDx = PITCH_HALF_L - actorLx;
  const toGoalDy = -actorLy;
  const toGoalD = Math.hypot(toGoalDx, toGoalDy) || 1;
  const gUx = toGoalDx / toGoalD;
  const gUy = toGoalDy / toGoalD;
  const cutInSign = actorLy >= 0 ? -1 : 1;

  const dribbleDirs = [
    { key: 'Dribble:fwd', dx: gUx * 4.8, dy: gUy * 4.8, isEscape: false },
    { key: 'Dribble:left', dx: 3.4, dy: cutInSign * 3.4, isEscape: false },
    { key: 'Dribble:right', dx: 3.2, dy: -cutInSign * 2.6, isEscape: false },
  ];
  if (isStalledOrCorner) {
    // Explicit inward escape vector out of corner/byline dead-ends
    const escapeDx = actorLx > 13.5 ? -3.0 : (actorLx < -13.5 ? 4.0 : 2.5);
    const escapeDy = cutInSign * 4.8;
    dribbleDirs.push({ key: 'Dribble:escape', dx: escapeDx, dy: escapeDy, isEscape: true });
  }

  for (let i = 0; i < dribbleDirs.length; i++) {
    const dlx = clamp(actorLx + dribbleDirs[i].dx, -17.5, 17.5);
    const dly = clamp(actorLy + dribbleDirs[i].dy, -9.5, 9.5);
    const [tx, ty] = fromTeamLocal(team, dlx, dly);
    let actorProg = clamp((dlx - actorLx) / 20.0, -1, 1);
    if (dribbleDirs[i].isEscape) {
      actorProg = Math.max(actorProg, 0.55);
    }
    const destSpace = clamp(minOppDistAtPoint(tx, ty, oppPlayers) / 7.0, 0, 1);

    const selfEta = estimatePlayerETA(actor, tx, ty, ctx.staminaEnabled, ctx.tick, 0.3);
    let oppEtaMin = 4.0;
    for (let j = 0; j < oppPlayers.length; j++) {
      const o = oppPlayers[j];
      const e = estimatePlayerETA(o, tx, ty, ctx.staminaEnabled, ctx.tick, 0.8);
      if (e < oppEtaMin) oppEtaMin = e;
    }
    const closingMargin = clamp((oppEtaMin - selfEta) / 1.5, -1, 1);
    const anchorDev = clamp(dist2(tx, ty, actor.anchorX, actor.anchorY) / 15.0, 0, 1);
    const pressureExp = clamp(pressure * 0.65, 0, 1);

    candidates.push({
      actionKey: dribbleDirs[i].key,
      type: 'Dribble',
      phase: 'ON_BALL',
      targetX: tx,
      targetY: ty,
      actorProgress: actorProg,
      skillBonus: dribbleDirs[i].isEscape ? 0.55 : 0,
      features: [actorProg, destSpace, closingMargin, anchorDev, pressureExp],
    });
  }

  // 3b) 1v1 BeatDefender (`变向过人`) candidate when facing a frontal blocker in [1.3, 4.2]m
  const beatBlocker = findFrontalBlocker(actor, ctx.allPlayers, 1.3, 4.2);
  if (beatBlocker && ctx.tick >= actor.beatCooldownUntil && ctx.tick >= beatBlocker.wrongFootedUntil) {
    const { targetX: btx, targetY: bty } = computeBeatCutTarget(actor, beatBlocker, ctx.allPlayers);
    const [bLx] = toTeamLocal(team, btx, bty);
    const beatProg = clamp((bLx - actorLx) / 20.0, 0.12, 1.0);
    const otherOpps = oppPlayers.filter((o) => o.slotIndex !== beatBlocker.slotIndex);
    const spaceBehind = clamp(minOppDistAtPoint(btx, bty, otherOpps) / 7.0, 0, 1);
    const dribbleBeat = getPlayerSkill(actor.player, 'dribbleBeat');
    const attScore = 0.40 * actor.phys.agilityHat + 0.35 * actor.phys.controlHat + 0.25 * dribbleBeat;
    const defHat = 0.55 * beatBlocker.phys.powerHat + 0.45 * beatBlocker.phys.controlHat;
    const defScore = 0.55 * defHat + 0.45 * beatBlocker.phys.agilityHat;
    const skillEdge = attScore - defScore;
    const beatBonus = 0.20 + 1.15 * dribbleBeat + 0.75 * skillEdge;

    candidates.push({
      actionKey: `Dribble:beat:${beatBlocker.slotIndex}`,
      type: 'Dribble',
      phase: 'ON_BALL',
      targetX: btx,
      targetY: bty,
      targetSlot: beatBlocker.slotIndex,
      actorProgress: beatProg,
      isBeatDefender: true,
      skillBonus: beatBonus,
      features: [beatProg, spaceBehind, clamp(skillEdge * 2.0 + 0.35, -1, 1), 0.0, clamp(pressure * 0.35, 0, 1)],
    });
  }

  // 4) ShieldBall — banned when uncontested (pressure < 0.25), held too long (> 75 ticks / 1.25s), or stalled!
  if (pressure >= 0.25 && actor.carrierHoldTicks <= 75 && actor.carrierStallTicks <= 45) {
    candidates.push({
      actionKey: 'ShieldBall',
      type: 'ShieldBall',
      phase: 'ON_BALL',
      targetX: actor.x,
      targetY: actor.y,
      features: [clamp(pressure * 0.85, 0, 1)],
    });
  }

  return candidates;
}

function generateOutfieldOffBallAttack(
  ctx: DecisionContext,
  runReservations: RunReservation[]
): CandidateAction[] {
  const actor = ctx.actor;
  const team = actor.team;
  const oppPlayers = ctx.allPlayers.filter((p) => p.team !== team);
  const carrier = ctx.allPlayers.find((p) => p.player.id === ctx.possession.ownerId) ?? null;
  const [actorLx] = toTeamLocal(team, actor.x, actor.y);
  const [ballLx, ballLy] = toTeamLocal(team, ctx.ball.x, ctx.ball.y);
  const coverMaxLx = actor.isCoverOwner ? getCoverMaxLocalX(actor, ballLx) : 18.5;

  const candidates: CandidateAction[] = [];

  // 1) SupportShort (passing option ~5.5m from carrier)
  if (carrier) {
    const [carLx, carLy] = toTeamLocal(team, carrier.x, carrier.y);
    const sideSign = actor.anchorY * (team === 'HOME' ? 1 : -1) >= carLy ? 1 : -1;
    let slx = clamp(carLx + 2.5, -17.0, Math.min(17.5, coverMaxLx));
    let sly = clamp(carLy + sideSign * 5.2, -10.5, 10.5);
    if (Math.abs(sly - carLy) < 2.5) sly = clamp(carLy - sideSign * 5.2, -10.5, 10.5);
    const [tx, ty] = fromTeamLocal(team, slx, sly);
    const destSpace = clamp(minOppDistAtPoint(tx, ty, oppPlayers) / 7.0, 0, 1);
    const supDistNorm = clamp(dist2(tx, ty, carrier.x, carrier.y) / 14.0, 0, 1);
    const anchorDev = clamp(dist2(tx, ty, actor.anchorX, actor.anchorY) / 15.0, 0, 1);
    const chem = getPairChem(ctx.pairChemistry, actor.player.id, carrier.player.id);

    candidates.push({
      actionKey: 'SupportShort',
      type: 'SupportShort',
      phase: 'OFF_BALL',
      targetX: tx,
      targetY: ty,
      targetSlot: carrier.slotIndex,
      features: [destSpace, supDistNorm, anchorDev, chem],
    });
  }

  // 2) RunIntoSpace (left / center / right corridors, gated by cover leash & target conflict)
  const runTargets = [
    { key: 'RunIntoSpace:left', lx: Math.min(coverMaxLx, clamp(Math.max(ballLx + 6.5, actorLx + 4.0), -12.0, 17.8)), ly: -7.2 },
    { key: 'RunIntoSpace:center', lx: Math.min(coverMaxLx, clamp(Math.max(ballLx + 7.5, actorLx + 4.5), -12.0, 17.8)), ly: clamp(-ballLy * 0.3, -3.0, 3.0) },
    { key: 'RunIntoSpace:right', lx: Math.min(coverMaxLx, clamp(Math.max(ballLx + 6.5, actorLx + 4.0), -12.0, 17.8)), ly: 7.2 },
  ];

  for (let i = 0; i < runTargets.length; i++) {
    const rt = runTargets[i];
    if (actor.isCoverOwner && rt.lx > coverMaxLx) continue;
    const [tx, ty] = fromTeamLocal(team, rt.lx, rt.ly);
    const selfEta = estimatePlayerETA(actor, tx, ty, ctx.staminaEnabled, ctx.tick, 0.5);

    // Target conflict check (SPEC P1-10): dist < 2.0m && |arrivalA - arrivalB| < 0.6s
    let conflicted = false;
    for (let r = 0; r < runReservations.length; r++) {
      const res = runReservations[r];
      if (res.slotIndex === actor.slotIndex) continue;
      if (dist2(tx, ty, res.x, res.y) < 2.0 && Math.abs(selfEta - res.arrivalTime) < 0.6) {
        conflicted = true;
        break;
      }
    }
    if (conflicted) continue;

    const actorProg = clamp((rt.lx - actorLx) / 20.0, -1, 1);
    const destSpace = clamp(minOppDistAtPoint(tx, ty, oppPlayers) / 7.0, 0, 1);
    let oppEtaMin = 4.0;
    for (let j = 0; j < oppPlayers.length; j++) {
      const e = estimatePlayerETA(oppPlayers[j], tx, ty, ctx.staminaEnabled, ctx.tick, 0.8);
      if (e < oppEtaMin) oppEtaMin = e;
    }
    const arrivalMargin = clamp((oppEtaMin - selfEta) / 1.5, -1, 1);
    const anchorDev = clamp(dist2(tx, ty, actor.anchorX, actor.anchorY) / 15.0, 0, 1);

    candidates.push({
      actionKey: rt.key,
      type: 'RunIntoSpace',
      phase: 'OFF_BALL',
      targetX: tx,
      targetY: ty,
      plannedTravelTime: selfEta,
      actorProgress: actorProg,
      features: [actorProg, destSpace, arrivalMargin, anchorDev],
    });
  }

  // 3) HoldAnchor (reference action: bias = 0, 0 weights)
  candidates.push({
    actionKey: 'HoldAnchor',
    type: 'HoldAnchor',
    phase: 'OFF_BALL',
    targetX: actor.anchorX,
    targetY: actor.anchorY,
    features: [],
  });

  return candidates;
}

function generateOutfieldDefending(ctx: DecisionContext): CandidateAction[] {
  const actor = ctx.actor;
  const team = actor.team;
  const oppPlayers = ctx.allPlayers.filter((p) => p.team !== team);
  const carrier = ctx.allPlayers.find((p) => p.player.id === ctx.possession.ownerId) ?? null;
  const [ballLx] = toTeamLocal(team, ctx.ball.x, ctx.ball.y);
  const coverMaxLx = actor.isCoverOwner ? getCoverMaxLocalX(actor, ballLx) : 18.5;
  const [ownGoalX, ownGoalY] = fromTeamLocal(team, -PITCH_HALF_L, 0);

  const candidates: CandidateAction[] = [];

  // 1) Press (ONLY if allowed by Layer 1 joint K_press assignment)
  if (actor.pressAllowed && carrier) {
    const eta = estimatePlayerETA(actor, carrier.x, carrier.y, ctx.staminaEnabled, ctx.tick, 0.8);
    const carrierSlow = carrier.carrierStallTicks >= 48 || Math.hypot(carrier.vx, carrier.vy) < 0.8;
    const etaNorm = actor.isPrimaryPresser && carrierSlow
      ? clamp(eta / 6.0, 0, 0.35)
      : clamp(eta / 3.0, 0, 1);
    const toCarX = carrier.x - actor.x;
    const toCarY = carrier.y - actor.y;
    const d = Math.hypot(toCarX, toCarY) || 1;
    const align = clamp((Math.cos(actor.heading) * toCarX + Math.sin(actor.heading) * toCarY) / d, 0, 1);
    // Waive anchorDev penalty on Press for isPrimaryPresser so no carrier can ever stand uncontested!
    const anchorDev = actor.isPrimaryPresser
      ? 0.0
      : clamp(dist2(carrier.x, carrier.y, actor.anchorX, actor.anchorY) / 15.0, 0, 1);
    const pressUrgencyBonus = actor.isPrimaryPresser ? (carrierSlow ? 1.15 : 0.45) : 0.0;

    candidates.push({
      actionKey: `Press:${carrier.slotIndex}`,
      type: 'Press',
      phase: 'DEFEND',
      targetX: carrier.x,
      targetY: carrier.y,
      targetSlot: carrier.slotIndex,
      skillBonus: pressUrgencyBonus,
      features: [etaNorm, align, anchorDev],
    });
  }

  // 2) Mark (team-assigned opponent threat, clamped by cover leash)
  if (actor.markedOppSlot >= 0) {
    const threat = ctx.allPlayers[actor.markedOppSlot];
    if (threat && threat.team !== team) {
      // Goal-side marking position 1.4m between threat and own goal
      const gx = ownGoalX - threat.x;
      const gy = ownGoalY - threat.y;
      const gd = Math.hypot(gx, gy) || 1;
      let mx = threat.x + (gx / gd) * 1.4;
      let my = threat.y + (gy / gd) * 1.4;
      const [mlx, mly] = toTeamLocal(team, mx, my);
      if (!actor.isCoverOwner || mlx <= coverMaxLx) {
        [mx, my] = fromTeamLocal(team, clamp(mlx, -18.5, 18.5), clamp(mly, -11.0, 11.0));
        const oppThreat = clamp(1.0 - dist2(threat.x, threat.y, ownGoalX, ownGoalY) / 36.0, 0, 1);
        const markDistNorm = clamp(dist2(actor.x, actor.y, mx, my) / 16.0, 0, 1);
        const anchorDev = clamp(dist2(mx, my, actor.anchorX, actor.anchorY) / 15.0, 0, 1);

        candidates.push({
          actionKey: `Mark:${threat.slotIndex}`,
          type: 'Mark',
          phase: 'DEFEND',
          targetX: mx,
          targetY: my,
          targetSlot: threat.slotIndex,
          features: [oppThreat, markDistNorm, anchorDev],
        });
      }
    }
  }

  // 3) InterceptLane (cut top dangerous passing lane from carrier, obeying cover spatial leash!)
  if (carrier) {
    let bestOpp: PlayerRuntime | null = null;
    let bestDanger = -1;
    for (let i = 0; i < oppPlayers.length; i++) {
      const o = oppPlayers[i];
      if (o.phys.isGk || o.slotIndex === carrier.slotIndex) continue;
      const danger = 1.0 - dist2(o.x, o.y, ownGoalX, ownGoalY) / 40.0;
      if (danger > bestDanger) {
        bestDanger = danger;
        bestOpp = o;
      }
    }
    if (bestOpp) {
      const midX = (carrier.x + bestOpp.x) * 0.5;
      const midY = (carrier.y + bestOpp.y) * 0.5;
      const [midLx] = toTeamLocal(team, midX, midY);
      if (!actor.isCoverOwner || midLx <= coverMaxLx) {
        const defEta = estimatePlayerETA(actor, midX, midY, ctx.staminaEnabled, ctx.tick, actor.phys.captureRadius);
        const passD = dist2(carrier.x, carrier.y, midX, midY);
        const estBallT = ballTravelTime(passD, 14.0) ?? 1.5;
        const defAdv = clamp((estBallT - defEta) / 1.5, -1, 1); // positive favors acting defender!
        const laneThreat = clamp(bestDanger, 0, 1);
        const etaNorm = clamp(defEta / 3.0, 0, 1);
        const anchorDev = clamp(dist2(midX, midY, actor.anchorX, actor.anchorY) / 15.0, 0, 1);

        candidates.push({
          actionKey: `InterceptLane:${bestOpp.slotIndex}`,
          type: 'InterceptLane',
          phase: 'DEFEND',
          targetX: midX,
          targetY: midY,
          targetSlot: bestOpp.slotIndex,
          features: [defAdv, laneThreat, etaNorm, anchorDev],
        });
      }
    }
  }

  // 4) CoverDepth (goal-side protective position respecting cover leash)
  const [covLx, covLy] = toTeamLocal(team, actor.anchorX, actor.anchorY);
  const safeLx = Math.min(covLx, coverMaxLx);
  const [covWorldX, covWorldY] = fromTeamLocal(team, clamp(safeLx, -17.5, 16.0), clamp(covLy * 0.85, -9.5, 9.5));
  const goalSideCov = clamp(1.0 - Math.max(0, safeLx - ballLx + 2.0) / 15.0, 0, 1);
  const threatDistNorm = clamp(dist2(ctx.ball.x, ctx.ball.y, ownGoalX, ownGoalY) / 36.0, 0, 1);
  const anchorDev = clamp(dist2(covWorldX, covWorldY, actor.anchorX, actor.anchorY) / 15.0, 0, 1);

  candidates.push({
    actionKey: 'CoverDepth',
    type: 'CoverDepth',
    phase: 'DEFEND',
    targetX: covWorldX,
    targetY: covWorldY,
    features: [goalSideCov, threatDistNorm, anchorDev],
  });

  // 5) RecoverAnchor (reference action: bias = 0, 0 weights)
  const [ancLx, ancLy] = toTeamLocal(team, actor.anchorX, actor.anchorY);
  const recLx = actor.isCoverOwner ? Math.min(ancLx, coverMaxLx) : ancLx;
  const [recX, recY] = fromTeamLocal(team, recLx, ancLy);
  candidates.push({
    actionKey: 'RecoverAnchor',
    type: 'RecoverAnchor',
    phase: 'DEFEND',
    targetX: recX,
    targetY: recY,
    features: [],
  });

  return candidates;
}

function generateGkCandidates(ctx: DecisionContext, isOwner: boolean): CandidateAction[] {
  const gk = ctx.actor;
  const team = gk.team;
  const ownPlayers = ctx.allPlayers.filter((p) => p.team === team && !p.phys.isGk);
  const oppPlayers = ctx.allPlayers.filter((p) => p.team !== team);
  const [ownGoalX, ownGoalY] = fromTeamLocal(team, -PITCH_HALF_L, 0);

  if (!isOwner) {
    // Off-ball GK: PositionBisect (ref: 0 bias, 0 weights) vs RushOut1v1 (1 bias + 3 weights)
    const [bx, by] = computeGkBasePosition(team, ctx.ball.x, ctx.ball.y);
    const candidates: CandidateAction[] = [
      {
        actionKey: 'PositionBisect',
        type: 'PositionBisect',
        phase: 'GK_OFF_BALL',
        targetX: bx,
        targetY: by,
        features: [],
      },
    ];

    const ballDistToGoal = dist2(ctx.ball.x, ctx.ball.y, ownGoalX, ownGoalY);
    if (ballDistToGoal <= 14.0 && ctx.possession.controllingTeam !== team) {
      const gkEta = estimatePlayerETA(gk, ctx.ball.x, ctx.ball.y, ctx.staminaEnabled, ctx.tick, gk.phys.gkHandReach);
      let attEta = 3.0;
      for (let i = 0; i < oppPlayers.length; i++) {
        const e = estimatePlayerETA(oppPlayers[i], ctx.ball.x, ctx.ball.y, ctx.staminaEnabled, ctx.tick, 0.8);
        if (e < attEta) attEta = e;
      }
      const rushMargin = clamp((attEta - gkEta) / 1.5, -1, 1);
      const attackerGoalDist = clamp(ballDistToGoal / 14.0, 0, 1);
      const openAngleThreat = clamp(1.0 - Math.abs(ctx.ball.y) / 10.0, 0, 1);
      candidates.push({
        actionKey: 'RushOut1v1',
        type: 'RushOut1v1',
        phase: 'GK_OFF_BALL',
        targetX: ctx.ball.x,
        targetY: ctx.ball.y,
        features: [rushMargin, attackerGoalDist, openAngleThreat],
      });
    }
    return candidates;
  }

  // On-ball GK (HOLDING): SweepClear (ref: 0 bias, 0 weights), DistributeShort, DistributeLong
  const [clearX, clearY] = fromTeamLocal(team, 4.0, ctx.ball.y >= 0 ? 7.0 : -7.0);
  const candidates: CandidateAction[] = [
    {
      actionKey: 'SweepClear',
      type: 'SweepClear',
      phase: 'GK_ON_BALL',
      targetX: clearX,
      targetY: clearY,
      plannedKickSpeed: gk.phys.kickMax * 0.92,
      features: [],
    },
  ];

  for (let i = 0; i < ownPlayers.length; i++) {
    const mate = ownPlayers[i];
    const d = dist2(ctx.ball.x, ctx.ball.y, mate.x, mate.y);
    const plan = solvePassFeet(ctx.ball.x, ctx.ball.y, mate.x, mate.y, gk.phys.kickMax, 5.2);
    if (!plan) continue;
    const margin = computeTrajectoryInterceptMargin(
      ctx.ball.x,
      ctx.ball.y,
      mate.x,
      mate.y,
      plan.v0,
      oppPlayers,
      ctx.staminaEnabled,
      ctx.tick
    );
    const recSpace = clamp(minOppDistAtPoint(mate.x, mate.y, oppPlayers) / 7.0, 0, 1);
    const [mlX] = toTeamLocal(team, mate.x, mate.y);
    const recProg = clamp((mlX + 18.0) / 36.0, 0, 1);

    const isLong = d >= 14.0;
    candidates.push({
      actionKey: `${isLong ? 'DistributeLong' : 'DistributeShort'}:${mate.slotIndex}`,
      type: isLong ? 'DistributeLong' : 'DistributeShort',
      phase: 'GK_ON_BALL',
      targetX: mate.x,
      targetY: mate.y,
      targetSlot: mate.slotIndex,
      plannedKickSpeed: plan.v0,
      plannedTravelTime: plan.travelTime,
      features: [clamp(margin / 1.5, -1, 1), recSpace, recProg],
    });
  }

  return candidates;
}
