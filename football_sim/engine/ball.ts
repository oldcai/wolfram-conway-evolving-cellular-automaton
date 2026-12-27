/**
 * Unified exact ball kinematics, closed-form trajectory solver,
 * 3-iteration PassLead solver, and kinematic player ETA estimator (SPEC v2.1 Sections 1.4 & 1.8).
 */

import type { BallRuntime, PlayerRuntime } from './types';

export const DT = 1 / 60;
export const PITCH_HALF_L = 20.0;
export const PITCH_HALF_W = 12.0;
export const GOAL_HALF_W = 2.2;
export const GK_BOX_X = 14.5;
export const GK_BOX_HALF_W = 5.0;
export const PLAYER_RADIUS = 0.45;
export const BALL_RADIUS = 0.22;

export const BALL_DRAG = 0.85;  // k (s^-1)
export const BALL_V_MIN = 0.08; // stop snap threshold (m/s)

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function dist2(x1: number, y1: number, x2: number, y2: number): number {
  return Math.hypot(x2 - x1, y2 - y1);
}

export function inPitch(x: number, y: number, margin = 0.25): boolean {
  return Math.abs(x) <= PITCH_HALF_L - margin && Math.abs(y) <= PITCH_HALF_W - margin;
}

export function ballStopTime(v0: number): number {
  if (v0 <= BALL_V_MIN) return 0;
  return Math.log(v0 / BALL_V_MIN) / BALL_DRAG;
}

export function ballStopDist(v0: number): number {
  if (v0 <= BALL_V_MIN) return 0;
  return (v0 - BALL_V_MIN) / BALL_DRAG;
}

export function ballSpeedAtDist(v0: number, d: number): number {
  const v = v0 - BALL_DRAG * d;
  return v <= BALL_V_MIN ? 0 : v;
}

/**
 * Exact closed-form ball travel time to cover distance d at initial speed v0.
 * Returns null if unreachable (never returns Infinity or NaN).
 */
export function ballTravelTime(d: number, v0: number): number | null {
  if (d <= 1e-6) return 0;
  if (v0 <= BALL_V_MIN) return null;
  const maxD = ballStopDist(v0);
  if (d > maxD) return null;
  const ratio = (BALL_DRAG * d) / v0;
  if (ratio >= 1.0 - 1e-9) return null;
  return -Math.log(1.0 - ratio) / BALL_DRAG;
}

/**
 * Exact ball displacement distance after time t seconds given initial speed v0.
 */
export function ballDistAtTime(v0: number, t: number): number {
  if (v0 <= BALL_V_MIN || t <= 0) return 0;
  const h = Math.min(t, ballStopTime(v0));
  return (v0 * (1.0 - Math.exp(-BALL_DRAG * h))) / BALL_DRAG;
}

/**
 * Exact exponential-drag integration for one physics step dt.
 * Matches closed-form ballTravelTime identically.
 */
export function integrateBallStep(ball: BallRuntime, dt = DT): { dx: number; dy: number } {
  const v0 = Math.hypot(ball.vx, ball.vy);
  if (v0 <= BALL_V_MIN) {
    ball.vx = 0;
    ball.vy = 0;
    return { dx: 0, dy: 0 };
  }
  const tStop = ballStopTime(v0);
  const h = Math.min(dt, tStop);
  const factor = (1.0 - Math.exp(-BALL_DRAG * h)) / BALL_DRAG;
  const dx = ball.vx * factor;
  const dy = ball.vy * factor;
  ball.x += dx;
  ball.y += dy;
  if (h >= tStop - 1e-9) {
    ball.vx = 0;
    ball.vy = 0;
  } else {
    const decay = Math.exp(-BALL_DRAG * h);
    ball.vx *= decay;
    ball.vy *= decay;
    if (Math.hypot(ball.vx, ball.vy) < BALL_V_MIN) {
      ball.vx = 0;
      ball.vy = 0;
    }
  }
  return { dx, dy };
}

/**
 * Effective max speed of a player given current stamina state.
 */
export function getPlayerEffectiveSpeed(p: PlayerRuntime, staminaEnabled: boolean): number {
  if (!staminaEnabled) return p.phys.baseSpeed;
  const ratio = clamp(p.energy / p.phys.eMax, 0, 1);
  return p.phys.baseSpeed * (0.65 + 0.35 * Math.sqrt(ratio));
}

/**
 * Shared kinematic ETA estimator (SPEC 1.8): accounts for parallel velocity,
 * acceleration, turn time, and recovery stagger.
 */
export function estimatePlayerETA(
  p: PlayerRuntime,
  targetX: number,
  targetY: number,
  staminaEnabled: boolean,
  currentTick: number,
  captureRadius = p.phys.captureRadius
): number {
  const dx = targetX - p.x;
  const dy = targetY - p.y;
  const rawDist = Math.hypot(dx, dy);
  const d = Math.max(0, rawDist - captureRadius);

  const recoveryTicks = Math.max(
    0,
    p.staggerUntil - currentTick,
    p.stumbleUntil - currentTick,
    p.phys.isGk && p.gkMode === 'RECOVERING' ? p.gkModeUntilTick - currentTick : 0
  );
  const tRecovery = recoveryTicks * DT;

  if (d <= 1e-4) return tRecovery;

  const vMax = Math.max(0.5, getPlayerEffectiveSpeed(p, staminaEnabled));
  const aMax = p.phys.aMax;

  const ux = dx / rawDist;
  const uy = dy / rawDist;
  const vPar = clamp(p.vx * ux + p.vy * uy, 0, vMax);

  const dAccel = (vMax * vMax - vPar * vPar) / (2.0 * aMax);
  let tMove: number;
  if (d <= dAccel) {
    tMove = (Math.sqrt(vPar * vPar + 2.0 * aMax * d) - vPar) / aMax;
  } else {
    tMove = (vMax - vPar) / aMax + (d - dAccel) / vMax;
  }

  // Approximate turn time when desired direction differs from current heading
  const targetAngle = Math.atan2(dy, dx);
  let angDiff = Math.abs(targetAngle - p.heading);
  if (angDiff > Math.PI) angDiff = 2 * Math.PI - angDiff;
  const tTurn = angDiff / Math.max(1.0, p.phys.omegaMax);

  return tRecovery + Math.max(tTurn * 0.5, tMove);
}

/**
 * Samples ball path at <= 0.5m intervals to compute minimum opponent intercept time margin.
 * Positive margin = acting team is safe (opponents arrive AFTER ball).
 */
export function computeTrajectoryInterceptMargin(
  originX: number,
  originY: number,
  targetX: number,
  targetY: number,
  v0: number,
  opponents: readonly PlayerRuntime[],
  staminaEnabled: boolean,
  currentTick: number,
  excludeGk = false
): number {
  if (opponents.length === 0) return 1.5;
  const totalD = dist2(originX, originY, targetX, targetY);
  if (totalD <= 0.25) return 1.5;
  const totalT = ballTravelTime(totalD, v0);
  if (totalT === null) return -1.5;

  const ux = (targetX - originX) / totalD;
  const uy = (targetY - originY) / totalD;
  const steps = Math.max(2, Math.ceil(totalD / 0.5));
  let minMargin = 1.5;

  for (let s = 1; s <= steps; s++) {
    const dSample = (totalD * s) / steps;
    const tBall = ballTravelTime(dSample, v0);
    if (tBall === null) return -1.5;
    const sx = originX + ux * dSample;
    const sy = originY + uy * dSample;

    for (let i = 0; i < opponents.length; i++) {
      const opp = opponents[i];
      if (excludeGk && opp.phys.isGk) continue;
      const eta = estimatePlayerETA(opp, sx, sy, staminaEnabled, currentTick, opp.phys.captureRadius);
      const margin = eta - tBall;
      if (margin < minMargin) minMargin = margin;
    }
  }
  return clamp(minMargin, -1.5, 1.5);
}

export interface PassPlan {
  targetX: number;
  targetY: number;
  v0: number;
  travelTime: number;
  arrivalSpeed: number;
}

/**
 * Fixed 3-iteration PassLead solver (SPEC 4.2) shared identically by evaluation & execution.
 */
export function solvePassLead(
  ballX: number,
  ballY: number,
  receiver: PlayerRuntime,
  estVx: number,
  estVy: number,
  kickerMaxSpeed: number,
  staminaEnabled: boolean,
  currentTick: number,
  desiredArrivalSpeed = 4.5
): PassPlan | null {
  let tx = receiver.x;
  let ty = receiver.y;
  let lastT = 0;
  let lastV0 = 0;

  for (let iter = 0; iter < 3; iter++) {
    const d = dist2(ballX, ballY, tx, ty);
    if (d < 1.0) return null;
    const v0 = Math.min(kickerMaxSpeed, desiredArrivalSpeed + BALL_DRAG * d);
    const t = ballTravelTime(d, v0);
    if (t === null || t > 2.0) return null;
    tx = receiver.x + estVx * t;
    ty = receiver.y + estVy * t;
    lastT = t;
    lastV0 = v0;
  }

  if (!inPitch(tx, ty, 0.5)) return null;
  const finalD = dist2(ballX, ballY, tx, ty);
  const finalV0 = Math.min(kickerMaxSpeed, desiredArrivalSpeed + BALL_DRAG * finalD);
  const finalT = ballTravelTime(finalD, finalV0);
  if (finalT === null || finalT > 2.0) return null;

  const predX = receiver.x + estVx * finalT;
  const predY = receiver.y + estVy * finalT;
  if (dist2(tx, ty, predX, predY) > 0.5) return null;

  const arrSpeed = ballSpeedAtDist(finalV0, finalD);
  if (arrSpeed < 1.5) return null;

  const recEta = estimatePlayerETA(receiver, tx, ty, staminaEnabled, currentTick, receiver.phys.captureRadius + 0.25);
  if (recEta > finalT + 0.25) return null;

  void lastT;
  void lastV0;
  return {
    targetX: tx,
    targetY: ty,
    v0: finalV0,
    travelTime: finalT,
    arrivalSpeed: arrSpeed,
  };
}

/**
 * Feet pass planner using the exact same ball speed / reachability physics.
 */
export function solvePassFeet(
  ballX: number,
  ballY: number,
  targetX: number,
  targetY: number,
  kickerMaxSpeed: number,
  desiredArrivalSpeed = 4.5
): PassPlan | null {
  const d = dist2(ballX, ballY, targetX, targetY);
  if (d < 0.8) return null;
  const v0 = Math.min(kickerMaxSpeed, desiredArrivalSpeed + BALL_DRAG * d);
  const t = ballTravelTime(d, v0);
  if (t === null || t > 2.2) return null;
  const arrSpeed = ballSpeedAtDist(v0, d);
  if (arrSpeed < 1.2) return null;
  return {
    targetX,
    targetY,
    v0,
    travelTime: t,
    arrivalSpeed: arrSpeed,
  };
}

/**
 * Checks if a shot toward target (tx, ty) is physically reachable with >= 2.0 m/s arrival speed.
 */
export function solveShot(
  ballX: number,
  ballY: number,
  targetX: number,
  targetY: number,
  kickerMaxSpeed: number,
  powerRatio = 0.96
): PassPlan | null {
  const d = dist2(ballX, ballY, targetX, targetY);
  if (d > 22.0 || d < 0.5) return null;
  const v0 = kickerMaxSpeed * clamp(powerRatio, 0.5, 1.0);
  const arrSpeed = ballSpeedAtDist(v0, d);
  if (arrSpeed < 2.0) return null;
  const t = ballTravelTime(d, v0);
  if (t === null) return null;
  return {
    targetX,
    targetY,
    v0,
    travelTime: t,
    arrivalSpeed: arrSpeed,
  };
}
