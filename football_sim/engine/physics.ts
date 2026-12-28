/**
 * 60Hz deterministic football physics engine (SPEC v2.1 Sections 1 & 2):
 * - Unified Outfield & GK physics profile derivation
 * - Vector acceleration & heading kinematics + braking + optional stamina ODE
 * - Continuous earliest-TOI ball/contact/goal/boundary resolution
 * - 2D Gaussian first-touch reception & physical tackle duels
 * - Explicit 6-mode GK state machine w/ 4-second max hold
 * - Deterministic Restart state machine (LIVE -> DEAD -> PLACE -> RESTART_KICK -> LIVE)
 */

import {
  BALL_DRAG,
  BALL_RADIUS,
  BALL_V_MIN,
  DT,
  GK_BOX_HALF_W,
  GK_BOX_X,
  GOAL_HALF_W,
  PITCH_HALF_L,
  PITCH_HALF_W,
  PLAYER_RADIUS,
  ballStopDist,
  ballTravelTime,
  clamp,
  computeTrajectoryInterceptMargin,
  dist2,
  getPlayerEffectiveSpeed,
  integrateBallStep,
  solvePassFeet,
  solvePassLead,
} from './ball';
import { RandomEventType, hashToGaussian, hashToGaussian2D, hashToUnitFloat } from './prng';
import {
  type BallRuntime,
  type DerivedPhysicsProfile,
  type DirectControlOutput,
  type MatchState,
  type Player,
  type PlayerRuntime,
  type TeamId,
  getPairChem,
} from './types';

export function statHat(val: number): number {
  return clamp((val - 20) / 75, 0, 1);
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export function attackDir(team: TeamId): 1 | -1 {
  return team === 'HOME' ? 1 : -1;
}

/** 180-degree rotated team-local coordinates (+X always attacks opponent goal). */
export function toTeamLocal(team: TeamId, x: number, y: number): [number, number] {
  const d = attackDir(team);
  return [d * x, d * y];
}

export function fromTeamLocal(team: TeamId, lx: number, ly: number): [number, number] {
  const d = attackDir(team);
  return [d * lx, d * ly];
}

export function isInOwnPenaltyBox(team: TeamId, x: number, y: number): boolean {
  const [lx, ly] = toTeamLocal(team, x, y);
  return lx <= -GK_BOX_X && Math.abs(ly) <= GK_BOX_HALF_W;
}

/**
 * Single-point physics mapping for both Outfield & GK players (SPEC 1.6, 1.7, 2.1).
 */
export function derivePhysicsProfile(player: Player): DerivedPhysicsProfile {
  if (player.position === 'OUTFIELD') {
    const s = player.stats;
    const paceHat = statHat(s.pace);
    const stamHat = statHat(s.stamina);
    const agilHat = statHat(s.agility);
    const ctrlHat = statHat(s.control);
    const powHat = statHat(s.power);
    const accHat = statHat(s.accuracy);
    return {
      baseSpeed: 4.4 + 3.0 * paceHat,
      aMax: 7.0 + 11.0 * agilHat,
      omegaMax: 3.2 + 5.8 * agilHat,
      dribbleMul: 0.78 + 0.14 * ctrlHat,
      captureRadius: 0.72 + 0.33 * ctrlHat,
      controlHat: ctrlHat,
      agilityHat: agilHat,
      powerHat: powHat,
      accuracyHat: accHat,
      staminaHat: stamHat,
      kickMax: 11.0 + 13.0 * powHat,
      kickScatterBase: 0.025 + 0.145 * (1 - accHat),
      eMax: 60.0 + 80.0 * stamHat,
      staminaRecoveryRate: 2.6 + 1.4 * stamHat,
      cooldownScale: 1.0 - 0.35 * stamHat,
      isGk: false,
      gkReflexDelay: 0.2,
      gkHandReach: 0,
      gkPosNoise: 0,
      gkPhysicalHat: powHat,
    };
  } else {
    const s = player.stats;
    const refHat = statHat(s.reflex);
    const posHat = statHat(s.positioning);
    const rushHat = statHat(s.rush);
    const distHat = statHat(s.distribution);
    const physHat = statHat(s.physical);
    const stamHat = statHat(s.stamina);
    return {
      baseSpeed: 4.6 + 2.8 * rushHat,
      aMax: 7.0 + 11.0 * refHat,
      omegaMax: 3.2 + 5.8 * refHat,
      dribbleMul: 0.80 + 0.10 * distHat,
      captureRadius: 0.72 + 0.33 * distHat,
      controlHat: distHat,
      agilityHat: refHat,
      powerHat: physHat,
      accuracyHat: distHat,
      staminaHat: stamHat,
      kickMax: 12.0 + 12.0 * distHat,
      kickScatterBase: 0.03 + 0.13 * (1 - distHat),
      eMax: 60.0 + 80.0 * stamHat,
      staminaRecoveryRate: 2.6 + 1.4 * stamHat,
      cooldownScale: 1.0 - 0.35 * stamHat,
      isGk: true,
      gkReflexDelay: 0.24 - 0.16 * refHat,
      gkHandReach: 0.54 + 0.24 * posHat,
      gkPosNoise: 0.45 - 0.38 * posHat,
      gkPhysicalHat: physHat,
    };
  }
}

export function scaleCooldownTicks(baseTicks: number, p: PlayerRuntime, staminaEnabled: boolean): number {
  if (staminaEnabled) return baseTicks;
  return Math.max(4, Math.round(baseTicks * p.phys.cooldownScale));
}

export function computeCarrierPressure(actor: PlayerRuntime, allPlayers: readonly PlayerRuntime[]): number {
  let minD = 999;
  for (let i = 0; i < allPlayers.length; i++) {
    const o = allPlayers[i];
    if (o.team === actor.team) continue;
    const d = dist2(actor.x, actor.y, o.x, o.y);
    if (d < minD) minD = d;
  }
  return clamp(1.0 - minD / 5.0, 0, 1);
}

/**
 * Integrates one 60Hz movement tick for a player with vector acceleration clamping,
 * heading turn rate, braking, optional stamina recovery hysteresis, and pitch bounds.
 */
export function stepPlayerMovement(
  p: PlayerRuntime,
  desiredWorldVx: number,
  desiredWorldVy: number,
  isCarryingBall: boolean,
  isEmergency: boolean,
  staminaEnabled: boolean,
  currentTick: number,
  wantShield: boolean
): number {
  // Manage ShieldBall duration (max 48 ticks) & cooldown (30 ticks)
  if (wantShield && isCarryingBall && currentTick >= p.shieldCooldownUntil) {
    if (!p.shieldActive) {
      p.shieldActive = true;
      p.shieldStartTick = currentTick;
    } else if (currentTick - p.shieldStartTick >= 48) {
      p.shieldActive = false;
      p.shieldCooldownUntil = currentTick + scaleCooldownTicks(30, p, staminaEnabled);
    }
  } else {
    if (p.shieldActive) {
      p.shieldActive = false;
      p.shieldCooldownUntil = currentTick + scaleCooldownTicks(18, p, staminaEnabled);
    }
  }

  // Anti-zero-absorption recovery hysteresis when stamina is enabled (SPEC 2.2)
  if (staminaEnabled) {
    const eRatio = p.energy / p.phys.eMax;
    if (eRatio < 0.15) p.inLowEnergyRecovery = true;
    else if (eRatio > 0.30) p.inLowEnergyRecovery = false;
  } else {
    p.inLowEnergyRecovery = false;
  }

  let vMax = getPlayerEffectiveSpeed(p, staminaEnabled);
  if (isCarryingBall) vMax *= p.phys.dribbleMul;
  if (isCarryingBall && currentTick < p.dribbleBurstUntil) vMax *= 1.12;
  if (p.shieldActive) vMax *= 0.35;
  if (currentTick < p.staggerUntil) vMax *= 0.45;
  if (currentTick < p.stumbleUntil) vMax *= 0.40;
  if (currentTick < p.wrongFootedUntil) vMax *= 0.45;
  if (p.phys.isGk && p.gkMode === 'DIVING') vMax = Math.min(5.6, Math.max(vMax, 5.2));
  if (p.phys.isGk && p.gkMode === 'RECOVERING') vMax *= 0.35;
  if (p.inLowEnergyRecovery && ((!isCarryingBall && (!isEmergency || p.energy / p.phys.eMax < 0.04)) || p.energy / p.phys.eMax < 0.015)) {
    // Active primary presser closing down a corner/nearby carrier keeps enough legs to avoid standoff freeze
    const floorMul = p.isPrimaryPresser && isEmergency ? 0.62 : 0.35;
    vMax = Math.min(vMax, p.phys.baseSpeed * floorMul);
  }

  let desSpeed = Math.hypot(desiredWorldVx, desiredWorldVy);
  let tvx = desiredWorldVx;
  let tvy = desiredWorldVy;
  if (desSpeed > vMax && desSpeed > 1e-6) {
    const scale = vMax / desSpeed;
    tvx *= scale;
    tvy *= scale;
    desSpeed = vMax;
  }

  // True vector acceleration limit: ||dv|| <= aMax * DT (SPEC P1-08)
  const dvx = tvx - p.vx;
  const dvy = tvy - p.vy;
  const dvMag = Math.hypot(dvx, dvy);
  const maxDv = p.phys.aMax * DT;
  if (dvMag > maxDv && dvMag > 1e-6) {
    const s = maxDv / dvMag;
    p.vx += dvx * s;
    p.vy += dvy * s;
  } else {
    p.vx = tvx;
    p.vy = tvy;
  }

  // Clamp total speed after acceleration
  const curSpeed = Math.hypot(p.vx, p.vy);
  if (curSpeed > vMax && curSpeed > 1e-6) {
    const s = vMax / curSpeed;
    p.vx *= s;
    p.vy *= s;
  }

  // Heading update (stationary players can pivot in place toward desired direction)
  const aimVx = desSpeed > 0.15 ? tvx : p.vx;
  const aimVy = desSpeed > 0.15 ? tvy : p.vy;
  if (Math.hypot(aimVx, aimVy) > 0.1) {
    const targetHeading = Math.atan2(aimVy, aimVx);
    let diff = targetHeading - p.heading;
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    const maxTurn = p.phys.omegaMax * DT * (currentTick < p.wrongFootedUntil ? 0.45 : 1.0);
    p.heading += clamp(diff, -maxTurn, maxTurn);
    while (p.heading > Math.PI) p.heading -= 2 * Math.PI;
    while (p.heading < -Math.PI) p.heading += 2 * Math.PI;
  }

  const oldX = p.x;
  const oldY = p.y;
  p.x = clamp(p.x + p.vx * DT, -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
  p.y = clamp(p.y + p.vy * DT, -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);

  // Actual achieved active speed (wall-push produces 0 achieved speed!)
  const achievedSpeed = dist2(oldX, oldY, p.x, p.y) / DT;
  if (Math.abs(p.x) >= PITCH_HALF_L - PLAYER_RADIUS - 1e-4 && Math.sign(p.vx) === Math.sign(p.x)) p.vx = 0;
  if (Math.abs(p.y) >= PITCH_HALF_W - PLAYER_RADIUS - 1e-4 && Math.sign(p.vy) === Math.sign(p.y)) p.vy = 0;

  return achievedSpeed;
}

/**
 * Helper to move smoothly toward a world target with braking curve sqrt(2 * a * d).
 */
export function computeSeekVelocity(
  p: PlayerRuntime,
  targetX: number,
  targetY: number,
  desiredSpeedRatio: number,
  staminaEnabled: boolean
): [number, number] {
  const dx = targetX - p.x;
  const dy = targetY - p.y;
  const d = Math.hypot(dx, dy);
  if (d < 0.08) return [0, 0];
  const vMax = getPlayerEffectiveSpeed(p, staminaEnabled) * clamp(desiredSpeedRatio, 0, 1);
  const vBrake = Math.sqrt(2.0 * p.phys.aMax * d);
  const speed = Math.min(vMax, vBrake);
  return [(dx / d) * speed, (dy / d) * speed];
}

/**
 * Updates physical stamina ODE & match-long recoverable cap erosion (SPEC Section 2.2).
 * Only called when MatchConfig.stamina.enabled === true.
 */
export function updatePlayerStamina(
  p: PlayerRuntime,
  achievedActiveSpeed: number,
  capErosionEnabled: boolean
): void {
  const u = clamp(achievedActiveSpeed / p.phys.baseSpeed, 0, 1);
  const r = p.phys.staminaRecoveryRate;
  const u2 = u * u;
  const dE = r * (1 - u) * (1 - u) - 2.2 * u2 - 8.5 * u2 * u2;

  if (capErosionEnabled) {
    const eff = clamp((u - 0.35) / 0.65, 0, 1);
    const dCap = -0.010 * p.phys.eMax * eff * eff;
    p.energyCap = Math.max(0.45 * p.phys.eMax, p.energyCap + dCap * DT);
  }
  p.energy = clamp(p.energy + dE * DT, 0, p.energyCap);

  if (p.energy <= 0.01) {
    p.zeroEnergyStreakTicks++;
    if (p.zeroEnergyStreakTicks > p.maxZeroEnergyStreakTicks) {
      p.maxZeroEnergyStreakTicks = p.zeroEnergyStreakTicks;
    }
  } else {
    p.zeroEnergyStreakTicks = 0;
  }
}

export function applyHalftimeStaminaRecovery(players: readonly PlayerRuntime[], staminaEnabled: boolean): void {
  if (!staminaEnabled) return;
  for (let i = 0; i < players.length; i++) {
    const p = players[i];
    // SPEC P0-10: update cap FIRST, then restore & clamp E
    p.energyCap = Math.min(p.phys.eMax, p.energyCap + 0.05 * p.phys.eMax);
    p.energy = Math.min(p.energyCap, p.energy + 0.18 * p.phys.eMax);
    p.inLowEnergyRecovery = false;
  }
}

/**
 * Soft circle-circle separation (2-3 passes, deterministic ID tie-break for zero distance).
 */
export function resolveSoftPlayerCollisions(players: readonly PlayerRuntime[]): void {
  const minSep = PLAYER_RADIUS * 2.0;
  const n = players.length;
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i < n; i++) {
      const a = players[i];
      for (let j = i + 1; j < n; j++) {
        const b = players[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d = Math.hypot(dx, dy);
        if (d < minSep) {
          if (d < 1e-5) {
            const ang = ((a.slotIndex * 7 + b.slotIndex * 13) % 16) * (Math.PI / 8);
            dx = Math.cos(ang);
            dy = Math.sin(ang);
            d = 1.0;
          }
          const push = (minSep - d) * 0.5;
          const nx = dx / d;
          const ny = dy / d;
          // Don't let collisions push a GK into their own goal
          const wa = a.phys.isGk ? 0.25 : 0.5;
          const wb = b.phys.isGk ? 0.25 : 0.5;
          const sumW = wa + wb;
          a.x = clamp(a.x - nx * push * (2 * wa / sumW), -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
          a.y = clamp(a.y - ny * push * (2 * wa / sumW), -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
          b.x = clamp(b.x + nx * push * (2 * wb / sumW), -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
          b.y = clamp(b.y + ny * push * (2 * wb / sumW), -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
        }
      }
    }
  }
}

/**
 * Executes a kick/pass/shot through unified accuracy scatter & CRN PRNG (SPEC 1.4).
 */
export function executeKick(
  state: MatchState,
  kicker: PlayerRuntime,
  targetX: number,
  targetY: number,
  plannedSpeed: number,
  intendedReceiverSlot: number | null,
  isShot: boolean,
  isPass: boolean
): void {
  const dx = targetX - state.ball.x;
  const dy = targetY - state.ball.y;
  const d = Math.hypot(dx, dy);
  const baseAngle = d > 1e-5 ? Math.atan2(dy, dx) : kicker.heading;

  const pressure = computeCarrierPressure(kicker, state.players);
  const fatigueFactor = state.config.stamina.enabled
    ? 1.0 + 0.45 * (1.0 - clamp(kicker.energy / kicker.phys.eMax, 0, 1))
    : 1.0;
  const sigmaTheta = kicker.phys.kickScatterBase * (1.0 + 0.55 * pressure) * fatigueFactor;

  let zGauss = hashToGaussian({
    matchSeed: state.seed,
    tick: state.tick,
    actorSlot: kicker.slotIndex,
    targetSlot: intendedReceiverSlot ?? 255,
    eventType: RandomEventType.KICK_SCATTER,
    drawIndex: 0,
  }, 2.5);
  if (state.config.mirrorLateral) zGauss = -zGauss;

  const finalAngle = baseAngle + zGauss * sigmaTheta;
  const speed = clamp(plannedSpeed, 1.5, kicker.phys.kickMax);

  state.ball.vx = Math.cos(finalAngle) * speed;
  state.ball.vy = Math.sin(finalAngle) * speed;
  kicker.heading = finalAngle;
  kicker.shieldActive = false;

  // Update possession state (preserve distinct previous touching player for accurate assist attribution!)
  const pos = state.possession;
  if (pos.lastTouchPlayerId !== null && pos.lastTouchPlayerId !== kicker.player.id) {
    pos.prevTouchPlayerId = pos.lastTouchPlayerId;
    pos.prevTouchTeam = pos.lastTouchTeam;
    pos.prevTouchTick = state.tick;
  }
  pos.lastTouchTeam = kicker.team;
  pos.lastTouchPlayerId = kicker.player.id;
  pos.ownerId = null;
  pos.flightId++;
  pos.kickLockPlayerId = kicker.player.id;
  pos.kickLockUntilTick = state.tick + 13;

  if (isPass) {
    kicker.passesAttempted++;
    pos.phase = 'IN_FLIGHT';
    pos.controllingTeam = kicker.team;
    pos.intendedReceiverId =
      intendedReceiverSlot !== null ? (state.players[intendedReceiverSlot]?.player.id ?? null) : null;
    state.events.push({
      tick: state.tick,
      activeTick: state.activeTick,
      type: 'PASS',
      team: kicker.team,
      actorId: kicker.player.id,
      targetId: pos.intendedReceiverId ?? undefined,
    });
  } else {
    pos.phase = isShot ? 'IN_FLIGHT' : 'LOOSE';
    pos.controllingTeam = isShot ? kicker.team : null;
    pos.intendedReceiverId = null;
  }

  if (isShot) {
    kicker.shots++;
    // Check if shot trajectory intersects opponent goal mouth
    const oppGoalX = kicker.team === 'HOME' ? PITCH_HALF_L : -PITCH_HALF_L;
    const vx = state.ball.vx;
    if ((oppGoalX - state.ball.x) * vx > 0) {
      const tLine = (oppGoalX - state.ball.x) / vx;
      const yAtGoal = state.ball.y + state.ball.vy * tLine;
      const distToGoal = Math.hypot(oppGoalX - state.ball.x, yAtGoal - state.ball.y);
      if (Math.abs(yAtGoal) <= GOAL_HALF_W && distToGoal <= ballStopDist(speed)) {
        kicker.shotsOnTarget++;
      }
    }
    state.events.push({
      tick: state.tick,
      activeTick: state.activeTick,
      type: 'SHOT',
      team: kicker.team,
      actorId: kicker.player.id,
    });
  }

  if (kicker.phys.isGk && kicker.gkMode === 'HOLDING') {
    kicker.gkMode = 'POSITION';
  }
}

/**
 * Checks whether a free ball is heading toward a GK's own goal within (0, 1.2s] (SPEC 1.7).
 */
export function detectIncomingOwnGoalShot(
  gk: PlayerRuntime,
  ball: BallRuntime
): { interceptX: number; interceptY: number; crossTime: number } | null {
  const speed = Math.hypot(ball.vx, ball.vy);
  if (speed < 2.2) return null;
  const ownGoalX = gk.team === 'HOME' ? -PITCH_HALF_L : PITCH_HALF_L;
  const dx = ownGoalX - ball.x;
  // Must be moving toward own goal
  if (dx * ball.vx <= 0) return null;

  const ux = ball.vx / speed;
  const uy = ball.vy / speed;
  if (Math.abs(ux) < 0.05) return null;

  const dToGoalLine = dx / ux;
  if (dToGoalLine <= 0) return null;
  const crossTime = ballTravelTime(dToGoalLine, speed);
  if (crossTime === null || crossTime <= 0 || crossTime > 1.2) return null;

  const crossY = ball.y + uy * dToGoalLine;
  if (Math.abs(crossY) > GOAL_HALF_W + BALL_RADIUS) return null;

  // Intercept slightly in front of own goal line at GK's x plane
  const interceptX = clamp(gk.x, -PITCH_HALF_L + 0.6, PITCH_HALF_L - 0.6);
  const dToGkPlane = Math.max(0.1, (interceptX - ball.x) / ux);
  const interceptY = clamp(ball.y + uy * dToGkPlane, -GOAL_HALF_W - 0.5, GOAL_HALF_W + 0.5);
  return { interceptX, interceptY, crossTime };
}

/**
 * Advances the explicit 6-mode GK state machine (SPEC 1.7).
 */
export function updateGkStateMachine(state: MatchState, gk: PlayerRuntime): void {
  const pos = state.possession;
  const isOwner = pos.ownerId === gk.player.id;

  if (isOwner) {
    if (gk.gkMode !== 'HOLDING') {
      gk.gkMode = 'HOLDING';
      gk.gkHoldStartTick = state.tick;
    }
    return;
  } else if (gk.gkMode === 'HOLDING') {
    gk.gkMode = 'POSITION';
  }

  if (gk.gkMode === 'RECOVERING') {
    if (state.tick >= gk.gkModeUntilTick) gk.gkMode = 'POSITION';
    return;
  }

  if (gk.gkMode === 'REACTING') {
    if (state.tick >= gk.gkModeUntilTick) {
      gk.gkMode = 'DIVING';
      gk.gkModeUntilTick = state.tick + 27; // max 0.45s dive
    }
    return;
  }

  if (gk.gkMode === 'DIVING') {
    if (state.tick >= gk.gkModeUntilTick) {
      gk.gkMode = 'RECOVERING';
      gk.gkModeUntilTick = state.tick + scaleCooldownTicks(24, gk, state.config.stamina.enabled);
    }
    return;
  }

  // POSITION or RUSH: check reactive save trigger once per flightId
  if (
    (pos.phase === 'IN_FLIGHT' || pos.phase === 'LOOSE') &&
    pos.flightId !== gk.gkLastReactedFlightId
  ) {
    const threat = detectIncomingOwnGoalShot(gk, state.ball);
    if (threat) {
      gk.gkLastReactedFlightId = pos.flightId;
      gk.gkDiveTargetX = threat.interceptX;
      gk.gkDiveTargetY = threat.interceptY;
      const reactionTicks = Math.max(2, Math.ceil(60 * gk.phys.gkReflexDelay));
      gk.gkMode = 'REACTING';
      gk.gkModeUntilTick = state.tick + reactionTicks;
    }
  }
}

/**
 * Computes earliest time t in [0, 1] along segment P0->P1 where it comes within radius R of point C.
 */
function segmentPointContactT(
  x0: number, y0: number, x1: number, y1: number,
  cx: number, cy: number, radius: number
): number | null {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const fx = x0 - cx;
  const fy = y0 - cy;
  const r2 = radius * radius;
  const c0 = fx * fx + fy * fy - r2;
  if (c0 <= 0) return 0; // already inside contact radius

  const a = dx * dx + dy * dy;
  if (a < 1e-10) return null;
  const b = 2 * (fx * dx + fy * dy);
  const disc = b * b - 4 * a * c0;
  if (disc < 0) return null;
  const sqrtD = Math.sqrt(disc);
  const t1 = (-b - sqrtD) / (2 * a);
  if (t1 >= 0 && t1 <= 1) return t1;
  return null;
}

/**
 * Triggers a deterministic restart (SPEC 1.2: LIVE -> DEAD -> PLACE -> RESTART_KICK -> LIVE).
 */
export function triggerRestart(
  state: MatchState,
  type: 'KICKOFF' | 'KICKIN' | 'CORNER' | 'GOALKICK',
  team: TeamId,
  spotX: number,
  spotY: number,
  deadTicks = 12
): void {
  state.ball.vx = 0;
  state.ball.vy = 0;
  state.ball.x = clamp(spotX, -PITCH_HALF_L + 0.25, PITCH_HALF_L - 0.25);
  state.ball.y = clamp(spotY, -PITCH_HALF_W + 0.25, PITCH_HALF_W - 0.25);

  state.possession.phase = 'DEAD';
  state.possession.ownerId = null;
  state.possession.controllingTeam = team;
  state.possession.intendedReceiverId = null;

  // Choose restart taker deterministically (GK for goal kick, else nearest outfielder of restarting team)
  let takerSlot = team === 'HOME' ? 1 : 6;
  if (type === 'GOALKICK') {
    takerSlot = team === 'HOME' ? 0 : 5;
  } else {
    let bestD = 1e9;
    for (let i = 0; i < state.players.length; i++) {
      const p = state.players[i];
      if (p.team !== team || p.phys.isGk) continue;
      const d = dist2(p.x, p.y, spotX, spotY);
      if (d < bestD) {
        bestD = d;
        takerSlot = p.slotIndex;
      }
    }
  }

  state.restart = {
    phase: 'DEAD',
    type,
    team,
    spotX: state.ball.x,
    spotY: state.ball.y,
    takerSlot,
    untilTick: state.tick + deadTicks,
  };

  for (let i = 0; i < state.players.length; i++) {
    state.players[i].pendingPass = null;
    state.players[i].commitment = null;
    state.players[i].shieldActive = false;
    state.players[i].wallPassState = null;
    state.players[i].carrierHoldTicks = 0;
    state.players[i].carrierStallTicks = 0;
  }
}

/**
 * Places players cleanly for restart (3m defender pushback + in-pitch clamping + fallback template).
 */
export function placePlayersForRestart(state: MatchState): void {
  const rs = state.restart;
  const team = rs.team ?? 'HOME';
  const bx = rs.spotX;
  const by = rs.spotY;
  state.ball.x = bx;
  state.ball.y = by;
  state.ball.vx = 0;
  state.ball.vy = 0;

  if (rs.type === 'KICKOFF') {
    // Clean kickoff formation reset
    for (let i = 0; i < state.players.length; i++) {
      const p = state.players[i];
      p.vx = 0;
      p.vy = 0;
      p.gkMode = 'POSITION';
      const [lx, ly] = toTeamLocal(p.team, p.anchorX, p.anchorY);
      const kickLx = p.phys.isGk ? -18.5 : Math.min(-1.5, lx * 0.65 - 2.0);
      const [wx, wy] = fromTeamLocal(p.team, kickLx, ly * 0.8);
      p.x = clamp(wx, -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
      p.y = clamp(wy, -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
      p.heading = p.team === 'HOME' ? 0 : Math.PI;
    }
    const taker = state.players[rs.takerSlot];
    if (taker) {
      taker.x = team === 'HOME' ? -0.6 : 0.6;
      taker.y = 0;
      taker.heading = team === 'HOME' ? 0 : Math.PI;
    }
  } else {
    // Place taker right behind ball facing inward
    const taker = state.players[rs.takerSlot];
    const inwardX = clamp(-bx * 0.15, -1, 1);
    const inwardY = clamp(-by * 0.15, -1, 1);
    const inNorm = Math.hypot(inwardX, inwardY) || 1;
    if (taker) {
      taker.x = clamp(bx - (inwardX / inNorm) * 0.55, -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
      taker.y = clamp(by - (inwardY / inNorm) * 0.55, -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
      taker.vx = 0;
      taker.vy = 0;
      taker.heading = Math.atan2(inwardY, inwardX);
    }

    // Push opposing defenders >= 3.0m away from ball
    for (let i = 0; i < state.players.length; i++) {
      const p = state.players[i];
      p.vx = 0;
      p.vy = 0;
      if (p.slotIndex === rs.takerSlot) continue;
      if (p.team !== team) {
        const d = dist2(p.x, p.y, bx, by);
        if (d < 3.2) {
          let ux = d > 1e-4 ? (p.x - bx) / d : (p.team === 'HOME' ? -1 : 1);
          let uy = d > 1e-4 ? (p.y - by) / d : (p.slotIndex % 2 === 0 ? 0.5 : -0.5);
          const un = Math.hypot(ux, uy) || 1;
          ux /= un;
          uy /= un;
          p.x = clamp(bx + ux * 3.4, -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
          p.y = clamp(by + uy * 3.4, -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
          // Fallback if corner clamped too close
          if (dist2(p.x, p.y, bx, by) < 3.0) {
            p.x = clamp(bx + (bx > 0 ? -3.6 : 3.6), -(PITCH_HALF_L - PLAYER_RADIUS), PITCH_HALF_L - PLAYER_RADIUS);
            p.y = clamp(by + (by > 0 ? -2.2 : 2.2), -(PITCH_HALF_W - PLAYER_RADIUS), PITCH_HALF_W - PLAYER_RADIUS);
          }
        }
      }
    }
    resolveSoftPlayerCollisions(state.players);
  }
}

/**
 * Executes an inward-directed legal restart pass/kick into LIVE play.
 */
export function executeRestartKick(state: MatchState): void {
  const rs = state.restart;
  const taker = state.players[rs.takerSlot];
  if (!taker) {
    state.restart.phase = 'LIVE';
    state.possession.phase = 'LOOSE';
    return;
  }

  // Pick safest open teammate inside pitch
  let bestTeammate: PlayerRuntime | null = null;
  let bestScore = -1e9;
  for (let i = 0; i < state.players.length; i++) {
    const mate = state.players[i];
    if (mate.team !== taker.team || mate.slotIndex === taker.slotIndex) continue;
    if (rs.type !== 'GOALKICK' && mate.phys.isGk) continue;
    const d = dist2(taker.x, taker.y, mate.x, mate.y);
    if (d < 1.5 || d > ballStopDist(taker.phys.kickMax) - 1.0) continue;
    // Nearest opponent to mate
    let oppD = 20;
    for (let j = 0; j < state.players.length; j++) {
      const o = state.players[j];
      if (o.team !== taker.team) oppD = Math.min(oppD, dist2(mate.x, mate.y, o.x, o.y));
    }
    const sc = oppD * 1.5 - Math.abs(d - 8.0) * 0.2;
    if (sc > bestScore) {
      bestScore = sc;
      bestTeammate = mate;
    }
  }

  state.restart.phase = 'LIVE';
  state.events.push({
    tick: state.tick,
    activeTick: state.activeTick,
    type: 'RESTART',
    team: taker.team,
    actorId: taker.player.id,
    detail: rs.type ?? 'RESTART',
  });

  if (bestTeammate) {
    const d = dist2(state.ball.x, state.ball.y, bestTeammate.x, bestTeammate.y);
    const v0 = Math.min(taker.phys.kickMax, 5.0 + BALL_DRAG * d);
    executeKick(state, taker, bestTeammate.x, bestTeammate.y, v0, bestTeammate.slotIndex, false, true);
  } else {
    // Fallback inward tap toward pitch center
    const tx = clamp(state.ball.x * 0.5, -14, 14);
    const ty = clamp(state.ball.y * 0.5, -8, 8);
    executeKick(state, taker, tx, ty, 7.5, null, false, false);
  }
}

/**
 * Resolves ball movement, continuous earliest-TOI player/GK contacts, boundaries/goals,
 * 2D first-touch reception, and physical tackle duels for one 60Hz tick.
 */
export function stepBallAndPhysicsEvents(state: MatchState): void {
  const pos = state.possession;
  const ball = state.ball;

  // 1) Controlled ball follows owner's front carry offset & check tackle duels
  if (pos.phase === 'CONTROLLED' && pos.ownerId !== null) {
    const carrier = state.players.find((p) => p.player.id === pos.ownerId);
    if (!carrier) {
      pos.phase = 'LOOSE';
      pos.ownerId = null;
    } else {
      const carryOffset = 0.58;
      ball.x = clamp(carrier.x + Math.cos(carrier.heading) * carryOffset, -(PITCH_HALF_L - 0.15), PITCH_HALF_L - 0.15);
      ball.y = clamp(carrier.y + Math.sin(carrier.heading) * carryOffset, -(PITCH_HALF_W - 0.15), PITCH_HALF_W - 0.15);
      ball.vx = carrier.vx;
      ball.vy = carrier.vy;

      // Track corner dwell telemetry (active on-ball within 2.0m of any pitch corner)
      const nearCorner =
        (PITCH_HALF_L - Math.abs(carrier.x) <= 2.0) &&
        (PITCH_HALF_W - Math.abs(carrier.y) <= 2.0);
      if (nearCorner) carrier.cornerDwellTicks++;

      // Physical tackle duel (max 1 duel per carrier per tick, GK holding in box is protected)
      const gkBoxProtected = carrier.phys.isGk && carrier.gkMode === 'HOLDING' && isInOwnPenaltyBox(carrier.team, carrier.x, carrier.y);
      if (!gkBoxProtected && state.tick >= carrier.newOwnerProtectUntil) {
        let bestChallenger: PlayerRuntime | null = null;
        let bestDist = 1.15;
        for (let i = 0; i < state.players.length; i++) {
          const def = state.players[i];
          if (def.team === carrier.team) continue;
          if (state.tick < def.tackleCooldownUntil || state.tick < def.staggerUntil || state.tick < def.wrongFootedUntil) continue;
          const d = dist2(def.x, def.y, carrier.x, carrier.y);
          if (d >= bestDist) continue;
          // Must face toward ball within 75 degrees
          const toBallAng = Math.atan2(ball.y - def.y, ball.x - def.x);
          let diff = Math.abs(toBallAng - def.heading);
          if (diff > Math.PI) diff = 2 * Math.PI - diff;
          if (diff <= (75 * Math.PI) / 180) {
            bestDist = d;
            bestChallenger = def;
          }
        }

        if (bestChallenger) {
          const def = bestChallenger;
          def.tackleCooldownUntil = state.tick + scaleCooldownTicks(27, def, state.config.stamina.enabled);

          const toDefX = def.x - carrier.x;
          const toDefY = def.y - carrier.y;
          const toDefD = Math.hypot(toDefX, toDefY) || 1;
          const fx = Math.cos(carrier.heading);
          const fy = Math.sin(carrier.heading);
          const frontAlign = clamp((fx * toDefX + fy * toDefY) / toDefD, 0, 1);

          // Directional shield: valid only when carrier's body is between defender and ball (frontAlign < 0.35)
          const shieldValid = carrier.shieldActive && frontAlign < 0.35;

          const delta =
            0.45 * (def.phys.agilityHat - carrier.phys.controlHat) +
            0.35 * (def.phys.powerHat - carrier.phys.agilityHat) +
            0.20 * frontAlign -
            (shieldValid ? 0.35 : 0);
          const pSteal = sigmoid(2.4 * delta);
          const uRoll = hashToUnitFloat({
            matchSeed: state.seed,
            tick: state.tick,
            actorSlot: def.slotIndex,
            targetSlot: carrier.slotIndex,
            eventType: RandomEventType.TACKLE_DUEL,
            drawIndex: 0,
          });

          if (uRoll < pSteal) {
            // Successful dispossession
            carrier.turnovers++;
            carrier.stumbleUntil = state.tick + scaleCooldownTicks(18, carrier, state.config.stamina.enabled);
            carrier.vx *= 0.4;
            carrier.vy *= 0.4;
            carrier.shieldActive = false;
            carrier.pendingPass = null;
            carrier.commitment = null;
            carrier.wallPassState = null;
            carrier.carrierHoldTicks = 0;
            carrier.carrierStallTicks = 0;

            def.interceptions++;
            def.newOwnerProtectUntil = state.tick + 8;
            def.commitment = null;

            pos.ownerId = def.player.id;
            pos.controllingTeam = def.team;
            pos.lastTouchTeam = def.team;
            pos.lastTouchPlayerId = def.player.id;
            pos.intendedReceiverId = null;
            pos.flightId++;

            state.events.push({
              tick: state.tick,
              activeTick: state.activeTick,
              type: 'TACKLE',
              team: def.team,
              actorId: def.player.id,
              targetId: carrier.player.id,
            });
          } else {
            // Failed lunge: defender staggers & burns stamina; NO global immunity for carrier
            def.staggerUntil = state.tick + scaleCooldownTicks(21, def, state.config.stamina.enabled);
            if (state.config.stamina.enabled) {
              def.energy = Math.max(0, def.energy - 4.0);
            }
          }
        }
      }
      return;
    }
  }

  // 2) Free ball (IN_FLIGHT or LOOSE): continuous earliest-TOI integration
  if (pos.phase !== 'IN_FLIGHT' && pos.phase !== 'LOOSE') return;

  const x0 = ball.x;
  const y0 = ball.y;
  const vIn = Math.hypot(ball.vx, ball.vy);
  integrateBallStep(ball, DT);
  const x1 = ball.x;
  const y1 = ball.y;

  // Earliest contact across all players/GKs
  let bestContactT = 2.0;
  let bestContactPlayer: PlayerRuntime | null = null;
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    if (pos.kickLockPlayerId === p.player.id && state.tick < pos.kickLockUntilTick) continue;
    if (state.tick < p.recaptureLockUntil) continue;

    // Fast shots zip past outstretched feet unless hitting body block radius (PLAYER_RADIUS + BALL_RADIUS)
    const bodyBlockR = PLAYER_RADIUS + BALL_RADIUS;
    const fastFactor = clamp((vIn - 10.0) / 8.0, 0, 1);
    let reach = p.phys.captureRadius * (1 - fastFactor) + bodyBlockR * fastFactor;
    if (p.phys.isGk && isInOwnPenaltyBox(p.team, p.x, p.y)) {
      if (p.gkMode === 'DIVING') reach = p.phys.gkHandReach;
      else if (p.gkMode !== 'RECOVERING') reach = Math.max(bodyBlockR, p.phys.gkHandReach * 0.65);
    }

    const t = segmentPointContactT(x0, y0, x1, y1, p.x, p.y, reach);
    const tiePreferP = !bestContactPlayer || ((state.tick + state.seed) % 2 === 0
      ? p.slotIndex < bestContactPlayer.slotIndex
      : p.slotIndex > bestContactPlayer.slotIndex);
    if (t !== null && (t < bestContactT - 1e-6 || (Math.abs(t - bestContactT) <= 1e-6 && tiePreferP))) {
      bestContactT = t;
      bestContactPlayer = p;
    }
  }

  // Earliest boundary crossing (ball center)
  let tGoalLine = 2.0;
  let goalSide: 'HOME_GOAL' | 'AWAY_GOAL' | null = null; // HOME_GOAL = x=-20 (Away scores), AWAY_GOAL = x=+20 (Home scores)
  if (x1 >= PITCH_HALF_L && x0 < PITCH_HALF_L && x1 !== x0) {
    tGoalLine = (PITCH_HALF_L - x0) / (x1 - x0);
    goalSide = 'AWAY_GOAL';
  } else if (x1 <= -PITCH_HALF_L && x0 > -PITCH_HALF_L && x1 !== x0) {
    tGoalLine = (-PITCH_HALF_L - x0) / (x1 - x0);
    goalSide = 'HOME_GOAL';
  } else if (Math.abs(x1) >= PITCH_HALF_L) {
    tGoalLine = 0;
    goalSide = x1 >= PITCH_HALF_L ? 'AWAY_GOAL' : 'HOME_GOAL';
  }

  let tTouchLine = 2.0;
  if (y1 >= PITCH_HALF_W && y0 < PITCH_HALF_W && y1 !== y0) {
    tTouchLine = (PITCH_HALF_W - y0) / (y1 - y0);
  } else if (y1 <= -PITCH_HALF_W && y0 > -PITCH_HALF_W && y1 !== y0) {
    tTouchLine = (-PITCH_HALF_W - y0) / (y1 - y0);
  } else if (Math.abs(y1) >= PITCH_HALF_W) {
    tTouchLine = 0;
  }

  // Resolve strictly smallest TOI (tie-break: contact < goal < touchline)
  const minBoundaryT = Math.min(tGoalLine, tTouchLine);
  if (bestContactPlayer && bestContactT <= minBoundaryT) {
    // Move ball to exact contact point
    ball.x = x0 + (x1 - x0) * bestContactT;
    ball.y = y0 + (y1 - y0) * bestContactT;
    handleBallContact(state, bestContactPlayer, vIn);
    return;
  }

  if (tGoalLine <= 1.0 && tGoalLine <= tTouchLine && goalSide) {
    const crossY = y0 + (y1 - y0) * tGoalLine;
    if (Math.abs(crossY) <= GOAL_HALF_W) {
      // GOAL!
      const scoringTeam: TeamId = goalSide === 'AWAY_GOAL' ? 'HOME' : 'AWAY';
      const concededTeam: TeamId = scoringTeam === 'HOME' ? 'AWAY' : 'HOME';
      if (scoringTeam === 'HOME') state.home.score++;
      else state.away.score++;

      // Attribute goal & assist
      let scorerId: string | undefined;
      let assisterId: string | undefined;
      if (pos.lastTouchTeam === scoringTeam && pos.lastTouchPlayerId) {
        scorerId = pos.lastTouchPlayerId;
        const scorer = state.players.find((p) => p.player.id === scorerId);
        if (scorer) scorer.goals++;
        if (
          pos.prevTouchTeam === scoringTeam &&
          pos.prevTouchPlayerId &&
          pos.prevTouchPlayerId !== scorerId &&
          state.tick - pos.prevTouchTick <= 240
        ) {
          assisterId = pos.prevTouchPlayerId;
          const assister = state.players.find((p) => p.player.id === assisterId);
          if (assister) assister.assists++;
        }
      }

      state.events.push({
        tick: state.tick,
        activeTick: state.activeTick,
        type: 'GOAL',
        team: scoringTeam,
        actorId: scorerId,
        targetId: assisterId,
      });
      triggerRestart(state, 'KICKOFF', concededTeam, 0, 0, 60);
      return;
    } else {
      // Goal line outside posts -> Goal kick or Corner
      const defendingTeam: TeamId = goalSide === 'HOME_GOAL' ? 'HOME' : 'AWAY';
      const attackingTeam: TeamId = defendingTeam === 'HOME' ? 'AWAY' : 'HOME';
      const isCorner = pos.lastTouchTeam === defendingTeam;
      if (isCorner) {
        const cx = goalSide === 'HOME_GOAL' ? -PITCH_HALF_L + 0.35 : PITCH_HALF_L - 0.35;
        const cy = crossY >= 0 ? PITCH_HALF_W - 0.35 : -(PITCH_HALF_W - 0.35);
        triggerRestart(state, 'CORNER', attackingTeam, cx, cy, 12);
      } else {
        const gx = defendingTeam === 'HOME' ? -16.5 : 16.5;
        const gy = clamp(crossY * 0.2, -2.5, 2.5);
        triggerRestart(state, 'GOALKICK', defendingTeam, gx, gy, 12);
      }
      return;
    }
  }

  if (tTouchLine <= 1.0) {
    const crossX = x0 + (x1 - x0) * tTouchLine;
    const restartTeam: TeamId = pos.lastTouchTeam === 'HOME' ? 'AWAY' : 'HOME';
    const ty = y1 >= 0 ? PITCH_HALF_W - 0.25 : -(PITCH_HALF_W - 0.25);
    triggerRestart(state, 'KICKIN', restartTeam, clamp(crossX, -PITCH_HALF_L + 0.5, PITCH_HALF_L - 0.5), ty, 12);
    return;
  }

  // If pass slowed down with no capture, transition to LOOSE
  if (pos.phase === 'IN_FLIGHT' && Math.hypot(ball.vx, ball.vy) < 1.2) {
    pos.phase = 'LOOSE';
    pos.intendedReceiverId = null;
    pos.controllingTeam = null;
  }
}

function handleBallContact(state: MatchState, p: PlayerRuntime, vIn: number): void {
  const pos = state.possession;
  const ball = state.ball;

  // GK box save (catch vs parry) when facing fast shot
  if (p.phys.isGk && isInOwnPenaltyBox(p.team, p.x, p.y) && vIn >= 5.0 && pos.lastTouchTeam !== p.team) {
    const pCatch = sigmoid(2.0 * (p.phys.gkPhysicalHat - vIn / 24.0));
    const uRoll = hashToUnitFloat({
      matchSeed: state.seed,
      tick: state.tick,
      actorSlot: p.slotIndex,
      targetSlot: 255,
      eventType: RandomEventType.GK_CATCH,
      drawIndex: 0,
    });
    state.events.push({
      tick: state.tick,
      activeTick: state.activeTick,
      type: 'SAVE',
      team: p.team,
      actorId: p.player.id,
      detail: uRoll < pCatch ? 'CATCH' : 'PARRY',
    });

    if (uRoll < pCatch) {
      // Clean catch -> HOLDING
      pos.phase = 'CONTROLLED';
      pos.ownerId = p.player.id;
      pos.controllingTeam = p.team;
      pos.lastTouchTeam = p.team;
      pos.lastTouchPlayerId = p.player.id;
      pos.intendedReceiverId = null;
      pos.flightId++;
      p.gkMode = 'HOLDING';
      p.gkHoldStartTick = state.tick;
      p.newOwnerProtectUntil = state.tick + 12;
      p.interceptions++;
      ball.vx = 0;
      ball.vy = 0;
    } else {
      // Parry outward away from own goal + brief GK recapture lock
      const outDirX = p.team === 'HOME' ? 1 : -1;
      const outDirY = ball.y >= p.y ? 0.65 : -0.65;
      const norm = Math.hypot(outDirX, outDirY);
      const parrySpeed = clamp(vIn * 0.35, 3.0, 8.0);
      ball.vx = (outDirX / norm) * parrySpeed;
      ball.vy = (outDirY / norm) * parrySpeed;
      pos.phase = 'LOOSE';
      pos.ownerId = null;
      pos.controllingTeam = null;
      pos.lastTouchTeam = p.team;
      pos.lastTouchPlayerId = p.player.id;
      pos.intendedReceiverId = null;
      pos.flightId++;
      p.recaptureLockUntil = state.tick + 10;
      p.gkMode = 'RECOVERING';
      p.gkModeUntilTick = state.tick + scaleCooldownTicks(24, p, state.config.stamina.enabled);
    }
    return;
  }

  // Standard 2D Gaussian first-touch reception (SPEC 1.6)
  const pressure = computeCarrierPressure(p, state.players);
  let backToBall = false;
  if (vIn > 0.5) {
    const dot = Math.cos(p.heading) * (ball.vx / vIn) + Math.sin(p.heading) * (ball.vy / vIn);
    backToBall = dot > 0.45;
  }
  const fDiff = 1.0 + 0.40 * pressure + (backToBall ? 0.35 : 0.0);
  const sigmaTouch = (0.10 + 0.34 * (1 - p.phys.controlHat)) * Math.min(1.6, vIn / 11.0) * fDiff;

  const [gx, gy] = hashToGaussian2D({
    matchSeed: state.seed,
    tick: state.tick,
    actorSlot: p.slotIndex,
    targetSlot: 255,
    eventType: RandomEventType.FIRST_TOUCH,
    drawIndex: 0,
  });
  const rErr = Math.hypot(gx * sigmaTouch, gy * sigmaTouch);

  const wasFriendlyPass =
    pos.phase === 'IN_FLIGHT' &&
    pos.controllingTeam === p.team &&
    pos.lastTouchTeam === p.team &&
    pos.lastTouchPlayerId !== null &&
    pos.lastTouchPlayerId !== p.player.id &&
    (pos.intendedReceiverId === p.player.id || pos.intendedReceiverId === null);
  const wasOppPass = pos.lastTouchTeam !== null && pos.lastTouchTeam !== p.team;

  if (rErr <= p.phys.captureRadius || vIn < 1.5) {
    // Clean reception
    if (wasFriendlyPass) {
      const passer = state.players.find((pl) => pl.player.id === pos.lastTouchPlayerId);
      if (passer && passer.passesCompleted < passer.passesAttempted) {
        passer.passesCompleted++;
        const [lx] = toTeamLocal(p.team, p.x, p.y);
        if (lx >= 8.0) passer.keyPasses++;
      }
    } else if (wasOppPass) {
      p.interceptions++;
      const loser = state.players.find((pl) => pl.player.id === pos.lastTouchPlayerId);
      if (loser) loser.turnovers++;
      state.events.push({
        tick: state.tick,
        activeTick: state.activeTick,
        type: 'INTERCEPT',
        team: p.team,
        actorId: p.player.id,
      });
    }

    if (pos.lastTouchPlayerId !== null && pos.lastTouchPlayerId !== p.player.id) {
      pos.prevTouchPlayerId = pos.lastTouchPlayerId;
      pos.prevTouchTeam = pos.lastTouchTeam;
      pos.prevTouchTick = state.tick;
    }
    pos.phase = 'CONTROLLED';
    pos.ownerId = p.player.id;
    pos.controllingTeam = p.team;
    pos.lastTouchTeam = p.team;
    pos.lastTouchPlayerId = p.player.id;
    pos.intendedReceiverId = null;
    pos.flightId++;
    p.newOwnerProtectUntil = state.tick + 8;
    p.commitment = null;
    ball.vx = p.vx;
    ball.vy = p.vy;
  } else {
    // Heavy touch deflection + 8-tick re-capture lock (never teleports ball!)
    const inUx = vIn > 1e-4 ? ball.vx / vIn : Math.cos(p.heading);
    const inUy = vIn > 1e-4 ? ball.vy / vIn : Math.sin(p.heading);
    const bx = inUx * 0.6 + Math.cos(p.heading) * 0.4 + gx * 0.25;
    const by = inUy * 0.6 + Math.sin(p.heading) * 0.4 + gy * 0.25;
    const bn = Math.hypot(bx, by) || 1;
    const bounceSpeed = Math.min(5.5, 0.45 * vIn + 1.5 * rErr);
    ball.vx = (bx / bn) * bounceSpeed;
    ball.vy = (by / bn) * bounceSpeed;

    pos.phase = 'LOOSE';
    pos.ownerId = null;
    pos.controllingTeam = null;
    pos.lastTouchTeam = p.team;
    pos.lastTouchPlayerId = p.player.id;
    pos.intendedReceiverId = null;
    pos.flightId++;
    p.recaptureLockUntil = state.tick + 8;
  }
}

export function getPlayerSkill(player: Player, key: 'dribbleBeat' | 'wallPass'): number {
  return clamp(player.skills?.[key] ?? 0.35, 0, 1);
}

/**
 * Finds the nearest opponent outfielder blocking the carrier in [minDist, maxDist] ahead toward opponent goal.
 */
export function findFrontalBlocker(
  carrier: PlayerRuntime,
  allPlayers: readonly PlayerRuntime[],
  minDist = 1.3,
  maxDist = 4.2
): PlayerRuntime | null {
  const [ax, ay] = toTeamLocal(carrier.team, carrier.x, carrier.y);
  let best: PlayerRuntime | null = null;
  let bestD = maxDist;
  for (let i = 0; i < allPlayers.length; i++) {
    const o = allPlayers[i];
    if (o.team === carrier.team || o.phys.isGk) continue;
    const d = dist2(carrier.x, carrier.y, o.x, o.y);
    if (d < minDist || d > bestD) continue;
    const [ox, oy] = toTeamLocal(carrier.team, o.x, o.y);
    // Ahead toward goal or squarely obstructing cut-inside lane
    if (ox >= ax - 0.15 && Math.abs(oy - ay) <= 3.0) {
      bestD = d;
      best = o;
    }
  }
  return best;
}

/**
 * Computes the open flank cut-target around a frontal blocker in world coordinates.
 */
export function computeBeatCutTarget(
  carrier: PlayerRuntime,
  blocker: PlayerRuntime,
  allPlayers: readonly PlayerRuntime[]
): { targetX: number; targetY: number; flankSign: 1 | -1 } {
  const [ax, ay] = toTeamLocal(carrier.team, carrier.x, carrier.y);
  const [bx, by] = toTeamLocal(carrier.team, blocker.x, blocker.y);

  const candPosLy = clamp(by + 2.3, -9.8, 9.8);
  const candNegLy = clamp(by - 2.3, -9.8, 9.8);
  const tgtLx = clamp(Math.max(ax + 3.2, bx + 2.2), -16.5, 17.5);

  const scoreFlank = (ly: number): number => {
    const [wx, wy] = fromTeamLocal(carrier.team, tgtLx, ly);
    const marginWall = PITCH_HALF_W - Math.abs(ly);
    let minOpp = 10;
    for (let i = 0; i < allPlayers.length; i++) {
      const o = allPlayers[i];
      if (o.team === carrier.team || o.slotIndex === blocker.slotIndex) continue;
      minOpp = Math.min(minOpp, dist2(wx, wy, o.x, o.y));
    }
    const centerBias = -Math.abs(ly) * 0.15;
    return Math.min(marginWall, 4.0) * 0.9 + Math.min(minOpp, 6.0) * 0.7 + centerBias;
  };

  const flankSign: 1 | -1 = scoreFlank(candPosLy) >= scoreFlank(candNegLy) ? 1 : -1;
  const chosenLy = flankSign > 0 ? candPosLy : candNegLy;
  const [targetX, targetY] = fromTeamLocal(carrier.team, tgtLx, chosenLy);
  return { targetX, targetY, flankSign };
}

/**
 * Executes a real 1v1 feint-and-burst dribble contest against a frontal blocker.
 * Success: carrier gets 1.12x burst for 0.45s (27 ticks), defender wrong-footed for 0.47s (28 ticks), emits DRIBBLE_BEAT.
 * Failure: defender cleanly intercepts/tackles the ball, emits TACKLE.
 */
export function attemptDribbleBeat(
  state: MatchState,
  carrier: PlayerRuntime,
  blocker: PlayerRuntime
): boolean {
  if (state.possession.ownerId !== carrier.player.id) return false;
  if (state.tick < carrier.beatCooldownUntil) return false;
  if (state.tick < blocker.wrongFootedUntil || state.tick < blocker.staggerUntil) return false;

  carrier.beatCooldownUntil = state.tick + 75;
  carrier.dribbleBeatsAttempted++;

  const dribbleBeat = getPlayerSkill(carrier.player, 'dribbleBeat');
  const attScore =
    0.40 * carrier.phys.agilityHat +
    0.35 * carrier.phys.controlHat +
    0.25 * dribbleBeat;
  const defendHat = 0.55 * blocker.phys.powerHat + 0.45 * blocker.phys.controlHat;
  const defScore = 0.55 * defendHat + 0.45 * blocker.phys.agilityHat;

  const pBeat = sigmoid(3.2 * (attScore - defScore) + 0.30);
  const uRoll = hashToUnitFloat({
    matchSeed: state.seed,
    tick: state.tick,
    actorSlot: carrier.slotIndex,
    targetSlot: blocker.slotIndex,
    eventType: RandomEventType.DRIBBLE_BEAT,
    drawIndex: 0,
  });

  if (uRoll < pBeat) {
    const { targetX, targetY } = computeBeatCutTarget(carrier, blocker, state.players);
    const dx = targetX - carrier.x;
    const dy = targetY - carrier.y;
    const d = Math.hypot(dx, dy) || 1;

    carrier.dribbleBeatsWon++;
    carrier.dribbleBurstUntil = state.tick + 27; // 0.45s at 1.12x speed
    carrier.dribbleBurstDirX = dx / d;
    carrier.dribbleBurstDirY = dy / d;
    carrier.newOwnerProtectUntil = Math.max(carrier.newOwnerProtectUntil, state.tick + 16);
    carrier.carrierStallTicks = 0;

    blocker.wrongFootedUntil = state.tick + 28; // 0.47s reduced speed & turn rate
    blocker.tackleCooldownUntil = Math.max(blocker.tackleCooldownUntil, state.tick + 28);

    state.events.push({
      tick: state.tick,
      activeTick: state.activeTick,
      type: 'DRIBBLE_BEAT',
      team: carrier.team,
      actorId: carrier.player.id,
      targetId: blocker.player.id,
      detail: '变向过人',
    });
    return true;
  } else {
    // Clean tackle win by the defender (real risk-reward!)
    const pos = state.possession;
    carrier.turnovers++;
    carrier.stumbleUntil = state.tick + scaleCooldownTicks(18, carrier, state.config.stamina.enabled);
    carrier.vx *= 0.4;
    carrier.vy *= 0.4;
    carrier.shieldActive = false;
    carrier.pendingPass = null;
    carrier.commitment = null;
    carrier.wallPassState = null;
    carrier.carrierHoldTicks = 0;
    carrier.carrierStallTicks = 0;

    blocker.interceptions++;
    blocker.newOwnerProtectUntil = state.tick + 8;
    blocker.commitment = null;

    pos.ownerId = blocker.player.id;
    pos.controllingTeam = blocker.team;
    pos.lastTouchTeam = blocker.team;
    pos.lastTouchPlayerId = blocker.player.id;
    pos.intendedReceiverId = null;
    pos.flightId++;

    state.events.push({
      tick: state.tick,
      activeTick: state.activeTick,
      type: 'TACKLE',
      team: blocker.team,
      actorId: blocker.player.id,
      targetId: carrier.player.id,
      detail: '断球成功',
    });
    return false;
  }
}

/**
 * Initiates a 1-2 Give-and-Go (Wall Pass): Pass 1 to wallMate + passer sprints past blocker.
 */
export function initiateWallPass(
  state: MatchState,
  passer: PlayerRuntime,
  wallMate: PlayerRuntime,
  passSpeed: number,
  runTargetX: number,
  runTargetY: number
): void {
  executeKick(state, passer, wallMate.x, wallMate.y, passSpeed, wallMate.slotIndex, false, true);
  const expiresAtTick = state.tick + 84; // 1.4s give-and-go window
  passer.wallPassState = {
    role: 'PASSER',
    partnerSlot: wallMate.slotIndex,
    expiresAtTick,
    runTargetX,
    runTargetY,
  };
  wallMate.wallPassState = {
    role: 'WALL',
    partnerSlot: passer.slotIndex,
    expiresAtTick,
    runTargetX,
    runTargetY,
  };
  passer.commitment = null;
  passer.carrierHoldTicks = 0;
  passer.carrierStallTicks = 0;
}

/**
 * Executes Pass 2 (one-touch return through-ball) when the wall teammate receives the ball.
 */
export function tryExecuteWallPassReturn(state: MatchState, wallMate: PlayerRuntime): boolean {
  const ws = wallMate.wallPassState;
  if (!ws || ws.role !== 'WALL') return false;
  if (state.tick > ws.expiresAtTick) {
    wallMate.wallPassState = null;
    return false;
  }
  if (state.possession.ownerId !== wallMate.player.id) return false;

  const origPasser = state.players[ws.partnerSlot];
  if (!origPasser || origPasser.team !== wallMate.team || origPasser.phys.isGk) {
    wallMate.wallPassState = null;
    return false;
  }

  const oppPlayers = state.players.filter((o) => o.team !== wallMate.team);
  const chem = getPairChem(state.pairChemistry, wallMate.player.id, origPasser.player.id);
  const wallSkill = 0.5 * getPlayerSkill(origPasser.player, 'wallPass') + 0.5 * getPlayerSkill(wallMate.player, 'wallPass');

  // Aim into origPasser's stride (blend current motion with planned runTarget behind defender)
  const leadDx = ws.runTargetX - origPasser.x;
  const leadDy = ws.runTargetY - origPasser.y;
  const leadD = Math.hypot(leadDx, leadDy);
  const estVx = leadD > 0.5 ? (leadDx / leadD) * origPasser.phys.baseSpeed * 0.85 : origPasser.vx;
  const estVy = leadD > 0.5 ? (leadDy / leadD) * origPasser.phys.baseSpeed * 0.85 : origPasser.vy;

  const leadPlan = solvePassLead(
    state.ball.x,
    state.ball.y,
    origPasser,
    estVx,
    estVy,
    wallMate.phys.kickMax,
    state.config.stamina.enabled,
    state.tick,
    5.2
  );
  const fallbackFeet = !leadPlan
    ? solvePassFeet(state.ball.x, state.ball.y, ws.runTargetX, ws.runTargetY, wallMate.phys.kickMax, 5.2)
    : null;

  const tx = leadPlan ? leadPlan.targetX : ws.runTargetX;
  const ty = leadPlan ? leadPlan.targetY : ws.runTargetY;
  const v0 = leadPlan ? leadPlan.v0 : (fallbackFeet ? fallbackFeet.v0 : 0);

  if (v0 <= 0) {
    wallMate.wallPassState = null;
    origPasser.wallPassState = null;
    return false;
  }

  const margin = computeTrajectoryInterceptMargin(
    state.ball.x,
    state.ball.y,
    tx,
    ty,
    v0,
    oppPlayers,
    state.config.stamina.enabled,
    state.tick
  );

  // Higher wallPass skill & pairChemistry tolerate tighter passing windows
  const minAllowedMargin = -0.18 - 0.25 * wallSkill - 0.15 * chem;
  if (margin < minAllowedMargin) {
    wallMate.wallPassState = null;
    origPasser.wallPassState = null;
    return false;
  }

  // Fire one-touch return through-ball!
  executeKick(state, wallMate, tx, ty, v0, origPasser.slotIndex, false, true);
  origPasser.forcedAction = 'RECEIVE';
  origPasser.forcedTargetX = tx;
  origPasser.forcedTargetY = ty;
  origPasser.wallPassesCompleted++;

  wallMate.wallPassState = null;
  origPasser.wallPassState = null;
  wallMate.commitment = null;

  state.events.push({
    tick: state.tick,
    activeTick: state.activeTick,
    type: 'WALL_PASS',
    team: origPasser.team,
    actorId: origPasser.player.id,
    targetId: wallMate.player.id,
    detail: '撞墙二过一',
  });
  return true;
}

export function applyDirectControlToPlayer(
  state: MatchState,
  p: PlayerRuntime,
  out: DirectControlOutput
): { desiredVx: number; desiredVy: number; wantShield: boolean } {
  const [wvx, wvy] = fromTeamLocal(p.team, out.moveVec[0], out.moveVec[1]);
  const isOwner = state.possession.ownerId === p.player.id;

  if (isOwner && out.kickIntent && state.restart.phase === 'LIVE') {
    const [kdx, kdy] = fromTeamLocal(p.team, out.kickIntent.dirX, out.kickIntent.dirY);
    const norm = Math.hypot(kdx, kdy);
    if (norm > 1e-4) {
      const ux = kdx / norm;
      const uy = kdy / norm;
      const powerRatio = clamp(out.kickIntent.powerRatio, 0.2, 1.0);
      const speed = p.phys.kickMax * powerRatio;
      const tx = state.ball.x + ux * 15.0;
      const ty = state.ball.y + uy * 15.0;
      // Check if roughly aimed at opponent goal
      const oppGoalX = p.team === 'HOME' ? PITCH_HALF_L : -PITCH_HALF_L;
      const aimedAtGoal = (oppGoalX - state.ball.x) * ux > 0 && Math.abs(state.ball.y + uy * ((oppGoalX - state.ball.x) / (ux || 1e-5))) <= GOAL_HALF_W + 1.5;
      executeKick(state, p, tx, ty, speed, null, aimedAtGoal, !aimedAtGoal);
    }
  }

  const vBase = p.phys.baseSpeed;
  const mag = Math.hypot(wvx, wvy);
  if (mag > 1.0) {
    return {
      desiredVx: (wvx / mag) * vBase,
      desiredVy: (wvy / mag) * vBase,
      wantShield: Boolean(out.shield),
    };
  }
  return {
    desiredVx: wvx * vBase,
    desiredVy: wvy * vBase,
    wantShield: Boolean(out.shield),
  };
}
