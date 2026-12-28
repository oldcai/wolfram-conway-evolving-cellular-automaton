/**
 * Layer 1 — Team Tactical Layer (SPEC v2.1 Section 4.1):
 * - 4 canonical formations (1-2-1, 2-2, 2-1-1, 3-1) in 180-deg rotated team-local coordinates
 * - GK excluded from outfield shift (uses angle-bisecting goal depth)
 * - Stateless deriveTactics(baseFormation, phase, activeShout) (zero cumulative drift)
 * - Formation Mastery PendingPhase delay (never reset by 4Hz ticks)
 * - Sequential joint spatial assignment: Cover (with hard X leash) -> Press -> Mark -> Receive/ChaseLoose
 * - Touchline Shouts (3 charges, max 1 active, 900 ticks duration, 1200 ticks global CD)
 */

import { PITCH_HALF_L, PITCH_HALF_W, clamp, dist2, estimatePlayerETA } from './ball';
import { fromTeamLocal, toTeamLocal } from './physics';
import { RandomEventType, hashToGaussian2D } from './prng';
import type {
  ActiveShout,
  FormationId,
  MatchState,
  MentalityId,
  PlayerRuntime,
  RoleId,
  ShoutId,
  TeamId,
  TeamPhase,
  TeamRuntimeState,
} from './types';

export interface FormationTemplate {
  id: FormationId;
  roles: readonly RoleId[]; // index 0 is always 'GK', 1..4 outfield
  outfieldAnchors: ReadonlyArray<{ role: RoleId; x: number; y: number }>; // team-local meters
  defaultKPress: number;
  defaultKCover: number;
  shiftKx: number;
  shiftKy: number;
}

export const FORMATION_TEMPLATES: Record<FormationId, FormationTemplate> = {
  '1-2-1': {
    id: '1-2-1',
    roles: ['GK', 'CB', 'LW', 'RW', 'ST'],
    outfieldAnchors: [
      { role: 'CB', x: -10.0, y: 0.0 },
      { role: 'LW', x: 0.0, y: -7.5 },
      { role: 'RW', x: 0.0, y: 7.5 },
      { role: 'ST', x: 9.5, y: 0.0 },
    ],
    defaultKPress: 1,
    defaultKCover: 1,
    shiftKx: 0.42,
    shiftKy: 0.25,
  },
  '2-2': {
    id: '2-2',
    roles: ['GK', 'LD', 'RD', 'LF', 'RF'],
    outfieldAnchors: [
      { role: 'LD', x: -9.5, y: -5.0 },
      { role: 'RD', x: -9.5, y: 5.0 },
      { role: 'LF', x: 8.0, y: -5.5 },
      { role: 'RF', x: 8.0, y: 5.5 },
    ],
    defaultKPress: 1,
    defaultKCover: 2,
    shiftKx: 0.38,
    shiftKy: 0.22,
  },
  '2-1-1': {
    id: '2-1-1',
    roles: ['GK', 'LD', 'RD', 'CAM', 'ST'],
    outfieldAnchors: [
      { role: 'LD', x: -6.5, y: -5.5 },
      { role: 'RD', x: -6.5, y: 5.5 },
      { role: 'CAM', x: 3.5, y: 0.0 },
      { role: 'ST', x: 12.0, y: 0.0 },
    ],
    defaultKPress: 2,
    defaultKCover: 1,
    shiftKx: 0.48,
    shiftKy: 0.25,
  },
  '3-1': {
    id: '3-1',
    roles: ['GK', 'LCB', 'CB', 'RCB', 'ST'],
    outfieldAnchors: [
      { role: 'LCB', x: -12.5, y: -7.0 },
      { role: 'CB', x: -13.5, y: 0.0 },
      { role: 'RCB', x: -12.5, y: 7.0 },
      { role: 'ST', x: 7.5, y: 0.0 },
    ],
    defaultKPress: 1,
    defaultKCover: 2,
    shiftKx: 0.32,
    shiftKy: 0.20,
  },
};

export interface MentalitySpec {
  id: MentalityId;
  labelZh: string;
  shortDescZh: string;
  offsetX: number;
  shiftKxScale: number;
  freeRadius: number;
  tetherStrength: number;
}

export const MENTALITY_CONFIG: Record<MentalityId, MentalitySpec> = {
  PARK_THE_BUS: {
    id: 'PARK_THE_BUS',
    labelZh: '铁桶防御',
    shortDescZh: '全线回收禁区弧顶，3人保护防线，严守站位纪律',
    offsetX: -4.0,
    shiftKxScale: 0.50,
    freeRadius: 4.0,
    tetherStrength: 0.85,
  },
  BALANCED: {
    id: 'BALANCED',
    labelZh: '攻守兼备',
    shortDescZh: '攻守转换均衡，兼顾阵型纪律与前场自由度',
    offsetX: 0.0,
    shiftKxScale: 1.0,
    freeRadius: 5.8,
    tetherStrength: 0.55,
  },
  ALL_OUT_ATTACK: {
    id: 'ALL_OUT_ATTACK',
    labelZh: '疯狗进攻',
    shortDescZh: '全线压上高位围抢，释放进攻自由度',
    offsetX: 4.5,
    shiftKxScale: 1.15,
    freeRadius: 7.2,
    tetherStrength: 0.40,
  },
};

export interface DerivedTactics {
  kPress: number;
  kCover: number;
  phaseOffsetX: number;
  mentalityOffsetX: number;
  shiftKxScale: number;
  shoutOffsetX: number;
  shoutWidthBoost: number;
  freeRadius: number;
  tetherStrength: number;
}

/**
 * Stateless tactical derivation (SPEC P1-11: zero cumulative drift).
 */
export function deriveTactics(
  formation: FormationId,
  phase: TeamPhase,
  activeShout: ActiveShout | null,
  currentTick: number,
  mentality: MentalityId = 'BALANCED'
): DerivedTactics {
  const tpl = FORMATION_TEMPLATES[formation];
  const mSpec = MENTALITY_CONFIG[mentality];
  let kPress = tpl.defaultKPress;
  let kCover = tpl.defaultKCover;
  let phaseOffsetX = phase === 'ATTACK' ? 2.5 : -2.5;
  const mentalityOffsetX = mSpec.offsetX;
  let shoutOffsetX = 0;
  let shoutWidthBoost = 0;

  if (mentality === 'PARK_THE_BUS') {
    kPress = 1;
    kCover = 3;
    phaseOffsetX = phase === 'ATTACK' ? -1.5 : -3.5;
  } else if (mentality === 'ALL_OUT_ATTACK') {
    kPress = Math.min(3, kPress + 1);
    kCover = 1;
    phaseOffsetX = phase === 'ATTACK' ? 3.0 : 0.0;
  }

  if (activeShout && currentTick < activeShout.expiresAtTick) {
    if (activeShout.id === 'HIGH_PRESS') {
      kPress = Math.min(3, kPress + 1);
      shoutOffsetX = 3.5;
    } else if (activeShout.id === 'COUNTER_BLOCK') {
      kCover = Math.min(3, kCover + 1);
      kPress = 1;
      shoutOffsetX = -3.5;
    } else if (activeShout.id === 'WING_OVERLOAD') {
      shoutWidthBoost = 2.5;
    }
  }

  return {
    kPress,
    kCover,
    phaseOffsetX,
    mentalityOffsetX,
    shiftKxScale: mSpec.shiftKxScale,
    shoutOffsetX,
    shoutWidthBoost,
    freeRadius: mSpec.freeRadius,
    tetherStrength: mSpec.tetherStrength,
  };
}

/**
 * Instant mid-match tactical mentality switcher with event logging.
 */
export function setTeamMentality(state: MatchState, team: TeamId, mentality: MentalityId): boolean {
  const ts = team === 'HOME' ? state.home : state.away;
  if (ts.mentality === mentality) return false;
  ts.mentality = mentality;
  updateTacticsForMatch(state, true);
  state.events.push({
    tick: state.tick,
    activeTick: state.activeTick,
    type: 'TACTIC',
    team,
    detail: `MENTALITY:${mentality}`,
  });
  return true;
}

/**
 * Instant mid-match formation switcher with role reassignment & event logging.
 */
export function setTeamFormation(state: MatchState, team: TeamId, formation: FormationId): boolean {
  const ts = team === 'HOME' ? state.home : state.away;
  if (ts.formation === formation) return false;
  ts.formation = formation;
  const tpl = FORMATION_TEMPLATES[formation];
  let outIdx = 1;
  for (let i = 0; i < state.players.length; i++) {
    const p = state.players[i];
    if (p.team !== team) continue;
    if (p.phys.isGk) {
      p.role = 'GK';
    } else {
      p.role = tpl.roles[outIdx] ?? tpl.roles[tpl.roles.length - 1];
      outIdx++;
      // Release positional holds so players transition immediately to the new formation
      if (p.commitment && (
        p.commitment.action.type === 'HoldAnchor' ||
        p.commitment.action.type === 'RecoverAnchor' ||
        p.commitment.action.type === 'CoverDepth'
      )) {
        p.commitment = null;
      }
    }
  }
  updateTacticsForMatch(state, true);
  state.events.push({
    tick: state.tick,
    activeTick: state.activeTick,
    type: 'TACTIC',
    team,
    detail: `FORMATION:${formation}`,
  });
  return true;
}

export const ANTI_BEEHIVE_SPACING_M = 3.2;

/**
 * Unified Neural-Network-Compatible Formation-Keeping Harness (applied identically across all 4 brain species):
 * 1. Soft Elastic Anchor Tether (off-ball, non-carrier, non-primary-presser): zero inside freeRadius, smooth quadratic return beyond.
 * 2. Anti-Beehive Teammate Spacing: gentle anchor-biased lateral separation when off-ball teammates are < 3.2m apart.
 * 3. Unified Cover Leash: smoothly enforces getCoverMaxLocalX for isCoverOwner while defending.
 */
export function applyFormationKeepingHarness(
  state: MatchState,
  player: PlayerRuntime,
  desVx: number,
  desVy: number,
  isOwner: boolean
): [number, number] {
  // GK, ball carrier, and forced Receive/ChaseLoose runners remain 100% exempt
  if (player.phys.isGk || isOwner || player.forcedAction !== 'NONE') {
    return [desVx, desVy];
  }

  const ts = player.team === 'HOME' ? state.home : state.away;
  const maxSpeed = player.phys.baseSpeed;
  let vx = desVx;
  let vy = desVy;

  // 1) Soft Elastic Anchor Tether (non-primary-presser only)
  if (!player.isPrimaryPresser) {
    const adx = player.anchorX - player.x;
    const ady = player.anchorY - player.y;
    const distAnc = Math.hypot(adx, ady);
    const freeR = ts.freeRadius;
    const [plx] = toTeamLocal(player.team, player.x, player.y);
    const [ancLx] = toTeamLocal(player.team, player.anchorX, player.anchorY);
    const teamAttacking = state.possession.controllingTeam === player.team;

    // Never yank attacking box-crashers backward when making forward runs into the attacking third
    let effTether = ts.tetherStrength;
    if (teamAttacking && plx > ancLx && plx > 2.0 && ts.mentality !== 'PARK_THE_BUS') {
      effTether *= 0.30;
    }

    if (distAnc > freeR && distAnc > 1e-4) {
      const excess = (distAnc - freeR) / 4.8;
      const blend = clamp(effTether * excess * excess, 0, 0.88);
      const curSpeed = Math.hypot(vx, vy);
      const retSpeed = Math.min(maxSpeed * 0.92, Math.max(curSpeed, maxSpeed * 0.68));
      const retVx = (adx / distAnc) * retSpeed;
      const retVy = (ady / distAnc) * retSpeed;
      vx = (1 - blend) * vx + blend * retVx;
      vy = (1 - blend) * vy + blend * retVy;
    }

    // Mentality directional line discipline (applies smoothly across all 4 AI species):
    // - ALL_OUT_ATTACK pushes lagging off-ball teammates up toward their high anchor line
    // - PARK_THE_BUS holds off-ball teammates deep in their compact low block
    const dirSign = player.team === 'HOME' ? 1 : -1;
    if (ts.mentality === 'ALL_OUT_ATTACK' && plx < ancLx - 1.2) {
      const lag = clamp((ancLx - plx - 1.2) / 4.2, 0, 1);
      const pushSpeed = maxSpeed * (0.45 + 0.45 * lag);
      const curLocalVx = vx * dirSign;
      const newLocalVx = Math.max(curLocalVx, curLocalVx * (1 - 0.65 * lag) + pushSpeed * (0.65 * lag));
      vx = newLocalVx * dirSign;
    } else if (ts.mentality === 'PARK_THE_BUS' && plx > ancLx + 1.0) {
      const drift = clamp((plx - ancLx - 1.0) / 3.2, 0, 1);
      const retreatSpeed = -maxSpeed * (0.55 + 0.40 * drift);
      const curLocalVx = vx * dirSign;
      const newLocalVx = Math.min(curLocalVx, curLocalVx * (1 - 0.85 * drift) + retreatSpeed * (0.85 * drift));
      vx = newLocalVx * dirSign;
    }
  }

  // 2) Anti-Beehive Teammate Spacing (< 3.2m between off-ball, non-carrier outfield teammates)
  let sepX = 0;
  let sepY = 0;
  const ownerId = state.possession.ownerId;
  for (let i = 0; i < state.players.length; i++) {
    const mate = state.players[i];
    if (mate.slotIndex === player.slotIndex) continue;
    if (mate.team !== player.team || mate.phys.isGk) continue;
    if (mate.player.id === ownerId) continue;

    const dx = player.x - mate.x;
    const dy = player.y - mate.y;
    const d = Math.hypot(dx, dy);
    if (d < ANTI_BEEHIVE_SPACING_M) {
      const pen = (ANTI_BEEHIVE_SPACING_M - d) / ANTI_BEEHIVE_SPACING_M;
      let ux = d > 1e-4 ? dx / d : (player.slotIndex < mate.slotIndex ? 0 : 0);
      let uy = d > 1e-4 ? dy / d : (player.slotIndex < mate.slotIndex ? -1 : 1);
      // Gently bias separation toward player's own tactical anchor lane
      const adx = player.anchorX - player.x;
      const ady = player.anchorY - player.y;
      const ad = Math.hypot(adx, ady);
      if (ad > 0.25) {
        ux = ux * 0.72 + (adx / ad) * 0.28;
        uy = uy * 0.72 + (ady / ad) * 0.28;
        const un = Math.hypot(ux, uy) || 1;
        ux /= un;
        uy /= un;
      }
      const weight = pen * maxSpeed * 0.62;
      sepX += ux * weight;
      sepY += uy * weight;
    }
  }
  if (sepX !== 0 || sepY !== 0) {
    vx += sepX;
    vy += sepY;
  }

  // 3) Unified Cover Leash (defending cover owners across ALL brain species)
  if (player.isCoverOwner && state.possession.controllingTeam !== player.team) {
    const [plx] = toTeamLocal(player.team, player.x, player.y);
    const [blx] = toTeamLocal(player.team, state.ball.x, state.ball.y);
    const maxLx = getCoverMaxLocalX(player, blx);
    const dirSign = player.team === 'HOME' ? 1 : -1;
    let vlx = vx * dirSign;

    if (plx > maxLx) {
      const over = plx - maxLx;
      const pullBack = clamp(over * 2.2, 0.9, maxSpeed * 0.92);
      if (vlx > -pullBack) vlx = -pullBack;
      vx = vlx * dirSign;
    } else if (plx > maxLx - 0.8 && vlx > 0) {
      const damp = clamp((maxLx - plx) / 0.8, 0, 1);
      vx = (vlx * damp) * dirSign;
    }
  }

  // Clamp final desired velocity cleanly inside player's physical speed cap
  const spd = Math.hypot(vx, vy);
  if (spd > maxSpeed && spd > 1e-5) {
    const scale = maxSpeed / spd;
    vx *= scale;
    vy *= scale;
  }

  return [vx, vy];
}

export function activateShout(state: MatchState, team: TeamId, shoutId: ShoutId): boolean {
  const ts = team === 'HOME' ? state.home : state.away;
  if (ts.shoutsLeft <= 0) return false;
  if (state.tick < ts.shoutCooldownUntil) return false;
  if (ts.activeShout && state.tick < ts.activeShout.expiresAtTick) return false;

  ts.shoutsLeft--;
  ts.activeShout = {
    id: shoutId,
    activatedAtTick: state.tick,
    expiresAtTick: state.tick + 900, // 15s
  };
  ts.shoutCooldownUntil = state.tick + 1200; // 20s global CD
  state.events.push({
    tick: state.tick,
    activeTick: state.activeTick,
    type: 'SHOUT',
    team,
    detail: shoutId,
  });
  return true;
}

/**
 * Computes GK angle-bisecting base position (completely independent of outfield formation shifts).
 */
export function computeGkBasePosition(team: TeamId, ballX: number, ballY: number): [number, number] {
  const ownGoalX = team === 'HOME' ? -PITCH_HALF_L : PITCH_HALF_L;
  const ownGoalY = 0;
  const dx = ballX - ownGoalX;
  const dy = ballY - ownGoalY;
  const d = Math.hypot(dx, dy) || 1;
  const depth = clamp(0.12 * d, 0.8, 3.5);
  return [
    clamp(ownGoalX + (dx / d) * depth, -(PITCH_HALF_L - 0.55), PITCH_HALF_L - 0.55),
    clamp(ownGoalY + (dy / d) * depth, -3.2, 3.2),
  ];
}

/**
 * Hard spatial cover leash in team-local X (SPEC P0-11).
 */
export function getCoverMaxLocalX(player: PlayerRuntime, ballLocalX: number): number {
  const [anchorLx] = toTeamLocal(player.team, player.anchorX, player.anchorY);
  return Math.min(anchorLx + 3.0, ballLocalX - 1.0);
}

/**
 * Updates tactical phase (with mastery delay), anchors, and joint spatial assignments for both teams.
 */
export function updateTacticsForMatch(state: MatchState, forceImmediate = false): void {
  updateTeamTactics(state, state.home, forceImmediate);
  updateTeamTactics(state, state.away, forceImmediate);
}

function updateTeamTactics(state: MatchState, ts: TeamRuntimeState, forceImmediate: boolean): void {
  const team = ts.team;
  if (ts.activeShout && state.tick >= ts.activeShout.expiresAtTick) {
    ts.activeShout = null;
  }

  // Determine desired team phase
  const desiredPhase: TeamPhase = state.possession.controllingTeam === team ? 'ATTACK' : 'DEFEND';

  // Detect breakaway emergency (opponent carrier past all our outfielders -> bypass mastery lag!)
  const [ballLx, ballLy] = toTeamLocal(team, state.ball.x, state.ball.y);
  let isBreakawayEmergency = false;
  if (desiredPhase === 'DEFEND' && ballLx < -6.0) {
    let defendersGoalSide = 0;
    for (let i = 0; i < state.players.length; i++) {
      const p = state.players[i];
      if (p.team !== team || p.phys.isGk) continue;
      const [plx] = toTeamLocal(team, p.x, p.y);
      if (plx <= ballLx + 1.0) defendersGoalSide++;
    }
    if (defendersGoalSide === 0) isBreakawayEmergency = true;
  }

  // Mastery delay: only schedule PendingPhase when desiredPhase actually changes (SPEC P1-09)
  if (desiredPhase !== ts.phase) {
    const delayTicks = (forceImmediate || isBreakawayEmergency) ? 0 : Math.round(27 - 22 * clamp(ts.mastery, 0, 1));
    if (delayTicks === 0) {
      ts.phase = desiredPhase;
      ts.pendingPhase = null;
      sampleAnchorDrift(state, ts);
    } else if (!ts.pendingPhase || ts.pendingPhase.desiredPhase !== desiredPhase) {
      ts.pendingPhase = {
        desiredPhase,
        applyAtTick: state.tick + delayTicks,
      };
    } else if (state.tick >= ts.pendingPhase.applyAtTick) {
      ts.phase = desiredPhase;
      ts.pendingPhase = null;
      sampleAnchorDrift(state, ts);
    }
  } else {
    ts.pendingPhase = null;
  }

  const eff = deriveTactics(ts.formation, ts.phase, ts.activeShout, state.tick, ts.mentality);
  ts.freeRadius = eff.freeRadius;
  ts.tetherStrength = eff.tetherStrength;
  const tpl = FORMATION_TEMPLATES[ts.formation];

  const teamPlayers = state.players.filter((p) => p.team === team);
  const outfield = teamPlayers.filter((p) => !p.phys.isGk);
  const gk = teamPlayers.find((p) => p.phys.isGk);
  const oppOutfield = state.players.filter((p) => p.team !== team && !p.phys.isGk);

  // 1) Update GK base anchor (independent of outfield formation shifts)
  if (gk) {
    const [gx, gy] = computeGkBasePosition(team, state.ball.x, state.ball.y);
    gk.anchorX = gx;
    gk.anchorY = gy;
    gk.isCoverOwner = false;
    gk.isPrimaryPresser = false;
    gk.pressAllowed = false;
    gk.markedOppSlot = -1;
    gk.forcedAction = 'NONE';
  }

  // 2) Update outfield dynamic anchors in team-local frame
  for (let i = 0; i < outfield.length; i++) {
    const p = outfield[i];
    const spec = tpl.outfieldAnchors[i] ?? tpl.outfieldAnchors[0];
    const ySign = spec.y > 0.5 ? 1 : spec.y < -0.5 ? -1 : 0;
    const rawLx = spec.x + tpl.shiftKx * eff.shiftKxScale * ballLx + eff.phaseOffsetX + eff.mentalityOffsetX + eff.shoutOffsetX + ts.anchorDriftX;
    const rawLy = spec.y + tpl.shiftKy * ballLy + ySign * eff.shoutWidthBoost + ts.anchorDriftY;
    const clampedLx = clamp(rawLx, -17.0, 17.0);
    const clampedLy = clamp(rawLy, -10.5, 10.5);
    const [wx, wy] = fromTeamLocal(team, clampedLx, clampedLy);
    p.anchorX = wx;
    p.anchorY = wy;
    p.isCoverOwner = false;
    p.isPrimaryPresser = false;
    p.pressAllowed = false;
    p.markedOppSlot = -1;
    p.forcedAction = 'NONE';
  }

  // 3) Forced deterministic Receive / ChaseLooseBall (SPEC P0-04)
  const pos = state.possession;
  if (pos.phase === 'IN_FLIGHT' && pos.controllingTeam === team && pos.intendedReceiverId) {
    const rec = teamPlayers.find((p) => p.player.id === pos.intendedReceiverId);
    if (rec && !rec.phys.isGk) {
      rec.forcedAction = 'RECEIVE';
      // Intercept current ball trajectory ~0.35s ahead or where ball stops
      const bSpeed = Math.hypot(state.ball.vx, state.ball.vy);
      if (bSpeed > 0.5) {
        const leadT = Math.min(0.45, dist2(rec.x, rec.y, state.ball.x, state.ball.y) / Math.max(4.0, bSpeed));
        rec.forcedTargetX = clamp(state.ball.x + state.ball.vx * leadT, -(PITCH_HALF_L - 0.5), PITCH_HALF_L - 0.5);
        rec.forcedTargetY = clamp(state.ball.y + state.ball.vy * leadT, -(PITCH_HALF_W - 0.5), PITCH_HALF_W - 0.5);
      } else {
        rec.forcedTargetX = state.ball.x;
        rec.forcedTargetY = state.ball.y;
      }
    }
  } else if (pos.phase === 'LOOSE' || (pos.phase === 'IN_FLIGHT' && pos.controllingTeam !== team)) {
    // Assign single lowest-ETA outfielder (or GK if ball is in own box and closer) to ChaseLooseBall
    let bestChaser: PlayerRuntime | null = null;
    let bestEta = 1e9;
    const candidates = outfield.length > 0 ? outfield : teamPlayers;
    for (let i = 0; i < candidates.length; i++) {
      const p = candidates[i];
      if (state.tick < p.recaptureLockUntil) continue;
      const eta = estimatePlayerETA(p, state.ball.x, state.ball.y, state.config.stamina.enabled, state.tick);
      if (eta < bestEta - 1e-6 || (Math.abs(eta - bestEta) <= 1e-6 && (!bestChaser || p.slotIndex < bestChaser.slotIndex))) {
        bestEta = eta;
        bestChaser = p;
      }
    }
    if (bestChaser) {
      bestChaser.forcedAction = 'CHASE_LOOSE';
      bestChaser.forcedTargetX = clamp(state.ball.x + state.ball.vx * 0.25, -(PITCH_HALF_L - 0.5), PITCH_HALF_L - 0.5);
      bestChaser.forcedTargetY = clamp(state.ball.y + state.ball.vy * 0.25, -(PITCH_HALF_W - 0.5), PITCH_HALF_W - 0.5);
    }
  }

  // 4) Sequential Joint Primary-Presser -> Cover -> Secondary-Press -> Mark assignment
  // Guarantee: when opponent controls the ball, ALWAYS assign the single lowest-ETA outfielder
  // to the ball FIRST as isPrimaryPresser (preventing corner/byline uncontested standoffs even in PARK_THE_BUS!).
  const kCoverEff = Math.min(eff.kCover, Math.max(0, outfield.length - 1));
  const kPressEff = Math.min(eff.kPress, Math.max(1, outfield.length - kCoverEff));
  ts.kCoverEff = kCoverEff;
  ts.kPressEff = kPressEff;

  const sortedByDepth = [...outfield].sort((a, b) => {
    const [ax] = toTeamLocal(team, a.x, a.y);
    const [bx] = toTeamLocal(team, b.x, b.y);
    if (Math.abs(ax - bx) > 0.15) return ax - bx;
    return a.slotIndex - b.slotIndex;
  });

  const coverSet = new Set<number>();
  let primaryPresser: PlayerRuntime | null = null;

  if (desiredPhase === 'DEFEND' && outfield.length > 0) {
    // Pick the single lowest-ETA outfielder to the ball carrier (or ball) FIRST!
    const carrier = state.possession.ownerId
      ? state.players.find((pl) => pl.player.id === state.possession.ownerId)
      : null;
    const pressTargetX = carrier ? carrier.x : state.ball.x;
    const pressTargetY = carrier ? carrier.y : state.ball.y;

    let bestEta = 1e9;
    for (let i = 0; i < outfield.length; i++) {
      const p = outfield[i];
      const eta = estimatePlayerETA(p, pressTargetX, pressTargetY, state.config.stamina.enabled, state.tick);
      if (
        eta < bestEta - 1e-6 ||
        (Math.abs(eta - bestEta) <= 1e-6 && (!primaryPresser || p.slotIndex < primaryPresser.slotIndex))
      ) {
        bestEta = eta;
        primaryPresser = p;
      }
    }
    if (primaryPresser) {
      primaryPresser.pressAllowed = true;
      primaryPresser.isPrimaryPresser = true;
    }
  }

  // Step 4a: Select up to K_cover deepest outfielders from the remaining pool
  for (let i = 0; i < sortedByDepth.length && coverSet.size < kCoverEff; i++) {
    if (primaryPresser && sortedByDepth[i].slotIndex === primaryPresser.slotIndex) continue;
    sortedByDepth[i].isCoverOwner = true;
    coverSet.add(sortedByDepth[i].slotIndex);
  }

  // Step 4b: Assign any remaining secondary pressers (up to kPressEff total) from non-cover pool
  const extraPressNeeded = Math.max(0, kPressEff - (primaryPresser ? 1 : 0));
  if (extraPressNeeded > 0 && !isBreakawayEmergency) {
    const pressPool = outfield.filter(
      (p) => !coverSet.has(p.slotIndex) && (!primaryPresser || p.slotIndex !== primaryPresser.slotIndex)
    );
    pressPool.sort((a, b) => {
      const aggrA = a.player.position === 'OUTFIELD' ? a.player.style.aggression : 0;
      const aggrB = b.player.position === 'OUTFIELD' ? b.player.style.aggression : 0;
      const scA = dist2(a.x, a.y, state.ball.x, state.ball.y) - 1.5 * aggrA;
      const scB = dist2(b.x, b.y, state.ball.x, state.ball.y) - 1.5 * aggrB;
      if (Math.abs(scA - scB) > 1e-4) return scA - scB;
      return a.slotIndex - b.slotIndex;
    });
    for (let i = 0; i < extraPressNeeded && i < pressPool.length; i++) {
      pressPool[i].pressAllowed = true;
      if (!primaryPresser && i === 0) pressPool[i].isPrimaryPresser = true;
    }
  }

  // Step 4c: Team-level unique Marking assignment for defending outfielders (SPEC P1-10)
  const claimedOpps = new Set<number>();
  const carrierId = state.possession.ownerId;
  const threats = oppOutfield
    .filter((o) => o.player.id !== carrierId)
    .sort((a, b) => {
      // Most dangerous opponent = closest to our goal (lowest team-local X)
      const [ax] = toTeamLocal(team, a.x, a.y);
      const [bx] = toTeamLocal(team, b.x, b.y);
      return ax - bx;
    });

  for (let i = 0; i < threats.length; i++) {
    const threat = threats[i];
    let bestDef: PlayerRuntime | null = null;
    let bestD = 1e9;
    for (let j = 0; j < outfield.length; j++) {
      const d = outfield[j];
      if (d.isPrimaryPresser || d.markedOppSlot >= 0) continue;
      const dist = dist2(d.x, d.y, threat.x, threat.y);
      if (dist < bestD) {
        bestD = dist;
        bestDef = d;
      }
    }
    if (bestDef && !claimedOpps.has(threat.slotIndex)) {
      bestDef.markedOppSlot = threat.slotIndex;
      claimedOpps.add(threat.slotIndex);
    }
  }
}

function sampleAnchorDrift(state: MatchState, ts: TeamRuntimeState): void {
  const amp = 1.2 * (1.0 - clamp(ts.mastery, 0, 1));
  if (amp <= 0.02) {
    ts.anchorDriftX = 0;
    ts.anchorDriftY = 0;
    return;
  }
  const [gx, gy] = hashToGaussian2D({
    matchSeed: state.seed,
    tick: state.tick,
    actorSlot: ts.team === 'HOME' ? 10 : 11,
    targetSlot: 255,
    eventType: RandomEventType.ANCHOR_DRIFT,
    drawIndex: 0,
  }, 1.5);
  ts.anchorDriftX = clamp(gx * amp * 0.5, -amp, amp);
  ts.anchorDriftY = clamp(gy * amp * 0.5, -amp, amp);
}
