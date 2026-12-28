/**
 * Crisp 60fps HTML5 Canvas 2D Pitch Renderer for BOTH:
 *  - 5v5 Match Pitch (40m x 24m horizontal world coordinates per SPEC.md Section 1.1)
 *  - 2v2 + GK / 1v1 + GK Training Half-Pitch (attacking bottom -> top)
 *
 * Supports broadcast display modes ('live' | 'tactical' | 'replay'),
 * optional under-foot stamina arcs (hidden when stamina.enabled === false),
 * subtle AI Algorithm School color cues, automatic nameplate de-cluttering,
 * click hit-testing for live substitutions, and goal flash animation.
 */

import { SCHOOL_META, type BrainSpeciesId } from './radar';

export type PitchLayoutMode = 'match_5v5' | 'training_half';
export type PitchDisplayMode = 'live' | 'tactical' | 'replay';
export type ImpactKind = 'TACKLE' | 'SHOT' | 'SAVE' | 'GOAL' | 'DRIBBLE_BEAT';

export interface ReplayDrawableBuildupLink {
  fromX: number;
  fromY: number;
  toX: number;
  toY: number;
  fromName: string;
  toName: string;
  tick: number;
  kind: 'PASS' | 'WALL_PASS' | 'DRIBBLE_BEAT' | 'SHOT';
}

export interface ReplayDrawableFrameSnap {
  tick: number;
  activeTick: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  ballVy: number;
  ownerId: string | null;
  players: ReadonlyArray<{
    id: string;
    slotIndex: number;
    team: 'HOME' | 'AWAY';
    x: number;
    y: number;
    vx: number;
    vy: number;
    heading: number;
    energyRatio: number;
    isGk: boolean;
  }>;
}

export interface ReplayDrawablePlayerMeta {
  id: string;
  slotIndex: number;
  team: 'HOME' | 'AWAY';
  name: string;
  jerseyNumber: number;
  role: string;
  brainSpecies: BrainSpeciesId;
  isGk: boolean;
}

export interface ReplayDrawableClip {
  triggerType: 'GOAL' | 'SAVE' | 'SHOT';
  minute: number;
  team: 'HOME' | 'AWAY';
  userTeam: 'HOME' | 'AWAY' | null;
  scorerName: string;
  assisterName?: string;
  staminaEnabled: boolean;
  triggerTick: number;
  playersMeta: ReadonlyArray<ReplayDrawablePlayerMeta>;
  buildupLinks: ReadonlyArray<ReplayDrawableBuildupLink>;
  frames: ReadonlyArray<ReplayDrawableFrameSnap>;
  events: ReadonlyArray<{
    tick: number;
    type: string;
    team?: 'HOME' | 'AWAY';
    x: number;
    y: number;
    label?: string;
  }>;
}

export interface ReplayRenderOptions {
  speedLabel?: string;
  showSlowMoBadge?: boolean;
}

interface ImpactRing {
  x: number;
  y: number;
  color: string;
  maxR: number;
  lineWidth: number;
  elapsed: number;
  duration: number;
}

interface ImpactParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  color: string;
  size: number;
  elapsed: number;
  duration: number;
}

interface NetRipple {
  side: 'LEFT' | 'RIGHT';
  color: string;
  elapsed: number;
  duration: number;
}

export interface RenderPlayerToken {
  id: string;
  team: 'HOME' | 'AWAY';
  jerseyNumber: number | string;
  name: string;
  roleLabel?: string;
  /** World meters: x in [-20, 20], y in [-12, 12]; Home attacks +x */
  x: number;
  y: number;
  vx?: number;
  vy?: number;
  /** Heading in radians (world frame) */
  facingRad?: number;
  /** Current stamina ratio [0..1] (only drawn when staminaEnabled === true) */
  staminaRatio?: number;
  isGk?: boolean;
  isSelected?: boolean;
  hasBall?: boolean;
  isActiveParticipant?: boolean;
  hideLabel?: boolean;
  brainSpecies?: BrainSpeciesId;
}

export interface RenderBall {
  x: number;
  y: number;
  vx?: number;
  vy?: number;
  trail?: ReadonlyArray<{ x: number; y: number }>;
}

export interface TacticalOverlayVector {
  kind: 'pass_traveled' | 'pass_predict' | 'run' | 'shot';
  from: { x: number; y: number };
  to: { x: number; y: number };
  control?: { x: number; y: number };
}

export interface TacticalTargetZone {
  x: number;
  y: number;
  rxMeters?: number;
  ryMeters?: number;
}

export interface SkillCallout {
  text: string;
  x: number;
  y: number;
}

export interface GoalFlashState {
  scorerName: string;
  team: 'HOME' | 'AWAY';
  assistText?: string;
  progress: number; // 0..1 (1 = just scored, fades cleanly to 0)
}

export interface PitchRenderState {
  layout: PitchLayoutMode;
  displayMode: PitchDisplayMode;
  staminaEnabled: boolean;
  /**
   * Which team belongs to the human manager during league matches ('HOME' | 'AWAY').
   * When set, the user's team ALWAYS renders in signature Red with a subtle warm-gold halo
   * and crisp orientation cues, while the opponent ALWAYS renders in cool muted Blue.
   * When null/undefined (e.g. neutral exhibition or training), 'HOME' defaults to Red.
   */
  userTeam?: 'HOME' | 'AWAY' | null;
  /** Optional subtle school trim dot on player tokens */
  showSchoolTrim?: boolean;
  players: readonly RenderPlayerToken[];
  ball: RenderBall;
  overlays?: readonly TacticalOverlayVector[];
  targetZone?: TacticalTargetZone | null;
  skillCallout?: SkillCallout | null;
  goalFlash?: GoalFlashState | null;
}

interface ScreenPt {
  x: number;
  y: number;
}

interface FieldRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface HitCircle {
  id: string;
  team: 'HOME' | 'AWAY';
  cx: number;
  cy: number;
  r: number;
}

interface RectBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

const WORLD_L = 40.0; // x in [-20, 20]
const WORLD_W = 24.0; // y in [-12, 12]
const GOAL_HALF_W = 2.2;
const PEN_DEPTH = 5.5;
const PEN_HALF_W = 5.0;
const GOAL_AREA_DEPTH = 2.2;
const GOAL_AREA_HALF_W = 2.8;

const PALETTE = {
  apron: '#123724',
  turfA: '#1B5235',
  turfB: '#1E593A',
  chalk: 'rgba(238, 246, 240, 0.56)',
  chalkStrong: 'rgba(238, 246, 240, 0.86)',
  homeFill: '#DC4C3E',
  homeRing: '#FAF4E8',
  awayFill: '#3B82C4',
  awayRing: '#D9ECFF',
  gkAwayFill: '#B5852A',
  gkAwayRing: '#F6E3B4',
  gold: '#EAB348',
  accent: '#34D37E',
  danger: '#E65D50',
  ink: '#F2F6F3',
  labelBg: 'rgba(13, 20, 16, 0.96)',
};

const FONT_UI = "'PingFang SC', 'Hiragino Sans GB', 'SF Pro Display', 'Helvetica Neue', sans-serif";
const FONT_NUM = "'DIN Alternate', 'SF Pro Display', 'Helvetica Neue', sans-serif";

function staminaArcColor(ratio: number): string {
  if (ratio >= 0.75) return PALETTE.accent;
  if (ratio >= 0.55) return PALETTE.gold;
  return PALETTE.danger;
}

function boxesOverlap(a: RectBox, b: RectBox, pad = 3): boolean {
  return !(
    a.x + a.w + pad < b.x ||
    b.x + b.w + pad < a.x ||
    a.y + a.h + pad < b.y ||
    b.y + b.h + pad < a.y
  );
}

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

export class PitchRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private cssW = 800;
  private cssH = 520;
  private dpr = 1;
  private lastHits: HitCircle[] = [];
  private grainPattern: CanvasPattern | null = null;

  // 60fps Canvas-Level Impact Juice State (zero DOM layout thrash)
  private shakeAmp = 0;
  private shakeDuration = 0;
  private shakeElapsed = 0;
  private shakeDirX = 1;
  private shakeDirY = 0;
  private impactRings: ImpactRing[] = [];
  private impactParticles: ImpactParticle[] = [];
  private netRipples: NetRipple[] = [];
  private lastJuiceTs = 0;
  private impactSeq = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('PitchRenderer: 2D canvas context unavailable');
    }
    this.ctx = ctx;
    this.buildGrainPattern();
    this.resize();
  }

  /** Triggers crisp canvas-level impact juice: damped screen shake, shockwaves, turf sparks & goal-net ripple. */
  triggerImpact(
    kind: ImpactKind,
    worldX: number,
    worldY: number,
    accentColor?: string,
  ): void {
    this.impactSeq += 1;
    const seed = this.impactSeq * 1.6180339;
    const addRing = (color: string, maxR: number, lineWidth: number, duration: number) => {
      this.impactRings.push({ x: worldX, y: worldY, color, maxR, lineWidth, elapsed: 0, duration });
    };
    const addParticles = (count: number, colors: string[], speedMin: number, speedMax: number, size: number, duration: number, biasX = 0) => {
      for (let i = 0; i < count; i++) {
        const ang = (Math.PI * 2 * i) / count + ((seed + i * 0.73) % 0.55);
        const spd = speedMin + (((i * 37 + this.impactSeq * 13) % 100) / 100) * (speedMax - speedMin);
        this.impactParticles.push({
          x: worldX,
          y: worldY,
          vx: Math.cos(ang) * spd + biasX,
          vy: Math.sin(ang) * spd,
          color: colors[i % colors.length],
          size: size * (0.78 + ((i % 3) * 0.16)),
          elapsed: 0,
          duration: duration * (0.82 + ((i % 4) * 0.08)),
        });
      }
    };

    if (kind === 'TACKLE') {
      this.startShake(4, 180, Math.cos(seed), Math.sin(seed));
      addRing(accentColor ?? '#F5E7C6', 2.4, 2.2, 260);
      addParticles(7, ['#FAF4E8', '#EAB348', '#8FE6B5'], 3.2, 7.0, 2.5, 320);
    } else if (kind === 'SHOT') {
      const dirX = worldX >= 0 ? -1 : 1;
      this.startShake(5, 200, dirX, 0.28);
      addRing(accentColor ?? '#F6E09B', 3.0, 2.6, 260);
      addParticles(8, ['#FFF8E2', '#EAB348', '#34D37E'], 4.0, 8.5, 2.6, 300, -dirX * 2.5);
    } else if (kind === 'SAVE') {
      this.startShake(4, 180, worldX >= 0 ? -1 : 1, 0.25);
      addRing(accentColor ?? '#7CE6F8', 3.1, 2.7, 290);
      addRing('#F2F9FF', 2.0, 1.8, 220);
      addParticles(8, ['#A7F3FC', '#E0F7FF', '#FFFFFF'], 3.5, 7.2, 2.4, 340);
    } else if (kind === 'DRIBBLE_BEAT') {
      addRing(accentColor ?? '#EAB348', 2.3, 2.2, 240);
      addParticles(6, ['#F7DC88', '#34D37E', '#FAF4E8'], 2.8, 6.2, 2.2, 280);
    } else if (kind === 'GOAL') {
      const side: 'LEFT' | 'RIGHT' = worldX < 0 ? 'LEFT' : 'RIGHT';
      this.startShake(10, 450, side === 'RIGHT' ? 1 : -1, 0.45);
      const col = accentColor ?? PALETTE.accent;
      addRing(col, 5.2, 3.4, 520);
      addRing(PALETTE.gold, 3.8, 2.4, 420);
      addParticles(18, [col, PALETTE.gold, '#FAF4E8', '#8FF2BE'], 4.5, 12.5, 3.4, 680, side === 'RIGHT' ? -2.2 : 2.2);
      this.netRipples.push({ side, color: col, elapsed: 0, duration: 540 });
    }
  }

  clearImpacts(): void {
    this.shakeAmp = 0;
    this.shakeElapsed = 0;
    this.shakeDuration = 0;
    this.impactRings = [];
    this.impactParticles = [];
    this.netRipples = [];
  }

  private startShake(amp: number, durationMs: number, dirX: number, dirY: number): void {
    const remaining = this.shakeDuration > 0 ? this.shakeAmp * Math.max(0, 1 - this.shakeElapsed / this.shakeDuration) : 0;
    if (amp >= remaining) {
      this.shakeAmp = amp;
      this.shakeDuration = durationMs;
      this.shakeElapsed = 0;
      const len = Math.hypot(dirX, dirY) || 1;
      this.shakeDirX = dirX / len;
      this.shakeDirY = dirY / len;
    }
  }

  private stepImpacts(): { shakeX: number; shakeY: number } {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const dtMs = this.lastJuiceTs > 0 ? Math.min(48, Math.max(4, now - this.lastJuiceTs)) : 16.7;
    this.lastJuiceTs = now;
    const dtSec = dtMs / 1000;

    let shakeX = 0;
    let shakeY = 0;
    if (this.shakeDuration > 0 && this.shakeElapsed < this.shakeDuration) {
      this.shakeElapsed += dtMs;
      const p = Math.min(1, this.shakeElapsed / this.shakeDuration);
      const decay = (1 - p) * (1 - p);
      const wave = Math.sin(p * Math.PI * 5.5);
      const mag = this.shakeAmp * decay * wave;
      shakeX = mag * this.shakeDirX + mag * 0.35 * Math.cos(p * Math.PI * 7.2);
      shakeY = mag * this.shakeDirY + mag * 0.45 * Math.sin(p * Math.PI * 6.4);
      if (p >= 1) {
        this.shakeAmp = 0;
        this.shakeDuration = 0;
      }
    }

    for (let i = this.impactRings.length - 1; i >= 0; i--) {
      this.impactRings[i].elapsed += dtMs;
      if (this.impactRings[i].elapsed >= this.impactRings[i].duration) {
        this.impactRings.splice(i, 1);
      }
    }

    for (let i = this.impactParticles.length - 1; i >= 0; i--) {
      const pt = this.impactParticles[i];
      pt.elapsed += dtMs;
      if (pt.elapsed >= pt.duration) {
        this.impactParticles.splice(i, 1);
        continue;
      }
      pt.x += pt.vx * dtSec;
      pt.y += pt.vy * dtSec;
      const drag = Math.pow(0.08, dtSec);
      pt.vx *= drag;
      pt.vy *= drag;
    }

    for (let i = this.netRipples.length - 1; i >= 0; i--) {
      this.netRipples[i].elapsed += dtMs;
      if (this.netRipples[i].elapsed >= this.netRipples[i].duration) {
        this.netRipples.splice(i, 1);
      }
    }

    return { shakeX, shakeY };
  }

  private buildGrainPattern(): void {
    if (typeof document === 'undefined') return;
    const tile = document.createElement('canvas');
    tile.width = 24;
    tile.height = 24;
    const g = tile.getContext('2d');
    if (!g) return;
    g.strokeStyle = 'rgba(255,255,255,0.018)';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(0, 6);
    g.lineTo(24, 6);
    g.stroke();
    g.strokeStyle = 'rgba(0,0,0,0.025)';
    g.beginPath();
    g.moveTo(0, 18);
    g.lineTo(24, 18);
    g.stroke();
    this.grainPattern = this.ctx.createPattern(tile, 'repeat');
  }

  /** Resizes the backing canvas to match CSS dimensions × devicePixelRatio. */
  resize(explicitW?: number, explicitH?: number): void {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round(explicitW ?? (rect.width || this.canvas.clientWidth || 800)));
    const h = Math.max(200, Math.round(explicitH ?? (rect.height || this.canvas.clientHeight || 520)));
    const dpr = typeof window !== 'undefined' ? Math.min(2.5, window.devicePixelRatio || 1) : 1;

    if (w !== this.cssW || h !== this.cssH || dpr !== this.dpr) {
      this.cssW = w;
      this.cssH = h;
      this.dpr = dpr;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
  }

  /** Hit-tests a pointer event (client coordinates) against rendered player tokens. */
  hitTestPlayer(clientX: number, clientY: number, teamFilter?: 'HOME' | 'AWAY'): string | null {
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let bestId: string | null = null;
    let bestD2 = Infinity;

    for (const h of this.lastHits) {
      if (teamFilter && h.team !== teamFilter) continue;
      const dx = px - h.cx;
      const dy = py - h.cy;
      const hitR = h.r + 7;
      const d2 = dx * dx + dy * dy;
      if (d2 <= hitR * hitR && d2 < bestD2) {
        bestD2 = d2;
        bestId = h.id;
      }
    }
    return bestId;
  }

  private computeFieldRect(layout: PitchLayoutMode): FieldRect {
    const isCompact = this.cssW < 540;
    if (layout === 'training_half') {
      const padX = isCompact ? Math.max(12, this.cssW * 0.032) : Math.max(22, this.cssW * 0.042);
      const padTop = isCompact ? Math.max(22, this.cssH * 0.068) : Math.max(32, this.cssH * 0.068);
      const padBot = isCompact ? Math.max(14, this.cssH * 0.04) : Math.max(20, this.cssH * 0.04);
      return {
        x: padX,
        y: padTop,
        w: this.cssW - padX * 2,
        h: this.cssH - padTop - padBot,
      };
    }
    const padX = isCompact ? Math.max(16, this.cssW * 0.036) : Math.max(30, this.cssW * 0.034);
    const padY = isCompact ? Math.max(14, this.cssH * 0.055) : Math.max(24, this.cssH * 0.052);
    return {
      x: padX,
      y: padY,
      w: this.cssW - padX * 2,
      h: this.cssH - padY * 2,
    };
  }

  /**
   * Maps world meters (x in [-20, 20], y in [-12, 12]) to canvas CSS pixels.
   * - match_5v5: horizontal (+x right, +y down)
   * - training_half: attacking half x in [0, 20] rotated vertical so x=+20 (goal) is at TOP!
   */
  private worldToScreen(wx: number, wy: number, field: FieldRect, layout: PitchLayoutMode): ScreenPt {
    if (layout === 'training_half') {
      // Half pitch: x in [0, 20] maps bottom -> top; y in [-12, 12] maps left -> right
      const nx = (wy + WORLD_W / 2) / WORLD_W;
      const ny = 1 - Math.max(-0.08, Math.min(1.08, wx / (WORLD_L / 2)));
      return {
        x: field.x + nx * field.w,
        y: field.y + ny * field.h,
      };
    }
    const nx = (wx + WORLD_L / 2) / WORLD_L;
    const ny = (wy + WORLD_W / 2) / WORLD_W;
    return {
      x: field.x + nx * field.w,
      y: field.y + ny * field.h,
    };
  }

  private facingToScreenRad(facingRad: number, layout: PitchLayoutMode): number {
    // In training_half, +x (0 rad) points UP (-PI/2), +y (+PI/2) points RIGHT (0)
    if (layout === 'training_half') {
      return facingRad - Math.PI / 2;
    }
    return facingRad;
  }

  render(state: PitchRenderState): void {
    this.resize();
    const ctx = this.ctx;
    const { shakeX, shakeY } = this.stepImpacts();
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    if (shakeX !== 0 || shakeY !== 0) {
      ctx.translate(shakeX, shakeY);
    }

    const field = this.computeFieldRect(state.layout);
    this.drawTurfAndMarkings(ctx, field, state.layout, state.userTeam ?? null);

    // Goal-net impact ripple wave
    if (state.layout === 'match_5v5' && this.netRipples.length > 0) {
      this.drawNetRipples(ctx, field);
    }

    // Tactical / Replay overlays (hidden in pure 'live' mode so live never shows unrequested future lines)
    if (state.displayMode !== 'live') {
      if (state.targetZone) {
        this.drawTargetZone(ctx, state.targetZone, field, state.layout);
      }
      if (state.overlays && state.overlays.length > 0) {
        for (const ov of state.overlays) {
          this.drawOverlayVector(ctx, ov, field, state.layout);
        }
      }
    } else if (state.overlays && state.overlays.length > 0) {
      // In 'live' mode, only draw already-traveled trails if explicitly supplied
      for (const ov of state.overlays) {
        if (ov.kind === 'pass_traveled') {
          this.drawOverlayVector(ctx, ov, field, state.layout);
        }
      }
    }

    // Ball motion trail (enhanced glowing comet on high-velocity shots/laser passes)
    if (state.ball.trail && state.ball.trail.length > 1) {
      const ballSpeed = Math.hypot(state.ball.vx ?? 0, state.ball.vy ?? 0);
      this.drawBallTrail(ctx, state.ball.trail, field, state.layout, ballSpeed);
    }

    // Draw players & collect hit targets + smart nameplate priority layout
    this.drawPlayers(ctx, state, field);

    // Impact shockwave rings & turf spark/celebratory burst particles
    if (this.impactRings.length > 0 || this.impactParticles.length > 0) {
      this.drawActiveImpacts(ctx, field, state.layout);
    }

    // Draw ball on top of player feet
    const bPt = this.worldToScreen(state.ball.x, state.ball.y, field, state.layout);
    const isCompact = this.cssW < 540;
    const ballR = isCompact
      ? state.layout === 'training_half'
        ? 6.6
        : 6.0
      : state.layout === 'training_half'
        ? 8.5
        : 8.0;
    this.drawBall(ctx, bPt.x, bPt.y, ballR);

    // Optional Skill Trigger callout pill
    if (state.skillCallout) {
      this.drawSkillCallout(ctx, state.skillCallout, field, state.layout);
    }

    // Subtle top-center orientation & attack-direction cue pill (never collides with top-left shout or top-right mode pills)
    if (state.layout === 'match_5v5' && state.userTeam) {
      this.drawOrientationCue(ctx, field, state.userTeam);
    }

    // Optional Goal Flash celebration banner
    if (state.goalFlash && state.goalFlash.progress > 0.01) {
      this.drawGoalFlash(ctx, state.goalFlash, state.userTeam ?? null);
    }

    ctx.restore();
  }

  /** Renders a HighlightClip frame directly onto this renderer's canvas (used for auto slow-mo & Replays view). */
  renderReplayClip(clip: ReplayDrawableClip, frameIndex: number, opts?: ReplayRenderOptions): void {
    this.resize();
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    renderReplayFrameOnContext(
      ctx,
      { x: 0, y: 0, w: this.cssW, h: this.cssH },
      clip,
      frameIndex,
      opts,
      this.grainPattern,
    );
    ctx.restore();
  }

  private drawTurfAndMarkings(
    ctx: CanvasRenderingContext2D,
    field: FieldRect,
    layout: PitchLayoutMode,
    userTeam: 'HOME' | 'AWAY' | null = null,
  ): void {
    // Apron
    ctx.fillStyle = PALETTE.apron;
    ctx.fillRect(0, 0, this.cssW, this.cssH);

    // Mowed grass stripes
    if (layout === 'training_half') {
      const bands = 8;
      const bh = field.h / bands;
      for (let i = 0; i < bands; i++) {
        ctx.fillStyle = i % 2 === 0 ? PALETTE.turfA : PALETTE.turfB;
        ctx.fillRect(field.x, field.y + i * bh, field.w, bh + 0.6);
      }
    } else {
      const bands = 10;
      const bw = field.w / bands;
      for (let i = 0; i < bands; i++) {
        ctx.fillStyle = i % 2 === 0 ? PALETTE.turfA : PALETTE.turfB;
        ctx.fillRect(field.x + i * bw, field.y, bw + 0.6, field.h);
      }
    }

    if (this.grainPattern) {
      ctx.fillStyle = this.grainPattern;
      ctx.fillRect(field.x, field.y, field.w, field.h);
    }

    // Floodlight radial glow
    const gx = this.cssW * 0.5;
    const gy = layout === 'training_half' ? this.cssH * 0.2 : this.cssH * 0.5;
    const grad = ctx.createRadialGradient(gx, gy, 20, gx, gy, Math.max(this.cssW, this.cssH) * 0.68);
    grad.addColorStop(0, 'rgba(228, 250, 235, 0.085)');
    grad.addColorStop(1, 'rgba(9, 27, 17, 0.28)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, this.cssW, this.cssH);

    // Restrained chalk pitch lines
    ctx.strokeStyle = PALETTE.chalk;
    ctx.lineWidth = 1.85;
    ctx.strokeRect(field.x, field.y, field.w, field.h);

    if (layout === 'training_half') {
      const sx = field.w / WORLD_W;
      const sy = field.h / (WORLD_L / 2);
      const midX = field.x + field.w / 2;

      // Top Goal Net (unified 22% visual opening or true 4.4m scaled cleanly)
      const gw = Math.max(field.w * 0.21, GOAL_HALF_W * 2 * sx);
      const gh = Math.min(24, field.y - 6);
      const goalX = midX - gw / 2;
      this.drawGoalNet(ctx, goalX, field.y - gh, gw, gh, true);

      // Penalty box & 6-yard box
      const pbW = Math.min(field.w * 0.58, PEN_HALF_W * 2 * sx * 1.25);
      const pbH = PEN_DEPTH * sy;
      ctx.strokeRect(midX - pbW / 2, field.y, pbW, pbH);

      const gbW = Math.min(pbW * 0.56, GOAL_AREA_HALF_W * 2 * sx * 1.2);
      const gbH = GOAL_AREA_DEPTH * sy;
      ctx.strokeRect(midX - gbW / 2, field.y, gbW, gbH);

      // Penalty spot & D-arc
      ctx.fillStyle = 'rgba(238, 246, 240, 0.65)';
      ctx.beginPath();
      ctx.arc(midX, field.y + pbH * 0.72, 3.1, 0, Math.PI * 2);
      ctx.fill();

      ctx.beginPath();
      ctx.arc(midX, field.y + pbH * 0.72, pbH * 0.44, 0.21 * Math.PI, 0.79 * Math.PI);
      ctx.stroke();

      // Bottom halfway circle arc (unified 13.5% proportion)
      const ccR = field.w * 0.135;
      ctx.beginPath();
      ctx.arc(midX, field.y + field.h, ccR, Math.PI, Math.PI * 2);
      ctx.stroke();

      // Top corner arcs
      ctx.beginPath();
      ctx.arc(field.x, field.y, 13, 0, Math.PI / 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(field.x + field.w, field.y, 13, Math.PI / 2, Math.PI);
      ctx.stroke();
    } else {
      const sx = field.w / WORLD_L;
      const sy = field.h / WORLD_W;
      const midX = field.x + field.w / 2;
      const midY = field.y + field.h / 2;

      // Halfway line & center circle
      ctx.beginPath();
      ctx.moveTo(midX, field.y);
      ctx.lineTo(midX, field.y + field.h);
      ctx.stroke();

      const ccR = field.h * 0.135;
      ctx.beginPath();
      ctx.arc(midX, midY, ccR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = 'rgba(238, 246, 240, 0.65)';
      ctx.beginPath();
      ctx.arc(midX, midY, 3.4, 0, Math.PI * 2);
      ctx.fill();

      const pbW = PEN_DEPTH * sx;
      const pbH = PEN_HALF_W * 2 * sy;
      const gbW = GOAL_AREA_DEPTH * sx;
      const gbH = GOAL_AREA_HALF_W * 2 * sy;
      const goalH = Math.max(field.h * 0.21, GOAL_HALF_W * 2 * sy);
      const goalDepth = Math.min(22, field.x - 6);

      // Left penalty box & goal
      ctx.strokeRect(field.x, midY - pbH / 2, pbW, pbH);
      ctx.strokeRect(field.x, midY - gbH / 2, gbW, gbH);
      ctx.beginPath();
      ctx.arc(field.x + pbW * 0.7, midY, 3.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(field.x + pbW * 0.7, midY, pbW * 0.45, -0.32 * Math.PI, 0.32 * Math.PI);
      ctx.stroke();
      this.drawGoalNet(ctx, field.x - goalDepth, midY - goalH / 2, goalDepth, goalH, false);

      // Right penalty box & goal
      ctx.strokeRect(field.x + field.w - pbW, midY - pbH / 2, pbW, pbH);
      ctx.strokeRect(field.x + field.w - gbW, midY - gbH / 2, gbW, gbH);
      ctx.beginPath();
      ctx.arc(field.x + field.w - pbW * 0.7, midY, 3.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(field.x + field.w - pbW * 0.7, midY, pbW * 0.45, 0.68 * Math.PI, 1.32 * Math.PI);
      ctx.stroke();
      this.drawGoalNet(ctx, field.x + field.w, midY - goalH / 2, goalDepth, goalH, false);

      // Corner arcs
      const cr = 13;
      ctx.beginPath(); ctx.arc(field.x, field.y, cr, 0, Math.PI / 2); ctx.stroke();
      ctx.beginPath(); ctx.arc(field.x + field.w, field.y, cr, Math.PI / 2, Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.arc(field.x, field.y + field.h, cr, -Math.PI / 2, 0); ctx.stroke();
      ctx.beginPath(); ctx.arc(field.x + field.w, field.y + field.h, cr, Math.PI, 1.5 * Math.PI); ctx.stroke();

      // Subtle low-opacity goal-area turf watermarks so Away right-to-left attack is unmistakable
      if (userTeam) {
        const isCompact = this.cssW < 540;
        ctx.save();
        ctx.font = `700 ${isCompact ? 9.5 : 11}px ${FONT_UI}`;
        ctx.textBaseline = 'bottom';
        const leftIsOurs = userTeam === 'HOME';
        const labelY = midY - pbH / 2 - (isCompact ? 4 : 7);

        ctx.textAlign = 'left';
        ctx.fillStyle = leftIsOurs ? 'rgba(248, 224, 214, 0.36)' : 'rgba(234, 198, 108, 0.44)';
        ctx.fillText(leftIsOurs ? '我方球门' : '◂ 攻向球门', field.x + 5, labelY);

        ctx.textAlign = 'right';
        ctx.fillStyle = leftIsOurs ? 'rgba(234, 198, 108, 0.44)' : 'rgba(248, 224, 214, 0.36)';
        ctx.fillText(leftIsOurs ? '攻向球门 ▸' : '我方球门', field.x + field.w - 5, labelY);
        ctx.restore();
      }
    }
  }

  private drawOrientationCue(
    ctx: CanvasRenderingContext2D,
    field: FieldRect,
    userTeam: 'HOME' | 'AWAY',
  ): void {
    const isCompact = this.cssW < 540;
    const text = isCompact
      ? userTeam === 'HOME'
        ? '我方(红) 进攻 →'
        : '← 我方(红) 进攻'
      : userTeam === 'HOME'
        ? '我方（红队）· 主场进攻 →'
        : '← 我方（红队）· 客场进攻';
    ctx.save();
    ctx.font = `600 ${isCompact ? 10 : 11.5}px ${FONT_UI}`;
    const textW = ctx.measureText(text).width;
    const dotPad = isCompact ? 11 : 14;
    const pillW = Math.ceil(textW) + dotPad + (isCompact ? 14 : 20);
    const pillH = isCompact ? 20 : 24;
    const px = Math.round(field.x + (field.w - pillW) / 2);
    const py = isCompact ? Math.max(4, Math.round(field.y + 3)) : Math.max(8, Math.round(field.y + 8));

    roundRectPath(ctx, px, py, pillW, pillH, pillH / 2);
    ctx.fillStyle = 'rgba(11, 20, 15, 0.86)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(220, 76, 62, 0.58)';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Signature Red team indicator dot
    ctx.fillStyle = PALETTE.homeFill;
    ctx.strokeStyle = PALETTE.homeRing;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(px + (isCompact ? 10 : 13), py + pillH / 2, isCompact ? 3.2 : 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#F6F0E8';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, px + (isCompact ? 18 : 23), py + pillH / 2 + 0.5);
    ctx.restore();
  }

  private drawGoalNet(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    horizontal: boolean,
  ): void {
    ctx.save();
    ctx.fillStyle = 'rgba(11, 31, 20, 0.8)';
    ctx.fillRect(x, y, w, h);

    ctx.strokeStyle = 'rgba(238, 246, 240, 0.2)';
    ctx.lineWidth = 1;
    const step = horizontal ? 12 : 10;
    for (let gx = x + step; gx < x + w; gx += step) {
      ctx.beginPath(); ctx.moveTo(gx, y); ctx.lineTo(gx, y + h); ctx.stroke();
    }
    for (let gy = y + 8; gy < y + h; gy += 8) {
      ctx.beginPath(); ctx.moveTo(x, gy); ctx.lineTo(x + w, gy); ctx.stroke();
    }

    ctx.strokeStyle = PALETTE.chalkStrong;
    ctx.lineWidth = 2.1;
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }

  private drawTargetZone(
    ctx: CanvasRenderingContext2D,
    zone: TacticalTargetZone,
    field: FieldRect,
    layout: PitchLayoutMode,
  ): void {
    const pt = this.worldToScreen(zone.x, zone.y, field, layout);
    const scale = layout === 'training_half' ? field.w / WORLD_W : field.w / WORLD_L;
    const rx = (zone.rxMeters ?? 1.8) * scale;
    const ry = (zone.ryMeters ?? 1.15) * scale;

    ctx.save();
    ctx.fillStyle = 'rgba(234, 179, 72, 0.10)';
    ctx.strokeStyle = 'rgba(234, 179, 72, 0.48)';
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.ellipse(pt.x, pt.y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(234, 179, 72, 0.24)';
    ctx.strokeStyle = PALETTE.gold;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  private drawOverlayVector(
    ctx: CanvasRenderingContext2D,
    ov: TacticalOverlayVector,
    field: FieldRect,
    layout: PitchLayoutMode,
  ): void {
    const p0 = this.worldToScreen(ov.from.x, ov.from.y, field, layout);
    const p1 = this.worldToScreen(ov.to.x, ov.to.y, field, layout);
    const pc = ov.control ? this.worldToScreen(ov.control.x, ov.control.y, field, layout) : null;

    ctx.save();
    let color = PALETTE.gold;
    let dash: number[] = [7, 5];
    let width = 2.5;
    let drawHead = true;

    if (ov.kind === 'pass_traveled') {
      color = PALETTE.gold;
      dash = [];
      width = 2.6;
      drawHead = false;
    } else if (ov.kind === 'run') {
      color = PALETTE.ink;
      dash = [5, 4];
      width = 2.25;
    } else if (ov.kind === 'shot') {
      color = PALETTE.accent;
      dash = [4, 4];
      width = 2.3;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    if (pc) {
      ctx.quadraticCurveTo(pc.x, pc.y, p1.x, p1.y);
    } else {
      ctx.lineTo(p1.x, p1.y);
    }
    ctx.stroke();

    if (drawHead) {
      const refX = pc ? pc.x : p0.x;
      const refY = pc ? pc.y : p0.y;
      const ang = Math.atan2(p1.y - refY, p1.x - refX);
      const headLen = 9.5;
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x - headLen * Math.cos(ang - 0.42), p1.y - headLen * Math.sin(ang - 0.42));
      ctx.lineTo(p1.x - headLen * Math.cos(ang + 0.42), p1.y - headLen * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  private drawBallTrail(
    ctx: CanvasRenderingContext2D,
    trail: ReadonlyArray<{ x: number; y: number }>,
    field: FieldRect,
    layout: PitchLayoutMode,
    ballSpeed = 0,
  ): void {
    const isShotComet = ballSpeed >= 11.5;
    ctx.save();
    for (let i = 1; i < trail.length; i++) {
      const a = this.worldToScreen(trail[i - 1].x, trail[i - 1].y, field, layout);
      const b = this.worldToScreen(trail[i].x, trail[i].y, field, layout);
      const ratio = i / trail.length;
      if (isShotComet) {
        ctx.strokeStyle = `rgba(234, 179, 72, ${(ratio * 0.42).toFixed(2)})`;
        ctx.lineWidth = 4.2 + ratio * 4.4;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      ctx.strokeStyle = isShotComet
        ? `rgba(255, 248, 224, ${(ratio * 0.78).toFixed(2)})`
        : `rgba(250, 252, 250, ${(ratio * 0.45).toFixed(2)})`;
      ctx.lineWidth = (isShotComet ? 2.2 : 1.5) + ratio * (isShotComet ? 3.2 : 2.2);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawNetRipples(ctx: CanvasRenderingContext2D, field: FieldRect): void {
    const sy = field.h / WORLD_W;
    const midY = field.y + field.h / 2;
    const goalH = Math.max(field.h * 0.21, GOAL_HALF_W * 2 * sy);
    const goalDepth = Math.min(22, field.x - 6);

    ctx.save();
    for (const nr of this.netRipples) {
      const p = Math.min(1, nr.elapsed / nr.duration);
      const alpha = (1 - p) * 0.75;
      const gx = nr.side === 'LEFT' ? field.x - goalDepth : field.x + field.w;
      const gy = midY - goalH / 2;
      const bulge = Math.sin(p * Math.PI * 3.5) * (1 - p) * 7;

      ctx.fillStyle = nr.color;
      ctx.globalAlpha = alpha * 0.28;
      ctx.fillRect(gx - (nr.side === 'LEFT' ? bulge : 0), gy - 3, goalDepth + Math.abs(bulge), goalH + 6);

      ctx.globalAlpha = alpha;
      ctx.strokeStyle = nr.color;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      const edgeX = nr.side === 'LEFT' ? gx - bulge : gx + goalDepth + bulge;
      ctx.moveTo(nr.side === 'LEFT' ? field.x : field.x + field.w, gy);
      ctx.quadraticCurveTo(edgeX, midY, nr.side === 'LEFT' ? field.x : field.x + field.w, gy + goalH);
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawActiveImpacts(
    ctx: CanvasRenderingContext2D,
    field: FieldRect,
    layout: PitchLayoutMode,
  ): void {
    const pxPerMeter = layout === 'training_half' ? field.w / WORLD_W : field.w / WORLD_L;
    ctx.save();
    for (const ring of this.impactRings) {
      const p = Math.min(1, ring.elapsed / ring.duration);
      const ease = 1 - Math.pow(1 - p, 2.2);
      const pt = this.worldToScreen(ring.x, ring.y, field, layout);
      const rad = Math.max(5, ring.maxR * pxPerMeter * ease);
      ctx.globalAlpha = (1 - p) * 0.85;
      ctx.strokeStyle = ring.color;
      ctx.lineWidth = Math.max(1, ring.lineWidth * (1 - p * 0.55));
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, rad, 0, Math.PI * 2);
      ctx.stroke();
    }

    for (const pt of this.impactParticles) {
      const p = Math.min(1, pt.elapsed / pt.duration);
      const sc = this.worldToScreen(pt.x, pt.y, field, layout);
      ctx.globalAlpha = Math.max(0, 1 - p * p);
      ctx.fillStyle = pt.color;
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, Math.max(1.1, pt.size * (1 - p * 0.45)), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  private drawPlayers(
    ctx: CanvasRenderingContext2D,
    state: PitchRenderState,
    field: FieldRect,
  ): void {
    this.lastHits = [];
    const isCompact = this.cssW < 540;
    const baseR = isCompact
      ? Math.max(11.5, Math.min(15.5, this.cssW * (state.layout === 'training_half' ? 0.043 : 0.036)))
      : state.layout === 'training_half'
        ? 19.5
        : 18.5;
    const effectiveUserTeam: 'HOME' | 'AWAY' = state.userTeam ?? 'HOME';
    const isUserControlled = (team: 'HOME' | 'AWAY'): boolean => team === effectiveUserTeam;

    // 1. Draw tokens first (opponent first, user team on top so our 5 players read crisply)
    const ordered = [...state.players].sort((a, b) => {
      const ua = isUserControlled(a.team) ? 1 : 0;
      const ub = isUserControlled(b.team) ? 1 : 0;
      return ua - ub;
    });
    const tokenCoords = new Map<string, { x: number; y: number; r: number }>();

    for (const p of ordered) {
      const isUser = isUserControlled(p.team);
      const pt = this.worldToScreen(p.x, p.y, field, state.layout);
      const r =
        p.isGk && state.layout === 'training_half'
          ? baseR - (isCompact ? 1.8 : 3)
          : !isUser
            ? baseR - 0.8
            : baseR;
      tokenCoords.set(p.id, { x: pt.x, y: pt.y, r });
      this.lastHits.push({ id: p.id, team: p.team, cx: pt.x, cy: pt.y, r });

      const fill = isUser
        ? PALETTE.homeFill
        : p.isGk && state.layout === 'training_half'
          ? PALETTE.gkAwayFill
          : PALETTE.awayFill;
      const ring = isUser
        ? PALETTE.homeRing
        : p.isGk && state.layout === 'training_half'
          ? PALETTE.gkAwayRing
          : PALETTE.awayRing;

      // Consistent bottom-right floodlight shadow
      ctx.fillStyle = 'rgba(5, 17, 10, 0.48)';
      ctx.beginPath();
      ctx.ellipse(pt.x + 2.4, pt.y + r + 1.8, r * 0.94, r * 0.34, 0, 0, Math.PI * 2);
      ctx.fill();

      // Subtle facing wedge
      if (typeof p.facingRad === 'number') {
        const ang = this.facingToScreenRad(p.facingRad, state.layout);
        const outer = r + (isCompact ? 9 : 12.5);
        ctx.fillStyle = isUser ? 'rgba(250, 244, 232, 0.10)' : 'rgba(217, 236, 255, 0.07)';
        ctx.beginPath();
        ctx.moveTo(pt.x, pt.y);
        ctx.arc(pt.x, pt.y, outer, ang - 0.42, ang + 0.42);
        ctx.closePath();
        ctx.fill();
      }

      // Subtle bright warm-gold / warm-white outer halo ring on USER's 5 players when userTeam is set
      if (state.userTeam && isUser) {
        ctx.save();
        ctx.strokeStyle = 'rgba(250, 230, 178, 0.42)';
        ctx.lineWidth = isCompact ? 1.3 : 1.6;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r + (isCompact ? 2.4 : 3.2), 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Optional under-foot stamina arc (ONLY when staminaEnabled === true!)
      if (state.staminaEnabled && typeof p.staminaRatio === 'number') {
        const muted = !isUser;
        const arcR = r + (isCompact ? 4.2 : 5.8);
        const startRad = (12 * Math.PI) / 180;
        const endRad = (168 * Math.PI) / 180;
        const ratio = Math.max(0.06, Math.min(1, p.staminaRatio));

        ctx.save();
        ctx.lineCap = 'round';
        ctx.strokeStyle = muted ? 'rgba(7, 18, 12, 0.40)' : 'rgba(7, 18, 12, 0.78)';
        ctx.lineWidth = isCompact ? 3.2 : 4.3;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, arcR, startRad, endRad, false);
        ctx.stroke();

        const fillEnd = endRad - (endRad - startRad) * ratio;
        ctx.strokeStyle = muted ? 'rgba(139, 178, 214, 0.45)' : staminaArcColor(ratio);
        ctx.lineWidth = muted ? (isCompact ? 1.7 : 2.1) : isCompact ? 2.4 : 3.1;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, arcR, endRad, fillEnd, true);
        ctx.stroke();
        ctx.restore();
      }

      // Selection ring (e.g. selected outgoing substitution target)
      if (p.isSelected) {
        ctx.save();
        ctx.strokeStyle = 'rgba(234, 179, 72, 0.86)';
        ctx.lineWidth = isCompact ? 1.5 : 1.75;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r + (isCompact ? 6.5 : 9.0), 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Main kit circle
      ctx.fillStyle = fill;
      ctx.strokeStyle = ring;
      ctx.lineWidth = isUser ? (isCompact ? 1.85 : 2.25) : isCompact ? 1.55 : 1.9;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Subtle inner rim
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, Math.max(4, r - 3.4), 0, Math.PI * 2);
      ctx.stroke();

      // Optional restrained AI school accent micro-dot at top-right rim (always on USER's team)
      if (state.showSchoolTrim && p.brainSpecies && isUser) {
        const meta = SCHOOL_META[p.brainSpecies];
        if (meta) {
          const dx = pt.x + (r - 1) * Math.cos(-Math.PI / 4);
          const dy = pt.y + (r - 1) * Math.sin(-Math.PI / 4);
          ctx.fillStyle = meta.accentHex;
          ctx.strokeStyle = '#0C110F';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(dx, dy, isCompact ? 2.6 : 3.4, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      // Jersey number
      ctx.fillStyle = '#FAF8F5';
      ctx.font = `700 ${Math.max(10, Math.round(r * 0.85))}px ${FONT_NUM}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(p.jerseyNumber), pt.x, pt.y + 0.8);
    }

    // 2. Draw high-opacity non-bleeding nameplates with automatic collision avoidance
    // Priority: ball carrier / selected > active play participants > user team > opponent team
    const labelPriority = (p: RenderPlayerToken): number => {
      if (p.hasBall || p.isSelected) return 4;
      if (p.isActiveParticipant) return 3;
      if (isUserControlled(p.team)) return 2;
      return 1;
    };

    const placedBoxes: RectBox[] = [];
    const labelOrder = [...state.players].sort((a, b) => labelPriority(b) - labelPriority(a));

    ctx.font = `600 ${isCompact ? 9.5 : 11.5}px ${FONT_UI}`;
    for (const p of labelOrder) {
      if (p.hideLabel || !p.name) continue;
      const pos = tokenCoords.get(p.id);
      if (!pos) continue;

      const isUser = isUserControlled(p.team);
      const lowStam =
        state.staminaEnabled &&
        isUser &&
        typeof p.staminaRatio === 'number' &&
        p.staminaRatio < 0.45;
      const text =
        isCompact && state.layout === 'match_5v5'
          ? p.name
          : p.roleLabel
            ? `${p.name} · ${p.roleLabel}`
            : p.name;
      const textW = ctx.measureText(text).width;
      const pillW = isCompact
        ? Math.max(36, Math.ceil(textW) + (lowStam ? 17 : 10))
        : Math.max(54, Math.ceil(textW) + (lowStam ? 24 : 16));
      const pillH = isCompact ? 16 : 20;
      let bx = pos.x - pillW / 2;
      let by = pos.y + pos.r + (isCompact ? 5.5 : 8.5);
      if (isCompact) {
        bx = Math.max(4, Math.min(this.cssW - pillW - 4, bx));
        if (by + pillH > this.cssH - 4) {
          by = Math.max(4, pos.y - pos.r - pillH - 5.5);
        }
      }
      const box: RectBox = {
        x: bx,
        y: by,
        w: pillW,
        h: pillH,
      };

      // Hide lower-priority labels if they collide with higher-priority labels
      const collides = placedBoxes.some((b) => boxesOverlap(box, b, isCompact ? 2 : 3));
      if (collides && labelPriority(p) <= (isCompact ? 3 : 2)) continue;
      placedBoxes.push(box);

      ctx.save();
      roundRectPath(ctx, box.x, box.y, box.w, box.h, isCompact ? 4 : 5);
      ctx.fillStyle = isUser ? 'rgba(20, 14, 13, 0.96)' : 'rgba(13, 20, 22, 0.86)';
      ctx.fill();
      ctx.strokeStyle = lowStam
        ? 'rgba(230, 93, 80, 0.8)'
        : isUser
          ? 'rgba(240, 174, 114, 0.62)'
          : 'rgba(139, 178, 214, 0.28)';
      ctx.lineWidth = isUser ? 1.15 : 0.9;
      ctx.stroke();

      if (lowStam) {
        ctx.fillStyle = PALETTE.danger;
        ctx.beginPath();
        ctx.arc(box.x + (isCompact ? 7 : 9), box.y + box.h / 2, isCompact ? 2.4 : 3, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = isUser ? '#FFF9F2' : '#C8D8E6';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, box.x + box.w / 2 + (lowStam ? (isCompact ? 3 : 4) : 0), box.y + box.h / 2 + 0.5);
      ctx.restore();
    }
  }

  private drawBall(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number): void {
    ctx.save();
    ctx.fillStyle = 'rgba(4, 13, 8, 0.58)';
    ctx.beginPath();
    ctx.ellipse(cx + 2.1, cy + r + 1.6, r, r * 0.42, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#FAFCFA';
    ctx.strokeStyle = '#18221D';
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Pentagon panel
    ctx.fillStyle = '#19231E';
    ctx.beginPath();
    for (let i = 0; i < 5; i++) {
      const ang = -Math.PI / 2 + (i * Math.PI * 2) / 5;
      const px = cx + r * 0.44 * Math.cos(ang);
      const py = cy + r * 0.44 * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  private drawSkillCallout(
    ctx: CanvasRenderingContext2D,
    callout: SkillCallout,
    field: FieldRect,
    layout: PitchLayoutMode,
  ): void {
    const isCompact = this.cssW < 540;
    const pt = this.worldToScreen(callout.x, callout.y, field, layout);
    ctx.save();
    ctx.font = `700 ${isCompact ? 10 : 11.5}px ${FONT_UI}`;
    const tw = ctx.measureText(callout.text).width;
    const w = tw + (isCompact ? 16 : 24);
    const h = isCompact ? 20 : 24;
    const x = Math.max(field.x + 6, Math.min(field.x + field.w - w - 6, pt.x - w / 2));
    const y = Math.max(field.y + 6, pt.y - h / 2);

    roundRectPath(ctx, x, y, w, h, h / 2);
    ctx.fillStyle = 'rgba(18, 27, 21, 0.94)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(234, 179, 72, 0.8)';
    ctx.lineWidth = 1.15;
    ctx.stroke();

    ctx.fillStyle = PALETTE.gold;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(callout.text, x + w / 2, y + h / 2 + 0.5);
    ctx.restore();
  }

  private drawGoalFlash(
    ctx: CanvasRenderingContext2D,
    flash: GoalFlashState,
    userTeam: 'HOME' | 'AWAY' | null = null,
  ): void {
    const isCompact = this.cssW < 540;
    const alpha = Math.min(1, flash.progress * 1.6);
    const isOurs = userTeam ? flash.team === userTeam : flash.team === 'HOME';
    const accent = isOurs ? PALETTE.accent : PALETTE.awayFill;
    const headline = userTeam ? (isOurs ? '我方破门 · GOAL!' : '对手进球 · GOAL') : 'GOAL · 破门得分';
    const bannerW = Math.min(320, this.cssW - 24);
    const bannerH = isCompact ? 52 : 66;
    const bx = (this.cssW - bannerW) / 2;
    const by = this.cssH * 0.14;

    ctx.save();
    ctx.globalAlpha = alpha;
    roundRectPath(ctx, bx, by, bannerW, bannerH, 10);
    ctx.fillStyle = 'rgba(15, 22, 18, 0.94)';
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.fillStyle = accent;
    ctx.font = `700 ${isCompact ? 11 : 12}px ${FONT_UI}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(headline, bx + bannerW / 2, by + (isCompact ? 17 : 20));

    ctx.fillStyle = PALETTE.ink;
    ctx.font = `700 ${isCompact ? 14 : 17}px ${FONT_UI}`;
    ctx.fillText(
      flash.assistText ? `${flash.scorerName}  ·  ${flash.assistText}` : flash.scorerName,
      bx + bannerW / 2,
      by + (isCompact ? 36 : 44),
    );
    ctx.restore();
  }
}

/**
 * Shared Broadcast Replay Frame Renderer used by:
 *  1) Live Match Auto Slow-Mo Replay on `#match-pitch-canvas`
 *  2) Standalone Highlights Page `#replays-pitch-canvas`
 *  3) Offscreen 1280×720 HD Video Exporter (`exportHighlightVideo`)
 *
 * Deterministically draws floodlit 5v5 pitch, glowing numbered buildup pass-chain arrows
 * (1 -> 2 -> 射门), ball speed comet trail, frame-synced impact shockwaves & goal burst
 * particles, crisp player tokens/nameplates, and optional slow-mo broadcast pill.
 */
export function renderReplayFrameOnContext(
  ctx: CanvasRenderingContext2D,
  rect: { x: number; y: number; w: number; h: number },
  clip: ReplayDrawableClip,
  frameIndex: number,
  opts: ReplayRenderOptions = {},
  grainPattern: CanvasPattern | null = null,
): void {
  if (clip.frames.length === 0) return;
  const idx = Math.max(0, Math.min(clip.frames.length - 1, Math.floor(frameIndex)));
  const snap = clip.frames[idx];
  const isCompact = rect.w < 540;

  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.w, rect.h);
  ctx.clip();
  ctx.translate(rect.x, rect.y);

  // Subtle deterministic impact shake around trigger / shot / save ticks
  let shakeX = 0;
  let shakeY = 0;
  for (const ev of clip.events) {
    const dtTicks = snap.tick - ev.tick;
    if (dtTicks >= 0 && dtTicks <= 24) {
      const p = dtTicks / 24;
      const amp = ev.type === 'GOAL' ? 8.5 : ev.type === 'SHOT' || ev.type === 'SAVE' ? 4.2 : 0;
      if (amp > 0) {
        const decay = (1 - p) * (1 - p);
        shakeX += Math.sin(p * Math.PI * 5.2) * amp * decay;
        shakeY += Math.cos(p * Math.PI * 6.1) * amp * 0.45 * decay;
      }
    }
  }
  if (shakeX !== 0 || shakeY !== 0) {
    ctx.translate(shakeX, shakeY);
  }

  const padX = isCompact ? Math.max(16, rect.w * 0.036) : Math.max(28, rect.w * 0.034);
  const padY = isCompact ? Math.max(14, rect.h * 0.055) : Math.max(22, rect.h * 0.052);
  const field: FieldRect = {
    x: padX,
    y: padY,
    w: rect.w - padX * 2,
    h: rect.h - padY * 2,
  };
  const toScreen = (wx: number, wy: number): ScreenPt => ({
    x: field.x + ((wx + WORLD_L / 2) / WORLD_L) * field.w,
    y: field.y + ((wy + WORLD_W / 2) / WORLD_W) * field.h,
  });

  // 1. Turf, stripes & chalk markings
  ctx.fillStyle = PALETTE.apron;
  ctx.fillRect(-16, -16, rect.w + 32, rect.h + 32);

  const bands = 10;
  const bw = field.w / bands;
  for (let i = 0; i < bands; i++) {
    ctx.fillStyle = i % 2 === 0 ? PALETTE.turfA : PALETTE.turfB;
    ctx.fillRect(field.x + i * bw, field.y, bw + 0.6, field.h);
  }
  if (grainPattern) {
    ctx.fillStyle = grainPattern;
    ctx.fillRect(field.x, field.y, field.w, field.h);
  }

  const grad = ctx.createRadialGradient(
    rect.w * 0.5,
    rect.h * 0.5,
    20,
    rect.w * 0.5,
    rect.h * 0.5,
    Math.max(rect.w, rect.h) * 0.68,
  );
  grad.addColorStop(0, 'rgba(228, 250, 235, 0.09)');
  grad.addColorStop(1, 'rgba(9, 27, 17, 0.30)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, rect.w, rect.h);

  const sx = field.w / WORLD_L;
  const sy = field.h / WORLD_W;
  const midX = field.x + field.w / 2;
  const midY = field.y + field.h / 2;
  const pbW = PEN_DEPTH * sx;
  const pbH = PEN_HALF_W * 2 * sy;
  const gbW = GOAL_AREA_DEPTH * sx;
  const gbH = GOAL_AREA_HALF_W * 2 * sy;
  const goalH = Math.max(field.h * 0.21, GOAL_HALF_W * 2 * sy);
  const goalDepth = Math.min(isCompact ? 14 : 22, field.x - 5);

  ctx.strokeStyle = PALETTE.chalk;
  ctx.lineWidth = 1.8;
  ctx.strokeRect(field.x, field.y, field.w, field.h);
  ctx.beginPath();
  ctx.moveTo(midX, field.y);
  ctx.lineTo(midX, field.y + field.h);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(midX, midY, field.h * 0.135, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = 'rgba(238, 246, 240, 0.65)';
  ctx.beginPath();
  ctx.arc(midX, midY, 3.2, 0, Math.PI * 2);
  ctx.fill();

  // Left & Right penalty areas + goals
  ctx.strokeRect(field.x, midY - pbH / 2, pbW, pbH);
  ctx.strokeRect(field.x, midY - gbH / 2, gbW, gbH);
  ctx.strokeRect(field.x + field.w - pbW, midY - pbH / 2, pbW, pbH);
  ctx.strokeRect(field.x + field.w - gbW, midY - gbH / 2, gbW, gbH);

  const drawNet = (nx: number, ny: number, nw: number, nh: number) => {
    ctx.save();
    ctx.fillStyle = 'rgba(11, 31, 20, 0.8)';
    ctx.fillRect(nx, ny, nw, nh);
    ctx.strokeStyle = 'rgba(238, 246, 240, 0.2)';
    ctx.lineWidth = 1;
    for (let gx = nx + 9; gx < nx + nw; gx += 9) {
      ctx.beginPath(); ctx.moveTo(gx, ny); ctx.lineTo(gx, ny + nh); ctx.stroke();
    }
    for (let gy = ny + 8; gy < ny + nh; gy += 8) {
      ctx.beginPath(); ctx.moveTo(nx, gy); ctx.lineTo(nx + nw, gy); ctx.stroke();
    }
    ctx.strokeStyle = PALETTE.chalkStrong;
    ctx.lineWidth = 2;
    ctx.strokeRect(nx, ny, nw, nh);
    ctx.restore();
  };
  drawNet(field.x - goalDepth, midY - goalH / 2, goalDepth, goalH);
  drawNet(field.x + field.w, midY - goalH / 2, goalDepth, goalH);

  // 2. Glowing Numbered Buildup Pass-Chain Arrows (progressively revealed up to snap.tick)
  if (clip.buildupLinks.length > 0) {
    let passCounter = 0;
    for (let i = 0; i < clip.buildupLinks.length; i++) {
      const ln = clip.buildupLinks[i];
      if (ln.kind !== 'SHOT') passCounter += 1;
      if (snap.tick < ln.tick - 6) continue;

      const p0 = toScreen(ln.fromX, ln.fromY);
      const p1 = toScreen(ln.toX, ln.toY);
      const isShot = ln.kind === 'SHOT';
      const isWall = ln.kind === 'WALL_PASS';
      const isBeat = ln.kind === 'DRIBBLE_BEAT';
      const color = isShot ? PALETTE.accent : isWall ? '#F7D26B' : isBeat ? '#F9A86A' : PALETTE.gold;
      const reveal = Math.max(0.25, Math.min(1, (snap.tick - (ln.tick - 6)) / 14));

      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const dist = Math.hypot(dx, dy) || 1;
      const nx = -dy / dist;
      const ny = dx / dist;
      const bow = isShot ? 0 : Math.min(24, dist * 0.14) * (i % 2 === 0 ? -1 : 1);
      const cx = (p0.x + p1.x) / 2 + nx * bow;
      const cy = (p0.y + p1.y) / 2 + ny * bow;

      ctx.save();
      // Subtle glow underlay
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.24 * reveal;
      ctx.lineWidth = isShot ? 7.5 : 6.0;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.quadraticCurveTo(cx, cy, p1.x, p1.y);
      ctx.stroke();

      // Crisp dashed/solid core vector
      ctx.globalAlpha = 0.92 * reveal;
      ctx.lineWidth = isShot ? 2.8 : 2.3;
      ctx.setLineDash(isShot ? [] : isWall ? [7, 4] : [6, 5]);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.quadraticCurveTo(cx, cy, p1.x, p1.y);
      ctx.stroke();

      // Arrowhead
      const ang = Math.atan2(p1.y - cy, p1.x - cx);
      const headLen = isCompact ? 8 : 10;
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x - headLen * Math.cos(ang - 0.42), p1.y - headLen * Math.sin(ang - 0.42));
      ctx.lineTo(p1.x - headLen * Math.cos(ang + 0.42), p1.y - headLen * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();

      // Numbered / Tag Pill at curve midpoint
      const mx = 0.25 * p0.x + 0.5 * cx + 0.25 * p1.x;
      const my = 0.25 * p0.y + 0.5 * cy + 0.25 * p1.y;
      const badgeLabel = isShot ? '射门' : isWall ? `${passCounter}·二过一` : isBeat ? `${passCounter}·过人` : `${passCounter}`;
      ctx.font = `700 ${isCompact ? 9.5 : 10.5}px ${FONT_UI}`;
      const tw = ctx.measureText(badgeLabel).width;
      const bwPill = Math.max(isCompact ? 18 : 20, Math.ceil(tw) + (isShot || isWall || isBeat ? 12 : 8));
      const bhPill = isCompact ? 17 : 19;
      roundRectPath(ctx, mx - bwPill / 2, my - bhPill / 2, bwPill, bhPill, bhPill / 2);
      ctx.fillStyle = 'rgba(11, 20, 15, 0.94)';
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeLabel, mx, my + 0.5);
      ctx.restore();
    }
  }

  // 3. Ball Comet Trail (last 10 replay frames)
  const trailStart = Math.max(0, idx - 10);
  const trailPts = clip.frames.slice(trailStart, idx + 1);
  if (trailPts.length > 1) {
    const ballSpeed = Math.hypot(snap.ballVx, snap.ballVy);
    const hot = ballSpeed >= 11.0;
    ctx.save();
    for (let i = 1; i < trailPts.length; i++) {
      const a = toScreen(trailPts[i - 1].ballX, trailPts[i - 1].ballY);
      const b = toScreen(trailPts[i].ballX, trailPts[i].ballY);
      const r = i / trailPts.length;
      if (hot) {
        ctx.strokeStyle = `rgba(234, 179, 72, ${(r * 0.45).toFixed(2)})`;
        ctx.lineWidth = 4 + r * 4.5;
        ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
      ctx.strokeStyle = hot
        ? `rgba(255, 248, 224, ${(r * 0.85).toFixed(2)})`
        : `rgba(250, 252, 250, ${(r * 0.55).toFixed(2)})`;
      ctx.lineWidth = 2 + r * 3;
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    ctx.restore();
  }

  // 4. Players + Smart Nameplates
  const metaMap = new Map(clip.playersMeta.map((m) => [m.id, m]));
  const effectiveUserTeam: 'HOME' | 'AWAY' = clip.userTeam ?? 'HOME';
  const isUserTeam = (t: 'HOME' | 'AWAY') => t === effectiveUserTeam;
  const baseR = isCompact
    ? Math.max(11.5, Math.min(15.5, rect.w * 0.036))
    : Math.max(15.5, Math.min(20.5, rect.w * 0.022));

  const ordered = [...snap.players].sort((a, b) => (isUserTeam(a.team) ? 1 : 0) - (isUserTeam(b.team) ? 1 : 0));
  const coords = new Map<string, { x: number; y: number; r: number }>();

  for (const pl of ordered) {
    const isUser = isUserTeam(pl.team);
    const meta = metaMap.get(pl.id);
    const pt = toScreen(pl.x, pl.y);
    const r = isUser ? baseR : baseR - 0.8;
    coords.set(pl.id, { x: pt.x, y: pt.y, r });

    // Floodlight shadow
    ctx.fillStyle = 'rgba(5, 17, 10, 0.48)';
    ctx.beginPath();
    ctx.ellipse(pt.x + 2.2, pt.y + r + 1.6, r * 0.92, r * 0.34, 0, 0, Math.PI * 2);
    ctx.fill();

    // User team warm halo
    if (clip.userTeam && isUser) {
      ctx.strokeStyle = 'rgba(250, 230, 178, 0.42)';
      ctx.lineWidth = isCompact ? 1.3 : 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r + (isCompact ? 2.4 : 3.2), 0, Math.PI * 2);
      ctx.stroke();
    }

    // Optional under-foot stamina arc
    if (clip.staminaEnabled) {
      const muted = !isUser;
      const arcR = r + (isCompact ? 4.0 : 5.4);
      const startRad = (12 * Math.PI) / 180;
      const endRad = (168 * Math.PI) / 180;
      const ratio = Math.max(0.06, Math.min(1, pl.energyRatio));
      ctx.save();
      ctx.lineCap = 'round';
      ctx.strokeStyle = muted ? 'rgba(7, 18, 12, 0.4)' : 'rgba(7, 18, 12, 0.78)';
      ctx.lineWidth = isCompact ? 3.0 : 4.0;
      ctx.beginPath(); ctx.arc(pt.x, pt.y, arcR, startRad, endRad, false); ctx.stroke();
      ctx.strokeStyle = muted ? 'rgba(139, 178, 214, 0.45)' : staminaArcColor(ratio);
      ctx.lineWidth = muted ? 1.8 : isCompact ? 2.2 : 2.9;
      ctx.beginPath(); ctx.arc(pt.x, pt.y, arcR, endRad, endRad - (endRad - startRad) * ratio, true); ctx.stroke();
      ctx.restore();
    }

    // Kit disc
    ctx.fillStyle = isUser ? PALETTE.homeFill : PALETTE.awayFill;
    ctx.strokeStyle = isUser ? PALETTE.homeRing : PALETTE.awayRing;
    ctx.lineWidth = isUser ? (isCompact ? 1.8 : 2.2) : 1.7;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Jersey number
    ctx.fillStyle = '#FAF8F5';
    ctx.font = `700 ${Math.max(10, Math.round(r * 0.85))}px ${FONT_NUM}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(meta?.jerseyNumber ?? (pl.isGk ? 'GK' : pl.slotIndex + 1)), pt.x, pt.y + 0.7);
  }

  // Nameplates (prioritize ball owner & scorer)
  const placed: RectBox[] = [];
  const labelOrder = [...snap.players].sort((a, b) => {
    const score = (p: typeof a) => {
      if (p.id === snap.ownerId) return 4;
      const m = metaMap.get(p.id);
      if (m && (m.name === clip.scorerName || m.name === clip.assisterName)) return 3;
      return isUserTeam(p.team) ? 2 : 1;
    };
    return score(b) - score(a);
  });

  ctx.font = `600 ${isCompact ? 9.5 : 11}px ${FONT_UI}`;
  for (const pl of labelOrder) {
    const meta = metaMap.get(pl.id);
    const pos = coords.get(pl.id);
    if (!meta || !pos) continue;
    const isUser = isUserTeam(pl.team);
    const text = meta.name;
    const pillW = Math.max(isCompact ? 36 : 48, Math.ceil(ctx.measureText(text).width) + (isCompact ? 10 : 14));
    const pillH = isCompact ? 16 : 19;
    let bx = Math.max(4, Math.min(rect.w - pillW - 4, pos.x - pillW / 2));
    let by = pos.y + pos.r + (isCompact ? 5 : 7.5);
    if (by + pillH > rect.h - 4) {
      by = Math.max(4, pos.y - pos.r - pillH - 5);
    }
    const box: RectBox = { x: bx, y: by, w: pillW, h: pillH };
    if (placed.some((b) => boxesOverlap(box, b, 2)) && pl.id !== snap.ownerId) continue;
    placed.push(box);

    ctx.save();
    roundRectPath(ctx, box.x, box.y, box.w, box.h, 4);
    ctx.fillStyle = isUser ? 'rgba(20, 14, 13, 0.94)' : 'rgba(13, 20, 22, 0.84)';
    ctx.fill();
    ctx.strokeStyle = isUser ? 'rgba(240, 174, 114, 0.58)' : 'rgba(139, 178, 214, 0.28)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = isUser ? '#FFF9F2' : '#C8D8E6';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, box.x + box.w / 2, box.y + box.h / 2 + 0.5);
    ctx.restore();
  }

  // 5. Frame-Synced Deterministic Impact Shockwaves & Goal Burst Particles
  const pxPerMeter = field.w / WORLD_L;
  for (const ev of clip.events) {
    const dtTicks = snap.tick - ev.tick;
    if (dtTicks < 0 || dtTicks > 36) continue;
    const p = dtTicks / 36;
    const sc = toScreen(ev.x, ev.y);
    const col =
      ev.type === 'GOAL'
        ? PALETTE.accent
        : ev.type === 'SAVE'
          ? '#7CE6F8'
          : ev.type === 'SHOT'
            ? PALETTE.gold
            : '#FAF4E8';
    const maxR = ev.type === 'GOAL' ? 5.2 : ev.type === 'SHOT' || ev.type === 'SAVE' ? 3.1 : 2.1;

    ctx.save();
    ctx.globalAlpha = Math.max(0, (1 - p) * 0.85);
    ctx.strokeStyle = col;
    ctx.lineWidth = ev.type === 'GOAL' ? 3.2 : 2.2;
    ctx.beginPath();
    ctx.arc(sc.x, sc.y, Math.max(6, maxR * pxPerMeter * (1 - Math.pow(1 - p, 2))), 0, Math.PI * 2);
    ctx.stroke();

    if (ev.type === 'GOAL' || ev.type === 'SHOT' || ev.type === 'SAVE') {
      const count = ev.type === 'GOAL' ? 16 : 8;
      const spread = (ev.type === 'GOAL' ? 6.5 : 3.2) * pxPerMeter * (1 - Math.pow(1 - p, 2.2));
      for (let i = 0; i < count; i++) {
        const ang = (Math.PI * 2 * i) / count + (ev.tick % 7) * 0.19;
        const dist = spread * (0.65 + (i % 3) * 0.22);
        ctx.fillStyle = i % 2 === 0 ? col : PALETTE.gold;
        ctx.globalAlpha = Math.max(0, 1 - p * p);
        ctx.beginPath();
        ctx.arc(sc.x + Math.cos(ang) * dist, sc.y + Math.sin(ang) * dist, ev.type === 'GOAL' ? 3.1 : 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // 6. Ball
  const bPt = toScreen(snap.ballX, snap.ballY);
  const ballR = isCompact ? 6.0 : 8.0;
  ctx.save();
  ctx.fillStyle = 'rgba(4, 13, 8, 0.58)';
  ctx.beginPath();
  ctx.ellipse(bPt.x + 2, bPt.y + ballR + 1.5, ballR, ballR * 0.42, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#FAFCFA';
  ctx.strokeStyle = '#18221D';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(bPt.x, bPt.y, ballR, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#19231E';
  ctx.beginPath();
  for (let i = 0; i < 5; i++) {
    const ang = -Math.PI / 2 + (i * Math.PI * 2) / 5;
    const px = bPt.x + ballR * 0.44 * Math.cos(ang);
    const py = bPt.y + ballR * 0.44 * Math.sin(ang);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // 7. Subtle Slow-Motion Broadcast Badge (top-left of pitch)
  if (opts.showSlowMoBadge !== false) {
    const label = opts.speedLabel ? `慢放回放 · ${opts.speedLabel}` : '慢放回放 · 0.4×';
    ctx.save();
    ctx.font = `700 ${isCompact ? 10 : 11.5}px ${FONT_UI}`;
    const tw = ctx.measureText(label).width;
    const pw = Math.ceil(tw) + (isCompact ? 24 : 28);
    const ph = isCompact ? 20 : 24;
    const px = field.x + 8;
    const py = field.y + 8;
    roundRectPath(ctx, px, py, pw, ph, ph / 2);
    ctx.fillStyle = 'rgba(13, 21, 16, 0.90)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(234, 179, 72, 0.65)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.fillStyle = '#EF4444';
    ctx.beginPath();
    ctx.arc(px + (isCompact ? 10 : 12), py + ph / 2, isCompact ? 3.0 : 3.6, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#FFF5D6';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, px + (isCompact ? 17 : 21), py + ph / 2 + 0.5);
    ctx.restore();
  }

  // 8. Impact Goal Flash right after triggerTick on GOAL clips
  if (clip.triggerType === 'GOAL' && snap.tick >= clip.triggerTick && snap.tick <= clip.triggerTick + 36) {
    const gp = 1 - (snap.tick - clip.triggerTick) / 36;
    const isOurs = clip.userTeam ? clip.team === clip.userTeam : clip.team === 'HOME';
    const accent = isOurs ? PALETTE.accent : PALETTE.awayFill;
    const bwBanner = Math.min(300, rect.w - 28);
    const bhBanner = isCompact ? 48 : 58;
    const bx = (rect.w - bwBanner) / 2;
    const by = rect.h * 0.13;
    ctx.save();
    ctx.globalAlpha = Math.min(1, gp * 1.8);
    roundRectPath(ctx, bx, by, bwBanner, bhBanner, 10);
    ctx.fillStyle = 'rgba(15, 22, 18, 0.92)';
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.7;
    ctx.stroke();
    ctx.fillStyle = accent;
    ctx.font = `700 ${isCompact ? 10.5 : 11.5}px ${FONT_UI}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(isOurs ? '我方破门 · GOAL!' : '对手进球 · GOAL', bx + bwBanner / 2, by + (isCompact ? 15 : 18));
    ctx.fillStyle = PALETTE.ink;
    ctx.font = `700 ${isCompact ? 13 : 16}px ${FONT_UI}`;
    const line2 = clip.assisterName ? `${clip.scorerName}  ·  ${clip.assisterName} 助攻` : clip.scorerName;
    ctx.fillText(line2, bx + bwBanner / 2, by + (isCompact ? 33 : 40));
    ctx.restore();
  }

  ctx.restore();
}
