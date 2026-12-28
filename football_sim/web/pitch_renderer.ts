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
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const field = this.computeFieldRect(state.layout);
    this.drawTurfAndMarkings(ctx, field, state.layout, state.userTeam ?? null);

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

    // Ball motion trail (subtle)
    if (state.ball.trail && state.ball.trail.length > 1) {
      this.drawBallTrail(ctx, state.ball.trail, field, state.layout);
    }

    // Draw players & collect hit targets + smart nameplate priority layout
    this.drawPlayers(ctx, state, field);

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
  ): void {
    ctx.save();
    for (let i = 1; i < trail.length; i++) {
      const a = this.worldToScreen(trail[i - 1].x, trail[i - 1].y, field, layout);
      const b = this.worldToScreen(trail[i].x, trail[i].y, field, layout);
      const alpha = (i / trail.length) * 0.45;
      ctx.strokeStyle = `rgba(250, 252, 250, ${alpha.toFixed(2)})`;
      ctx.lineWidth = 1.5 + (i / trail.length) * 2.2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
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
