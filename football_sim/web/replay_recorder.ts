/**
 * Match Highlight Extraction, Persistent Highlight Store & HD Broadcast Video Exporter.
 * Pure browser-native implementation (zero external deps, `file://`-safe `localStorage`,
 * offscreen 1280x720 Canvas + MediaRecorder MP4/WebM slow-mo export).
 */

import { PITCH_HALF_L, clamp } from '../engine/ball';
import type { BrainSpeciesId, MatchEvent, MatchState } from '../engine/types';

export type HighlightTriggerType = 'GOAL' | 'SAVE' | 'SHOT';

export interface HighlightBuildupLink {
  fromX: number;
  fromY: number;
  toX: number;
  toY: number;
  fromName: string;
  toName: string;
  tick: number;
  kind: 'PASS' | 'WALL_PASS' | 'DRIBBLE_BEAT' | 'SHOT';
}

export interface HighlightFrameSnap {
  tick: number;
  activeTick: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  ballVy: number;
  ownerId: string | null;
  players: Array<{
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

export interface HighlightPlayerMeta {
  id: string;
  slotIndex: number;
  team: 'HOME' | 'AWAY';
  name: string;
  jerseyNumber: number;
  role: string;
  brainSpecies: BrainSpeciesId;
  isGk: boolean;
}

export interface HighlightClipEvent {
  tick: number;
  type: MatchEvent['type'];
  team?: 'HOME' | 'AWAY';
  x: number;
  y: number;
  label?: string;
}

export interface HighlightClip {
  id: string;
  createdAt: number;
  triggerType: HighlightTriggerType;
  minute: number;
  clockLabel: string;
  title: string; // e.g. "65' 林羽 · 反跑推射破门"
  subtitle: string; // e.g. "3 脚快速配合 · 雷霆铁军 2 : 1 铁锤竞技"
  team: 'HOME' | 'AWAY';
  userTeam: 'HOME' | 'AWAY' | null;
  homeName: string;
  awayName: string;
  homeMono: string;
  awayMono: string;
  homeScore: number;
  awayScore: number;
  scorerName: string;
  assisterName?: string;
  buildupPassCount: number;
  staminaEnabled: boolean;
  triggerTick: number;
  playersMeta: HighlightPlayerMeta[];
  buildupLinks: HighlightBuildupLink[];
  frames: HighlightFrameSnap[]; // sampled at 30fps (every 2 engine ticks), ~3.5–5.5s window
  events: HighlightClipEvent[];
}

export interface ExtractHighlightClipParams {
  frames: readonly HighlightFrameSnap[];
  recentEvents: readonly MatchEvent[];
  playersMeta: readonly HighlightPlayerMeta[];
  triggerEvent: MatchEvent;
  triggerType: HighlightTriggerType;
  userTeam: 'HOME' | 'AWAY' | null;
  homeName: string;
  awayName: string;
  homeMono: string;
  awayMono: string;
  homeScore: number;
  awayScore: number;
  staminaEnabled: boolean;
  durationTicks?: number;
}

/**
 * Helper to snapshot a live 60Hz `MatchState` into a compact 30fps `HighlightFrameSnap`.
 */
export function captureHighlightFrameSnap(state: MatchState): HighlightFrameSnap {
  const stamOn = state.config.stamina.enabled;
  return {
    tick: state.tick,
    activeTick: state.activeTick,
    ballX: Math.round(state.ball.x * 100) / 100,
    ballY: Math.round(state.ball.y * 100) / 100,
    ballVx: Math.round(state.ball.vx * 100) / 100,
    ballVy: Math.round(state.ball.vy * 100) / 100,
    ownerId: state.possession.ownerId,
    players: state.players.map((p) => ({
      id: p.player.id,
      slotIndex: p.slotIndex,
      team: p.team,
      x: Math.round(p.x * 100) / 100,
      y: Math.round(p.y * 100) / 100,
      vx: Math.round(p.vx * 100) / 100,
      vy: Math.round(p.vy * 100) / 100,
      heading: Math.round(p.heading * 1000) / 1000,
      energyRatio: stamOn ? Math.round(clamp(p.energy / p.phys.eMax, 0, 1) * 100) / 100 : 1,
      isGk: p.phys.isGk,
    })),
  };
}

function findNearestFrame(frames: readonly HighlightFrameSnap[], tick: number): HighlightFrameSnap | null {
  if (frames.length === 0) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].tick < tick) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].tick - tick) < Math.abs(frames[lo].tick - tick)) {
    return frames[lo - 1];
  }
  return frames[lo];
}

function findPlayerPosAtTick(
  frames: readonly HighlightFrameSnap[],
  tick: number,
  playerId?: string
): { x: number; y: number } | null {
  const snap = findNearestFrame(frames, tick);
  if (!snap) return null;
  if (playerId) {
    const pl = snap.players.find((p) => p.id === playerId);
    if (pl) return { x: pl.x, y: pl.y };
  }
  return { x: snap.ballX, y: snap.ballY };
}

function getEventLabelZh(type: MatchEvent['type']): string | undefined {
  switch (type) {
    case 'GOAL':
      return '破门！';
    case 'SAVE':
      return '门线神扑！';
    case 'SHOT':
      return '起脚射门';
    case 'WALL_PASS':
      return '撞墙二过一';
    case 'DRIBBLE_BEAT':
      return '变向过人';
    case 'TACKLE':
      return '关键抢断';
    default:
      return undefined;
  }
}

/**
 * Extracts a broadcast-ready `HighlightClip` (~3.5–5.5s @ 30fps) starting right before
 * the pre-shot rapid passing chain (2–4 passes / wall-passes / dribble-beats) and
 * including ~0.8s post-impact celebration/reaction.
 */
export function extractHighlightClip(params: ExtractHighlightClipParams): HighlightClip {
  const {
    frames,
    recentEvents,
    playersMeta,
    triggerEvent,
    triggerType,
    userTeam,
    homeName,
    awayName,
    homeMono,
    awayMono,
    homeScore,
    awayScore,
    staminaEnabled,
  } = params;

  const durationTicks = Math.max(1, params.durationTicks ?? 7200);
  const metaById = new Map<string, HighlightPlayerMeta>();
  for (let i = 0; i < playersMeta.length; i++) {
    metaById.set(playersMeta[i].id, playersMeta[i]);
  }
  const nameOf = (id?: string): string => {
    if (!id) return '球员';
    return metaById.get(id)?.name ?? '球员';
  };

  const triggerTick = triggerEvent.tick;
  const triggerTeam: 'HOME' | 'AWAY' =
    triggerEvent.team ?? (triggerEvent.actorId ? metaById.get(triggerEvent.actorId)?.team : undefined) ?? 'HOME';
  // For SAVE, the attacking buildup chain belongs to the team taking the shot (opponent of saving GK)
  const attackingTeam: 'HOME' | 'AWAY' =
    triggerType === 'SAVE' ? (triggerTeam === 'HOME' ? 'AWAY' : 'HOME') : triggerTeam;

  // 1) Walk backward up to 4.5s (270 ticks) to collect the continuous pre-shot buildup chain
  const BUILDUP_LOOKBACK_TICKS = 270;
  const MAX_CHAIN_GAP_TICKS = 150;
  const windowEvents = recentEvents
    .filter((ev) => ev.tick <= triggerTick && ev.tick >= triggerTick - BUILDUP_LOOKBACK_TICKS)
    .sort((a, b) => a.tick - b.tick);

  const selectedReversed: MatchEvent[] = [];
  let cursorTick = triggerTick;
  let passLinksPicked = 0;
  let shotPicked = false;

  for (let i = windowEvents.length - 1; i >= 0; i--) {
    const ev = windowEvents[i];
    if (cursorTick - ev.tick > MAX_CHAIN_GAP_TICKS && selectedReversed.length > 0) {
      break;
    }
    // Stop walking back if opponent cleanly won the ball or a restart reset possession
    if (
      (ev.type === 'TACKLE' || ev.type === 'INTERCEPT') &&
      ev.team &&
      ev.team !== attackingTeam &&
      ev.tick < triggerTick - 6
    ) {
      break;
    }
    if (ev.type === 'RESTART' && ev.tick < triggerTick - 24) {
      break;
    }

    if (ev.team !== attackingTeam) continue;

    if (ev.type === 'SHOT' && !shotPicked) {
      selectedReversed.push(ev);
      shotPicked = true;
      cursorTick = ev.tick;
    } else if ((ev.type === 'PASS' || ev.type === 'WALL_PASS' || ev.type === 'DRIBBLE_BEAT') && passLinksPicked < 4) {
      selectedReversed.push(ev);
      passLinksPicked++;
      cursorTick = ev.tick;
    }
  }

  const buildupEvents = selectedReversed.reverse();
  const buildupLinks: HighlightBuildupLink[] = [];
  let buildupPassCount = 0;
  let hasWallPass = false;
  let hasDribbleBeat = false;
  let lastPasserName: string | undefined;

  for (let i = 0; i < buildupEvents.length; i++) {
    const ev = buildupEvents[i];
    const fromPos = findPlayerPosAtTick(frames, ev.tick, ev.actorId);
    if (!fromPos) continue;

    if (ev.type === 'PASS' || ev.type === 'WALL_PASS') {
      buildupPassCount++;
      if (ev.type === 'WALL_PASS') hasWallPass = true;
      lastPasserName = nameOf(ev.actorId);

      // Estimate receiver arrival position (~18 ticks after pass, or next event's tick)
      const nextTick = i + 1 < buildupEvents.length ? buildupEvents[i + 1].tick : Math.min(triggerTick, ev.tick + 24);
      const recvTick = Math.min(nextTick, ev.tick + 30);
      const toPos =
        (ev.targetId ? findPlayerPosAtTick(frames, recvTick, ev.targetId) : null) ??
        findPlayerPosAtTick(frames, recvTick);

      if (toPos && Math.hypot(toPos.x - fromPos.x, toPos.y - fromPos.y) >= 1.0) {
        buildupLinks.push({
          fromX: fromPos.x,
          fromY: fromPos.y,
          toX: toPos.x,
          toY: toPos.y,
          fromName: nameOf(ev.actorId),
          toName: ev.targetId ? nameOf(ev.targetId) : '接应队友',
          tick: ev.tick,
          kind: ev.type === 'WALL_PASS' ? 'WALL_PASS' : 'PASS',
        });
      }
    } else if (ev.type === 'DRIBBLE_BEAT') {
      hasDribbleBeat = true;
      const burstPos =
        findPlayerPosAtTick(frames, Math.min(triggerTick, ev.tick + 22), ev.actorId) ??
        (ev.targetId ? findPlayerPosAtTick(frames, ev.tick, ev.targetId) : null);
      if (burstPos && Math.hypot(burstPos.x - fromPos.x, burstPos.y - fromPos.y) >= 0.8) {
        buildupLinks.push({
          fromX: fromPos.x,
          fromY: fromPos.y,
          toX: burstPos.x,
          toY: burstPos.y,
          fromName: nameOf(ev.actorId),
          toName: ev.targetId ? `晃开 ${nameOf(ev.targetId)}` : '变向突破',
          tick: ev.tick,
          kind: 'DRIBBLE_BEAT',
        });
      }
    } else if (ev.type === 'SHOT') {
      const impactSnap = findNearestFrame(frames, triggerTick);
      const goalX = attackingTeam === 'HOME' ? PITCH_HALF_L : -PITCH_HALF_L;
      const toX = triggerType === 'GOAL' ? goalX : (impactSnap?.ballX ?? goalX);
      const toY = impactSnap?.ballY ?? 0;
      if (Math.hypot(toX - fromPos.x, toY - fromPos.y) >= 0.8) {
        buildupLinks.push({
          fromX: fromPos.x,
          fromY: fromPos.y,
          toX,
          toY,
          fromName: nameOf(ev.actorId),
          toName: triggerType === 'GOAL' ? '破门' : triggerType === 'SAVE' ? '被扑出' : '球门',
          tick: ev.tick,
          kind: 'SHOT',
        });
      }
    }
  }

  // 2) Choose optimal clip time window (~3.0–4.8s before trigger + ~0.8s post-impact)
  const earliestBuildupTick = buildupLinks.length > 0 ? buildupLinks[0].tick : triggerTick - 210;
  const desiredPreTicks = clamp(triggerTick - earliestBuildupTick + 36, 180, 288);
  const startTick = triggerTick - desiredPreTicks;
  const endTick = triggerTick + 54; // ~0.9s tail (capped by available buffer)

  let clipFrames = frames.filter((f) => f.tick >= startTick && f.tick <= endTick);
  if (clipFrames.length === 0 && frames.length > 0) {
    clipFrames = frames.slice(-Math.min(frames.length, 120));
  }

  // Deep-clone frames so later rolling-buffer mutations never corrupt saved clips
  const clonedFrames: HighlightFrameSnap[] = clipFrames.map((f) => ({
    ...f,
    players: f.players.map((p) => ({ ...p })),
  }));

  const actualStartTick = clonedFrames.length > 0 ? clonedFrames[0].tick : startTick;
  const actualEndTick = clonedFrames.length > 0 ? clonedFrames[clonedFrames.length - 1].tick : endTick;

  // 3) Collect in-window highlight events with exact world coordinates
  const clipEvents: HighlightClipEvent[] = [];
  for (let i = 0; i < recentEvents.length; i++) {
    const ev = recentEvents[i];
    if (ev.tick < actualStartTick || ev.tick > actualEndTick) continue;
    if (
      ev.type !== 'GOAL' &&
      ev.type !== 'SAVE' &&
      ev.type !== 'SHOT' &&
      ev.type !== 'TACKLE' &&
      ev.type !== 'DRIBBLE_BEAT' &&
      ev.type !== 'WALL_PASS' &&
      ev.type !== 'PASS'
    ) {
      continue;
    }
    const pos = findPlayerPosAtTick(clonedFrames, ev.tick, ev.actorId);
    clipEvents.push({
      tick: ev.tick,
      type: ev.type,
      team: ev.team,
      x: pos?.x ?? 0,
      y: pos?.y ?? 0,
      label: getEventLabelZh(ev.type),
    });
  }

  // 4) Compose broadcast minute, title, and subtitle
  const minute = clamp(Math.round((triggerEvent.activeTick / durationTicks) * 90), 1, 90);
  const clockLabel = `${minute}'`;
  const scorerName = nameOf(triggerEvent.actorId);
  const assisterName =
    triggerType === 'GOAL'
      ? (triggerEvent.targetId ? nameOf(triggerEvent.targetId) : lastPasserName !== scorerName ? lastPasserName : undefined)
      : undefined;

  let actionPhrase = '反跑推射破门';
  if (triggerType === 'GOAL') {
    if (hasWallPass) actionPhrase = '撞墙二过一破门';
    else if (hasDribbleBeat) actionPhrase = '变向过人破门';
    else if (buildupPassCount >= 2) actionPhrase = '连续快传推射破门';
  } else if (triggerType === 'SAVE') {
    actionPhrase = '门线飞身神扑';
  } else {
    actionPhrase = hasDribbleBeat ? '变向突破劲射' : '禁区起脚造险';
  }

  const title = `${clockLabel} ${scorerName} · ${actionPhrase}`;
  const scorePart = `${homeName} ${homeScore} : ${awayScore} ${awayName}`;
  const buildupTag =
    buildupPassCount >= 2
      ? `${buildupPassCount} 脚快速配合`
      : assisterName
        ? `助攻 ${assisterName}`
        : hasDribbleBeat
          ? '1v1 突破制造杀机'
          : triggerType === 'SAVE'
            ? '关键封堵'
            : '精彩瞬间';
  const subtitle = `${buildupTag} · ${scorePart}`;

  const clipId = `hl_${Date.now().toString(36)}_${triggerTick}_${Math.floor(Math.random() * 1e4).toString(36)}`;

  return {
    id: clipId,
    createdAt: Date.now(),
    triggerType,
    minute,
    clockLabel,
    title,
    subtitle,
    team: triggerTeam,
    userTeam,
    homeName,
    awayName,
    homeMono,
    awayMono,
    homeScore,
    awayScore,
    scorerName,
    assisterName,
    buildupPassCount,
    staminaEnabled,
    triggerTick,
    playersMeta: playersMeta.map((m) => ({ ...m })),
    buildupLinks,
    frames: clonedFrames,
    events: clipEvents,
  };
}

// ============================================================================
// Persistent Highlight Store (`localStorage`, capped to 14 clips & ~1.4 MB)
// ============================================================================

const HIGHLIGHT_STORAGE_KEY = 'ddf_highlights_v1';
const MAX_STORED_CLIPS = 14;
const MAX_STORAGE_BYTES = 1_400_000;

function pickEvictionIndex(clips: readonly HighlightClip[]): number {
  // Prune oldest SHOT first, then oldest SAVE, then oldest GOAL (preserving goals longest!)
  const priorities: HighlightTriggerType[] = ['SHOT', 'SAVE', 'GOAL'];
  for (const kind of priorities) {
    let oldestIdx = -1;
    let oldestTs = Infinity;
    for (let i = 0; i < clips.length; i++) {
      if (clips[i].triggerType === kind && clips[i].createdAt < oldestTs) {
        oldestTs = clips[i].createdAt;
        oldestIdx = i;
      }
    }
    if (oldestIdx >= 0) return oldestIdx;
  }
  return clips.length - 1;
}

function pruneClipsForBudget(clips: HighlightClip[]): HighlightClip[] {
  const list = [...clips].sort((a, b) => b.createdAt - a.createdAt);
  while (list.length > MAX_STORED_CLIPS) {
    const idx = pickEvictionIndex(list);
    if (idx < 0) break;
    list.splice(idx, 1);
  }
  while (list.length > 1) {
    const serialized = JSON.stringify(list);
    if (serialized.length <= MAX_STORAGE_BYTES) break;
    const idx = pickEvictionIndex(list);
    if (idx < 0) break;
    list.splice(idx, 1);
  }
  return list;
}

function persistClipsSafe(clips: HighlightClip[]): HighlightClip[] {
  let pruned = pruneClipsForBudget(clips);
  if (typeof localStorage === 'undefined') return pruned;
  while (pruned.length >= 0) {
    try {
      localStorage.setItem(HIGHLIGHT_STORAGE_KEY, JSON.stringify(pruned));
      return pruned;
    } catch {
      if (pruned.length <= 1) {
        try {
          localStorage.removeItem(HIGHLIGHT_STORAGE_KEY);
        } catch {
          // ignore storage errors under restricted environments
        }
        return [];
      }
      const idx = pickEvictionIndex(pruned);
      pruned = pruned.filter((_, i) => i !== idx);
    }
  }
  return pruned;
}

export function loadHighlightClips(): HighlightClip[] {
  if (typeof localStorage === 'undefined') return [];
  try {
    const raw = localStorage.getItem(HIGHLIGHT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (c): c is HighlightClip =>
        Boolean(c) &&
        typeof c === 'object' &&
        typeof c.id === 'string' &&
        Array.isArray(c.frames) &&
        c.frames.length > 0
    );
  } catch {
    return [];
  }
}

export function saveHighlightClip(clip: HighlightClip): HighlightClip[] {
  const existing = loadHighlightClips().filter((c) => c.id !== clip.id);
  return persistClipsSafe([clip, ...existing]);
}

export function deleteHighlightClip(id: string): HighlightClip[] {
  const next = loadHighlightClips().filter((c) => c.id !== id);
  return persistClipsSafe(next);
}

export function clearHighlightClips(): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.removeItem(HIGHLIGHT_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

export const HighlightClipStore = {
  load: loadHighlightClips,
  save: saveHighlightClip,
  delete: deleteHighlightClip,
  clear: clearHighlightClips,
};

// ============================================================================
// HD 1280x720 Broadcast Video Exporter (Canvas + captureStream + MediaRecorder)
// ============================================================================

export interface VideoExportOptions {
  speed?: number; // default 0.45 (broadcast slow-mo!)
  width?: number; // default 1280
  height?: number; // default 720
  fps?: number; // default 30
  renderPitchFrame: (
    ctx: CanvasRenderingContext2D,
    rect: { x: number; y: number; w: number; h: number },
    clip: HighlightClip,
    frameIndex: number,
    playbackProgress: number
  ) => void;
  onProgress?: (ratio: number) => void;
}

const PREFERRED_MIME_TYPES: readonly string[] = [
  'video/mp4;codecs=avc1.42E01E',
  'video/mp4',
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
];

function selectSupportedMimeType(): string | null {
  if (typeof MediaRecorder === 'undefined') return null;
  if (typeof MediaRecorder.isTypeSupported !== 'function') return 'video/webm';
  for (let i = 0; i < PREFERRED_MIME_TYPES.length; i++) {
    const mime = PREFERRED_MIME_TYPES[i];
    try {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    } catch {
      // continue
    }
  }
  return '';
}

export function isVideoExportSupported(): boolean {
  if (typeof document === 'undefined' || typeof MediaRecorder === 'undefined') return false;
  const proto = typeof HTMLCanvasElement !== 'undefined' ? HTMLCanvasElement.prototype : null;
  if (!proto || typeof proto.captureStream !== 'function') return false;
  return selectSupportedMimeType() !== null;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawBroadcastFrameChrome(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  pitchRect: { x: number; y: number; w: number; h: number },
  clip: HighlightClip,
  speed: number,
  playbackProgress: number
): void {
  // 1) Deep floodlit broadcast canvas backdrop
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, '#09110E');
  bg.addColorStop(1, '#0D1713');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  const fontSans = '-apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif';
  const topH = 66;
  const botH = 64;

  // 2) Top Broadcast Scorebug Bar
  ctx.fillStyle = '#0F1C16';
  ctx.fillRect(0, 0, width, topH);
  ctx.fillStyle = 'rgba(62, 207, 142, 0.22)';
  ctx.fillRect(0, topH - 1, width, 1);

  const homeColor = clip.userTeam === 'AWAY' ? '#3B82C4' : '#DC4C3E';
  const awayColor = clip.userTeam === 'AWAY' ? '#DC4C3E' : '#3B82C4';
  const centerX = width * 0.5;

  // Center score pill
  drawRoundedRect(ctx, centerX - 240, 11, 480, 44, 10);
  ctx.fillStyle = '#15251E';
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.10)';
  ctx.lineWidth = 1;
  ctx.stroke();

  // Home crest badge
  drawRoundedRect(ctx, centerX - 228, 19, 34, 28, 6);
  ctx.fillStyle = homeColor;
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = `700 13px ${fontSans}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(clip.homeMono.slice(0, 2), centerX - 211, 33);

  // Home name
  ctx.fillStyle = '#E8F2EC';
  ctx.font = `600 15px ${fontSans}`;
  ctx.textAlign = 'right';
  ctx.fillText(clip.homeName.slice(0, 10), centerX - 46, 33);

  // Score numerals
  ctx.fillStyle = '#FFFFFF';
  ctx.font = `800 22px ${fontSans}`;
  ctx.textAlign = 'center';
  ctx.fillText(`${clip.homeScore} : ${clip.awayScore}`, centerX, 33);

  // Away name
  ctx.fillStyle = '#E8F2EC';
  ctx.font = `600 15px ${fontSans}`;
  ctx.textAlign = 'left';
  ctx.fillText(clip.awayName.slice(0, 10), centerX + 46, 33);

  // Away crest badge
  drawRoundedRect(ctx, centerX + 194, 19, 34, 28, 6);
  ctx.fillStyle = awayColor;
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = `700 13px ${fontSans}`;
  ctx.textAlign = 'center';
  ctx.fillText(clip.awayMono.slice(0, 2), centerX + 211, 33);

  // Top-left replay indicator badge
  drawRoundedRect(ctx, 24, 18, 174, 30, 15);
  ctx.fillStyle = 'rgba(220, 76, 62, 0.18)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(220, 76, 62, 0.55)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(41, 33, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = '#FF5C4D';
  ctx.fill();

  const speedLabel = `${Number(speed.toFixed(2))}×`;
  ctx.fillStyle = '#FFE8E5';
  ctx.font = `700 13px ${fontSans}`;
  ctx.textAlign = 'left';
  ctx.fillText(`慢放回放 · ${speedLabel}`, 53, 33);

  // Top-right minute badge
  drawRoundedRect(ctx, width - 122, 18, 98, 30, 15);
  ctx.fillStyle = 'rgba(62, 207, 142, 0.14)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(62, 207, 142, 0.42)';
  ctx.stroke();
  ctx.fillStyle = '#7CE8B4';
  ctx.font = `700 13px ${fontSans}`;
  ctx.textAlign = 'center';
  ctx.fillText(`第 ${clip.minute} 分钟`, width - 73, 33);

  // 3) Pitch Viewport Frame border
  drawRoundedRect(ctx, pitchRect.x - 2, pitchRect.y - 2, pitchRect.w + 4, pitchRect.h + 4, 12);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 2;
  ctx.stroke();

  // 4) Bottom Highlight Caption Strip
  const botY = height - botH;
  ctx.fillStyle = '#0F1C16';
  ctx.fillRect(0, botY, width, botH);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.fillRect(0, botY, width, 1);

  // Thin progress bar along top of bottom strip
  ctx.fillStyle = '#3ECF8E';
  ctx.fillRect(0, botY, width * clamp(playbackProgress, 0, 1), 2.5);

  ctx.fillStyle = '#F2F8F4';
  ctx.font = `700 18px ${fontSans}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(clip.title, 28, botY + 24);

  ctx.fillStyle = '#9BB8AA';
  ctx.font = `500 13px ${fontSans}`;
  ctx.fillText(clip.subtitle, 28, botY + 46);

  ctx.fillStyle = '#6FA68D';
  ctx.font = `600 13px ${fontSans}`;
  ctx.textAlign = 'right';
  ctx.fillText('football.oldcai.com · 60Hz AI 足球经理', width - 28, botY + 34);
}

function buildExportFilename(clip: HighlightClip, mimeType: string): string {
  const ext = mimeType.toLowerCase().includes('mp4') ? 'mp4' : 'webm';
  const safeScorer = clip.scorerName.replace(/[^a-zA-Z0-9\u4e00-\u9fa5_-]/g, '') || 'highlight';
  const tag = clip.triggerType.toLowerCase();
  return `football_replay_${clip.minute}m_${safeScorer}_${tag}.${ext}`;
}

/**
 * Exports a `HighlightClip` into a broadcast-framed HD MP4/WebM slow-motion video Blob.
 */
export async function exportHighlightVideo(
  clip: HighlightClip,
  opts: VideoExportOptions
): Promise<{ blob: Blob; filename: string; mimeType: string }> {
  if (!isVideoExportSupported()) {
    throw new Error('当前浏览器不支持 Canvas MediaRecorder 视频导出');
  }
  if (!clip.frames || clip.frames.length === 0) {
    throw new Error('回放片段为空，无法导出视频');
  }

  const width = opts.width ?? 1280;
  const height = opts.height ?? 720;
  const fps = clamp(opts.fps ?? 30, 15, 60);
  const speed = clamp(opts.speed ?? 0.45, 0.2, 2.0);

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('无法创建 2D Canvas 渲染上下文');
  }

  // Compute centered 40:24 pitch rectangle between top & bottom broadcast bars
  const topBarH = 66;
  const bottomBarH = 64;
  const padX = 28;
  const padY = 14;
  const availW = width - padX * 2;
  const availH = height - topBarH - bottomBarH - padY * 2;
  const targetAspect = 40 / 24;
  let pitchW = availW;
  let pitchH = pitchW / targetAspect;
  if (pitchH > availH) {
    pitchH = availH;
    pitchW = pitchH * targetAspect;
  }
  const pitchRect = {
    x: Math.round((width - pitchW) * 0.5),
    y: Math.round(topBarH + (height - topBarH - bottomBarH - pitchH) * 0.5),
    w: Math.round(pitchW),
    h: Math.round(pitchH),
  };

  const chosenMime = selectSupportedMimeType() ?? '';
  const stream = canvas.captureStream(fps);
  const recorderOpts: MediaRecorderOptions = { videoBitsPerSecond: 4_500_000 };
  if (chosenMime) recorderOpts.mimeType = chosenMime;

  let recorder: MediaRecorder;
  try {
    recorder = new MediaRecorder(stream, recorderOpts);
  } catch {
    recorder = new MediaRecorder(stream);
  }

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (ev: BlobEvent) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };

  const stoppedPromise = new Promise<void>((resolve, reject) => {
    recorder.onstop = () => resolve();
    recorder.onerror = () => reject(new Error('视频编码录制过程中发生错误'));
  });

  const sourceFps = 30;
  const playDurationMs = Math.max(900, ((clip.frames.length / sourceFps) * 1000) / speed);
  const endHoldMs = 650;
  const totalDurationMs = playDurationMs + endHoldMs;
  const stepMs = 1000 / fps;

  const drawAtProgress = (frameIndex: number, progress: number): void => {
    drawBroadcastFrameChrome(ctx, width, height, pitchRect, clip, speed, progress);
    ctx.save();
    drawRoundedRect(ctx, pitchRect.x, pitchRect.y, pitchRect.w, pitchRect.h, 10);
    ctx.clip();
    opts.renderPitchFrame(ctx, pitchRect, clip, frameIndex, progress);
    ctx.restore();
  };

  try {
    // Draw frame 0 before starting MediaRecorder so stream has an immediate crisp keyframe
    drawAtProgress(0, 0);
    opts.onProgress?.(0);
    recorder.start(250);

    const startWall = performance.now();
    await new Promise<void>((resolve) => {
      const tick = () => {
        const elapsed = performance.now() - startWall;
        const playRatio = clamp(elapsed / playDurationMs, 0, 1);
        const frameIdx = Math.min(
          clip.frames.length - 1,
          Math.floor(playRatio * (clip.frames.length - 1))
        );
        drawAtProgress(frameIdx, playRatio);
        opts.onProgress?.(clamp(elapsed / totalDurationMs, 0, 0.99));

        if (elapsed >= totalDurationMs) {
          resolve();
          return;
        }
        setTimeout(tick, stepMs);
      };
      setTimeout(tick, stepMs);
    });

    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
    await stoppedPromise;
    opts.onProgress?.(1);

    const finalMime = recorder.mimeType || chosenMime || 'video/webm';
    const blob = new Blob(chunks, { type: finalMime });
    const filename = buildExportFilename(clip, finalMime);
    return { blob, filename, mimeType: finalMime };
  } finally {
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // ignore cleanup error
      }
    }
  }
}

/**
 * Triggers a clean browser file download for an exported video Blob.
 */
export function triggerBlobDownload(blob: Blob, filename: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') return;
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    a.remove();
    URL.revokeObjectURL(url);
  }, 1500);
}
