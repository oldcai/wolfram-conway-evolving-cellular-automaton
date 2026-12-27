/**
 * Reusable pure SVG 6-Axis Zero-Sum Dual-Overlay Radar Chart
 * + 4D Bipolar Playstyle Spectrum + AI Algorithm School Badge helpers.
 *
 * Self-contained types aligned 1:1 with football_sim/SPEC.md Section 8
 * so Wave 2 (web/app.ts) can pass Player objects straight in.
 */

export type BrainSpeciesId =
  | 'rule_utility'
  | 'cmaes_linear'
  | 'cmaes_mlp'
  | 'sparse_growth_rnn'
  | 'nca_local_field';

export interface OutfieldStatsView {
  pace: number;
  stamina: number;
  agility: number;
  control: number;
  power: number;
  accuracy: number;
}

export interface GkStatsView {
  reflex: number;
  positioning: number;
  rush: number;
  distribution: number;
  physical: number;
  stamina: number;
}

export interface PlaystyleZView {
  verticality: number; // [-1, +1]
  teamwork: number;    // [-1, +1] (-1 = 独狼, +1 = 团队)
  aggression: number;  // [-1, +1]
  forwardRuns: number; // [-1, +1]
}

export interface SchoolBadgeMeta {
  id: BrainSpeciesId;
  label: string;
  shortLabel: string;
  bg: string;
  fg: string;
  border: string;
  accentHex: string;
}

export const SCHOOL_META: Record<BrainSpeciesId, SchoolBadgeMeta> = {
  cmaes_linear: {
    id: 'cmaes_linear',
    label: '演化 CMA',
    shortLabel: 'CMA',
    bg: '#172C21',
    fg: '#7AD3A4',
    border: '#294D3B',
    accentHex: '#34D37E',
  },
  nca_local_field: {
    id: 'nca_local_field',
    label: '元胞 NCA',
    shortLabel: 'NCA',
    bg: '#2B2415',
    fg: '#E8C374',
    border: '#4D3E1E',
    accentHex: '#EAB348',
  },
  sparse_growth_rnn: {
    id: 'sparse_growth_rnn',
    label: '生长 RNN',
    shortLabel: 'RNN',
    bg: '#182532',
    fg: '#8BBCE6',
    border: '#2B4359',
    accentHex: '#6CACE6',
  },
  rule_utility: {
    id: 'rule_utility',
    label: '学院规则',
    shortLabel: '规则',
    bg: '#1D2421',
    fg: '#9EB0A6',
    border: '#313D37',
    accentHex: '#A9B9B0',
  },
  cmaes_mlp: {
    id: 'cmaes_mlp',
    label: '深度演化',
    shortLabel: 'MLP',
    bg: '#242130',
    fg: '#B8AEE0',
    border: '#3C3652',
    accentHex: '#B8AEE0',
  },
};

export interface RadarOptions {
  position: 'OUTFIELD' | 'GK';
  primary: OutfieldStatsView | GkStatsView;
  partner?: OutfieldStatsView | GkStatsView;
  /** Optional stat deltas previewed on primary (e.g. Solo Drill +2) */
  deltaPreview?: Partial<Record<string, number>>;
  /** When false, renders base stamina axis subtly with recovery composure sense */
  staminaEnabled?: boolean;
  width?: number;
  height?: number;
}

export interface PlaystyleSpectrumOptions {
  current: PlaystyleZView;
  /** Preview values after training (in [-1, +1]); only changed axes show green shift */
  preview?: Partial<PlaystyleZView>;
  width?: number;
}

const FONT_UI = "'PingFang SC', 'Hiragino Sans GB', 'SF Pro Display', 'Helvetica Neue', sans-serif";
const FONT_NUM = "'DIN Alternate', 'SF Pro Display', 'Helvetica Neue', sans-serif";

const RADAR_COLORS = {
  panel: '#141C18',
  border: '#24302A',
  borderStrong: '#32443A',
  ink: '#F2F6F3',
  inkSec: '#A9B9B0',
  inkMuted: '#7C9085',
  home: '#DC4C3E',
  homeLight: '#F27467',
  gold: '#EAB348',
  accent: '#28B86B',
  accentBright: '#34D37E',
  danger: '#E65D50',
  track: '#0D1410',
};

interface AxisDef {
  key: string;
  label: string;
  deg: number;
  ox: number;
  oy: number;
  anchor: 'middle' | 'start' | 'end';
}

const OUTFIELD_AXES: readonly AxisDef[] = [
  { key: 'pace', label: '速度', deg: -90, ox: 0, oy: -13, anchor: 'middle' },
  { key: 'control', label: '控球', deg: -30, ox: 13, oy: -2, anchor: 'start' },
  { key: 'agility', label: '敏捷', deg: 30, ox: 13, oy: 11, anchor: 'start' },
  { key: 'accuracy', label: '精度', deg: 90, ox: 0, oy: 20, anchor: 'middle' },
  { key: 'power', label: '力量', deg: 150, ox: -13, oy: 11, anchor: 'end' },
  { key: 'stamina', label: '体能', deg: 210, ox: -13, oy: -2, anchor: 'end' },
];

const GK_AXES: readonly AxisDef[] = [
  { key: 'reflex', label: '反应', deg: -90, ox: 0, oy: -13, anchor: 'middle' },
  { key: 'positioning', label: '站位', deg: -30, ox: 13, oy: -2, anchor: 'start' },
  { key: 'rush', label: '出击', deg: 30, ox: 13, oy: 11, anchor: 'start' },
  { key: 'distribution', label: '开球', deg: 90, ox: 0, oy: 20, anchor: 'middle' },
  { key: 'physical', label: '对抗', deg: 150, ox: -13, oy: 11, anchor: 'end' },
  { key: 'stamina', label: '体能', deg: 210, ox: -13, oy: -2, anchor: 'end' },
];

function clampStat(v: number): number {
  if (!Number.isFinite(v)) return 20;
  return Math.max(0, Math.min(100, Math.round(v)));
}

function statMap(stats: OutfieldStatsView | GkStatsView): Record<string, number> {
  return stats as unknown as Record<string, number>;
}

export function sumStats(stats: OutfieldStatsView | GkStatsView): number {
  const vals = Object.values(statMap(stats));
  let total = 0;
  for (const v of vals) {
    if (Number.isFinite(v)) total += Math.round(v);
  }
  return total;
}

export function renderSchoolBadgeHtml(species: BrainSpeciesId): string {
  const meta = SCHOOL_META[species] ?? SCHOOL_META.rule_utility;
  return `<span class="school-badge school-badge--${meta.id}">${meta.label}</span>`;
}

/**
 * Generates a crisp standalone SVG string for the 6-axis asymmetric zero-sum radar chart.
 */
export function renderRadarSvg(opts: RadarOptions): string {
  const width = opts.width ?? 344;
  const height = opts.height ?? 198;
  const compact = height < 180;
  const cx = width / 2;
  const cy = height / 2 + (compact ? 2 : -2);
  const radius = Math.min(width, height) * (compact ? 0.34 : 0.37);

  const axes = opts.position === 'GK' ? GK_AXES : OUTFIELD_AXES;
  const primaryMap = statMap(opts.primary);
  const partnerMap = opts.partner ? statMap(opts.partner) : null;

  const parts: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="六维能力雷达图">`,
  ];

  // Concentric hexagonal rings (25 / 50 / 75 / 100)
  for (const level of [0.25, 0.5, 0.75, 1.0]) {
    const pts = axes.map((a) => {
      const rad = (a.deg * Math.PI) / 180;
      return `${(cx + radius * level * Math.cos(rad)).toFixed(1)},${(cy + radius * level * Math.sin(rad)).toFixed(1)}`;
    });
    const stroke = level === 1.0 ? RADAR_COLORS.borderStrong : RADAR_COLORS.border;
    const sw = level === 1.0 ? '1.2' : '0.85';
    parts.push(`<polygon points="${pts.join(' ')}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`);
  }

  // Axis spokes
  for (const a of axes) {
    const rad = (a.deg * Math.PI) / 180;
    const x2 = cx + radius * Math.cos(rad);
    const y2 = cy + radius * Math.sin(rad);
    parts.push(`<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${RADAR_COLORS.border}" stroke-width="0.85" />`);
  }

  // Partner complementary dashed gold polygon (same 0..100 scale -> exact zero-sum visual parity)
  if (partnerMap) {
    const pPts = axes.map((a) => {
      const rad = (a.deg * Math.PI) / 180;
      const val = clampStat(partnerMap[a.key] ?? 40);
      const d = radius * (val / 100);
      return `${(cx + d * Math.cos(rad)).toFixed(1)},${(cy + d * Math.sin(rad)).toFixed(1)}`;
    });
    parts.push(
      `<polygon points="${pPts.join(' ')}" fill="${RADAR_COLORS.gold}" fill-opacity="0.08" stroke="${RADAR_COLORS.gold}" stroke-opacity="0.8" stroke-width="1.5" stroke-dasharray="4 3" />`,
    );
  }

  // Optional Solo-Drill stat delta preview polygon
  if (opts.deltaPreview && Object.keys(opts.deltaPreview).length > 0) {
    const dPts = axes.map((a) => {
      const rad = (a.deg * Math.PI) / 180;
      const base = clampStat(primaryMap[a.key] ?? 40);
      const delta = opts.deltaPreview?.[a.key] ?? 0;
      const val = clampStat(base + delta);
      const d = radius * (val / 100);
      return `${(cx + d * Math.cos(rad)).toFixed(1)},${(cy + d * Math.sin(rad)).toFixed(1)}`;
    });
    parts.push(
      `<polygon points="${dPts.join(' ')}" fill="${RADAR_COLORS.accent}" fill-opacity="0.12" stroke="${RADAR_COLORS.accentBright}" stroke-width="1.5" stroke-dasharray="3 2" />`,
    );
  }

  // Primary asymmetric polygon
  const polyPts: string[] = [];
  const vertices: Array<{ x: number; y: number; val: number; delta: number }> = [];
  for (const a of axes) {
    const rad = (a.deg * Math.PI) / 180;
    const val = clampStat(primaryMap[a.key] ?? 40);
    const delta = opts.deltaPreview?.[a.key] ?? 0;
    const d = radius * (val / 100);
    const vx = cx + d * Math.cos(rad);
    const vy = cy + d * Math.sin(rad);
    polyPts.push(`${vx.toFixed(1)},${vy.toFixed(1)}`);
    vertices.push({ x: vx, y: vy, val, delta });
  }

  parts.push(
    `<polygon points="${polyPts.join(' ')}" fill="${RADAR_COLORS.home}" fill-opacity="0.26" stroke="${RADAR_COLORS.homeLight}" stroke-width="2.2" />`,
  );

  // Vertex dots (peaks >= 80 emerald, flaws <= 44 coral, neutral off-white)
  for (const v of vertices) {
    const dotCol =
      v.val >= 80
        ? RADAR_COLORS.accentBright
        : v.val <= 44
          ? RADAR_COLORS.danger
          : RADAR_COLORS.ink;
    parts.push(
      `<circle cx="${v.x.toFixed(1)}" cy="${v.y.toFixed(1)}" r="4.1" fill="${dotCol}" stroke="${RADAR_COLORS.panel}" stroke-width="1.4" />`,
    );
  }

  // Axis labels + numeric values
  for (let i = 0; i < axes.length; i++) {
    const a = axes[i];
    const v = vertices[i];
    const rad = (a.deg * Math.PI) / 180;
    const lx = cx + radius * Math.cos(rad) + a.ox;
    const ly = cy + radius * Math.sin(rad) + a.oy;
    const valCol =
      v.val >= 80
        ? RADAR_COLORS.accentBright
        : v.val <= 44
          ? RADAR_COLORS.danger
          : RADAR_COLORS.ink;
    const axisLabel =
      a.key === 'stamina' && opts.staminaEnabled === false ? '体能' : a.label;
    const deltaTag =
      v.delta > 0
        ? `<tspan font-family="${FONT_NUM}" font-size="11.5" font-weight="700" fill="${RADAR_COLORS.accentBright}"> +${v.delta}</tspan>`
        : '';
    parts.push(
      `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${a.anchor}" font-family="${FONT_UI}" font-size="12" font-weight="600" fill="${RADAR_COLORS.inkSec}">${axisLabel} <tspan font-family="${FONT_NUM}" font-size="14" font-weight="700" fill="${valCol}">${v.val}</tspan>${deltaTag}</text>`,
    );
  }

  parts.push('</svg>');
  return parts.join('');
}

export function mountRadar(container: HTMLElement, opts: RadarOptions): void {
  container.innerHTML = renderRadarSvg(opts);
}

interface StyleAxisDef {
  key: keyof PlaystyleZView;
  title: string;
  leftPole: string;
  rightPole: string;
  positiveDeltaLabel: string;
  negativeDeltaLabel: string;
}

const STYLE_AXES: readonly StyleAxisDef[] = [
  {
    key: 'verticality',
    title: '纵深传球',
    leftPole: '短传稳控',
    rightPole: '穿透直塞',
    positiveDeltaLabel: '穿透直塞',
    negativeDeltaLabel: '短传稳控',
  },
  {
    key: 'teamwork',
    title: '独狼 ↔ 团队',
    leftPole: '个人单干',
    rightPole: '团队配合',
    positiveDeltaLabel: '团队配合',
    negativeDeltaLabel: '个人突破',
  },
  {
    key: 'aggression',
    title: '逼抢侵略',
    leftPole: '稳健站位',
    rightPole: '主动上抢',
    positiveDeltaLabel: '主动上抢',
    negativeDeltaLabel: '稳健站位',
  },
  {
    key: 'forwardRuns',
    title: '前插意识',
    leftPole: '回撤接应',
    rightPole: '前插身后',
    positiveDeltaLabel: '前插身后',
    negativeDeltaLabel: '回撤接应',
  },
];

function zToPct(z: number): number {
  const clamped = Math.max(-1, Math.min(1, Number.isFinite(z) ? z : 0));
  return (clamped + 1) * 50;
}

/**
 * Generates the unified 4D Bipolar Playstyle Spectrum SVG.
 * Consistent symbol grammar: ALL current positions use hollow circles (○);
 * ONLY shifted axes draw the green delta bar + solid emerald preview dot (●).
 */
export function renderPlaystyleSpectrumSvg(opts: PlaystyleSpectrumOptions): string {
  const width = opts.width ?? 344;
  const rowH = 35;
  const height = STYLE_AXES.length * rowH + 4;
  const trackX = 58;
  const trackW = width - 116;

  const parts: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="四维球风倾向光谱">`,
  ];

  STYLE_AXES.forEach((axis, idx) => {
    const y0 = idx * rowH;
    const curZ = opts.current[axis.key] ?? 0;
    const nextZ = opts.preview?.[axis.key];
    const hasShift = typeof nextZ === 'number' && Math.abs(nextZ - curZ) > 0.005;

    const curPct = zToPct(curZ);
    const nextPct = hasShift ? zToPct(nextZ!) : curPct;
    const deltaPts = Math.round(nextPct - curPct);

    // Axis title
    parts.push(
      `<text x="0" y="${y0 + 12}" font-family="${FONT_UI}" font-size="12" font-weight="${hasShift ? '700' : '500'}" fill="${hasShift ? RADAR_COLORS.ink : RADAR_COLORS.inkSec}">${axis.title}</text>`,
    );

    if (hasShift && deltaPts !== 0) {
      const dirLabel = deltaPts > 0 ? axis.positiveDeltaLabel : axis.negativeDeltaLabel;
      parts.push(
        `<text x="${width}" y="${y0 + 12}" text-anchor="end" font-family="${FONT_UI}" font-size="11.5" font-weight="700" fill="${RADAR_COLORS.accentBright}">${dirLabel} +${Math.abs(deltaPts)}</text>`,
      );
    }

    // Flanking uniform 4-char poles
    const poleCol = hasShift ? RADAR_COLORS.inkSec : RADAR_COLORS.inkMuted;
    parts.push(
      `<text x="0" y="${y0 + 29}" font-family="${FONT_UI}" font-size="11" fill="${poleCol}">${axis.leftPole}</text>`,
    );
    parts.push(
      `<text x="${width}" y="${y0 + 29}" text-anchor="end" font-family="${FONT_UI}" font-size="11" fill="${poleCol}">${axis.rightPole}</text>`,
    );

    // Track + center tick
    const ty = y0 + 22;
    parts.push(
      `<rect x="${trackX}" y="${ty}" width="${trackW}" height="6" rx="3" fill="${RADAR_COLORS.track}" stroke="${RADAR_COLORS.border}" stroke-width="0.8" />`,
    );
    parts.push(
      `<line x1="${(trackX + trackW / 2).toFixed(1)}" y1="${ty - 2}" x2="${(trackX + trackW / 2).toFixed(1)}" y2="${ty + 8}" stroke="${RADAR_COLORS.borderStrong}" stroke-width="1.1" />`,
    );

    const curX = trackX + trackW * (curPct / 100);
    if (hasShift) {
      const nxtX = trackX + trackW * (nextPct / 100);
      parts.push(
        `<rect x="${Math.min(curX, nxtX).toFixed(1)}" y="${ty}" width="${Math.abs(nxtX - curX).toFixed(1)}" height="6" rx="3" fill="${RADAR_COLORS.accent}" />`,
      );
      parts.push(
        `<circle cx="${curX.toFixed(1)}" cy="${(ty + 3).toFixed(1)}" r="4.3" fill="${RADAR_COLORS.panel}" stroke="${RADAR_COLORS.inkSec}" stroke-width="1.7" />`,
      );
      parts.push(
        `<circle cx="${nxtX.toFixed(1)}" cy="${(ty + 3).toFixed(1)}" r="5.3" fill="${RADAR_COLORS.accentBright}" stroke="${RADAR_COLORS.panel}" stroke-width="1.5" />`,
      );
    } else {
      parts.push(
        `<circle cx="${curX.toFixed(1)}" cy="${(ty + 3).toFixed(1)}" r="4.1" fill="${RADAR_COLORS.panel}" stroke="${RADAR_COLORS.inkMuted}" stroke-width="1.6" />`,
      );
    }
  });

  parts.push('</svg>');
  return parts.join('');
}

export function mountPlaystyleSpectrum(
  container: HTMLElement,
  opts: PlaystyleSpectrumOptions,
): void {
  container.innerHTML = renderPlaystyleSpectrumSvg(opts);
}
