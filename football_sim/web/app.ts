/**
 * 5v5 AI Football Manager — Full Playable Browser Application (Milestone M6).
 * Zero external CDN dependencies; bundles cleanly with `bun build` for local server & GitHub Pages.
 */

import rawArenaReport from '../training/arena_report.json';
import rawWeightsDefault from '../training/weights_default.json';

import {
  advanceOffseason,
  deserializeSeasonState,
  getActiveStarters,
  getMarketRerollFee,
  getSortedStandings,
  LEAGUE_ROUNDS_PER_SEASON,
  MARKET_FREEZE_FEE,
  MARKET_TRIAL_FEE,
  repairLineupAndBench,
  rerollMarket,
  runTrialScrimmage,
  sellRosterPlayer,
  serializeSeasonState,
  settleWeekAndAdvance,
  signMarketPlayer,
  toggleFreezeMarketPlayer,
  type TrialScrimmageReport,
} from '../club/economy';
import {
  canApplyGrowth,
  ClubRng,
  computeSaleValue,
  createStarterClub,
  generatePlayer,
  getAvailableGrowthHeadroom,
  getPlayerOverall,
  getPlayerStatSum,
  GK_STAT_KEYS,
  OUTFIELD_STAT_KEYS,
  PHASE1_SPECIES,
  STARTER_SHIRT_NUMBERS,
  USER_CLUB_ID,
  type ClubSeasonState,
} from '../club/generator';
import {
  DEFAULT_TRAINING_CONFIG,
  getPairChemistryLevel,
  previewTrainingSession,
  runTrainingSession,
  VENUE_FITNESS_COST,
  type SoloFocusMode,
  type TrainingExecutionResult,
  type TrainingPreviewResult,
  type TrainingRequest,
  type TrainingVenueId,
} from '../club/training';
import { createPlayerBrain, type BrainRegistryOverrides } from '../engine/brains/registry';
import { derivePhysicsProfile, executeRestartKick, placePlayersForRestart, triggerRestart } from '../engine/physics';
import {
  createDiagTracker,
  createMatchState,
  stepMatchTick,
  type StepDiagnosticsTracker,
} from '../engine/simulator';
import { activateShout, FORMATION_TEMPLATES, updateTacticsForMatch } from '../engine/tactics';
import {
  getPairChem,
  pairChemKey,
  validateBrainWeights,
  type BrainSpeciesId,
  type FormationId,
  type FormationSelection,
  type IPlayerBrain,
  type LinearBrainWeights,
  type MatchEvent,
  type MatchFrame,
  type MatchState,
  type Player,
  type PlayerId,
  type PlaystyleZ,
  type Scenario,
  type ShoutId,
  type TeamId,
  type TrainingConfig,
} from '../engine/types';
import {
  PitchRenderer,
  type GoalFlashState,
  type PitchDisplayMode,
  type PitchRenderState,
  type RenderPlayerToken,
  type TacticalOverlayVector,
} from './pitch_renderer';
import {
  mountPlaystyleSpectrum,
  mountRadar,
  renderRadarSvg,
  renderSchoolBadgeHtml,
  SCHOOL_META,
} from './radar';

// ============================================================================
// STATIC BUNDLED ASSETS & CONSTANTS
// ============================================================================

const STORAGE_KEY = 'football_sim_season_v1';
const SETTINGS_KEY = 'football_sim_settings_v1';

interface WeightsBundleJson {
  weights: LinearBrainWeights;
}

interface ArenaStandingRow {
  species: BrainSpeciesId;
  elo: number;
  matchesPlayed: number;
  wins: number;
  draws: number;
  losses: number;
  winRatePct: number;
  goalsPer90: number;
  assistsPer90: number;
  passCompletionPct: number;
  shotConversionPct: number;
  keyPassesPer90: number;
  interceptionsPer90: number;
  turnoversPer90: number;
  cornerDwellPct: number;
  meanAnchorDevMeters: number;
  avgComputeMsPerTick: number;
  p95ComputeMsPerTick: number;
  paramCount: number;
}

interface ArenaReportJson {
  generatedAt: string;
  matchesPerPair: number;
  totalMatches: number;
  standings: ArenaStandingRow[];
}

const DEFAULT_WEIGHTS: LinearBrainWeights = (() => {
  const parsed = rawWeightsDefault as WeightsBundleJson;
  validateBrainWeights(parsed.weights);
  return parsed.weights;
})();

const ARENA_REPORT = rawArenaReport as ArenaReportJson;

const BRAIN_OVERRIDES: BrainRegistryOverrides = {
  cmaesLinearWeights: DEFAULT_WEIGHTS,
};

const DIVISION_NAMES: Record<1 | 2 | 3, string> = {
  3: '业余乙级',
  2: '甲级联赛',
  1: '超级联赛',
};

const FORMATION_LABELS: Record<FormationId, string> = {
  '1-2-1': '1-2-1 菱形',
  '2-2': '2-2 双核',
  '2-1-1': '2-1-1 高压',
  '3-1': '3-1 反击',
};

const FORMATION_SHORT_DESC: Record<FormationId, string> = {
  '1-2-1': '菱形平衡',
  '2-2': '双核控场',
  '2-1-1': '高位压迫',
  '3-1': '低位反击',
};

const STAT_LABELS: Record<string, string> = {
  pace: '速度',
  stamina: '体能',
  agility: '敏捷',
  control: '控球',
  power: '力量',
  accuracy: '精度',
  reflex: '反应',
  positioning: '站位',
  rush: '出击',
  distribution: '开球',
  physical: '对抗',
};

const STYLE_LABELS: Record<keyof PlaystyleZ, string> = {
  verticality: '纵深传球',
  teamwork: '独狼↔团队',
  aggression: '逼抢侵略',
  forwardRuns: '前插意识',
};

const SHOUT_META: ReadonlyArray<{ id: ShoutId; key: string; title: string; eff: string }> = [
  { id: 'HIGH_PRESS', key: '1', title: '高位逼抢', eff: '前场抢断 ↑ · 风险 ↑' },
  { id: 'COUNTER_BLOCK', key: '2', title: '稳守反击', eff: '防线回撤 · 长传快反' },
  { id: 'WING_OVERLOAD', key: '3', title: '边中结合', eff: '边锋内切 · 肋部直塞' },
];

type NavViewId = 'training' | 'match' | 'squad' | 'market' | 'league';
type ExhibitionSpeciesChoice = BrainSpeciesId | 'mixed';

// ============================================================================
// RUNTIME APPLICATION STATE
// ============================================================================

interface LiveMatchSession {
  mode: 'league' | 'exhibition';
  state: MatchState;
  brains: IPlayerBrain[];
  diag: StepDiagnosticsTracker;
  userSide: TeamId;
  homeName: string;
  awayName: string;
  roundLabel: string;
  benchPool: Player[]; // available user bench players
  selectedSubOutId: PlayerId | null;
  paused: boolean;
  speed: 1 | 2 | 4;
  displayMode: PitchDisplayMode;
  settled: boolean;
  ballTrail: Array<{ x: number; y: number }>;
  goalFlash: GoalFlashState | null;
  lastEventCount: number;
}

interface DrillPlaybackState {
  frames: MatchFrame[];
  events: MatchEvent[];
  playersMeta: Player[];
  awayPlayersMeta: Player[];
  frameIdx: number;
  playing: boolean;
  speed: 1 | 2 | 4;
  isExecutedResult: boolean;
  lastExecSummary: TrainingExecutionResult['summary'];
  accumMs: number;
}

interface AppSettings {
  staminaEnabled: boolean;
}

class FootballManagerApp {
  private season: ClubSeasonState;
  private settings: AppSettings;
  private activeView: NavViewId = 'training';
  private resetConfirmPending = false;

  // Training Ground state
  private trainingVenue: TrainingVenueId = 'pair_chemistry';
  private pairSlotA: PlayerId | null = null;
  private pairSlotB: PlayerId | null = null;
  private pairNudgeTeamwork = true;
  private soloPlayerId: PlayerId | null = null;
  private soloMode: SoloFocusMode = 'stat';
  private soloTargetStats: string[] = ['pace'];
  private soloStyleAxis: keyof PlaystyleZ = 'teamwork';
  private soloStyleDir: 1 | -1 = 1;
  private teamScrimmageFormation: FormationId = '1-2-1';
  private inspectedPlayerId: PlayerId | null = null;
  private currentPreview: TrainingPreviewResult | null = null;
  private drillPlayback: DrillPlaybackState = {
    frames: [],
    events: [],
    playersMeta: [],
    awayPlayersMeta: [],
    frameIdx: 0,
    playing: true,
    speed: 2,
    isExecutedResult: false,
    lastExecSummary: null,
    accumMs: 0,
  };

  // Squad tab state
  private squadSelectedId: PlayerId | null = null;

  // Market Trial state
  private activeTrial: {
    report: TrialScrimmageReport;
    frameIdx: number;
    accumMs: number;
    renderer: PitchRenderer | null;
  } | null = null;

  // League Exhibition state
  private exhibitionHomeSpecies: ExhibitionSpeciesChoice = 'mixed';
  private exhibitionAwaySpecies: ExhibitionSpeciesChoice = 'sparse_growth_rnn';

  // Live Match state
  private matchSession: LiveMatchSession | null = null;

  // Renderers
  private trainingRenderer: PitchRenderer | null = null;
  private matchRenderer: PitchRenderer | null = null;
  private rafId = 0;
  private lastRafTime = 0;

  constructor() {
    this.settings = this.loadSettings();
    this.season = this.loadSeason();
    this.syncDefaultTrainingSelections();
    this.initRenderers();
    this.bindStaticEvents();
    this.refreshTrainingPreview();
    this.renderAll();
    this.startLoop();
  }

  // --------------------------------------------------------------------------
  // PERSISTENCE
  // --------------------------------------------------------------------------

  private loadSettings(): AppSettings {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<AppSettings>;
        return { staminaEnabled: parsed.staminaEnabled !== false };
      }
    } catch {
      // ignore storage errors
    }
    return { staminaEnabled: true };
  }

  private saveSettings(): void {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch {
      // ignore
    }
  }

  private loadSeason(): ClubSeasonState {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const loaded = deserializeSeasonState(raw);
        repairLineupAndBench(loaded);
        return loaded;
      }
    } catch {
      // fallback cleanly to fresh club
    }
    return createStarterClub(2026);
  }

  private saveSeason(): void {
    try {
      localStorage.setItem(STORAGE_KEY, serializeSeasonState(this.season));
    } catch {
      // ignore
    }
  }

  private getTrainingConfig(): TrainingConfig {
    return {
      weeklySlots: DEFAULT_TRAINING_CONFIG.weeklySlots,
      fitnessCostEnabled: this.settings.staminaEnabled,
    };
  }

  private showToast(msg: string): void {
    const root = document.getElementById('toast-root');
    if (!root) return;
    while (root.children.length >= 2) {
      root.firstElementChild?.remove();
    }
    const el = document.createElement('div');
    el.className = 'toast';
    el.textContent = msg;
    root.appendChild(el);
    window.setTimeout(() => {
      el.remove();
    }, 2400);
  }

  // --------------------------------------------------------------------------
  // HELPERS
  // --------------------------------------------------------------------------

  private getShirtNumber(p: Player, idxFallback: number): number {
    return STARTER_SHIRT_NUMBERS[p.id] ?? ((idxFallback % 29) + 1);
  }

  private getPlayerRole(p: Player): string {
    const lineup = this.season.activeTactics.lineup as Record<string, PlayerId>;
    for (const [role, pid] of Object.entries(lineup)) {
      if (pid === p.id) return role;
    }
    return p.position === 'GK' ? 'GK' : 'OF';
  }

  private getPosBadgeClass(role: string): string {
    if (role === 'GK') return 'pos-badge--gk';
    if (role === 'CB' || role === 'LD' || role === 'RD' || role === 'LCB' || role === 'RCB') return 'pos-badge--def';
    if (role === 'CM' || role === 'CAM') return 'pos-badge--mid';
    return '';
  }

  private getStaminaColor(pct: number): string {
    if (pct >= 75) return '#34D37E';
    if (pct >= 55) return '#EAB348';
    return '#E65D50';
  }

  private getNextOpponent(): { name: string; formation: FormationId; clubId: string } | null {
    const fx = this.season.fixtures.find(
      (f) => f.week === this.season.week && !f.played && (f.homeTeamId === USER_CLUB_ID || f.awayTeamId === USER_CLUB_ID),
    );
    if (!fx) return null;
    const oppId = fx.homeTeamId === USER_CLUB_ID ? fx.awayTeamId : fx.homeTeamId;
    const club = this.season.aiClubs.find((c) => c.teamId === oppId);
    if (!club) return null;
    return { name: club.name, formation: club.formation, clubId: club.teamId };
  }

  private syncDefaultTrainingSelections(): void {
    const starters = getActiveStarters(this.season);
    const outfieldStarters = starters.filter((p) => p.position === 'OUTFIELD');
    const rosterIds = new Set(this.season.roster.map((p) => p.id));

    if (!this.pairSlotA || !rosterIds.has(this.pairSlotA)) {
      const lw = this.season.roster.find((p) => p.id === 'ms_lw_07') ?? outfieldStarters[1] ?? outfieldStarters[0];
      this.pairSlotA = lw?.id ?? null;
    }
    if (!this.pairSlotB || !rosterIds.has(this.pairSlotB) || this.pairSlotB === this.pairSlotA) {
      const st =
        this.season.roster.find((p) => p.id === 'ms_st_09' && p.id !== this.pairSlotA) ??
        outfieldStarters.find((p) => p.id !== this.pairSlotA) ??
        this.season.roster.find((p) => p.position === 'OUTFIELD' && p.id !== this.pairSlotA);
      this.pairSlotB = st?.id ?? null;
    }
    if (!this.soloPlayerId || !rosterIds.has(this.soloPlayerId)) {
      this.soloPlayerId = this.pairSlotA ?? starters[0]?.id ?? null;
    }
    if (!this.inspectedPlayerId || !rosterIds.has(this.inspectedPlayerId)) {
      this.inspectedPlayerId = this.pairSlotA ?? starters[0]?.id ?? null;
    }
    if (!this.squadSelectedId || !rosterIds.has(this.squadSelectedId)) {
      this.squadSelectedId = starters[1]?.id ?? starters[0]?.id ?? null;
    }
    this.teamScrimmageFormation = this.season.activeTactics.formation;
    this.ensureValidSoloStatSelection();
  }

  private ensureValidSoloStatSelection(): void {
    const p = this.season.roster.find((r) => r.id === this.soloPlayerId);
    if (!p) return;
    if (p.position === 'GK' && this.soloMode === 'style') {
      this.soloMode = 'stat';
    }
    const keys = p.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
    const valid = this.soloTargetStats.filter((k) => keys.includes(k) && getAvailableGrowthHeadroom(p, k) > 0);
    if (valid.length === 0) {
      const firstLegal = keys.find((k) => getAvailableGrowthHeadroom(p, k) > 0);
      this.soloTargetStats = firstLegal ? [firstLegal] : [keys[0]];
    } else {
      this.soloTargetStats = valid.slice(0, 2);
    }
  }

  // --------------------------------------------------------------------------
  // INITIALIZATION & EVENT BINDING
  // --------------------------------------------------------------------------

  private initRenderers(): void {
    const tCanvas = document.getElementById('training-pitch-canvas') as HTMLCanvasElement | null;
    if (tCanvas) {
      this.trainingRenderer = new PitchRenderer(tCanvas);
    }
    const mCanvas = document.getElementById('match-pitch-canvas') as HTMLCanvasElement | null;
    if (mCanvas) {
      this.matchRenderer = new PitchRenderer(mCanvas);
      mCanvas.addEventListener('click', (ev) => {
        if (!this.matchSession || !this.matchRenderer) return;
        const hitId = this.matchRenderer.hitTestPlayer(ev.clientX, ev.clientY, this.matchSession.userSide);
        if (hitId) {
          this.matchSession.selectedSubOutId = hitId;
          this.renderMatchDock();
          this.renderMatchCanvas();
        }
      });
    }
    window.addEventListener('resize', () => {
      this.trainingRenderer?.resize();
      this.matchRenderer?.resize();
      this.activeTrial?.renderer?.resize();
      this.renderActiveCanvas();
    });
  }

  private bindStaticEvents(): void {
    // Global nav tabs
    document.querySelectorAll<HTMLButtonElement>('.nav-tab[data-nav]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nav = btn.dataset.nav as NavViewId;
        this.switchView(nav);
      });
    });

    // Global Stamina Toggle (header + squad sync)
    const hdrStamina = document.getElementById('btn-stamina-toggle');
    hdrStamina?.addEventListener('click', () => {
      this.toggleStaminaModule(!this.settings.staminaEnabled);
    });
    const squadStamina = document.getElementById('toggle-stamina-module') as HTMLInputElement | null;
    squadStamina?.addEventListener('change', () => {
      this.toggleStaminaModule(squadStamina.checked);
    });

    // Reset Save (2-click safe confirm)
    const btnReset = document.getElementById('btn-reset-save');
    btnReset?.addEventListener('click', () => {
      if (!this.resetConfirmPending) {
        this.resetConfirmPending = true;
        btnReset.textContent = '再点确认重置';
        btnReset.classList.add('is-danger');
        window.setTimeout(() => {
          this.resetConfirmPending = false;
          btnReset.textContent = '重置存档';
          btnReset.classList.remove('is-danger');
        }, 3000);
        return;
      }
      this.resetConfirmPending = false;
      btnReset.textContent = '重置存档';
      btnReset.classList.remove('is-danger');
      try {
        localStorage.removeItem(STORAGE_KEY);
      } catch {
        // ignore storage errors under strict file:// origins
      }
      this.season = createStarterClub(2026);
      this.matchSession = null;
      this.activeTrial = null;
      this.syncDefaultTrainingSelections();
      this.saveSeason();
      this.refreshTrainingPreview();
      this.switchView('training');
      this.showToast('已重置存档，欢迎回到第 1 赛季第 1 周！');
    });

    // Training Venue tabs
    document.querySelectorAll<HTMLButtonElement>('.venue-tab[data-venue]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const v = btn.dataset.venue;
        const map: Record<string, TrainingVenueId> = {
          solo: 'solo_drill',
          pair: 'pair_chemistry',
          team: 'team_scrimmage',
        };
        this.trainingVenue = map[v ?? 'pair'] ?? 'pair_chemistry';
        this.drillPlayback.isExecutedResult = false;
        this.drillPlayback.lastExecSummary = null;
        this.refreshTrainingPreview();
        this.renderTrainingView();
      });
    });

    // Drill playback controls
    document.getElementById('btn-drill-play')?.addEventListener('click', () => {
      this.drillPlayback.playing = !this.drillPlayback.playing;
      this.updateDrillPlayButton();
    });

    document.querySelectorAll<HTMLButtonElement>('.seg-speed[data-drill-speed]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sp = Number(btn.dataset.drillSpeed) as 1 | 2 | 4;
        this.drillPlayback.speed = sp;
        document.querySelectorAll<HTMLButtonElement>('.seg-speed[data-drill-speed]').forEach((b) => {
          b.classList.toggle('is-active', Number(b.dataset.drillSpeed) === sp);
        });
      });
    });

    const scrubber = document.getElementById('drill-scrubber-track');
    scrubber?.addEventListener('click', (ev) => {
      if (this.drillPlayback.frames.length === 0) return;
      const rect = scrubber.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      this.drillPlayback.frameIdx = Math.min(
        this.drillPlayback.frames.length - 1,
        Math.floor(ratio * this.drillPlayback.frames.length),
      );
      this.renderTrainingCanvas();
      this.updateDrillScrubberDom();
    });

    // Primary Training CTA
    document.getElementById('btn-start-training')?.addEventListener('click', () => {
      this.handleExecuteTraining();
    });

    // Match header controls
    document.getElementById('btn-match-back')?.addEventListener('click', () => {
      if (this.matchSession && this.matchSession.mode === 'exhibition') {
        this.matchSession = null;
        this.switchView('league');
      } else {
        if (this.matchSession) this.matchSession.paused = true;
        this.switchView('training');
      }
    });

    document.querySelectorAll<HTMLButtonElement>('.speed-btn[data-speed]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!this.matchSession) return;
        const sp = Number(btn.dataset.speed) as 1 | 2 | 4;
        this.matchSession.speed = sp;
        this.matchSession.paused = false;
        this.renderMatchHeader();
      });
    });

    document.getElementById('btn-match-pause')?.addEventListener('click', () => {
      if (!this.matchSession) return;
      this.matchSession.paused = !this.matchSession.paused;
      this.renderMatchHeader();
    });

    document.getElementById('btn-match-finish')?.addEventListener('click', () => {
      this.fastForwardCurrentMatch();
    });

    document.querySelectorAll<HTMLButtonElement>('.mode-btn[data-pitch-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!this.matchSession) return;
        const mode = btn.dataset.pitchMode as PitchDisplayMode;
        this.matchSession.displayMode = mode;
        document.querySelectorAll<HTMLButtonElement>('.mode-btn[data-pitch-mode]').forEach((b) => {
          const act = b.dataset.pitchMode === mode;
          b.classList.toggle('is-active', act);
          b.setAttribute('aria-selected', String(act));
        });
        this.renderMatchCanvas();
      });
    });

    document.getElementById('btn-clear-sub-target')?.addEventListener('click', () => {
      if (!this.matchSession) return;
      this.matchSession.selectedSubOutId = null;
      this.renderMatchDock();
      this.renderMatchCanvas();
    });

    // Market reroll
    document.getElementById('btn-market-reroll')?.addEventListener('click', () => {
      const res = rerollMarket(this.season);
      if (!res.ok) {
        this.showToast(res.error ?? '刷新失败');
        return;
      }
      this.season = res.state;
      this.saveSeason();
      this.renderHeader();
      this.renderMarketView();
      this.showToast(`已刷新转会市场（花费 ¥${res.data?.fee ?? 0}）`);
    });

    // Keyboard shortcuts 1 / 2 / 3 for touchline shouts + Space for pause in Match view
    window.addEventListener('keydown', (ev) => {
      if (this.activeView !== 'match' || !this.matchSession || this.matchSession.state.finished) return;
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;
      if (ev.key === '1') this.triggerUserShout('HIGH_PRESS');
      else if (ev.key === '2') this.triggerUserShout('COUNTER_BLOCK');
      else if (ev.key === '3') this.triggerUserShout('WING_OVERLOAD');
      else if (ev.key === ' ') {
        ev.preventDefault();
        this.matchSession.paused = !this.matchSession.paused;
        this.renderMatchHeader();
      }
    });
  }

  private toggleStaminaModule(enabled: boolean): void {
    this.settings.staminaEnabled = enabled;
    this.saveSettings();
    if (this.matchSession) {
      this.matchSession.state.config.stamina.enabled = enabled;
      this.matchSession.state.config.stamina.capErosionEnabled = enabled;
    }
    this.refreshTrainingPreview();
    this.renderAll();
    this.showToast(enabled ? '体能系统已开启（比赛消耗体力与训练体力代价生效）' : '体能系统已关闭（专注战术与算法对抗）');
  }

  private switchView(view: NavViewId): void {
    if (view === 'match' && (!this.matchSession || this.matchSession.mode === 'exhibition')) {
      if (this.season.phase === 'OFFSEASON') {
        this.showToast('本赛季 14 轮已全部结束，请前往「联赛与流派」进入新赛季！');
        view = 'league';
      } else if (!this.matchSession) {
        this.startLeagueMatch();
      }
    }

    this.activeView = view;
    const appEl = document.getElementById('app');
    const clubHdr = document.getElementById('club-header');
    const matchHdr = document.getElementById('match-header');
    if (appEl) appEl.dataset.view = view;
    if (clubHdr) clubHdr.hidden = view === 'match';
    if (matchHdr) matchHdr.hidden = view !== 'match';

    const views: NavViewId[] = ['training', 'match', 'squad', 'market', 'league'];
    for (const v of views) {
      const sec = document.getElementById(`view-${v}`);
      if (sec) {
        sec.hidden = v !== view;
        sec.classList.toggle('is-active', v === view);
      }
    }

    document.querySelectorAll<HTMLButtonElement>('.nav-tab[data-nav]').forEach((btn) => {
      const act = btn.dataset.nav === view;
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-selected', String(act));
    });

    if (view === 'training') {
      this.renderTrainingView();
      this.trainingRenderer?.resize();
      this.renderTrainingCanvas();
    } else if (view === 'match') {
      this.renderMatchAll();
      this.matchRenderer?.resize();
      this.renderMatchCanvas();
    } else if (view === 'squad') {
      this.renderSquadView();
    } else if (view === 'market') {
      this.renderMarketView();
    } else if (view === 'league') {
      this.renderLeagueView();
    }
    this.renderHeader();
  }

  // --------------------------------------------------------------------------
  // GLOBAL HEADER RENDER
  // --------------------------------------------------------------------------

  private renderHeader(): void {
    const sorted = getSortedStandings(this.season);
    const rank = Math.max(1, sorted.findIndex((s) => s.teamId === USER_CLUB_ID) + 1);
    const divName = DIVISION_NAMES[this.season.division];

    const nameEl = document.getElementById('club-name');
    if (nameEl) nameEl.textContent = this.season.clubName;

    const standEl = document.getElementById('club-standing');
    if (standEl) {
      const wkStr =
        this.season.phase === 'OFFSEASON'
          ? `休赛期 · 第 ${this.season.season} 季完结`
          : `第 ${this.season.week}/${LEAGUE_ROUNDS_PER_SEASON} 周`;
      standEl.textContent = `${divName} · 第 ${rank} 名 · ${wkStr}`;
    }

    const opp = this.getNextOpponent();
    const oppEl = document.getElementById('hdr-next-opp');
    const oppFormEl = document.getElementById('hdr-next-form');
    if (oppEl) oppEl.textContent = opp ? opp.name : '休赛期结算';
    if (oppFormEl) oppFormEl.textContent = opp ? FORMATION_LABELS[opp.formation] : '—';

    const slotsLeft = this.season.training.slotsLeft;
    const totalSlots = DEFAULT_TRAINING_CONFIG.weeklySlots;
    const pipsEl = document.getElementById('hdr-slot-pips');
    if (pipsEl) {
      pipsEl.innerHTML = Array.from({ length: totalSlots })
        .map((_, i) => `<span class="slot-pip ${i < slotsLeft ? 'is-filled' : ''}"></span>`)
        .join('');
    }
    const countEl = document.getElementById('hdr-slot-count');
    if (countEl) {
      countEl.textContent = `${slotsLeft}/${totalSlots}`;
      countEl.className = `num ${slotsLeft > 0 ? 'text-accent' : 'text-muted'}`;
    }

    const coinsEl = document.getElementById('hdr-coins');
    if (coinsEl) {
      coinsEl.textContent = `¥ ${this.season.coins.toLocaleString('en-US')}`;
      coinsEl.classList.toggle('text-danger', this.season.coins < 0);
    }

    const stamBtn = document.getElementById('btn-stamina-toggle');
    if (stamBtn) {
      stamBtn.textContent = `体能系统：${this.settings.staminaEnabled ? '开' : '关'}`;
      stamBtn.classList.toggle('is-on', this.settings.staminaEnabled);
    }
    const squadToggle = document.getElementById('toggle-stamina-module') as HTMLInputElement | null;
    if (squadToggle) squadToggle.checked = this.settings.staminaEnabled;
  }

  // --------------------------------------------------------------------------
  // TAB 1: TRAINING GROUND (3 VENUES + REAL SCENARIO PREVIEW & EXECUTION)
  // --------------------------------------------------------------------------

  private buildCurrentTrainingRequest(): TrainingRequest | null {
    if (this.trainingVenue === 'pair_chemistry') {
      if (!this.pairSlotA || !this.pairSlotB) return null;
      return {
        venue: 'pair_chemistry',
        playerAId: this.pairSlotA,
        playerBId: this.pairSlotB,
        nudgeTeamwork: this.pairNudgeTeamwork,
      };
    }
    if (this.trainingVenue === 'solo_drill') {
      if (!this.soloPlayerId) return null;
      return {
        venue: 'solo_drill',
        playerId: this.soloPlayerId,
        mode: this.soloMode,
        targetStats: this.soloMode === 'stat' ? this.soloTargetStats : undefined,
        styleAxis: this.soloMode === 'style' ? this.soloStyleAxis : undefined,
        styleDirection: this.soloMode === 'style' ? this.soloStyleDir : undefined,
      };
    }
    const starters = getActiveStarters(this.season);
    if (starters.length < 5) return null;
    return {
      venue: 'team_scrimmage',
      playerIds: starters.map((p) => p.id),
      formation: this.teamScrimmageFormation,
    };
  }

  private refreshTrainingPreview(): void {
    this.syncDefaultTrainingSelections();
    const req = this.buildCurrentTrainingRequest();
    if (!req) {
      this.currentPreview = null;
      this.drillPlayback.frames = [];
      return;
    }

    const preview = previewTrainingSession(this.season, req, this.getTrainingConfig(), BRAIN_OVERRIDES);
    this.currentPreview = preview;

    if (!this.drillPlayback.isExecutedResult) {
      this.loadDrillFrames(preview.previewFrames, preview.previewEvents, preview.previewResult?.finalState.players.map((r) => r.player) ?? []);
    }
  }

  private loadDrillFrames(frames: MatchFrame[], events: MatchEvent[], allSimPlayers: Player[]): void {
    this.drillPlayback.frames = frames;
    this.drillPlayback.events = events;
    this.drillPlayback.frameIdx = Math.min(frames.length - 1, 12);
    this.drillPlayback.playing = frames.length > 1;
    this.drillPlayback.accumMs = 0;

    // Separate home/away player references by canonical slot mapping from preview result
    this.drillPlayback.playersMeta = allSimPlayers;
    this.updateDrillPlayButton();
  }

  private handleExecuteTraining(): void {
    const req = this.buildCurrentTrainingRequest();
    if (!req) return;

    const exec = runTrainingSession(this.season, req, this.getTrainingConfig(), BRAIN_OVERRIDES);
    if (!exec.ok || !exec.summary) {
      this.showToast(exec.error ?? '当前无法执行训练');
      return;
    }

    this.season = exec.state;
    this.saveSeason();

    // Load the ACTUAL executed drill frames for live replay!
    this.drillPlayback.isExecutedResult = true;
    this.drillPlayback.lastExecSummary = exec.summary;
    const simPlayers = exec.result?.finalState.players.map((r) => r.player) ?? [];
    this.loadDrillFrames(exec.frames, exec.events, simPlayers);
    this.drillPlayback.frameIdx = 0;
    this.drillPlayback.playing = true;

    // Toast concrete outcome
    const s = exec.summary;
    if (s.venue === 'pair_chemistry') {
      this.showToast(
        `双人特训完成！3 组演练助攻破门 ${s.assistedGoals ?? 0} 次 · 默契 Lv.${s.chemistryLevelAfter ?? 1} (+${Math.round((s.chemistryDelta ?? 0) * 100)}%)`,
      );
    } else if (s.venue === 'solo_drill') {
      if (s.soloStyleDelta) {
        this.showToast(`个人专项完成！${STYLE_LABELS[s.soloStyleDelta.axis]} 已调整`);
      } else {
        const gained = Object.entries(s.soloStatDeltas ?? {})
          .map(([k, v]) => `${STAT_LABELS[k] ?? k}+${v}`)
          .join(' ');
        this.showToast(`个人专项完成！${gained || '训练达标'}`);
      }
    } else {
      this.showToast(
        `全队合练完成！${s.formation} 熟练度提升至 ${Math.round((s.masteryAfter ?? 0) * 100)}%`,
      );
    }

    this.currentPreview = previewTrainingSession(this.season, req, this.getTrainingConfig(), BRAIN_OVERRIDES);
    this.renderHeader();
    this.renderTrainingView();
  }

  private renderTrainingView(): void {
    // Venue active tabs
    const venueKeyMap: Record<TrainingVenueId, string> = {
      solo_drill: 'solo',
      pair_chemistry: 'pair',
      team_scrimmage: 'team',
    };
    const curKey = venueKeyMap[this.trainingVenue];
    document.querySelectorAll<HTMLButtonElement>('.venue-tab[data-venue]').forEach((btn) => {
      const act = btn.dataset.venue === curKey;
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-selected', String(act));
    });

    this.renderTrainingLeftPanel();
    this.renderTrainingStageChrome();
    this.renderTrainingInspector();
    this.renderTrainingCanvas();
  }

  private renderTrainingLeftPanel(): void {
    const dockEl = document.getElementById('training-pair-dock');
    const colLabel = document.getElementById('roster-col-label');
    if (colLabel) {
      colLabel.textContent = this.settings.staminaEnabled ? '决策流派 / 体力' : '决策流派';
    }

    if (dockEl) {
      if (this.trainingVenue === 'pair_chemistry') {
        const pA = this.season.roster.find((p) => p.id === this.pairSlotA) ?? null;
        const pB = this.season.roster.find((p) => p.id === this.pairSlotB) ?? null;
        const chem = pA && pB ? getPairChem(this.season.pairChemistry, pA.id, pB.id) : 0;
        const lv = getPairChemistryLevel(chem);
        const pct = Math.min(100, Math.round(chem * 100));
        const selectedCount = (pA ? 1 : 0) + (pB ? 1 : 0);

        dockEl.innerHTML = `
          <div class="panel-head">
            <h2 class="panel-title">参训搭档</h2>
            <span class="text-gold num fw-700">已选 ${selectedCount} / 2</span>
          </div>
          <div class="pair-slots">
            ${
              pA
                ? `<div class="pair-slot-card">
                    <div class="pair-slot-top">
                      <span class="num">A · #${this.getShirtNumber(pA, 1)} ${this.getPlayerRole(pA)}</span>
                      <button class="pair-slot-remove" data-clear-slot="A" type="button" aria-label="移出搭档 A"><svg width="11" height="11"><use href="#icon-close"></use></svg></button>
                    </div>
                    <div class="pair-slot-bottom">
                      <span class="pair-slot-name">${pA.name}</span>
                      <span class="pair-slot-school" style="color:${SCHOOL_META[pA.brainSpecies].fg}">${SCHOOL_META[pA.brainSpecies].label}</span>
                    </div>
                  </div>`
                : `<div class="pair-slot-card is-empty">点选外场球员 A</div>`
            }
            <div class="pair-connector"></div>
            ${
              pB
                ? `<div class="pair-slot-card">
                    <div class="pair-slot-top">
                      <span class="num">B · #${this.getShirtNumber(pB, 2)} ${this.getPlayerRole(pB)}</span>
                      <button class="pair-slot-remove" data-clear-slot="B" type="button" aria-label="移出搭档 B"><svg width="11" height="11"><use href="#icon-close"></use></svg></button>
                    </div>
                    <div class="pair-slot-bottom">
                      <span class="pair-slot-name">${pB.name}</span>
                      <span class="pair-slot-school" style="color:${SCHOOL_META[pB.brainSpecies].fg}">${SCHOOL_META[pB.brainSpecies].label}</span>
                    </div>
                  </div>`
                : `<div class="pair-slot-card is-empty">点选外场球员 B</div>`
            }
          </div>
          <div class="pair-chem-strip">
            <div class="pair-chem-head">
              <span class="text-gold fw-700">当前搭档默契 · Lv.${lv}</span>
              <span class="text-muted num">${pct}%</span>
            </div>
            <div class="progress-track"><div class="progress-fill" style="width:${Math.max(8, pct)}%"></div></div>
          </div>
        `;

        dockEl.querySelectorAll<HTMLButtonElement>('[data-clear-slot]').forEach((btn) => {
          btn.addEventListener('click', () => {
            if (btn.dataset.clearSlot === 'A') this.pairSlotA = null;
            else this.pairSlotB = null;
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
      } else if (this.trainingVenue === 'solo_drill') {
        const p = this.season.roster.find((r) => r.id === this.soloPlayerId) ?? this.season.roster[0];
        const keys = p.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
        dockEl.innerHTML = `
          <div class="panel-head">
            <h2 class="panel-title">个人专项对象</h2>
            <span class="text-accent fw-700">${p.name} · ${this.getPlayerRole(p)}</span>
          </div>
          <div class="venue-subcontrols">
            <div class="mini-seg">
              <button class="mini-seg-btn ${this.soloMode === 'stat' ? 'is-active' : ''}" data-solo-mode="stat" type="button">专项属性 (+2~3)</button>
              <button class="mini-seg-btn ${this.soloMode === 'style' ? 'is-active' : ''}" data-solo-mode="style" type="button" ${p.position === 'GK' ? 'disabled' : ''}>球风微调</button>
            </div>
            ${
              this.soloMode === 'stat'
                ? `<div class="chip-grid">${keys
                    .map((k) => {
                      const room = getAvailableGrowthHeadroom(p, k);
                      const sel = this.soloTargetStats.includes(k);
                      return `<button class="stat-chip ${sel ? 'is-selected' : ''}" data-solo-stat="${k}" ${room <= 0 ? 'disabled' : ''} type="button">${STAT_LABELS[k]} ${room > 0 ? `+${Math.min(3, room)}` : '上限'}</button>`;
                    })
                    .join('')}</div>`
                : `<div class="chip-grid">${(['verticality', 'teamwork', 'aggression', 'forwardRuns'] as const)
                    .map(
                      (ax) =>
                        `<button class="stat-chip ${this.soloStyleAxis === ax ? 'is-selected' : ''}" data-solo-axis="${ax}" type="button">${STYLE_LABELS[ax]}</button>`,
                    )
                    .join('')}
                  </div>
                  <div class="mini-seg">
                    <button class="mini-seg-btn ${this.soloStyleDir === -1 ? 'is-active' : ''}" data-solo-dir="-1" type="button">← 左移 -0.12</button>
                    <button class="mini-seg-btn ${this.soloStyleDir === 1 ? 'is-active' : ''}" data-solo-dir="1" type="button">右移 +0.12 →</button>
                  </div>`
            }
          </div>
        `;

        dockEl.querySelectorAll<HTMLButtonElement>('[data-solo-mode]').forEach((b) => {
          b.addEventListener('click', () => {
            this.soloMode = b.dataset.soloMode as SoloFocusMode;
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
        dockEl.querySelectorAll<HTMLButtonElement>('[data-solo-stat]').forEach((b) => {
          b.addEventListener('click', () => {
            const k = b.dataset.soloStat!;
            this.soloTargetStats = [k];
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
        dockEl.querySelectorAll<HTMLButtonElement>('[data-solo-axis]').forEach((b) => {
          b.addEventListener('click', () => {
            this.soloStyleAxis = b.dataset.soloAxis as keyof PlaystyleZ;
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
        dockEl.querySelectorAll<HTMLButtonElement>('[data-solo-dir]').forEach((b) => {
          b.addEventListener('click', () => {
            this.soloStyleDir = Number(b.dataset.soloDir) as 1 | -1;
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
      } else {
        const curM = Math.round((this.season.formationMastery[this.teamScrimmageFormation] ?? 0) * 100);
        dockEl.innerHTML = `
          <div class="panel-head">
            <h2 class="panel-title">全队合练阵型</h2>
            <span class="text-accent num fw-700">熟练度 ${curM}%</span>
          </div>
          <div class="chip-grid">
            ${(['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
              .map(
                (fid) =>
                  `<button class="stat-chip ${this.teamScrimmageFormation === fid ? 'is-selected' : ''}" data-scrim-form="${fid}" type="button">${FORMATION_LABELS[fid]} (${Math.round((this.season.formationMastery[fid] ?? 0) * 100)}%)</button>`,
              )
              .join('')}
          </div>
          <div class="pair-chem-strip">
            <div class="progress-track"><div class="progress-fill progress-fill--accent" style="width:${Math.max(8, curM)}%"></div></div>
          </div>
        `;
        dockEl.querySelectorAll<HTMLButtonElement>('[data-scrim-form]').forEach((b) => {
          b.addEventListener('click', () => {
            this.teamScrimmageFormation = b.dataset.scrimForm as FormationId;
            this.drillPlayback.isExecutedResult = false;
            this.refreshTrainingPreview();
            this.renderTrainingView();
          });
        });
      }
    }

    // Roster list (Starters + Bench)
    const starters = getActiveStarters(this.season);
    const starterIds = new Set(starters.map((p) => p.id));
    const bench = this.season.roster.filter((p) => !starterIds.has(p.id));
    const trainedSet = new Set(this.season.training.participantsThisWeek);

    const renderRow = (p: Player, idx: number): string => {
      const role = this.getPlayerRole(p);
      const stamPct = Math.round(p.preMatchFitness * 100);
      let slotTag = '';
      let isSelected = false;

      if (this.trainingVenue === 'pair_chemistry') {
        if (p.id === this.pairSlotA) {
          slotTag = 'A';
          isSelected = true;
        } else if (p.id === this.pairSlotB) {
          slotTag = 'B';
          isSelected = true;
        }
      } else if (this.trainingVenue === 'solo_drill') {
        isSelected = p.id === this.soloPlayerId;
        if (isSelected) slotTag = '练';
      } else {
        isSelected = starterIds.has(p.id);
      }

      const alreadyTrained = trainedSet.has(p.id);
      return `
        <button class="roster-row ${isSelected ? 'is-selected' : ''}" data-train-pick="${p.id}" type="button">
          <div class="roster-row-top">
            <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
            <span class="roster-name">${p.name}</span>
            <span class="roster-num num">#${this.getShirtNumber(p, idx + 1)}</span>
            <span class="roster-row-right">
              ${renderSchoolBadgeHtml(p.brainSpecies)}
              ${slotTag ? `<span class="slot-tag">${slotTag}</span>` : ''}
            </span>
          </div>
          <div class="roster-row-bottom">
            <span class="roster-archetype">${p.archetypeTag}${alreadyTrained ? ' · 本周已练' : ''}</span>
            ${
              this.settings.staminaEnabled
                ? `<span class="stamina-mini">
                    <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stamPct}%;background:${this.getStaminaColor(stamPct)}"></span></span>
                    <span class="stamina-pct num">${stamPct}%</span>
                  </span>`
                : `<span class="stamina-pct num text-muted">总评 ${getPlayerOverall(p)}</span>`
            }
          </div>
        </button>
      `;
    };

    const startersEl = document.getElementById('training-starters-list');
    const benchEl = document.getElementById('training-bench-list');
    if (startersEl) startersEl.innerHTML = starters.map(renderRow).join('');
    if (benchEl) benchEl.innerHTML = bench.map((p, i) => renderRow(p, i + 10)).join('');

    document.querySelectorAll<HTMLButtonElement>('[data-train-pick]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const pid = btn.dataset.trainPick!;
        const pl = this.season.roster.find((r) => r.id === pid);
        if (!pl) return;
        this.inspectedPlayerId = pid;

        if (this.trainingVenue === 'pair_chemistry') {
          if (pl.position === 'GK') {
            this.showToast('双人配合场仅支持外场球员配对');
          } else if (pid === this.pairSlotA || pid === this.pairSlotB) {
            // Focus inspector on clicked paired player
          } else if (!this.pairSlotA) {
            this.pairSlotA = pid;
          } else if (!this.pairSlotB) {
            this.pairSlotB = pid;
          } else {
            this.pairSlotB = pid;
          }
        } else if (this.trainingVenue === 'solo_drill') {
          this.soloPlayerId = pid;
          this.ensureValidSoloStatSelection();
        }
        this.drillPlayback.isExecutedResult = false;
        this.refreshTrainingPreview();
        this.renderTrainingView();
      });
    });

    const hintEl = document.getElementById('training-roster-hint');
    if (hintEl) {
      hintEl.textContent =
        this.trainingVenue === 'pair_chemistry'
          ? '点击上方 × 移出搭档，再点选名单替换外场球员'
          : this.trainingVenue === 'solo_drill'
            ? '点选任意球员切换专项对象 · 成长受零和偏科约束'
            : '全队合练由当前首发 5 人出战 · 可在「阵容战术」换首发';
    }
  }

  private renderTrainingStageChrome(): void {
    const titleEl = document.getElementById('drill-title');
    const goalEl = document.getElementById('drill-goal');
    const modeTextEl = document.getElementById('drill-mode-text');
    const modeDot = document.querySelector('#drill-mode-pill .state-dot');
    const opp = this.getNextOpponent();

    if (this.trainingVenue === 'pair_chemistry') {
      if (titleEl) titleEl.textContent = '边锋内切 · 肋部斜塞';
      if (goalEl) goalEl.textContent = '3×8 秒 2v2+GK 纯助攻破门检验';
    } else if (this.trainingVenue === 'solo_drill') {
      const p = this.season.roster.find((r) => r.id === this.soloPlayerId);
      if (titleEl) titleEl.textContent = p?.position === 'GK' ? '门线反应扑救专项' : '单兵突破与终结专项';
      if (goalEl) goalEl.textContent = '8 秒结果检验 · 达标额外 +1 属性';
    } else {
      if (titleEl) titleEl.textContent = `${FORMATION_LABELS[this.teamScrimmageFormation]} 5v5 队内合练`;
      if (goalEl) goalEl.textContent = '15 秒实景对抗 · 降低阵型切换延迟';
    }

    if (modeTextEl && modeDot) {
      if (this.drillPlayback.isExecutedResult) {
        modeTextEl.textContent = '本次特训实景回放 · 已结算';
        modeDot.className = 'state-dot state-dot--accent';
      } else {
        modeTextEl.textContent = '战术预演 · 不消耗槽位';
        modeDot.className = 'state-dot state-dot--gold';
      }
    }

    const matchupEl = document.getElementById('rationale-matchup');
    const speciesEl = document.getElementById('rationale-species');
    if (matchupEl) {
      matchupEl.textContent = opp
        ? `下轮对手 ${opp.name}（${FORMATION_LABELS[opp.formation]}），针对性演练可直接兑现到比赛日`
        : '赛季末段演练，为下赛季阵容磨合提前积累默契与熟练度';
    }
    if (speciesEl) {
      if (this.trainingVenue === 'pair_chemistry') {
        const pA = this.season.roster.find((p) => p.id === this.pairSlotA);
        const pB = this.season.roster.find((p) => p.id === this.pairSlotB);
        speciesEl.textContent =
          pA && pB
            ? `${SCHOOL_META[pA.brainSpecies].label}（${pA.name}）× ${SCHOOL_META[pB.brainSpecies].label}（${pB.name}）· 仅以真实助攻破门结算`
            : '选择两位外场球员组成配合搭档';
      } else {
        speciesEl.textContent = '统一 60Hz 物理引擎演练，零刷分奖励，纯粹以真实场上表现结算';
      }
    }

    this.updateDrillScrubberDom();
  }

  private renderTrainingInspector(): void {
    const tabsEl = document.getElementById('inspector-player-tabs');
    const pA = this.season.roster.find((p) => p.id === this.pairSlotA) ?? null;
    const pB = this.season.roster.find((p) => p.id === this.pairSlotB) ?? null;

    let primary: Player | null = null;
    let partner: Player | null = null;

    if (this.trainingVenue === 'pair_chemistry') {
      if (this.inspectedPlayerId !== pA?.id && this.inspectedPlayerId !== pB?.id) {
        this.inspectedPlayerId = pA?.id ?? pB?.id ?? this.season.roster[0]?.id ?? null;
      }
      primary = this.season.roster.find((p) => p.id === this.inspectedPlayerId) ?? pA ?? this.season.roster[0];
      partner = primary?.id === pA?.id ? pB : pA;

      if (tabsEl) {
        tabsEl.innerHTML = [pA, pB]
          .filter((x): x is Player => Boolean(x))
          .map(
            (pl) => `
            <button class="inspector-tab ${pl.id === primary?.id ? 'is-active' : ''}" data-inspect-id="${pl.id}" type="button">
              ${pl.name} · ${this.getPlayerRole(pl)} ${renderSchoolBadgeHtml(pl.brainSpecies)}
            </button>
          `,
          )
          .join('');
        tabsEl.querySelectorAll<HTMLButtonElement>('[data-inspect-id]').forEach((b) => {
          b.addEventListener('click', () => {
            this.inspectedPlayerId = b.dataset.inspectId!;
            this.renderTrainingInspector();
          });
        });
      }
    } else {
      primary =
        this.trainingVenue === 'solo_drill'
          ? (this.season.roster.find((p) => p.id === this.soloPlayerId) ?? this.season.roster[0])
          : (this.season.roster.find((p) => p.id === this.inspectedPlayerId) ?? getActiveStarters(this.season)[1] ?? this.season.roster[0]);
      if (tabsEl && primary) {
        tabsEl.innerHTML = `
          <button class="inspector-tab is-active" style="grid-column: 1 / -1" type="button">
            ${primary.name} · ${this.getPlayerRole(primary)} ${renderSchoolBadgeHtml(primary.brainSpecies)}
          </button>
        `;
      }
    }

    if (!primary) return;

    const budgetEl = document.getElementById('inspector-budget');
    if (budgetEl) {
      const sum = getPlayerStatSum(primary);
      budgetEl.innerHTML = `${primary.archetypeTag} · 属性总值 <strong class="num text-ink">${sum}/${primary.initialBudget + 18}</strong>`;
    }

    // Mount 6-axis zero-sum radar
    const radarMount = document.getElementById('training-radar-mount');
    if (radarMount) {
      const deltaPreview: Record<string, number> = {};
      if (this.trainingVenue === 'solo_drill' && this.soloMode === 'stat') {
        for (const k of this.soloTargetStats) {
          const room = getAvailableGrowthHeadroom(primary, k);
          if (room > 0) deltaPreview[k] = Math.min(2, room);
        }
      }
      mountRadar(radarMount, {
        position: primary.position,
        primary: primary.stats,
        partner: partner && partner.position === primary.position ? partner.stats : undefined,
        deltaPreview,
        staminaEnabled: this.settings.staminaEnabled,
      });
    }

    const synEl = document.getElementById('training-radar-synergy');
    if (synEl) {
      if (partner && primary.position === 'OUTFIELD' && partner.position === 'OUTFIELD') {
        synEl.innerHTML = `
          <span class="text-sec"><i style="display:inline-block;width:10px;height:3px;background:#F27467;vertical-align:middle;margin-right:5px;border-radius:2px"></i>${primary.name} 速度${primary.stats.pace}</span>
          <span class="text-gold"><i style="display:inline-block;width:12px;border-top:2px dashed #EAB348;vertical-align:middle;margin-right:5px"></i>${partner.name} 精度${partner.stats.accuracy}（双人互补）</span>
        `;
      } else {
        synEl.innerHTML = `<span class="text-muted">已用生涯成长 ${primary.careerGrowthUsed}/18 · 保持偏科特质</span>`;
      }
    }

    // Mount 4D Playstyle Spectrum
    const playMount = document.getElementById('training-playstyle-mount');
    if (playMount) {
      if (primary.position === 'OUTFIELD') {
        const previewStyle: Partial<PlaystyleZ> = {};
        if (this.trainingVenue === 'pair_chemistry' && this.pairNudgeTeamwork && primary.style.teamwork < 0) {
          previewStyle.teamwork = Math.min(0, +(primary.style.teamwork + 0.08).toFixed(2));
        } else if (this.trainingVenue === 'solo_drill' && this.soloMode === 'style') {
          previewStyle[this.soloStyleAxis] = Math.max(
            -1,
            Math.min(1, +(primary.style[this.soloStyleAxis] + this.soloStyleDir * 0.12).toFixed(2)),
          );
        }
        mountPlaystyleSpectrum(playMount, {
          current: primary.style,
          preview: previewStyle,
        });
      } else {
        playMount.innerHTML = `<div class="text-muted" style="padding:18px 0;text-align:center">门将使用专用 6 态扑救与出球模型，无外场球风偏移</div>`;
      }
    }

    // Expected Outcome & Optional Stamina Tradeoff + Primary CTA
    const chemDeltaEl = document.getElementById('outcome-chem-delta');
    const outcomeBox = document.getElementById('training-outcome-box');
    const fitnessEl = document.getElementById('training-fitness-line');
    const ctaBtn = document.getElementById('btn-start-training') as HTMLButtonElement | null;
    const ctaLabel = document.getElementById('btn-start-training-label');
    const ctaFoot = document.getElementById('training-cta-footnote');

    const prev = this.currentPreview;
    const eligible = prev?.eligibility.eligible ?? false;
    const costPct = Math.round(VENUE_FITNESS_COST[this.trainingVenue] * 100);

    if (this.trainingVenue === 'pair_chemistry' && pA && pB) {
      const chem = getPairChem(this.season.pairChemistry, pA.id, pB.id);
      const lv = getPairChemistryLevel(chem);
      const nextLv = Math.min(5, lv + 1);
      if (chemDeltaEl) chemDeltaEl.textContent = `默契 Lv.${lv} → Lv.${nextLv}`;
      if (outcomeBox) {
        outcomeBox.innerHTML = `
          <div class="outcome-hero">
            <span class="outcome-hero-label">3 组助攻破门默契上限</span>
            <span class="outcome-hero-val num">${Math.round(chem * 100)}% → <span class="text-accent">${Math.min(100, Math.round((chem + 0.12) * 100))}%</span></span>
            <span class="outcome-hero-delta num">+12pp</span>
          </div>
          <div class="outcome-sub">
            <label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer">
              <input id="chk-pair-nudge" type="checkbox" ${this.pairNudgeTeamwork ? 'checked' : ''} />
              <span>助攻后微调独狼倾向</span>
            </label>
            <span class="text-gold fw-700">解锁：高速斜塞</span>
          </div>
        `;
        const chk = document.getElementById('chk-pair-nudge') as HTMLInputElement | null;
        chk?.addEventListener('change', () => {
          this.pairNudgeTeamwork = chk.checked;
          this.renderTrainingInspector();
        });
      }
      if (fitnessEl) {
        if (this.settings.staminaEnabled) {
          const aNow = Math.round(pA.preMatchFitness * 100);
          const bNow = Math.round(pB.preMatchFitness * 100);
          fitnessEl.innerHTML = `
            <div>体力代价（-${costPct}% · 低于 60% 不可参训）</div>
            <div class="fitness-tradeoff-row">
              <span>${pA.name} <strong class="num text-ink">${aNow}→${Math.max(60, aNow - costPct)}%</strong></span>
              <span>${pB.name} <strong class="num text-ink">${bNow}→${Math.max(60, bNow - costPct)}%</strong></span>
            </div>
          `;
        } else {
          fitnessEl.innerHTML = `<div class="text-muted">体能系统已关闭 · 不扣除赛前体力</div>`;
        }
      }
      if (ctaLabel) ctaLabel.textContent = eligible ? '开始双人特训 · 消耗 1 槽位' : (prev?.eligibility.reason ?? '不可训练');
    } else if (this.trainingVenue === 'solo_drill') {
      if (chemDeltaEl) chemDeltaEl.textContent = this.soloMode === 'stat' ? '专项属性成长' : '球风倾向塑形';
      if (outcomeBox) {
        outcomeBox.innerHTML = `
          <div class="outcome-hero">
            <span class="outcome-hero-label">${prev?.expectedSummary.expectedGainLabel ?? '单人专项演练'}</span>
          </div>
          <div class="outcome-sub">
            <span>生涯剩余成长额度 <strong class="num text-ink">${18 - primary.careerGrowthUsed}/18</strong></span>
            <span class="text-accent fw-700">8 秒实景检验</span>
          </div>
        `;
      }
      if (fitnessEl) {
        const now = Math.round(primary.preMatchFitness * 100);
        fitnessEl.innerHTML = this.settings.staminaEnabled
          ? `<div>体力代价（-${costPct}%）：${primary.name} <strong class="num text-ink">${now}→${Math.max(60, now - costPct)}%</strong></div>`
          : `<div class="text-muted">体能系统已关闭 · 不扣除赛前体力</div>`;
      }
      if (ctaLabel) ctaLabel.textContent = eligible ? '开始个人专项 · 消耗 1 槽位' : (prev?.eligibility.reason ?? '不可训练');
    } else {
      const mNow = Math.round((this.season.formationMastery[this.teamScrimmageFormation] ?? 0) * 100);
      const gain = Math.round((prev?.expectedSummary.projectedMasteryGain ?? 0.1) * 100);
      if (chemDeltaEl) chemDeltaEl.textContent = `${this.teamScrimmageFormation} 熟练度`;
      if (outcomeBox) {
        outcomeBox.innerHTML = `
          <div class="outcome-hero">
            <span class="outcome-hero-label">阵型切换熟练度</span>
            <span class="outcome-hero-val num">${mNow}% → <span class="text-accent">${Math.min(100, mNow + gain)}%</span></span>
            <span class="outcome-hero-delta num">+${gain}pp</span>
          </div>
          <div class="outcome-sub">
            <span>5v5 首发全员参训</span>
            <span class="text-gold fw-700">降低攻防转换延迟</span>
          </div>
        `;
      }
      if (fitnessEl) {
        fitnessEl.innerHTML = this.settings.staminaEnabled
          ? `<div>全队首发体力代价：-${costPct}%（每名球员每周限练 1 次）</div>`
          : `<div class="text-muted">体能系统已关闭 · 不扣除赛前体力</div>`;
      }
      if (ctaLabel) ctaLabel.textContent = eligible ? '开始全队合练 · 消耗 1 槽位' : (prev?.eligibility.reason ?? '不可训练');
    }

    if (ctaBtn) ctaBtn.disabled = !eligible;
    if (ctaFoot) {
      const rem = Math.max(0, this.season.training.slotsLeft - 1);
      ctaFoot.textContent = eligible
        ? `执行后本周剩余训练槽：${rem} / ${DEFAULT_TRAINING_CONFIG.weeklySlots}`
        : `本周剩余训练槽：${this.season.training.slotsLeft} / ${DEFAULT_TRAINING_CONFIG.weeklySlots}`;
    }
  }

  private renderTrainingCanvas(): void {
    if (!this.trainingRenderer) return;
    const frames = this.drillPlayback.frames;
    const isHalf = this.trainingVenue !== 'team_scrimmage';

    if (frames.length === 0) {
      // Clean static fallback state if pair incomplete
      this.trainingRenderer.render({
        layout: isHalf ? 'training_half' : 'match_5v5',
        displayMode: 'tactical',
        staminaEnabled: false,
        players: [],
        ball: { x: 10, y: 0 },
      });
      return;
    }

    const frame = frames[Math.min(frames.length - 1, Math.max(0, this.drillPlayback.frameIdx))];
    const simPlayers = this.drillPlayback.playersMeta;
    const tokens: RenderPlayerToken[] = [];

    for (let i = 0; i < frame.players.length; i++) {
      const fp = frame.players[i];
      const pl = simPlayers[i];
      const isHome = fp.slot < 5;
      // In half-pitch drills (Solo/Pair), skip our own far-away dummy GK at x=-18.5
      if (isHalf && isHome && fp.slot === 0 && pl?.id.startsWith('pair_hgk') || (isHalf && isHome && pl?.id.startsWith('drill_h_gk'))) {
        continue;
      }
      tokens.push({
        id: pl?.id ?? `slot_${fp.slot}`,
        team: isHome ? 'HOME' : 'AWAY',
        jerseyNumber: pl?.position === 'GK' ? 'GK' : pl ? this.getShirtNumber(pl, fp.slot) : fp.slot,
        name: isHome ? (pl?.name ?? '') : '',
        roleLabel: isHome && pl ? this.getPlayerRole(pl) : undefined,
        x: fp.x,
        y: fp.y,
        facingRad: fp.heading,
        staminaRatio: fp.energyRatio,
        isGk: pl?.position === 'GK',
        hasBall: fp.slot === frame.ownerSlot,
        hideLabel: !isHome,
        brainSpecies: pl?.brainSpecies,
      });
    }

    // Build crisp lookahead tactical vectors from upcoming frames (shows true physics trajectory!)
    const overlays: TacticalOverlayVector[] = [];
    const lookIdx = Math.min(frames.length - 1, this.drillPlayback.frameIdx + 14);
    const future = frames[lookIdx];
    if (future && Math.hypot(future.ballX - frame.ballX, future.ballY - frame.ballY) > 1.2) {
      overlays.push({
        kind: frame.ballPhase === 'IN_FLIGHT' ? 'pass_predict' : 'shot',
        from: { x: frame.ballX, y: frame.ballY },
        to: { x: future.ballX, y: future.ballY },
      });
    }

    const renderState: PitchRenderState = {
      layout: isHalf ? 'training_half' : 'match_5v5',
      displayMode: 'tactical',
      staminaEnabled: false,
      showSchoolTrim: true,
      players: tokens,
      ball: { x: frame.ballX, y: frame.ballY },
      overlays,
    };
    this.trainingRenderer.render(renderState);
  }

  private updateDrillPlayButton(): void {
    const btn = document.getElementById('btn-drill-play');
    if (!btn) return;
    btn.innerHTML = this.drillPlayback.playing
      ? '<svg width="14" height="14" aria-hidden="true"><use href="#icon-pause"></use></svg>'
      : '<svg width="14" height="14" aria-hidden="true"><use href="#icon-play"></use></svg>';
  }

  private updateDrillScrubberDom(): void {
    const total = Math.max(1, this.drillPlayback.frames.length - 1);
    const ratio = Math.min(1, Math.max(0, this.drillPlayback.frameIdx / total));
    const pct = (ratio * 100).toFixed(1);
    const fill = document.getElementById('drill-scrubber-fill');
    const thumb = document.getElementById('drill-scrubber-thumb');
    if (fill) fill.style.width = `${pct}%`;
    if (thumb) thumb.style.left = `${pct}%`;

    const curFrame = this.drillPlayback.frames[this.drillPlayback.frameIdx];
    const lastFrame = this.drillPlayback.frames[this.drillPlayback.frames.length - 1];
    const curSec = curFrame ? (curFrame.activeTick / 60).toFixed(1) : '0.0';
    const maxSec = lastFrame ? (lastFrame.activeTick / 60).toFixed(1) : '8.0';
    const timeEl = document.getElementById('training-pitch-time');
    if (timeEl) {
      const prefix = this.drillPlayback.isExecutedResult ? '实景回放' : '预演';
      timeEl.textContent = `${prefix} ${curSec}s / ${maxSec}s`;
    }
  }

  // --------------------------------------------------------------------------
  // TAB 2: LIVE INTERACTIVE 5v5 MATCH ENGINE & TOUCHLINE COACHING
  // --------------------------------------------------------------------------

  private startLeagueMatch(): void {
    const fx = this.season.fixtures.find(
      (f) => f.week === this.season.week && !f.played && (f.homeTeamId === USER_CLUB_ID || f.awayTeamId === USER_CLUB_ID),
    );
    if (!fx) {
      this.showToast('本周联赛已完成');
      return;
    }

    const userIsHome = fx.homeTeamId === USER_CLUB_ID;
    const rivalId = userIsHome ? fx.awayTeamId : fx.homeTeamId;
    const rival = this.season.aiClubs.find((c) => c.teamId === rivalId)!;
    const userStarters = getActiveStarters(this.season);
    const starterIds = new Set(userStarters.map((p) => p.id));
    const benchPool = this.season.roster.filter((p) => !starterIds.has(p.id));
    const rivalGk = rival.roster.find((p) => p.position === 'GK')!;
    const rivalStarters = [rivalGk, ...rival.roster.filter((p) => p.position === 'OUTFIELD').slice(0, 4)];

    const seed = (this.season.seed ^ (this.season.season * 10007) ^ (this.season.week * 617)) | 0;
    const sc: Scenario = {
      id: `live_league_S${this.season.season}_W${this.season.week}`,
      controlledSide: userIsHome ? 'HOME' : 'AWAY',
      durationTicks: 7200,
      objective: 'MATCH_RESULT',
      matchConfig: {
        durationTicks: 7200,
        stamina: {
          enabled: this.settings.staminaEnabled,
          capErosionEnabled: this.settings.staminaEnabled,
        },
        recordFrames: false,
      },
      homeFormation: userIsHome ? this.season.activeTactics.formation : rival.formation,
      awayFormation: userIsHome ? rival.formation : this.season.activeTactics.formation,
      homePlayers: userIsHome ? userStarters : rivalStarters,
      awayPlayers: userIsHome ? rivalStarters : userStarters,
      homeMastery: userIsHome ? (this.season.formationMastery[this.season.activeTactics.formation] ?? 0.5) : 0.55,
      awayMastery: userIsHome ? 0.55 : (this.season.formationMastery[this.season.activeTactics.formation] ?? 0.5),
      pairChemistry: { ...this.season.pairChemistry },
    };

    this.launchLiveSession({
      mode: 'league',
      scenario: sc,
      seed,
      userSide: userIsHome ? 'HOME' : 'AWAY',
      homeName: userIsHome ? this.season.clubName : rival.name,
      awayName: userIsHome ? rival.name : this.season.clubName,
      roundLabel: `${DIVISION_NAMES[this.season.division]} · 第 ${this.season.week} 轮`,
      benchPool,
    });
  }

  private startExhibitionMatch(homeSpec: ExhibitionSpeciesChoice, awaySpec: ExhibitionSpeciesChoice): void {
    const seed = (Date.now() & 0x7fffffff) ^ 0x4123;
    const rng = new ClubRng(seed);
    const buildSquad = (choice: ExhibitionSpeciesChoice, prefix: string): Player[] => {
      const speciesList: BrainSpeciesId[] =
        choice === 'mixed'
          ? ['rule_utility', 'cmaes_linear', 'nca_local_field', 'sparse_growth_rnn', 'cmaes_linear']
          : [choice, choice, choice, choice, choice];
      const names = prefix === 'h' ? ['陈守', '赵铁', '林羽', '周明', '陆远'] : ['马丁', '科尔', '安东', '罗杰', '雷恩'];
      return [
        generatePlayer(rng, { id: `${prefix}_gk`, name: names[0], position: 'GK', tier: 2, brainSpecies: speciesList[0] }),
        generatePlayer(rng, { id: `${prefix}_p1`, name: names[1], position: 'OUTFIELD', tier: 2, brainSpecies: speciesList[1], archetypeTag: '重型中卫' }),
        generatePlayer(rng, { id: `${prefix}_p2`, name: names[2], position: 'OUTFIELD', tier: 2, brainSpecies: speciesList[2], archetypeTag: '爆发边锋' }),
        generatePlayer(rng, { id: `${prefix}_p3`, name: names[3], position: 'OUTFIELD', tier: 2, brainSpecies: speciesList[3], archetypeTag: '节拍中场' }),
        generatePlayer(rng, { id: `${prefix}_p4`, name: names[4], position: 'OUTFIELD', tier: 2, brainSpecies: speciesList[4], archetypeTag: '独狼射手' }),
      ];
    };

    const labelOf = (c: ExhibitionSpeciesChoice) => (c === 'mixed' ? '混合全明星' : SCHOOL_META[c].label);
    const sc: Scenario = {
      id: `exhibition_${homeSpec}_vs_${awaySpec}_${seed}`,
      controlledSide: 'HOME',
      durationTicks: 7200,
      objective: 'MATCH_RESULT',
      matchConfig: {
        durationTicks: 7200,
        stamina: {
          enabled: this.settings.staminaEnabled,
          capErosionEnabled: this.settings.staminaEnabled,
        },
        recordFrames: false,
      },
      homeFormation: '1-2-1',
      awayFormation: '2-2',
      homePlayers: buildSquad(homeSpec, 'exh_h'),
      awayPlayers: buildSquad(awaySpec, 'exh_a'),
      homeMastery: 0.75,
      awayMastery: 0.75,
      pairChemistry: {},
    };

    this.launchLiveSession({
      mode: 'exhibition',
      scenario: sc,
      seed,
      userSide: 'HOME',
      homeName: `${labelOf(homeSpec)}队`,
      awayName: `${labelOf(awaySpec)}队`,
      roundLabel: '流派对抗展示赛',
      benchPool: [],
    });
    this.switchView('match');
  }

  private launchLiveSession(opts: {
    mode: 'league' | 'exhibition';
    scenario: Scenario;
    seed: number;
    userSide: TeamId;
    homeName: string;
    awayName: string;
    roundLabel: string;
    benchPool: Player[];
  }): void {
    const state = createMatchState(opts.scenario, this.settings.staminaEnabled);
    state.seed = opts.seed;
    state.events = [];
    const firstKickoff: TeamId = (state.seed & 1) === 0 ? 'HOME' : 'AWAY';
    triggerRestart(state, 'KICKOFF', firstKickoff, 0, 0, 1);
    placePlayersForRestart(state);
    state.restart.phase = 'RESTART_KICK';
    executeRestartKick(state);

    const brains = state.players.map((p, idx) => {
      const b = createPlayerBrain(p.player.brainSpecies, BRAIN_OVERRIDES);
      b.reset?.(state.seed, idx);
      return b;
    });

    const defaultOut = state.players.find((p) => p.team === opts.userSide && !p.phys.isGk)?.player.id ?? null;

    this.matchSession = {
      mode: opts.mode,
      state,
      brains,
      diag: createDiagTracker(),
      userSide: opts.userSide,
      homeName: opts.homeName,
      awayName: opts.awayName,
      roundLabel: opts.roundLabel,
      benchPool: opts.benchPool,
      selectedSubOutId: defaultOut,
      paused: false,
      speed: 2,
      displayMode: 'tactical',
      settled: false,
      ballTrail: [],
      goalFlash: null,
      lastEventCount: 0,
    };

    const overlay = document.getElementById('match-settlement-overlay');
    if (overlay) overlay.hidden = true;
  }

  private triggerUserFormationSwitch(formation: FormationId): void {
    if (!this.matchSession || this.matchSession.state.finished) return;
    const teamState = this.matchSession.userSide === 'HOME' ? this.matchSession.state.home : this.matchSession.state.away;
    if (teamState.formation === formation) return;
    teamState.formation = formation;
    teamState.mastery = this.season.formationMastery[formation] ?? 0.5;
    updateTacticsForMatch(this.matchSession.state, true);
    this.matchSession.state.events.push({
      tick: this.matchSession.state.tick,
      activeTick: this.matchSession.state.activeTick,
      type: 'SHOUT',
      team: this.matchSession.userSide,
      detail: `FORMATION:${formation}`,
    });
    this.renderMatchHeader();
    this.renderMatchDock();
    this.renderMatchTimeline();
    this.showToast(`实时切换阵型：${FORMATION_LABELS[formation]}`);
  }

  private triggerUserShout(shoutId: ShoutId): void {
    if (!this.matchSession || this.matchSession.state.finished) return;
    const ok = activateShout(this.matchSession.state, this.matchSession.userSide, shoutId);
    if (!ok) {
      this.showToast('当前指令冷却中或本场次数已用完');
      return;
    }
    updateTacticsForMatch(this.matchSession.state, true);
    this.renderMatchDock();
    this.renderMatchTimeline();
    const meta = SHOUT_META.find((s) => s.id === shoutId);
    this.showToast(`场边指令生效：${meta?.title ?? shoutId}`);
  }

  private performLiveSubstitution(benchPlayerId: PlayerId): void {
    const sess = this.matchSession;
    if (!sess || sess.state.finished) return;
    const teamState = sess.userSide === 'HOME' ? sess.state.home : sess.state.away;
    if (teamState.subsUsed >= 3) {
      this.showToast('本场 3 个换人名额已用完');
      return;
    }
    if (!sess.selectedSubOutId) {
      this.showToast('请先点击场上己方球员，指定换下对象');
      return;
    }
    const benchIdx = sess.benchPool.findIndex((p) => p.id === benchPlayerId);
    if (benchIdx < 0) return;
    const incoming = sess.benchPool[benchIdx];

    const slotIdx = sess.state.players.findIndex(
      (p) => p.team === sess.userSide && p.player.id === sess.selectedSubOutId,
    );
    if (slotIdx < 0) return;
    const outgoingRt = sess.state.players[slotIdx];

    if (outgoingRt.phys.isGk !== (incoming.position === 'GK')) {
      this.showToast('门将与外场球员不能互换位置');
      return;
    }

    // Mutate live match PlayerRuntime & instantiate incoming player's IPlayerBrain!
    const newPhys = derivePhysicsProfile(incoming);
    const startCap = this.settings.staminaEnabled ? incoming.preMatchFitness * newPhys.eMax : newPhys.eMax;
    const outName = outgoingRt.player.name;

    outgoingRt.player = incoming;
    outgoingRt.phys = newPhys;
    outgoingRt.energy = startCap;
    outgoingRt.energyCap = startCap;
    outgoingRt.inLowEnergyRecovery = false;
    outgoingRt.commitment = null;
    outgoingRt.pendingPass = null;
    outgoingRt.directOutput = null;
    outgoingRt.goals = 0;
    outgoingRt.assists = 0;
    outgoingRt.shots = 0;
    outgoingRt.shotsOnTarget = 0;
    outgoingRt.passesAttempted = 0;
    outgoingRt.passesCompleted = 0;
    outgoingRt.keyPasses = 0;

    const newBrain = createPlayerBrain(incoming.brainSpecies, BRAIN_OVERRIDES);
    newBrain.reset?.(sess.state.seed, slotIdx);
    sess.brains[slotIdx] = newBrain;

    teamState.subsUsed++;
    teamState.subbedOutIds.push(sess.selectedSubOutId);
    sess.benchPool.splice(benchIdx, 1);
    sess.selectedSubOutId = incoming.id;

    sess.state.events.push({
      tick: sess.state.tick,
      activeTick: sess.state.activeTick,
      type: 'SUB',
      team: sess.userSide,
      actorId: incoming.id,
      detail: `${incoming.name} 换下 ${outName}`,
    });

    this.renderMatchDock();
    this.renderMatchTimeline();
    this.renderMatchCanvas();
    this.showToast(`换人完成：${incoming.name} 替换 ${outName}`);
  }

  private fastForwardCurrentMatch(): void {
    const sess = this.matchSession;
    if (!sess || sess.state.finished) return;
    const maxRaw = sess.state.config.durationTicks * 3 + 2000;
    while (!sess.state.finished && sess.state.tick < maxRaw) {
      stepMatchTick(sess.state, sess.brains, sess.diag);
    }
    sess.paused = true;
    this.renderMatchAll();
    this.showPostMatchSettlement();
  }

  private stepLiveMatchFrame(): void {
    const sess = this.matchSession;
    if (!sess || sess.paused || sess.state.finished) return;

    const ticksPerFrame = sess.speed; // 1x = 60Hz, 2x = 120Hz, 4x = 240Hz
    for (let k = 0; k < ticksPerFrame; k++) {
      if (sess.state.finished) break;
      stepMatchTick(sess.state, sess.brains, sess.diag);
    }

    // Track short ball trail
    sess.ballTrail.push({ x: sess.state.ball.x, y: sess.state.ball.y });
    if (sess.ballTrail.length > 10) sess.ballTrail.shift();

    // Detect newly scored goals for Goal Flash
    if (sess.state.events.length > sess.lastEventCount) {
      for (let i = sess.lastEventCount; i < sess.state.events.length; i++) {
        const ev = sess.state.events[i];
        if (ev.type === 'GOAL') {
          const scorer = sess.state.players.find((p) => p.player.id === ev.actorId)?.player.name ?? '破门';
          const assister = ev.targetId
            ? sess.state.players.find((p) => p.player.id === ev.targetId)?.player.name
            : undefined;
          sess.goalFlash = {
            scorerName: scorer,
            team: ev.team ?? 'HOME',
            assistText: assister ? `助攻：${assister}` : undefined,
            progress: 1.0,
          };
        }
      }
      sess.lastEventCount = sess.state.events.length;
      this.renderMatchTimeline();
    }

    if (sess.goalFlash) {
      sess.goalFlash.progress = Math.max(0, sess.goalFlash.progress - 0.015);
      if (sess.goalFlash.progress <= 0) sess.goalFlash = null;
    }

    this.renderMatchHeader();
    this.renderMatchCanvas();
    if (sess.state.tick % 12 === 0) {
      this.renderMatchDock();
      this.renderMatchSpeciesDigest();
    }
    if (sess.state.finished) {
      this.renderMatchAll();
      this.showPostMatchSettlement();
    }
  }

  private showPostMatchSettlement(): void {
    const sess = this.matchSession;
    const overlay = document.getElementById('match-settlement-overlay');
    if (!sess || !overlay) return;

    const st = sess.state;
    const userGF = sess.userSide === 'HOME' ? st.home.score : st.away.score;
    const userGA = sess.userSide === 'HOME' ? st.away.score : st.home.score;
    const resLabel = userGF > userGA ? '全取 3 分 · 胜' : userGF === userGA ? '握手言和 · 平' : '惜败 · 负';
    const resClass = userGF > userGA ? 'text-accent' : userGF === userGA ? 'text-gold' : 'text-danger';

    if (sess.mode === 'exhibition') {
      overlay.innerHTML = `
        <div class="settlement-card">
          <div class="section-head">
            <h3 class="panel-title">流派对抗赛终场</h3>
            <span class="${resClass} fw-700">${resLabel}</span>
          </div>
          <div class="settlement-score">
            <strong>${sess.homeName}</strong>
            <span class="num-condensed" style="font-size:36px">${st.home.score} : ${st.away.score}</span>
            <strong>${sess.awayName}</strong>
          </div>
          <div class="settlement-rows">
            <div class="settlement-row"><span class="text-muted">展示赛模式</span><span>不计入联赛积分与金币</span></div>
          </div>
          <button id="btn-exh-return" class="btn-primary-cta" type="button">返回跨算法流派竞技场</button>
        </div>
      `;
      overlay.hidden = false;
      document.getElementById('btn-exh-return')?.addEventListener('click', () => {
        this.matchSession = null;
        overlay.hidden = true;
        this.switchView('league');
      });
      return;
    }

    overlay.innerHTML = `
      <div class="settlement-card">
        <div class="section-head">
          <h3 class="panel-title">终场哨响 · 第 ${this.season.week} 轮结算</h3>
          <span class="${resClass} fw-700">${resLabel}</span>
        </div>
        <div class="settlement-score">
          <strong>${sess.homeName}</strong>
          <span class="num-condensed" style="font-size:36px">${st.home.score} : ${st.away.score}</span>
          <strong>${sess.awayName}</strong>
        </div>
        <div class="settlement-rows">
          <div class="settlement-row"><span class="text-muted">首发默契自然增长</span><span class="text-gold">+2% ~ +8%</span></div>
          <div class="settlement-row"><span class="text-muted">下周训练槽重置</span><span class="text-accent">2 / 2</span></div>
          <div class="settlement-row"><span class="text-muted">预计薪资扣除</span><span class="num">¥ ${this.season.weeklyWageLiability}</span></div>
        </div>
        <button id="btn-settle-week" class="btn-primary-cta" type="button">结算本周奖金并进入下一周</button>
      </div>
    `;
    overlay.hidden = false;

    document.getElementById('btn-settle-week')?.addEventListener('click', () => {
      if (sess.settled) return;
      sess.settled = true;
      const settled = settleWeekAndAdvance(
        this.season,
        {
          userGF,
          userGA,
          userIsHome: sess.userSide === 'HOME',
        },
        this.getTrainingConfig(),
      );
      this.season = settled.state;
      this.saveSeason();
      overlay.hidden = true;
      this.matchSession = null;

      if (settled.summary) {
        const net = settled.summary.netCashChange;
        const sign = net >= 0 ? '+' : '';
        this.showToast(
          `第 ${settled.summary.weekId} 结算完成：奖金 ¥${settled.summary.prizeIncome + settled.summary.goalBonus}，净变动 ${sign}¥${net}`,
        );
      }
      this.drillPlayback.isExecutedResult = false;
      this.refreshTrainingPreview();
      this.switchView(this.season.phase === 'OFFSEASON' ? 'league' : 'training');
    });
  }

  private renderMatchAll(): void {
    this.renderMatchHeader();
    this.renderMatchTimeline();
    this.renderMatchSpeciesDigest();
    this.renderMatchDock();
    this.renderMatchCanvas();
  }

  private renderMatchHeader(): void {
    const sess = this.matchSession;
    if (!sess) return;
    const st = sess.state;
    const total = Math.max(1, st.config.durationTicks);
    const matchSeconds = Math.floor((st.activeTick / total) * 90 * 60);
    const mm = String(Math.min(90, Math.floor(matchSeconds / 60))).padStart(2, '0');
    const ss = String(matchSeconds % 60).padStart(2, '0');

    const roundEl = document.getElementById('match-round-label');
    if (roundEl) roundEl.textContent = sess.roundLabel;
    const hName = document.getElementById('bug-home-name');
    const aName = document.getElementById('bug-away-name');
    const hForm = document.getElementById('bug-home-form');
    const aForm = document.getElementById('bug-away-form');
    const hScore = document.getElementById('bug-score-home');
    const aScore = document.getElementById('bug-score-away');
    const clockEl = document.getElementById('bug-clock');
    const halfEl = document.getElementById('bug-half');

    if (hName) hName.textContent = sess.homeName;
    if (aName) aName.textContent = sess.awayName;
    if (hForm) hForm.textContent = `阵型 ${FORMATION_LABELS[st.home.formation]}`;
    if (aForm) aForm.textContent = `阵型 ${FORMATION_LABELS[st.away.formation]}`;
    if (hScore) hScore.textContent = String(st.home.score);
    if (aScore) aScore.textContent = String(st.away.score);
    if (clockEl) clockEl.textContent = `${mm}:${ss}`;
    if (halfEl) halfEl.textContent = st.finished ? '终场' : st.half === 1 ? '上半场' : '下半场';

    // Compact live stats
    const hTouch = Math.max(1, sess.diag.homeTotalTouches);
    const aTouch = Math.max(1, sess.diag.awayTotalTouches);
    const hPoss = Math.round((hTouch / (hTouch + aTouch)) * 100);
    const hShotsOn = st.players.filter((p) => p.team === 'HOME').reduce((s, p) => s + p.shotsOnTarget, 0);
    const aShotsOn = st.players.filter((p) => p.team === 'AWAY').reduce((s, p) => s + p.shotsOnTarget, 0);
    const flankPct = Math.round((sess.diag.homeWingTouches / hTouch) * 100);

    const possEl = document.getElementById('mh-poss');
    const shotsEl = document.getElementById('mh-shots');
    const flankEl = document.getElementById('mh-flank');
    if (possEl) possEl.textContent = `${hPoss}% : ${100 - hPoss}%`;
    if (shotsEl) shotsEl.textContent = `${hShotsOn} : ${aShotsOn}`;
    if (flankEl) flankEl.textContent = `${flankPct}%`;

    // Speed & Pause active styles
    document.querySelectorAll<HTMLButtonElement>('.speed-btn[data-speed]').forEach((b) => {
      b.classList.toggle('is-active', !sess.paused && Number(b.dataset.speed) === sess.speed);
    });
    const pauseBtn = document.getElementById('btn-match-pause');
    if (pauseBtn) {
      pauseBtn.textContent = sess.paused ? '继续' : '暂停';
      pauseBtn.classList.toggle('is-active', sess.paused);
    }

    // Active shout HUD on pitch
    const userTeam = sess.userSide === 'HOME' ? st.home : st.away;
    const shoutHud = document.getElementById('match-active-shout-hud');
    const shoutName = document.getElementById('hud-shout-name');
    const shoutTimer = document.getElementById('hud-shout-timer');
    if (shoutHud && shoutName && shoutTimer) {
      if (userTeam.activeShout && st.tick < userTeam.activeShout.expiresAtTick) {
        const remSec = Math.ceil((userTeam.activeShout.expiresAtTick - st.tick) / 60);
        const meta = SHOUT_META.find((s) => s.id === userTeam.activeShout!.id);
        shoutHud.hidden = false;
        shoutName.textContent = `${meta?.title ?? ''}生效`;
        shoutTimer.textContent = `剩余 ${remSec}s`;
      } else {
        shoutHud.hidden = true;
      }
    }
  }

  private renderMatchTimeline(): void {
    const sess = this.matchSession;
    const listEl = document.getElementById('match-timeline-list');
    const metaEl = document.getElementById('timeline-minute-meta');
    if (!sess || !listEl) return;

    const st = sess.state;
    const curMin = Math.min(90, Math.floor((st.activeTick / Math.max(1, st.config.durationTicks)) * 90));
    if (metaEl) metaEl.textContent = `${st.half === 1 ? '上半场' : '下半场'} · 第 ${curMin} 分钟`;

    const nameOf = (pid?: PlayerId) => st.players.find((p) => p.player.id === pid)?.player.name ?? '球员';
    const interesting = st.events
      .filter((e) => e.type === 'GOAL' || e.type === 'SAVE' || e.type === 'SHOUT' || e.type === 'SUB' || e.type === 'HALFTIME')
      .slice(-14)
      .reverse();

    if (interesting.length === 0) {
      listEl.innerHTML = `<div class="text-muted" style="padding:18px 8px;text-align:center">比赛刚刚开球，等待关键进攻事件…</div>`;
      return;
    }

    let runningH = st.home.score;
    let runningA = st.away.score;
    const rows: string[] = [];

    for (const ev of interesting) {
      const min = Math.max(1, Math.min(90, Math.ceil((ev.activeTick / Math.max(1, st.config.durationTicks)) * 90)));
      if (ev.type === 'GOAL') {
        const isUserGoal = ev.team === sess.userSide;
        const scorer = nameOf(ev.actorId);
        const assister = ev.targetId ? nameOf(ev.targetId) : null;
        const chem = ev.actorId && ev.targetId ? getPairChem(st.pairChemistry, ev.actorId, ev.targetId) : 0;
        const payoffHtml =
          isUserGoal && assister && chem >= 0.2
            ? `<span class="timeline-payoff"><svg width="11" height="11"><use href="#icon-star"></use></svg>本周特训兑现 · 高速斜塞</span>`
            : '';
        rows.push(`
          <div class="timeline-item ${isUserGoal ? 'timeline-item--goal' : 'timeline-item--concede'}">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline"><svg width="13" height="13" style="color:${isUserGoal ? '#34D37E' : '#E65D50'}"><use href="#icon-ball"></use></svg>${scorer} · 反跑推射远角</span>
              <span class="timeline-sub">${assister ? `助攻：${assister}（肋部直塞）` : '个人突破低射破门'}</span>
              ${payoffHtml}
            </div>
            <span class="timeline-score num ${isUserGoal ? 'text-accent' : 'text-danger'}">${runningH}–${runningA}</span>
          </div>
        `);
        if (ev.team === 'HOME') runningH = Math.max(0, runningH - 1);
        else runningA = Math.max(0, runningA - 1);
      } else if (ev.type === 'SAVE') {
        rows.push(`
          <div class="timeline-item">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline">${nameOf(ev.actorId)} 门线扑救</span>
              <span class="timeline-sub">力保球门不失</span>
            </div>
          </div>
        `);
      } else if (ev.type === 'SHOUT') {
        const isForm = ev.detail?.startsWith('FORMATION:');
        const label = isForm
          ? `变阵 ${FORMATION_LABELS[ev.detail!.replace('FORMATION:', '') as FormationId]}`
          : `启动「${SHOUT_META.find((s) => s.id === ev.detail)?.title ?? ev.detail}」`;
        rows.push(`
          <div class="timeline-item">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline">主帅指令：${label}</span>
              <span class="timeline-sub">即时调整场上阵型与压迫策略</span>
            </div>
          </div>
        `);
      } else if (ev.type === 'SUB') {
        rows.push(`
          <div class="timeline-item">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline">临场换人：${ev.detail ?? ''}</span>
              <span class="timeline-sub">生力军登场</span>
            </div>
          </div>
        `);
      } else if (ev.type === 'HALFTIME') {
        rows.push(`
          <div class="timeline-item timeline-item--live">
            <span class="timeline-min num">45'</span>
            <div class="timeline-body">
              <span class="timeline-headline">半场休息</span>
              <span class="timeline-sub">双方体能小幅恢复，下半场开球</span>
            </div>
          </div>
        `);
      }
    }

    listEl.innerHTML = rows.join('');
  }

  private renderMatchSpeciesDigest(): void {
    const sess = this.matchSession;
    const el = document.getElementById('match-species-digest');
    if (!sess || !el) return;

    // Aggregate real-time apples-to-apples performance per AI species in THIS match
    const bySpecies = new Map<BrainSpeciesId, { count: number; goals: number; assists: number; kp: number; shots: number }>();
    for (const p of sess.state.players) {
      const sp = p.player.brainSpecies;
      const cur = bySpecies.get(sp) ?? { count: 0, goals: 0, assists: 0, kp: 0, shots: 0 };
      cur.count++;
      cur.goals += p.goals;
      cur.assists += p.assists;
      cur.kp += p.keyPasses;
      cur.shots += p.shotsOnTarget;
      bySpecies.set(sp, cur);
    }

    const rows = Array.from(bySpecies.entries())
      .sort((a, b) => b[1].goals * 3 + b[1].assists * 2 + b[1].kp - (a[1].goals * 3 + a[1].assists * 2 + a[1].kp))
      .slice(0, 3)
      .map(([sp, s]) => {
        const meta = SCHOOL_META[sp];
        return `<div class="digest-row">
          <span class="text-muted">${meta.label} · ${s.count} 人</span>
          <strong style="color:${meta.fg}" class="num">${s.goals} 球 ${s.assists} 助 · ${s.shots} 射正</strong>
        </div>`;
      });

    el.innerHTML = rows.join('');
  }

  private renderMatchDock(): void {
    const sess = this.matchSession;
    if (!sess) return;
    const st = sess.state;
    const userTeam = sess.userSide === 'HOME' ? st.home : st.away;

    // 1. Formation switcher
    const curFormEl = document.getElementById('dock-current-formation');
    if (curFormEl) curFormEl.textContent = `当前 ${FORMATION_LABELS[userTeam.formation]}`;

    const formGrid = document.getElementById('dock-formation-grid');
    if (formGrid) {
      formGrid.innerHTML = (['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
        .map((fid) => {
          const sel = userTeam.formation === fid;
          return `
            <button class="formation-btn ${sel ? 'is-selected' : ''}" data-live-form="${fid}" type="button">
              <div>
                <span class="formation-code num">${fid}</span>
                <span class="formation-name">${FORMATION_SHORT_DESC[fid]}</span>
              </div>
            </button>
          `;
        })
        .join('');
      formGrid.querySelectorAll<HTMLButtonElement>('[data-live-form]').forEach((b) => {
        b.addEventListener('click', () => this.triggerUserFormationSwitch(b.dataset.liveForm as FormationId));
      });
    }

    // 2. 3 Touchline shouts
    const shoutGrid = document.getElementById('dock-shout-grid');
    if (shoutGrid) {
      shoutGrid.innerHTML = SHOUT_META.map((sh) => {
        const isAct = userTeam.activeShout?.id === sh.id && st.tick < userTeam.activeShout.expiresAtTick;
        const remTicks = isAct ? userTeam.activeShout!.expiresAtTick - st.tick : 0;
        const remSec = Math.ceil(remTicks / 60);
        const progPct = isAct ? Math.round((remTicks / 900) * 100) : 0;
        const onCd = !isAct && st.tick < userTeam.shoutCooldownUntil;
        const cdSec = onCd ? Math.ceil((userTeam.shoutCooldownUntil - st.tick) / 60) : 0;

        return `
          <button class="shout-card ${isAct ? 'is-active' : ''}" data-live-shout="${sh.id}" type="button">
            <div class="shout-head"><span class="keycap num">${sh.key}</span><span class="shout-name">${sh.title}</span></div>
            <div class="shout-eff">${sh.eff}</div>
            ${
              isAct
                ? `<div class="shout-progress-row">
                    <div class="progress-track"><div class="progress-fill progress-fill--accent" style="width:${progPct}%"></div></div>
                    <span class="num text-accent fw-700" style="font-size:11.5px">${remSec}s</span>
                  </div>
                  <div class="shout-foot">生效中 · 剩余 ${userTeam.shoutsLeft}/3</div>`
                : `<div class="shout-foot">${onCd ? `冷却 ${cdSec}s · ` : ''}剩余 ${userTeam.shoutsLeft}/3</div>`
            }
          </button>
        `;
      }).join('');

      shoutGrid.querySelectorAll<HTMLButtonElement>('[data-live-shout]').forEach((b) => {
        b.addEventListener('click', () => this.triggerUserShout(b.dataset.liveShout as ShoutId));
      });
    }

    // 3. Generalized Live Substitution Bench
    const targetChip = document.getElementById('sub-selected-chip');
    const targetText = document.getElementById('sub-target-text');
    const remEl = document.getElementById('sub-remaining-count');
    if (remEl) remEl.textContent = `${Math.max(0, 3 - userTeam.subsUsed)}/3`;

    const selectedRt = sess.selectedSubOutId
      ? st.players.find((p) => p.team === sess.userSide && p.player.id === sess.selectedSubOutId) ?? null
      : null;

    if (targetChip && targetText) {
      if (selectedRt) {
        targetChip.hidden = false;
        targetText.textContent = `已选换下：${selectedRt.player.name} ${selectedRt.role}`;
      } else {
        targetChip.hidden = true;
      }
    }

    const subList = document.getElementById('dock-sub-list');
    if (subList) {
      if (sess.benchPool.length === 0) {
        subList.innerHTML = `<div class="text-muted" style="padding:14px 4px;font-size:12px">${sess.mode === 'exhibition' ? '展示赛模式不设替补换人' : '替补席已全部登场'}</div>`;
      } else {
        subList.innerHTML = sess.benchPool
          .slice(0, 3)
          .map((bp) => {
            const role = bp.position === 'GK' ? 'GK' : 'OF';
            const sameType = selectedRt ? selectedRt.phys.isGk === (bp.position === 'GK') : false;
            const stamPct = Math.round(bp.preMatchFitness * 100);
            const fitText = !selectedRt ? '先选场上球员' : sameType ? '对位替换' : '位置不符';
            const rec = sameType && selectedRt !== null && this.settings.staminaEnabled && selectedRt.energy / selectedRt.phys.eMax < 0.55;
            return `
              <div class="sub-row ${rec ? 'is-recommended' : ''}">
                <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
                <span class="sub-name">${bp.name}</span>
                ${renderSchoolBadgeHtml(bp.brainSpecies)}
                <span class="sub-fit">${fitText}</span>
                <span class="sub-stam">
                  ${
                    this.settings.staminaEnabled
                      ? `<span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stamPct}%;background:${this.getStaminaColor(stamPct)}"></span></span>
                         <span class="stamina-pct num">${stamPct}%</span>`
                      : `<span class="stamina-pct num text-muted">评 ${getPlayerOverall(bp)}</span>`
                  }
                </span>
                <button class="btn-sub-action ${rec ? 'is-primary' : ''}" data-sub-in="${bp.id}" ${!sameType || userTeam.subsUsed >= 3 ? 'disabled' : ''} type="button">
                  ${selectedRt ? `换上 · 替${selectedRt.player.name}` : '请选换下'}
                </button>
              </div>
            `;
          })
          .join('');

        subList.querySelectorAll<HTMLButtonElement>('[data-sub-in]').forEach((b) => {
          b.addEventListener('click', () => this.performLiveSubstitution(b.dataset.subIn!));
        });
      }
    }
  }

  private renderMatchCanvas(): void {
    const sess = this.matchSession;
    if (!sess || !this.matchRenderer) return;
    const st = sess.state;

    const tokens: RenderPlayerToken[] = st.players.map((rt, idx) => ({
      id: rt.player.id,
      team: rt.team,
      jerseyNumber: rt.phys.isGk ? 1 : this.getShirtNumber(rt.player, idx + 1),
      name: rt.player.name,
      roleLabel: rt.team === sess.userSide ? rt.role : undefined,
      x: rt.x,
      y: rt.y,
      facingRad: rt.heading,
      staminaRatio: rt.energy / rt.phys.eMax,
      isGk: rt.phys.isGk,
      isSelected: rt.team === sess.userSide && rt.player.id === sess.selectedSubOutId,
      hasBall: st.possession.ownerId === rt.player.id,
      isActiveParticipant:
        st.possession.ownerId === rt.player.id || st.possession.intendedReceiverId === rt.player.id,
      brainSpecies: rt.player.brainSpecies,
    }));

    // Build tactical overlay vectors from active commitments & pending passes (shown in 'tactical'/'replay')
    const overlays: TacticalOverlayVector[] = [];
    let skillCallout: { text: string; x: number; y: number } | null = null;

    if (sess.displayMode !== 'live') {
      for (const rt of st.players) {
        if (rt.pendingPass) {
          const act = rt.pendingPass.action;
          overlays.push({
            kind: 'pass_predict',
            from: { x: st.ball.x, y: st.ball.y },
            to: { x: act.targetX, y: act.targetY },
          });
          skillCallout = {
            text: '高速斜塞 · 触发',
            x: (st.ball.x + act.targetX) / 2,
            y: (st.ball.y + act.targetY) / 2 - 2.0,
          };
        } else if (rt.commitment && rt.commitment.action.type === 'RunIntoSpace' && rt.team === sess.userSide) {
          overlays.push({
            kind: 'run',
            from: { x: rt.x, y: rt.y },
            to: { x: rt.commitment.action.targetX, y: rt.commitment.action.targetY },
          });
        }
      }
    }

    this.matchRenderer.render({
      layout: 'match_5v5',
      displayMode: sess.displayMode,
      staminaEnabled: this.settings.staminaEnabled,
      showSchoolTrim: true,
      players: tokens,
      ball: { x: st.ball.x, y: st.ball.y, trail: sess.ballTrail },
      overlays,
      skillCallout,
      goalFlash: sess.goalFlash,
    });
  }

  // --------------------------------------------------------------------------
  // TAB 3: SQUAD & TACTICS (SWAP STARTERS, FORMATION MASTERY, SPECIES SWITCHER)
  // --------------------------------------------------------------------------

  private renderSquadView(): void {
    const formPills = document.getElementById('squad-formation-pills');
    const curForm = this.season.activeTactics.formation;
    if (formPills) {
      formPills.innerHTML = (['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
        .map(
          (fid) => `
          <button class="pill-tab ${curForm === fid ? 'is-active' : ''}" data-squad-form="${fid}" type="button">
            ${FORMATION_LABELS[fid]} · ${Math.round((this.season.formationMastery[fid] ?? 0) * 100)}%
          </button>
        `,
        )
        .join('');
      formPills.querySelectorAll<HTMLButtonElement>('[data-squad-form]').forEach((b) => {
        b.addEventListener('click', () => {
          const nextForm = b.dataset.squadForm as FormationId;
          this.changeClubFormation(nextForm);
        });
      });
    }

    const starters = getActiveStarters(this.season);
    const starterIds = new Set(starters.map((p) => p.id));
    const bench = this.season.roster.filter((p) => !starterIds.has(p.id));
    const board = document.getElementById('squad-board-mount');

    const cardHtml = (p: Player, idx: number, isStarter: boolean): string => {
      const role = this.getPlayerRole(p);
      const sel = p.id === this.squadSelectedId;
      const stam = Math.round(p.preMatchFitness * 100);
      return `
        <div class="squad-card ${sel ? 'is-selected' : ''}" data-squad-card="${p.id}">
          <div class="roster-row-top">
            <span class="pos-badge ${this.getPosBadgeClass(role)}">${isStarter ? role : p.position === 'GK' ? 'GK' : '替补'}</span>
            <span class="roster-name">${p.name}</span>
            <span class="roster-num num">#${this.getShirtNumber(p, idx + 1)}</span>
            <span class="roster-row-right">${renderSchoolBadgeHtml(p.brainSpecies)}</span>
          </div>
          <div class="roster-row-bottom">
            <span class="roster-archetype">${p.archetypeTag} · ${p.age}岁</span>
            <span class="num text-sec">总评 ${getPlayerOverall(p)}</span>
          </div>
          ${
            this.settings.staminaEnabled
              ? `<div class="roster-row-bottom">
                  <span class="text-muted">赛前体力</span>
                  <span class="stamina-mini">
                    <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stam}%;background:${this.getStaminaColor(stam)}"></span></span>
                    <span class="stamina-pct num">${stam}%</span>
                  </span>
                </div>`
              : ''
          }
          <div class="roster-row-bottom">
            <span class="text-muted" style="white-space:nowrap">周薪 ¥${p.weeklyWage}</span>
            ${
              sel
                ? `<span class="text-gold fw-700" style="white-space:nowrap;font-size:11.5px">已选中 · 点他人互换</span>`
                : `<button class="stat-chip" data-squad-swap="${p.id}" type="button">${isStarter ? '选为首发' : '换入首发'}</button>`
            }
          </div>
        </div>
      `;
    };

    if (board) {
      board.innerHTML = `
        <div>
          <div class="section-head">
            <h3 class="section-title">首发 5 人（${FORMATION_LABELS[curForm]} · 熟练度 ${Math.round((this.season.formationMastery[curForm] ?? 0) * 100)}%）</h3>
            <span class="text-muted">点击选中一名球员，再点另一名球员即可互换首发与替补</span>
          </div>
          <div class="squad-grid">${starters.map((p, i) => cardHtml(p, i, true)).join('')}</div>
        </div>
        <div class="panel-sep"></div>
        <div>
          <div class="section-head">
            <h3 class="section-title">替补席（${bench.length} 人）</h3>
          </div>
          <div class="squad-grid">${bench.map((p, i) => cardHtml(p, i + 10, false)).join('')}</div>
        </div>
      `;

      board.querySelectorAll<HTMLElement>('[data-squad-card]').forEach((el) => {
        el.addEventListener('click', () => {
          const pid = el.dataset.squadCard!;
          if (this.squadSelectedId && this.squadSelectedId !== pid) {
            this.trySwapSquadPlayers(this.squadSelectedId, pid);
          } else {
            this.squadSelectedId = pid;
            this.renderSquadView();
          }
        });
      });
    }

    // Right inspector for selected player (full radar + playstyle + AI species experimentation!)
    const insp = document.getElementById('squad-inspector-mount');
    const selPlayer = this.season.roster.find((p) => p.id === this.squadSelectedId) ?? starters[0];
    if (insp && selPlayer) {
      const pairs = this.season.roster
        .filter((o) => o.id !== selPlayer.id && o.position === 'OUTFIELD')
        .map((o) => ({ o, c: getPairChem(this.season.pairChemistry, selPlayer.id, o.id) }))
        .filter((x) => x.c > 0)
        .sort((a, b) => b.c - a.c)
        .slice(0, 3);

      insp.innerHTML = `
        <div class="section-head">
          <h3 class="panel-title">${selPlayer.name} · ${selPlayer.archetypeTag}</h3>
          ${renderSchoolBadgeHtml(selPlayer.brainSpecies)}
        </div>
        <div class="text-muted" style="font-size:12px">
          ${selPlayer.age} 岁（预计 ${selPlayer.retirementAge} 岁退役）· 合同价 ¥${selPlayer.contractValue} · 周薪 ¥${selPlayer.weeklyWage}
        </div>
        <div id="squad-radar-box" class="radar-mount"></div>
        <div id="squad-playstyle-box" class="playstyle-mount"></div>
        <div class="panel-sep"></div>
        <div>
          <div class="section-head">
            <h3 class="section-title">切换球员 AI 决策流派（实时实验）</h3>
          </div>
          <div class="species-picker">
            ${PHASE1_SPECIES.map(
              (sp) => `
              <button class="species-opt ${selPlayer.brainSpecies === sp ? 'is-active' : ''}" data-set-species="${sp}" type="button">
                ${SCHOOL_META[sp].label}
              </button>
            `,
            ).join('')}
          </div>
        </div>
        ${
          pairs.length > 0
            ? `<div class="panel-sep"></div>
               <div>
                 <div class="section-head"><h3 class="section-title">双人配合默契</h3></div>
                 <div class="digest-rows">
                   ${pairs
                     .map(
                       ({ o, c }) =>
                         `<div class="digest-row"><span>${o.name}</span><strong class="text-gold num">Lv.${getPairChemistryLevel(c)} (${Math.round(c * 100)}%)</strong></div>`,
                     )
                     .join('')}
                 </div>
               </div>`
            : ''
        }
      `;

      const rBox = document.getElementById('squad-radar-box');
      if (rBox) {
        mountRadar(rBox, {
          position: selPlayer.position,
          primary: selPlayer.stats,
          staminaEnabled: this.settings.staminaEnabled,
        });
      }
      const pBox = document.getElementById('squad-playstyle-box');
      if (pBox && selPlayer.position === 'OUTFIELD') {
        mountPlaystyleSpectrum(pBox, { current: selPlayer.style });
      }

      insp.querySelectorAll<HTMLButtonElement>('[data-set-species]').forEach((b) => {
        b.addEventListener('click', () => {
          const sp = b.dataset.setSpecies as BrainSpeciesId;
          const idx = this.season.roster.findIndex((p) => p.id === selPlayer.id);
          if (idx >= 0) {
            this.season.roster[idx] = { ...this.season.roster[idx], brainSpecies: sp };
            this.saveSeason();
            this.refreshTrainingPreview();
            this.renderSquadView();
            this.showToast(`${selPlayer.name} 已切换至「${SCHOOL_META[sp].label}」流派`);
          }
        });
      });
    }
  }

  private changeClubFormation(nextForm: FormationId): void {
    const oldStarters = getActiveStarters(this.season);
    const tpl = FORMATION_TEMPLATES[nextForm];
    const lineup: Record<string, PlayerId> = {};
    const gk = oldStarters.find((p) => p.position === 'GK') ?? this.season.roster.find((p) => p.position === 'GK')!;
    const ofs = oldStarters.filter((p) => p.position === 'OUTFIELD');
    lineup['GK'] = gk.id;
    let oi = 0;
    for (const role of tpl.roles) {
      if (role === 'GK') continue;
      lineup[role] = ofs[oi++]?.id ?? this.season.roster.find((p) => p.position === 'OUTFIELD')!.id;
    }
    this.season.activeTactics = { formation: nextForm, lineup } as FormationSelection;
    repairLineupAndBench(this.season);
    this.saveSeason();
    this.renderHeader();
    this.renderSquadView();
    this.showToast(`默认阵型已切换为 ${FORMATION_LABELS[nextForm]}`);
  }

  private trySwapSquadPlayers(idA: PlayerId, idB: PlayerId): void {
    const pA = this.season.roster.find((p) => p.id === idA);
    const pB = this.season.roster.find((p) => p.id === idB);
    if (!pA || !pB) return;

    if (pA.position !== pB.position) {
      this.showToast('门将与外场球员不能互换位置');
      this.squadSelectedId = idB;
      this.renderSquadView();
      return;
    }

    const lineup = { ...(this.season.activeTactics.lineup as Record<string, PlayerId>) };
    let roleA: string | null = null;
    let roleB: string | null = null;
    for (const [role, pid] of Object.entries(lineup)) {
      if (pid === idA) roleA = role;
      if (pid === idB) roleB = role;
    }

    if (roleA && roleB) {
      lineup[roleA] = idB;
      lineup[roleB] = idA;
    } else if (roleA && !roleB) {
      lineup[roleA] = idB;
    } else if (!roleA && roleB) {
      lineup[roleB] = idA;
    } else {
      this.squadSelectedId = idB;
      this.renderSquadView();
      return;
    }

    this.season.activeTactics = {
      formation: this.season.activeTactics.formation,
      lineup,
    } as FormationSelection;
    repairLineupAndBench(this.season);
    this.squadSelectedId = idB;
    this.saveSeason();
    this.refreshTrainingPreview();
    this.renderSquadView();
    this.showToast(`已完成换位：${pA.name} ⇄ ${pB.name}`);
  }

  // --------------------------------------------------------------------------
  // TAB 4: TRANSFER MARKET + LIVE 15s TRIAL SCRIMMAGE
  // --------------------------------------------------------------------------

  private renderMarketView(): void {
    const rerollBtn = document.getElementById('btn-market-reroll');
    if (rerollBtn) {
      rerollBtn.textContent = `刷新名单 · ¥${getMarketRerollFee(this.season.market.rerollsUsed)}`;
    }

    // Inline Live Trial Stage
    const trialStage = document.getElementById('market-trial-stage');
    if (trialStage) {
      if (this.activeTrial) {
        const rep = this.activeTrial.report;
        trialStage.hidden = false;
        trialStage.innerHTML = `
          <div class="trial-canvas-wrap">
            <canvas id="trial-pitch-canvas" class="pitch-canvas"></canvas>
            <div class="pitch-hud-chip pitch-hud-chip--tl">15s 实景试训 · 2× 回放</div>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px">
            <div class="section-head">
              <h3 class="panel-title">球探试训报告：${rep.player.name} (${rep.player.archetypeTag})</h3>
              ${renderSchoolBadgeHtml(rep.player.brainSpecies)}
            </div>
            <div class="digest-rows">
              <div class="digest-row"><span class="text-muted">试训赛比分</span><strong class="num">${rep.result.homeScore} : ${rep.result.awayScore}</strong></div>
              <div class="digest-row"><span class="text-muted">个人进攻数据</span><strong class="num text-accent">${rep.statsSummary.goals} 球 ${rep.statsSummary.assists} 助 · ${rep.statsSummary.shots} 射门</strong></div>
              <div class="digest-row"><span class="text-muted">传球与拦截</span><strong class="num">${rep.statsSummary.passesCompleted}/${rep.statsSummary.passesAttempted} 传球 · ${rep.statsSummary.interceptions} 拦截</strong></div>
            </div>
            <div style="display:flex;gap:8px;margin-top:4px">
              <button id="btn-trial-sign" class="btn-secondary" style="border-color:var(--accent);color:var(--accent-bright)" type="button">直接签约 · ¥${rep.player.contractValue}</button>
              <button id="btn-trial-close" class="btn-secondary" type="button">关闭试训窗口</button>
            </div>
          </div>
        `;
        const canvas = document.getElementById('trial-pitch-canvas') as HTMLCanvasElement | null;
        this.activeTrial.renderer = canvas ? new PitchRenderer(canvas) : null;
        this.renderTrialCanvas();

        document.getElementById('btn-trial-close')?.addEventListener('click', () => {
          this.activeTrial = null;
          this.renderMarketView();
        });
        document.getElementById('btn-trial-sign')?.addEventListener('click', () => {
          this.handleSignMarketPlayer(rep.player.id);
        });
      } else {
        trialStage.hidden = true;
        trialStage.innerHTML = '';
      }
    }

    // Market listings
    const grid = document.getElementById('market-listings-mount');
    if (grid) {
      grid.innerHTML = this.season.market.listings
        .map((p) => {
          const frozen = this.season.market.frozenPlayerId === p.id;
          const radarSvg = renderRadarSvg({
            position: p.position,
            primary: p.stats,
            width: 240,
            height: 158,
            staminaEnabled: this.settings.staminaEnabled,
          });
          return `
            <div class="market-card">
              <div class="market-card-head">
                <div style="display:flex;align-items:center;gap:7px">
                  <span class="pos-badge ${this.getPosBadgeClass(p.position === 'GK' ? 'GK' : 'ST')}">${p.position === 'GK' ? 'GK' : 'OF'}</span>
                  <strong style="font-size:14.5px">${p.name}</strong>
                  <span class="text-muted">${p.age}岁</span>
                </div>
                ${renderSchoolBadgeHtml(p.brainSpecies)}
              </div>
              <div class="roster-row-bottom">
                <span class="text-sec">${p.archetypeTag}</span>
                <span class="num text-muted">预算 ${getPlayerStatSum(p)}</span>
              </div>
              <div class="radar-mount">${radarSvg}</div>
              <div class="roster-row-bottom">
                <span class="text-muted">转会费 <strong class="num text-ink">¥${p.contractValue}</strong></span>
                <span class="text-muted">周薪 <strong class="num">¥${p.weeklyWage}</strong></span>
              </div>
              <div class="market-card-actions">
                <button class="btn-secondary" data-mkt-freeze="${p.id}" type="button">${frozen ? '已锁定' : `锁定 ¥${MARKET_FREEZE_FEE}`}</button>
                <button class="btn-secondary" data-mkt-trial="${p.id}" type="button">试训 ¥${MARKET_TRIAL_FEE}</button>
                <button class="btn-sub-action is-primary btn-sign" style="height:32px" data-mkt-sign="${p.id}" type="button">签约入队 · ¥${p.contractValue}</button>
              </div>
            </div>
          `;
        })
        .join('');

      grid.querySelectorAll<HTMLButtonElement>('[data-mkt-freeze]').forEach((b) => {
        b.addEventListener('click', () => {
          const res = toggleFreezeMarketPlayer(this.season, b.dataset.mktFreeze!);
          if (!res.ok) return this.showToast(res.error ?? '操作失败');
          this.season = res.state;
          this.saveSeason();
          this.renderHeader();
          this.renderMarketView();
          this.showToast(res.data?.frozen ? '已锁定该球员，下周刷新将保留' : '已取消锁定');
        });
      });

      grid.querySelectorAll<HTMLButtonElement>('[data-mkt-trial]').forEach((b) => {
        b.addEventListener('click', () => {
          const res = runTrialScrimmage(this.season, b.dataset.mktTrial!, { overrides: BRAIN_OVERRIDES });
          if (!res.ok || !res.data) return this.showToast(res.error ?? '试训失败');
          this.season = res.state;
          this.saveSeason();
          this.activeTrial = { report: res.data, frameIdx: 0, accumMs: 0, renderer: null };
          this.renderHeader();
          this.renderMarketView();
          this.showToast(`试训完成！已开启 15s 实景回放考察 ${res.data.player.name}`);
        });
      });

      grid.querySelectorAll<HTMLButtonElement>('[data-mkt-sign]').forEach((b) => {
        b.addEventListener('click', () => this.handleSignMarketPlayer(b.dataset.mktSign!));
      });
    }

    // Sell strip
    const wageEl = document.getElementById('market-wage-summary');
    if (wageEl) wageEl.textContent = `本周薪资支出：¥${this.season.weeklyWageLiability}`;

    const sellEl = document.getElementById('market-sell-mount');
    if (sellEl) {
      sellEl.innerHTML = this.season.roster
        .map((p) => {
          const sv = computeSaleValue(p);
          return `
            <div class="sell-chip">
              <strong>${p.name}</strong>
              ${renderSchoolBadgeHtml(p.brainSpecies)}
              <span class="num text-muted">¥${sv}</span>
              <button class="stat-chip" data-sell-id="${p.id}" ${p.academyRescue ? 'disabled' : ''} type="button">${p.academyRescue ? '青训' : '出售'}</button>
            </div>
          `;
        })
        .join('');

      sellEl.querySelectorAll<HTMLButtonElement>('[data-sell-id]').forEach((b) => {
        b.addEventListener('click', () => {
          const res = sellRosterPlayer(this.season, b.dataset.sellId!);
          if (!res.ok) return this.showToast(res.error ?? '无法出售');
          this.season = res.state;
          this.saveSeason();
          this.syncDefaultTrainingSelections();
          this.renderHeader();
          this.renderMarketView();
          this.showToast(`已出售 ${res.data?.player.name}，回收 ¥${res.data?.saleValue ?? 0}`);
        });
      });
    }
  }

  private handleSignMarketPlayer(pid: PlayerId): void {
    const res = signMarketPlayer(this.season, pid);
    if (!res.ok) return this.showToast(res.error ?? '签约失败');
    this.season = res.state;
    if (this.activeTrial?.report.player.id === pid) this.activeTrial = null;
    this.saveSeason();
    this.renderHeader();
    this.renderMarketView();
    this.showToast(`签约成功！${res.data?.player.name} 已加入替补席`);
  }

  private renderTrialCanvas(): void {
    if (!this.activeTrial || !this.activeTrial.renderer) return;
    const frames = this.activeTrial.report.frames;
    if (frames.length === 0) return;
    const frame = frames[this.activeTrial.frameIdx % frames.length];
    const simPlayers = this.activeTrial.report.result.finalState.players;

    const tokens: RenderPlayerToken[] = frame.players.map((fp, i) => {
      const rt = simPlayers[i];
      const isTrial = rt?.player.id === this.activeTrial!.report.player.id;
      return {
        id: rt?.player.id ?? `tr_${i}`,
        team: fp.slot < 5 ? 'HOME' : 'AWAY',
        jerseyNumber: rt?.phys.isGk ? 1 : (fp.slot % 5) + 4,
        name: isTrial ? `${rt.player.name} (试训)` : fp.slot < 5 ? (rt?.player.name ?? '') : '',
        x: fp.x,
        y: fp.y,
        facingRad: fp.heading,
        isSelected: isTrial,
        hideLabel: fp.slot >= 5,
      };
    });

    this.activeTrial.renderer.render({
      layout: 'match_5v5',
      displayMode: 'live',
      staminaEnabled: false,
      players: tokens,
      ball: { x: frame.ballX, y: frame.ballY },
    });
  }

  // --------------------------------------------------------------------------
  // TAB 5: LEAGUE STANDINGS + CROSS-ALGORITHM ARENA TELEMETRY & EXHIBITION
  // --------------------------------------------------------------------------

  private renderLeagueView(): void {
    const titleEl = document.getElementById('league-title');
    const metaEl = document.getElementById('league-season-meta');
    if (titleEl) titleEl.textContent = `${DIVISION_NAMES[this.season.division]}积分榜`;
    if (metaEl) metaEl.textContent = `第 ${this.season.season} 赛季 · 第 ${this.season.week}/${LEAGUE_ROUNDS_PER_SEASON} 轮`;

    const headAct = document.getElementById('league-head-actions');
    if (headAct) {
      if (this.season.phase === 'OFFSEASON') {
        headAct.innerHTML = `<button id="btn-advance-offseason" class="btn-sub-action is-primary" style="padding:0 14px;height:30px" type="button">休赛期结算 · 开启新赛季</button>`;
        document.getElementById('btn-advance-offseason')?.addEventListener('click', () => {
          const { state, summary } = advanceOffseason(this.season, this.getTrainingConfig());
          this.season = state;
          this.saveSeason();
          this.syncDefaultTrainingSelections();
          this.refreshTrainingPreview();
          this.renderAll();
          const move = summary.promoted ? '成功升级！' : summary.relegated ? '降级重整' : '保级留任';
          this.showToast(`第 ${summary.previousSeason} 季第 ${summary.finalRank} 名（${move}），奖金 ¥${summary.rankBonus}，退役 ${summary.retiredPlayers.length} 人`);
        });
      } else {
        headAct.innerHTML = `<button id="btn-go-matchday" class="btn-secondary" type="button">进入第 ${this.season.week} 轮比赛</button>`;
        document.getElementById('btn-go-matchday')?.addEventListener('click', () => this.switchView('match'));
      }
    }

    // Standings table
    const standingsMount = document.getElementById('league-standings-mount');
    if (standingsMount) {
      const sorted = getSortedStandings(this.season);
      standingsMount.innerHTML = `
        <table class="data-table">
          <thead>
            <tr><th>#</th><th>俱乐部</th><th>赛</th><th>进/失</th><th>净胜</th><th>积分</th></tr>
          </thead>
          <tbody>
            ${sorted
              .map(
                (s, i) => `
                <tr class="${s.teamId === USER_CLUB_ID ? 'is-user-club' : ''}">
                  <td class="num">${i + 1}</td>
                  <td>${s.name}</td>
                  <td class="num">${s.played}</td>
                  <td class="num">${s.gf} / ${s.ga}</td>
                  <td class="num">${s.gf - s.ga >= 0 ? '+' : ''}${s.gf - s.ga}</td>
                  <td class="num text-accent">${s.pts}</td>
                </tr>
              `,
              )
              .join('')}
          </tbody>
        </table>
      `;
    }

    // Current round fixtures
    const fixMount = document.getElementById('league-fixtures-mount');
    if (fixMount) {
      const clubName = (id: string) =>
        id === USER_CLUB_ID ? this.season.clubName : (this.season.aiClubs.find((c) => c.teamId === id)?.name ?? id);
      const roundFx = this.season.fixtures.filter((f) => f.week === this.season.week);
      fixMount.innerHTML = `
        <div class="section-head"><h3 class="section-title">第 ${this.season.week} 轮对阵</h3></div>
        <div class="fixture-list">
          ${roundFx
            .map((f) => {
              const isUser = f.homeTeamId === USER_CLUB_ID || f.awayTeamId === USER_CLUB_ID;
              return `
                <div class="fixture-item ${isUser ? 'is-user' : ''}">
                  <span>${clubName(f.homeTeamId)}</span>
                  <strong class="num">${f.played && f.score ? `${f.score[0]} : ${f.score[1]}` : 'VS'}</strong>
                  <span>${clubName(f.awayTeamId)}</span>
                </div>
              `;
            })
            .join('')}
        </div>
      `;
    }

    // Cross-Algorithm Exhibition Launcher
    const launcher = document.getElementById('arena-exhibition-launcher');
    if (launcher) {
      const opts: Array<[ExhibitionSpeciesChoice, string]> = [
        ['mixed', '混合全明星'],
        ['cmaes_linear', '演化 CMA'],
        ['sparse_growth_rnn', '生长 RNN'],
        ['rule_utility', '学院规则'],
        ['nca_local_field', '元胞 NCA'],
      ];
      const renderOpts = (cur: ExhibitionSpeciesChoice) =>
        opts.map(([v, l]) => `<option value="${v}" ${cur === v ? 'selected' : ''}>${l}</option>`).join('');

      launcher.innerHTML = `
        <div class="arena-select-row">
          <select id="sel-exh-home" class="select-input">${renderOpts(this.exhibitionHomeSpecies)}</select>
          <span class="text-muted" style="text-align:center">VS</span>
          <select id="sel-exh-away" class="select-input">${renderOpts(this.exhibitionAwaySpecies)}</select>
        </div>
        <button id="btn-launch-exhibition" class="btn-primary-cta" style="height:38px;font-size:13.5px" type="button">立即开打流派对抗赛</button>
      `;

      document.getElementById('sel-exh-home')?.addEventListener('change', (ev) => {
        this.exhibitionHomeSpecies = (ev.target as HTMLSelectElement).value as ExhibitionSpeciesChoice;
      });
      document.getElementById('sel-exh-away')?.addEventListener('change', (ev) => {
        this.exhibitionAwaySpecies = (ev.target as HTMLSelectElement).value as ExhibitionSpeciesChoice;
      });
      document.getElementById('btn-launch-exhibition')?.addEventListener('click', () => {
        this.startExhibitionMatch(this.exhibitionHomeSpecies, this.exhibitionAwaySpecies);
      });
    }

    // Verified Arena Benchmark Report Table (from arena_report.json)
    const arenaMount = document.getElementById('arena-species-mount');
    if (arenaMount) {
      arenaMount.innerHTML = `
        <div class="text-muted" style="font-size:11.5px;margin-bottom:10px">
          基线实测：${ARENA_REPORT.totalMatches} 场镜像 5v5 循环赛（每对 ${ARENA_REPORT.matchesPerPair} 场 · 同物理引擎）
        </div>
        ${ARENA_REPORT.standings
          .map(
            (s, i) => `
            <div class="species-card">
              <div class="species-card-top">
                <div style="display:flex;align-items:center;gap:8px">
                  <span class="num text-muted">#${i + 1}</span>
                  ${renderSchoolBadgeHtml(s.species)}
                  <span class="text-muted num">${s.paramCount} 参数</span>
                </div>
                <strong class="num text-gold" style="font-size:15px">Elo ${Math.round(s.elo)}</strong>
              </div>
              <div class="species-card-stats num">
                <span>胜率 ${s.winRatePct.toFixed(1)}%</span>
                <span>场均 ${s.goalsPer90.toFixed(2)} 球</span>
                <span>传球 ${s.passCompletionPct.toFixed(1)}%</span>
                <span>助攻 ${s.assistsPer90.toFixed(2)}</span>
                <span>角球滞留 ${s.cornerDwellPct.toFixed(2)}%</span>
                <span>耗时 ${s.avgComputeMsPerTick.toFixed(4)}ms</span>
              </div>
            </div>
          `,
          )
          .join('')}
      `;
    }
  }

  // --------------------------------------------------------------------------
  // MAIN 60FPS ANIMATION LOOP
  // --------------------------------------------------------------------------

  private renderAll(): void {
    this.renderHeader();
    if (this.activeView === 'training') this.renderTrainingView();
    else if (this.activeView === 'match') this.renderMatchAll();
    else if (this.activeView === 'squad') this.renderSquadView();
    else if (this.activeView === 'market') this.renderMarketView();
    else if (this.activeView === 'league') this.renderLeagueView();
  }

  private renderActiveCanvas(): void {
    if (this.activeView === 'training') this.renderTrainingCanvas();
    else if (this.activeView === 'match') this.renderMatchCanvas();
    else if (this.activeView === 'market' && this.activeTrial) this.renderTrialCanvas();
  }

  private startLoop(): void {
    this.lastRafTime = performance.now();
    const tick = (now: number) => {
      const dtMs = Math.min(50, now - this.lastRafTime);
      this.lastRafTime = now;

      if (this.activeView === 'training' && this.drillPlayback.playing && this.drillPlayback.frames.length > 1) {
        // Recorded frames are 30fps (stride=2 @ 60Hz)
        const msPerFrame = (1000 / 30) / this.drillPlayback.speed;
        this.drillPlayback.accumMs += dtMs;
        if (this.drillPlayback.accumMs >= msPerFrame) {
          const adv = Math.floor(this.drillPlayback.accumMs / msPerFrame);
          this.drillPlayback.accumMs -= adv * msPerFrame;
          this.drillPlayback.frameIdx = (this.drillPlayback.frameIdx + adv) % this.drillPlayback.frames.length;
          this.renderTrainingCanvas();
          this.updateDrillScrubberDom();
        }
      } else if (this.activeView === 'match' && this.matchSession) {
        this.stepLiveMatchFrame();
      } else if (this.activeView === 'market' && this.activeTrial && this.activeTrial.report.frames.length > 1) {
        const msPerFrame = 1000 / 60; // 2x playback of 30fps trial recording
        this.activeTrial.accumMs += dtMs;
        if (this.activeTrial.accumMs >= msPerFrame) {
          this.activeTrial.accumMs -= msPerFrame;
          this.activeTrial.frameIdx = (this.activeTrial.frameIdx + 1) % this.activeTrial.report.frames.length;
          this.renderTrialCanvas();
        }
      }

      this.rafId = window.requestAnimationFrame(tick);
    };
    this.rafId = window.requestAnimationFrame(tick);
  }
}

function boot(): void {
  const app = new FootballManagerApp();
  (window as unknown as { __footballApp?: FootballManagerApp }).__footballApp = app;
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
