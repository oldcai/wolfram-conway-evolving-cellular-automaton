/**
 * 5v5 AI Football Manager — Full Playable Browser Application (Milestone M6).
 * Zero external CDN dependencies; bundles cleanly with `bun build` for local server & GitHub Pages.
 */

import rawArenaReport from '../training/arena_report.json';
import rawWeightsDefault from '../training/weights_default.json';

import {
  advanceOffseason,
  deserializeSeasonState,
  dismissClubRenamePrompt,
  getActiveStarters,
  getMarketRerollFee,
  getRivalMentality,
  getSortedStandings,
  GOAL_BONUS_CAP,
  GOAL_BONUS_PER_GOAL,
  LEAGUE_ROUNDS_PER_SEASON,
  MARKET_FREEZE_FEE,
  MARKET_TRIAL_FEE,
  MATCH_PRIZES,
  MIN_GK_COUNT,
  MIN_OUTFIELD_COUNT,
  MIN_SQUAD_SIZE,
  renameUserClub,
  repairLineupAndBench,
  rerollMarket,
  runTrialScrimmage,
  sellRosterPlayer,
  serializeSeasonState,
  setDefaultFormation,
  setDefaultMentality,
  settleWeekAndAdvance,
  shouldPromptClubRename,
  signMarketPlayer,
  SPONSOR_INCOME,
  toggleFreezeMarketPlayer,
  type TrialScrimmageReport,
} from '../club/economy';
import {
  ClubRng,
  computeSaleValue,
  createStarterClub,
  deriveClubMonogram,
  generateEntropySeed,
  generatePlayer,
  generateUniqueClubName,
  getAvailableGrowthHeadroom,
  getDefaultSkillsForPlayer,
  getPlayerOverall,
  getPlayerStatSum,
  getSkillLevel,
  GK_STAT_KEYS,
  OUTFIELD_STAT_KEYS,
  PHASE1_SPECIES,
  STARTER_SHIRT_NUMBERS,
  USER_CLUB_ID,
  type ClubSeasonState,
  type PlayerSkillKey,
  type SoloPlayerFocus,
  type TrainingZoneId,
} from '../club/generator';
import {
  applyTacticsRecommendedTraining,
  assignStartersToTeamZone,
  DEFAULT_TRAINING_CONFIG,
  evaluateDailyTrainingPlan,
  getPairChemistryLevel,
  getPlayersInTrainingZone,
  getTacticsTrainingRecommendation,
  movePlayerToTrainingZone,
  previewTrainingSession,
  runDailyTrainingPlan,
  setPairNudgeTeamwork,
  setSoloPlayerFocus,
  setTeamTrainingFormation,
  VENUE_FITNESS_COST,
  WEEKLY_REST_RECOVERY,
  ZONE_CAPS,
  type DailyTrainingPlanEvaluation,
  type TrainingSlotStatus,
} from '../club/training';
import { createPlayerBrain, type BrainRegistryOverrides } from '../engine/brains/registry';
import { derivePhysicsProfile, executeRestartKick, placePlayersForRestart, triggerRestart } from '../engine/physics';
import {
  createDiagTracker,
  createMatchState,
  stepMatchTick,
  type StepDiagnosticsTracker,
} from '../engine/simulator';
import {
  activateShout,
  FORMATION_TEMPLATES,
  MENTALITY_CONFIG,
  setTeamFormation,
  setTeamMentality,
  updateTacticsForMatch,
} from '../engine/tactics';
import {
  getPairChem,
  validateBrainWeights,
  type BrainSpeciesId,
  type FormationId,
  type FormationSelection,
  type IPlayerBrain,
  type LinearBrainWeights,
  type MatchEvent,
  type MatchFrame,
  type MatchState,
  type MentalityId,
  type Player,
  type PlayerId,
  type PlaystyleZ,
  type Scenario,
  type ShoutId,
  type TeamId,
  type TrainingConfig,
} from '../engine/types';
import {
  buildLadderMatchScenario,
  type ChallengeRequest,
  type ChallengeResponse,
  type LadderClubSnapshot,
  type LadderErrorResponse,
  type StandingsResponse,
  type SyncClubRequest,
  type SyncClubResponse,
} from '../worker/protocol';
import { FootballSoundEngine } from './audio/sound_engine';
import {
  PitchRenderer,
  renderReplayFrameOnContext,
  type GoalFlashState,
  type PitchDisplayMode,
  type PitchRenderState,
  type RenderPlayerToken,
  type TacticalOverlayVector,
} from './pitch_renderer';
import {
  captureHighlightFrameSnap,
  exportHighlightVideo,
  extractHighlightClip,
  HighlightClipStore,
  isVideoExportSupported,
  triggerBlobDownload,
  type HighlightClip,
  type HighlightFrameSnap,
  type HighlightPlayerMeta,
  type HighlightTriggerType,
} from './replay_recorder';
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
const LADDER_IDENTITY_KEY = 'football_sim_ladder_id_v1';
const NAV_DOTS_KEY = 'football_sim_nav_dots_v1';

interface NavDotState {
  training: boolean;
  market: boolean;
  league: boolean;
}

interface LadderIdentity {
  clubId: string;
  clubSecret: string;
}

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

type NavViewId = 'training' | 'match' | 'squad' | 'market' | 'replays' | 'league';
type ExhibitionSpeciesChoice = BrainSpeciesId | 'mixed';

// ============================================================================
// RUNTIME APPLICATION STATE
// ============================================================================

interface LiveMatchSession {
  mode: 'league' | 'exhibition' | 'ladder';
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
  recentSkillCallout: { text: string; x: number; y: number; expiresAtTick: number } | null;
  ladderMeta?: ChallengeResponse;
  lastEventCount: number;
  highlightBuffer: HighlightFrameSnap[];
  pendingHighlight: { triggerEvent: MatchEvent; triggerType: HighlightTriggerType; fireAtTick: number } | null;
  replayPrompt: { clip: HighlightClip; expiresAtMs: number } | null;
  lastPromptShotTick: number;
  activeSlowMo: { clip: HighlightClip; frameIdx: number; accumMs: number; holdMs: number; speed: number } | null;
  matchHighlightIds: string[];
}

interface DrillPlaybackState {
  frames: MatchFrame[];
  events: MatchEvent[];
  playersMeta: Player[];
  frameIdx: number;
  playing: boolean;
  speed: 1 | 2 | 4;
  accumMs: number;
}

interface AppSettings {
  staminaEnabled: boolean;
  soundEnabled: boolean;
  autoSlowMoReplay: boolean;
}

const MENTALITY_ORDER: ReadonlyArray<MentalityId> = ['PARK_THE_BUS', 'BALANCED', 'ALL_OUT_ATTACK'];

const MENTALITY_UI: Record<MentalityId, { title: string; sub: string; cls: string }> = {
  PARK_THE_BUS: { title: '铁桶防御', sub: '严守防线', cls: 'is-mentality-bus' },
  BALANCED: { title: '攻守兼备', sub: '平衡转换', cls: '' },
  ALL_OUT_ATTACK: { title: '疯狗进攻', sub: '全线压上', cls: 'is-mentality-atk' },
};

const ZONE_LABELS: Record<TrainingZoneId, string> = {
  rest: '休整恢复区',
  pair: '双人配合场',
  solo: '个人专项场',
  team: '全队合练场',
};

const SOLO_STYLE_OPTIONS: ReadonlyArray<{
  axis: keyof PlaystyleZ;
  dir: 1 | -1;
  label: string;
}> = [
  { axis: 'verticality', dir: 1, label: '球风 · 纵深直塞 (+0.12)' },
  { axis: 'verticality', dir: -1, label: '球风 · 短传渗透 (-0.12)' },
  { axis: 'teamwork', dir: 1, label: '球风 · 团队协作 (+0.12)' },
  { axis: 'teamwork', dir: -1, label: '球风 · 个人突破 (-0.12)' },
  { axis: 'aggression', dir: 1, label: '球风 · 高位逼抢 (+0.12)' },
  { axis: 'aggression', dir: -1, label: '球风 · 稳守站位 (-0.12)' },
  { axis: 'forwardRuns', dir: 1, label: '球风 · 积极前插 (+0.12)' },
  { axis: 'forwardRuns', dir: -1, label: '球风 · 拖后策应 (-0.12)' },
];

class FootballManagerApp {
  private season: ClubSeasonState;
  private settings: AppSettings;
  private navDots: NavDotState = { training: false, market: false, league: false };
  private sound: FootballSoundEngine;
  private activeView: NavViewId = 'squad';
  private resetConfirmPending = false;
  private resetConfirmTimer: number | null = null;
  private renameModalAsOnboarding = false;

  // Spatial Training Board state
  private inspectedPlayerId: PlayerId | null = null;
  private draggingPlayerId: PlayerId | null = null;
  private lastPairPreviewKey = '';
  private drillPlayback: DrillPlaybackState = {
    frames: [],
    events: [],
    playersMeta: [],
    frameIdx: 0,
    playing: true,
    speed: 2,
    accumMs: 0,
  };

  // Squad tab state (drag-only swaps + shared Player Profile Modal)
  private draggingSquadPlayerId: PlayerId | null = null;
  private profileModalPlayerId: PlayerId | null = null;

  // Market Trial state
  private activeTrial: {
    report: TrialScrimmageReport;
    frameIdx: number;
    accumMs: number;
    renderer: PitchRenderer | null;
  } | null = null;

  // League & Online Async Ladder state
  private exhibitionHomeSpecies: ExhibitionSpeciesChoice = 'mixed';
  private exhibitionAwaySpecies: ExhibitionSpeciesChoice = 'sparse_growth_rnn';
  private ladderIdentity: LadderIdentity;
  private leagueSubTab: 'online' | 'local' = 'local';
  private arenaSpeciesMode: 'live' | 'baseline' = 'live';
  private ladderStandings: StandingsResponse | null = null;
  private ladderLoading = false;
  private ladderBusy = false;
  private ladderOfflineReason: string | null = null;

  // Live Match state
  private matchSession: LiveMatchSession | null = null;

  // Standalone Highlights / Replays state
  private savedClips: HighlightClip[] = [];
  private activeReplayId: string | null = null;
  private replayFilter: 'ALL' | 'GOAL' | 'ACTION' = 'ALL';
  private replayPlayback = {
    frameIdx: 0,
    playing: true,
    speed: 0.4,
    loop: true,
    accumMs: 0,
  };
  private replayExporting = false;

  // Renderers
  private trainingRenderer: PitchRenderer | null = null;
  private matchRenderer: PitchRenderer | null = null;
  private replaysRenderer: PitchRenderer | null = null;
  private rafId = 0;
  private lastRafTime = 0;

  constructor() {
    this.settings = this.loadSettings();
    this.navDots = this.loadNavDots();
    this.savedClips = HighlightClipStore.load();
    this.activeReplayId = this.savedClips[0]?.id ?? null;
    this.ladderIdentity = this.loadOrCreateLadderIdentity();
    this.sound = new FootballSoundEngine({
      basePath: './audio',
      muted: !this.settings.soundEnabled,
    });
    this.season = this.loadSeason();
    this.leagueSubTab = this.isOnlineRuntime() && this.season.phase !== 'OFFSEASON' ? 'online' : 'local';
    this.syncDefaultTrainingSelections();
    this.initRenderers();
    this.bindStaticEvents();
    this.refreshTrainingPreview();
    this.renderAll();
    if (shouldPromptClubRename(this.season)) {
      this.openClubRenameModal(true);
    }
    if (this.isOnlineRuntime()) {
      void this.fetchLadderStandings(true);
    }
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
        return {
          staminaEnabled: parsed.staminaEnabled !== false,
          soundEnabled: parsed.soundEnabled !== false,
          autoSlowMoReplay: parsed.autoSlowMoReplay !== false,
        };
      }
    } catch {
      // ignore storage errors
    }
    return { staminaEnabled: true, soundEnabled: true, autoSlowMoReplay: true };
  }

  private saveSettings(): void {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch {
      // ignore
    }
  }

  private loadNavDots(): NavDotState {
    try {
      const raw = localStorage.getItem(NAV_DOTS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<NavDotState>;
        return {
          training: Boolean(parsed.training),
          market: Boolean(parsed.market),
          league: Boolean(parsed.league),
        };
      }
    } catch {
      // ignore
    }
    return { training: false, market: false, league: false };
  }

  private saveNavDots(): void {
    try {
      localStorage.setItem(NAV_DOTS_KEY, JSON.stringify(this.navDots));
    } catch {
      // ignore
    }
  }

  private renderNavDots(): void {
    const keys: Array<keyof NavDotState> = ['training', 'market', 'league'];
    for (const key of keys) {
      const el = document.querySelector<HTMLElement>(`[data-nav-dot="${key}"]`);
      if (el) el.hidden = !this.navDots[key];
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
    const fresh = createStarterClub();
    try {
      localStorage.setItem(STORAGE_KEY, serializeSeasonState(fresh));
    } catch {
      // ignore
    }
    return fresh;
  }

  private saveSeason(): void {
    try {
      localStorage.setItem(STORAGE_KEY, serializeSeasonState(this.season));
    } catch {
      // ignore
    }
  }

  private isOnlineRuntime(): boolean {
    if (typeof window === 'undefined') return false;
    return window.location.protocol === 'http:' || window.location.protocol === 'https:';
  }

  private randomHex(bytesLen: number): string {
    const arr = new Uint8Array(bytesLen);
    if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
      crypto.getRandomValues(arr);
    } else {
      for (let i = 0; i < bytesLen; i++) arr[i] = Math.floor(Math.random() * 256);
    }
    return Array.from(arr)
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }

  private loadOrCreateLadderIdentity(): LadderIdentity {
    try {
      const raw = localStorage.getItem(LADDER_IDENTITY_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<LadderIdentity>;
        if (
          typeof parsed.clubId === 'string' &&
          parsed.clubId.length >= 6 &&
          typeof parsed.clubSecret === 'string' &&
          parsed.clubSecret.length >= 12
        ) {
          return { clubId: parsed.clubId, clubSecret: parsed.clubSecret };
        }
      }
    } catch {
      // ignore storage errors
    }
    const created: LadderIdentity = {
      clubId: `club_${this.randomHex(6)}`,
      clubSecret: this.randomHex(16),
    };
    try {
      localStorage.setItem(LADDER_IDENTITY_KEY, JSON.stringify(created));
    } catch {
      // ignore
    }
    return created;
  }

  private buildLadderSnapshot(): LadderClubSnapshot {
    const starters = getActiveStarters(this.season);
    const gk = starters.find((p) => p.position === 'GK') ?? this.season.roster.find((p) => p.position === 'GK')!;
    const outfields = starters.filter((p) => p.position === 'OUTFIELD').slice(0, 4);
    const ordered5 = [gk, ...outfields];
    return {
      clubId: this.ladderIdentity.clubId,
      clubName: this.season.clubName,
      clubMonogram: this.season.clubMonogram || deriveClubMonogram(this.season.clubName),
      formation: this.season.activeTactics.formation,
      mentality: this.season.defaultMentality ?? 'BALANCED',
      starters: ordered5,
      pairChemistry: { ...this.season.pairChemistry },
      formationMastery: { ...this.season.formationMastery },
    };
  }

  private async fetchLadderStandings(silent = false): Promise<void> {
    if (!this.isOnlineRuntime()) {
      this.ladderOfflineReason = '本地离线模式 · 线上部署自动开启全服天梯';
      return;
    }
    this.ladderLoading = true;
    if (!silent && this.activeView === 'league') this.renderLeagueView();
    try {
      const resp = await fetch('./api/ladder/standings', { headers: { Accept: 'application/json' } });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as StandingsResponse | LadderErrorResponse;
      if (!data.ok) throw new Error(data.error || '加载失败');
      this.ladderStandings = data;
      this.ladderOfflineReason = null;
    } catch {
      this.ladderOfflineReason = '全服天梯暂不可达 · 可随时切回本地 14 轮生涯';
      if (!silent) this.showToast('全服天梯连接失败，请稍后重试');
    } finally {
      this.ladderLoading = false;
      this.renderHeader();
      if (this.activeView === 'league') this.renderLeagueView();
    }
  }

  private async syncClubToLadder(silent = false): Promise<SyncClubResponse | null> {
    if (!this.isOnlineRuntime()) {
      if (!silent) this.showToast('本地离线模式无法同步全服天梯');
      return null;
    }
    this.ladderBusy = true;
    if (!silent && this.activeView === 'league') this.renderLeagueView();
    try {
      const payload: SyncClubRequest = {
        clubSecret: this.ladderIdentity.clubSecret,
        snapshot: this.buildLadderSnapshot(),
      };
      const resp = await fetch('./api/ladder/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = (await resp.json()) as SyncClubResponse | LadderErrorResponse;
      if (!resp.ok || !data.ok) {
        if (!silent) this.showToast((!data.ok && data.error) || '同步全服战队失败');
        return null;
      }
      this.ladderOfflineReason = null;
      if (!silent) {
        this.showToast(`已同步至全服天梯 · 全服第 #${data.rank}/${data.totalClubs} 名（Elo ${Math.round(data.club.elo)}）`);
      }
      await this.fetchLadderStandings(true);
      return data;
    } catch {
      if (!silent) this.showToast('网络异常，未能同步至全服天梯');
      return null;
    } finally {
      this.ladderBusy = false;
      if (this.activeView === 'league') this.renderLeagueView();
    }
  }

  private async challengeLadderOpponent(opponentClubId?: string): Promise<void> {
    if (!this.isOnlineRuntime()) {
      this.showToast('本地离线模式 · 线上部署自动开启全服天梯');
      return;
    }
    if (this.ladderBusy) return;
    this.ladderBusy = true;
    if (this.activeView === 'league') this.renderLeagueView();
    try {
      const payload: ChallengeRequest = {
        challengerClubId: this.ladderIdentity.clubId,
        clubSecret: this.ladderIdentity.clubSecret,
        opponentClubId,
        staminaEnabled: this.settings.staminaEnabled,
        snapshot: this.buildLadderSnapshot(),
      };
      const resp = await fetch('./api/ladder/challenge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = (await resp.json()) as ChallengeResponse | LadderErrorResponse;
      if (!resp.ok || !data.ok) {
        this.showToast((!data.ok && data.error) || '发起全服挑战失败');
        return;
      }
      this.startLadderReplayMatch(data);
    } catch {
      this.showToast('网络异常，发起全服挑战失败');
    } finally {
      this.ladderBusy = false;
      if (this.activeView === 'league') this.renderLeagueView();
    }
  }

  private startLadderReplayMatch(res: ChallengeResponse): void {
    const sc = buildLadderMatchScenario(res.homeSnapshot, res.awaySnapshot, res.staminaEnabled, false);
    this.launchLiveSession({
      mode: 'ladder',
      scenario: sc,
      seed: res.match.matchSeed,
      userSide: res.challengerSide,
      homeName: res.homeSnapshot.clubName,
      awayName: res.awaySnapshot.clubName,
      roundLabel: `全服天梯赛 · Elo ${Math.round(res.eloBefore)}`,
      benchPool: [],
      ladderMeta: res,
    });
    this.switchView('match');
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
    const rosterIds = new Set(this.season.roster.map((p) => p.id));
    const pairPlayers = getPlayersInTrainingZone(this.season, 'pair');
    const soloPlayers = getPlayersInTrainingZone(this.season, 'solo');

    if (!this.inspectedPlayerId || !rosterIds.has(this.inspectedPlayerId)) {
      this.inspectedPlayerId = pairPlayers[0]?.id ?? soloPlayers[0]?.id ?? starters[1]?.id ?? starters[0]?.id ?? null;
    }
    if (this.profileModalPlayerId && !rosterIds.has(this.profileModalPlayerId)) {
      this.closePlayerProfileModal();
    }
  }

  private sanitizeTrainingSelections(): void {
    this.syncDefaultTrainingSelections();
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
        if (!this.matchSession || !this.matchRenderer || this.matchSession.activeSlowMo) return;
        const hitId = this.matchRenderer.hitTestPlayer(ev.clientX, ev.clientY, this.matchSession.userSide);
        if (hitId) {
          this.matchSession.selectedSubOutId = hitId;
          this.renderMatchDock();
          this.renderMatchCanvas();
        }
      });
    }
    const rCanvas = document.getElementById('replays-pitch-canvas') as HTMLCanvasElement | null;
    if (rCanvas) {
      this.replaysRenderer = new PitchRenderer(rCanvas);
    }
    window.addEventListener('resize', () => {
      this.trainingRenderer?.resize();
      this.matchRenderer?.resize();
      this.activeTrial?.renderer?.resize();
      this.renderActiveCanvas();
    });
  }

  private bindStaticEvents(): void {
    // Unlock HTMLAudioElement pools on first user gesture
    const unlockOnce = () => {
      this.sound.unlock();
    };
    window.addEventListener('pointerdown', unlockOnce, { once: true });
    window.addEventListener('keydown', unlockOnce, { once: true });

    // Global nav tabs
    document.querySelectorAll<HTMLButtonElement>('.nav-tab[data-nav]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nav = btn.dataset.nav as NavViewId;
        this.switchView(nav);
      });
    });

    // Click club name in header anytime to rename club
    document.getElementById('club-name')?.addEventListener('click', () => {
      this.openClubRenameModal(false);
    });

    // Club Rename Modal controls
    const renameInput = document.getElementById('input-club-name') as HTMLInputElement | null;
    renameInput?.addEventListener('input', () => {
      const errEl = document.getElementById('rename-error-msg');
      if (errEl) errEl.hidden = true;
      const monoEl = document.getElementById('crest-home-mono');
      if (monoEl) {
        const val = renameInput.value.trim();
        monoEl.textContent = val.length > 0 ? deriveClubMonogram(val) : this.season.clubMonogram;
      }
    });
    renameInput?.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        this.submitClubRename();
      } else if (ev.key === 'Escape') {
        this.closeClubRenameModal(true);
      }
    });
    document.getElementById('btn-rename-random')?.addEventListener('click', () => {
      if (!renameInput) return;
      const used = new Set<string>([
        this.season.clubName,
        renameInput.value.trim(),
        ...this.season.aiClubs.map((c) => c.name),
      ]);
      const nextName = generateUniqueClubName(new ClubRng(generateEntropySeed()), used);
      renameInput.value = nextName;
      const monoEl = document.getElementById('crest-home-mono');
      if (monoEl) monoEl.textContent = deriveClubMonogram(nextName);
      const errEl = document.getElementById('rename-error-msg');
      if (errEl) errEl.hidden = true;
    });
    document.getElementById('btn-rename-dismiss')?.addEventListener('click', () => {
      this.closeClubRenameModal(true);
    });
    document.getElementById('btn-rename-confirm')?.addEventListener('click', () => {
      this.submitClubRename();
    });

    // Match Day header quick sound mute toggle
    document.getElementById('btn-match-sound-toggle')?.addEventListener('click', () => {
      this.toggleSoundEnabled(!this.settings.soundEnabled);
    });

    // Bottom-of-Page Settings Trigger & Settings Modal (Sound / Stamina / Reset Save)
    document.getElementById('btn-open-settings')?.addEventListener('click', () => {
      this.openSettingsModal();
    });
    document.getElementById('btn-settings-close')?.addEventListener('click', () => {
      this.closeSettingsModal();
    });
    document.getElementById('btn-settings-done')?.addEventListener('click', () => {
      this.closeSettingsModal();
    });
    document.getElementById('settings-modal')?.addEventListener('click', (ev) => {
      if (ev.target === ev.currentTarget) {
        this.closeSettingsModal();
      }
    });
    document.getElementById('btn-player-profile-close')?.addEventListener('click', () => {
      this.closePlayerProfileModal();
    });
    document.getElementById('player-profile-modal')?.addEventListener('click', (ev) => {
      if (ev.target === ev.currentTarget) {
        this.closePlayerProfileModal();
      }
    });
    window.addEventListener('keydown', (ev) => {
      if (ev.key !== 'Escape') return;
      const profileModal = document.getElementById('player-profile-modal');
      if (profileModal && !profileModal.hidden) {
        ev.preventDefault();
        this.closePlayerProfileModal();
        return;
      }
      const settingsModal = document.getElementById('settings-modal');
      if (settingsModal && !settingsModal.hidden) {
        ev.preventDefault();
        this.closeSettingsModal();
      }
    });
    document.getElementById('btn-settings-sound')?.addEventListener('click', () => {
      this.toggleSoundEnabled(!this.settings.soundEnabled);
    });
    document.getElementById('btn-settings-stamina')?.addEventListener('click', () => {
      this.toggleStaminaModule(!this.settings.staminaEnabled);
    });
    document.getElementById('btn-settings-slowmo')?.addEventListener('click', () => {
      this.toggleAutoSlowMo(!this.settings.autoSlowMoReplay);
    });

    // Live Match Opt-In Slow-Mo Prompt Pill + Skip Button
    document.getElementById('btn-trigger-prompt-replay')?.addEventListener('click', () => {
      this.startSlowMoFromPrompt();
    });
    document.getElementById('btn-dismiss-replay-prompt')?.addEventListener('click', () => {
      this.hideReplayPrompt();
    });
    document.getElementById('btn-skip-slowmo')?.addEventListener('click', () => {
      this.finishActiveSlowMo();
    });

    // Standalone Replays Page Static Controls
    document.getElementById('btn-replay-play')?.addEventListener('click', () => {
      const clip = this.getActiveReplayClip();
      if (!clip) return;
      if (!this.replayPlayback.playing && this.replayPlayback.frameIdx >= clip.frames.length - 1) {
        this.replayPlayback.frameIdx = 0;
      }
      this.replayPlayback.playing = !this.replayPlayback.playing;
      this.updateReplayTransportDom();
    });

    const replayScrub = document.getElementById('replay-scrubber') as HTMLInputElement | null;
    replayScrub?.addEventListener('input', () => {
      const clip = this.getActiveReplayClip();
      if (!clip || clip.frames.length === 0) return;
      const maxIdx = Math.max(0, clip.frames.length - 1);
      this.replayPlayback.frameIdx = Math.min(maxIdx, Math.max(0, Math.round((Number(replayScrub.value) / 100) * maxIdx)));
      this.replayPlayback.playing = false;
      this.renderReplaysCanvas();
      this.updateReplayTransportDom();
    });

    document.querySelectorAll<HTMLButtonElement>('[data-replay-speed]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sp = Number(btn.dataset.replaySpeed);
        if (!Number.isFinite(sp) || sp <= 0) return;
        this.replayPlayback.speed = sp;
        this.updateReplayTransportDom();
        this.renderReplaysCanvas();
      });
    });

    document.getElementById('btn-replay-loop')?.addEventListener('click', () => {
      this.replayPlayback.loop = !this.replayPlayback.loop;
      this.updateReplayTransportDom();
    });

    document.getElementById('btn-replay-download')?.addEventListener('click', () => {
      void this.handleExportActiveReplay();
    });

    document.querySelectorAll<HTMLButtonElement>('[data-replay-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const f = btn.dataset.replayFilter;
        this.replayFilter = f === 'GOAL' || f === 'ACTION' ? f : 'ALL';
        this.renderReplaysView();
      });
    });

    document.getElementById('btn-replay-clear-all')?.addEventListener('click', () => {
      HighlightClipStore.clear();
      this.savedClips = [];
      this.activeReplayId = null;
      this.renderHeader();
      this.renderReplaysView();
      this.showToast('已清空所有本地保存的精彩回放');
    });

    document.getElementById('btn-replay-goto-squad')?.addEventListener('click', () => {
      this.switchView('squad');
    });

    // Reset Save (2-click safe confirm inside Settings Modal)
    const btnReset = document.getElementById('btn-settings-reset');
    btnReset?.addEventListener('click', () => {
      if (!this.resetConfirmPending) {
        this.resetConfirmPending = true;
        btnReset.textContent = '确认重置？';
        btnReset.classList.add('is-danger');
        if (this.resetConfirmTimer !== null) window.clearTimeout(this.resetConfirmTimer);
        this.resetConfirmTimer = window.setTimeout(() => {
          this.resetConfirmPending = false;
          this.resetConfirmTimer = null;
          btnReset.textContent = '重置存档';
          btnReset.classList.remove('is-danger');
        }, 3500);
        return;
      }
      this.resetConfirmPending = false;
      if (this.resetConfirmTimer !== null) {
        window.clearTimeout(this.resetConfirmTimer);
        this.resetConfirmTimer = null;
      }
      btnReset.textContent = '重置存档';
      btnReset.classList.remove('is-danger');
      this.closeSettingsModal();
      this.sound.stopAmbience();
      try {
        localStorage.removeItem(STORAGE_KEY);
      } catch {
        // ignore storage errors under strict file:// origins
      }
      this.season = createStarterClub();
      this.navDots = { training: false, market: false, league: false };
      this.saveNavDots();
      this.matchSession = null;
      this.activeTrial = null;
      this.lastPairPreviewKey = '';
      this.closePlayerProfileModal();
      this.draggingSquadPlayerId = null;
      this.syncDefaultTrainingSelections();
      this.saveSeason();
      this.refreshTrainingPreview(true);
      this.switchView('squad');
      this.showToast(`已开启全新随机存档：${this.season.clubName}！`);
    });

    // Spatial Training Board Drop-Zones (HTML5 Drag-and-Drop across all 4 zones)
    document.querySelectorAll<HTMLElement>('[data-drop-zone]').forEach((zoneEl) => {
      const targetZone = zoneEl.dataset.dropZone as TrainingZoneId;

      zoneEl.addEventListener('dragover', (ev) => {
        ev.preventDefault();
        const pid = this.draggingPlayerId;
        const player = pid ? this.season.roster.find((r) => r.id === pid) : null;
        const invalid = Boolean(player && targetZone === 'pair' && player.position === 'GK');
        zoneEl.classList.toggle('is-drag-invalid', invalid);
        zoneEl.classList.toggle('is-drag-over', !invalid);
        if (ev.dataTransfer) {
          ev.dataTransfer.dropEffect = invalid ? 'none' : 'move';
        }
      });

      zoneEl.addEventListener('dragleave', (ev) => {
        const rel = ev.relatedTarget as Node | null;
        if (rel && zoneEl.contains(rel)) return;
        zoneEl.classList.remove('is-drag-over', 'is-drag-invalid');
      });

      zoneEl.addEventListener('drop', (ev) => {
        ev.preventDefault();
        zoneEl.classList.remove('is-drag-over', 'is-drag-invalid');
        const pid = ev.dataTransfer?.getData('text/plain') || this.draggingPlayerId;
        this.draggingPlayerId = null;
        if (!pid) return;
        this.handleMovePlayerToZone(pid, targetZone);
      });
    });

    // Pair teamwork nudge inline checkbox
    const pairNudgeChk = document.getElementById('chk-pair-nudge-board') as HTMLInputElement | null;
    pairNudgeChk?.addEventListener('change', () => {
      this.season = setPairNudgeTeamwork(this.season, pairNudgeChk.checked);
      this.saveSeason();
      this.renderHeader();
      this.renderTrainingView();
    });

    // Team zone: assign all 5 starters one-click (low-fitness starters stay queued & auto-rest in-place!)
    document.getElementById('btn-assign-starters-team')?.addEventListener('click', () => {
      const res = assignStartersToTeamZone(this.season, this.getTrainingConfig());
      this.season = res.state;
      this.saveSeason();
      this.refreshTrainingPreview();
      this.renderHeader();
      this.renderTrainingView();
      if (res.skippedLowFitness.length > 0) {
        this.showToast(`已拉入首发 5 人（${res.skippedLowFitness.length} 名体能不足球员将在场内自动休整恢复）`);
      } else {
        this.showToast(`已将首发 5 人一键拉入全队合练场（${FORMATION_LABELS[this.season.trainingPlan.teamFormation]}）`);
      }
    });

    // 2v2 mini-pitch play/pause button
    document.getElementById('btn-drill-play')?.addEventListener('click', () => {
      this.drillPlayback.playing = !this.drillPlayback.playing;
      this.updateDrillPlayButton();
    });

    // Unified Primary CTA: Confirm Daily Training & Immediately Kick Off Match
    document.getElementById('btn-start-training')?.addEventListener('click', () => {
      this.handleConfirmTrainingAndKickoff();
    });

    // Training Tactics Recommendation one-click apply button
    document.getElementById('btn-apply-tactics-rec')?.addEventListener('click', () => {
      this.season = applyTacticsRecommendedTraining(this.season, this.getTrainingConfig());
      this.saveSeason();
      this.renderHeader();
      this.renderTrainingView();
      const rec = getTacticsTrainingRecommendation(
        this.season.activeTactics.formation,
        this.season.defaultMentality ?? 'BALANCED',
      );
      this.showToast(`已按当前战术同步合练阵型与专项科目：${rec.headline}`);
    });

    // Squad & Tactics Primary Kickoff CTA (runs daily training automatically if needed)
    document.getElementById('btn-squad-kickoff')?.addEventListener('click', () => {
      this.handleConfirmTrainingAndKickoff();
    });

    // League 2-Mode Switcher (全服在线天梯 vs 本地生涯 14轮)
    document.querySelectorAll<HTMLButtonElement>('#league-mode-tabs [data-league-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.leagueMode === 'online' ? 'online' : 'local';
        this.leagueSubTab = mode;
        if (mode === 'online' && this.isOnlineRuntime() && !this.ladderStandings && !this.ladderLoading) {
          void this.fetchLadderStandings(false);
        }
        this.renderLeagueView();
      });
    });

    // Match header controls
    document.getElementById('btn-match-back')?.addEventListener('click', () => {
      if (this.matchSession && (this.matchSession.mode === 'exhibition' || this.matchSession.mode === 'ladder')) {
        const wasLadder = this.matchSession.mode === 'ladder';
        this.matchSession = null;
        if (wasLadder) {
          this.leagueSubTab = 'online';
          void this.fetchLadderStandings(true);
        }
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
        if (!this.matchSession.state.finished) this.sound.startAmbience();
        this.renderMatchHeader();
      });
    });

    document.getElementById('btn-match-pause')?.addEventListener('click', () => {
      if (!this.matchSession) return;
      this.matchSession.paused = !this.matchSession.paused;
      if (this.matchSession.paused || this.matchSession.state.finished) {
        this.sound.stopAmbience();
      } else {
        this.sound.startAmbience();
      }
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
      if (ev.key === '1' && this.matchSession.mode !== 'ladder') this.triggerUserShout('HIGH_PRESS');
      else if (ev.key === '2' && this.matchSession.mode !== 'ladder') this.triggerUserShout('COUNTER_BLOCK');
      else if (ev.key === '3' && this.matchSession.mode !== 'ladder') this.triggerUserShout('WING_OVERLOAD');
      else if (ev.key === ' ') {
        ev.preventDefault();
        this.matchSession.paused = !this.matchSession.paused;
        if (this.matchSession.paused || this.matchSession.state.finished) {
          this.sound.stopAmbience();
        } else {
          this.sound.startAmbience();
        }
        this.renderMatchHeader();
      }
    });
  }

  private openClubRenameModal(asOnboarding: boolean): void {
    const modal = document.getElementById('club-rename-modal');
    const input = document.getElementById('input-club-name') as HTMLInputElement | null;
    const titleEl = document.getElementById('rename-modal-title');
    const subEl = document.getElementById('rename-modal-sub');
    const dismissBtn = document.getElementById('btn-rename-dismiss');
    const errEl = document.getElementById('rename-error-msg');
    if (!modal || !input) return;

    this.renameModalAsOnboarding = asOnboarding;
    input.value = this.season.clubName;
    if (errEl) errEl.hidden = true;
    if (titleEl) titleEl.textContent = asOnboarding ? '为你的战队正式命名' : '修改俱乐部名称';
    if (subEl) {
      subEl.textContent = asOnboarding
        ? '首战已打响！给这支 5v5 战队起一个专属队名（2–16 字），之后也可随时点击左上角队名修改。'
        : '输入 2–16 个字符的新俱乐部名称，队徽字母将同步更新。';
    }
    if (dismissBtn) dismissBtn.textContent = asOnboarding ? '先用当前队名' : '取消';
    modal.hidden = false;
    window.setTimeout(() => {
      input.focus();
      input.select();
    }, 30);
  }

  private closeClubRenameModal(dismissPrompt: boolean): void {
    const modal = document.getElementById('club-rename-modal');
    if (modal) modal.hidden = true;
    if (dismissPrompt && this.renameModalAsOnboarding) {
      this.season = dismissClubRenamePrompt(this.season);
      this.saveSeason();
    }
    this.renameModalAsOnboarding = false;
    this.renderHeader();
  }

  private submitClubRename(): void {
    const input = document.getElementById('input-club-name') as HTMLInputElement | null;
    const errEl = document.getElementById('rename-error-msg');
    if (!input) return;
    const res = renameUserClub(this.season, input.value);
    if (!res.ok) {
      if (errEl) {
        errEl.hidden = false;
        errEl.textContent = res.error ?? '俱乐部名称长度需为 2–16 个字符';
      }
      return;
    }
    this.season = res.state;
    this.saveSeason();
    this.renameModalAsOnboarding = false;
    const modal = document.getElementById('club-rename-modal');
    if (modal) modal.hidden = true;
    this.renderAll();
    this.showToast(`战队已正式命名为「${this.season.clubName}」（队徽 ${this.season.clubMonogram}）`);
    if (this.isOnlineRuntime()) {
      void this.syncClubToLadder(true);
    }
  }

  private openSettingsModal(): void {
    this.syncSettingsModalControls();
    const modal = document.getElementById('settings-modal');
    if (modal) modal.hidden = false;
  }

  private closeSettingsModal(): void {
    const modal = document.getElementById('settings-modal');
    if (modal) modal.hidden = true;
    this.resetConfirmPending = false;
    if (this.resetConfirmTimer !== null) {
      window.clearTimeout(this.resetConfirmTimer);
      this.resetConfirmTimer = null;
    }
    const btnReset = document.getElementById('btn-settings-reset');
    if (btnReset) {
      btnReset.textContent = '重置存档';
      btnReset.classList.remove('is-danger');
    }
  }

  private syncSettingsModalControls(): void {
    const soundBtn = document.getElementById('btn-settings-sound');
    if (soundBtn) {
      soundBtn.textContent = this.settings.soundEnabled ? '开' : '关';
      soundBtn.classList.toggle('is-on', this.settings.soundEnabled);
      soundBtn.setAttribute('aria-checked', String(this.settings.soundEnabled));
    }
    const stamBtn = document.getElementById('btn-settings-stamina');
    if (stamBtn) {
      stamBtn.textContent = this.settings.staminaEnabled ? '开' : '关';
      stamBtn.classList.toggle('is-on', this.settings.staminaEnabled);
      stamBtn.setAttribute('aria-checked', String(this.settings.staminaEnabled));
    }
    const slowMoBtn = document.getElementById('btn-settings-slowmo');
    if (slowMoBtn) {
      slowMoBtn.textContent = this.settings.autoSlowMoReplay ? '开' : '关';
      slowMoBtn.classList.toggle('is-on', this.settings.autoSlowMoReplay);
      slowMoBtn.setAttribute('aria-checked', String(this.settings.autoSlowMoReplay));
    }
  }

  private toggleAutoSlowMo(enabled: boolean): void {
    this.settings.autoSlowMoReplay = enabled;
    this.saveSettings();
    this.syncSettingsModalControls();
    if (!enabled) this.hideReplayPrompt();
    this.showToast(enabled ? '射门后慢放提示已开启（点击提示即可慢放）' : '射门后慢放提示已关闭（片段仍会自动保存至回放室）');
  }

  private isUntrainedNewArrival(p: Player): boolean {
    return (
      p.position === 'OUTFIELD' &&
      p.skills != null &&
      p.skills.dribbleBeat === 0 &&
      p.skills.wallPass === 0
    );
  }

  private renderNewArrivalPillHtml(p: Player): string {
    return this.isUntrainedNewArrival(p)
      ? `<span class="new-arrival-pill" title="新援刚入队，过人、二过一与队友默契均从 0 起步，建议安排至训练场">新援 · 0基础待训</span>`
      : '';
  }

  private toggleSoundEnabled(enabled: boolean): void {
    this.settings.soundEnabled = enabled;
    this.saveSettings();
    this.sound.unlock();
    this.sound.setMuted(!enabled);
    if (enabled && this.activeView === 'match' && this.matchSession && !this.matchSession.paused && !this.matchSession.state.finished) {
      this.sound.startAmbience();
    }
    this.renderHeader();
    this.renderMatchHeader();
    this.syncSettingsModalControls();
    this.showToast(enabled ? '比赛音效已开启' : '比赛音效已静音');
  }

  private changeDefaultMentality(mentality: MentalityId): void {
    if (this.season.defaultMentality === mentality) return;
    this.season = setDefaultMentality(this.season, mentality);
    this.saveSeason();
    this.renderAll();
    this.showToast(`默认攻防策略已切换为「${MENTALITY_CONFIG[mentality].labelZh}」`);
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
    if (view === 'match' && !this.matchSession) {
      if (this.season.phase === 'OFFSEASON') {
        this.showToast('本赛季 14 轮已全部结束，请前往「联赛天梯」完成休赛期结算！');
        view = 'league';
      } else {
        this.startLeagueMatch();
      }
    }

    this.activeView = view;
    if (view === 'training' || view === 'market' || view === 'league') {
      if (this.navDots[view]) {
        this.navDots[view] = false;
        this.saveNavDots();
      }
    }
    this.renderNavDots();
    if (view !== 'match') {
      this.sound.stopAmbience();
    } else if (this.matchSession && !this.matchSession.paused && !this.matchSession.state.finished) {
      this.sound.startAmbience();
    }
    const appEl = document.getElementById('app');
    const clubHdr = document.getElementById('club-header');
    const matchHdr = document.getElementById('match-header');
    if (appEl) appEl.dataset.view = view;
    if (clubHdr) clubHdr.hidden = view === 'match';
    if (matchHdr) matchHdr.hidden = view !== 'match';

    const views: NavViewId[] = ['training', 'match', 'squad', 'market', 'replays', 'league'];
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

    if (view !== 'match') {
      const slowHud = document.getElementById('match-slowmo-hud');
      if (slowHud) slowHud.hidden = true;
      const settleOverlay = document.getElementById('match-settlement-overlay');
      if (settleOverlay) settleOverlay.hidden = true;
      this.hideReplayPrompt();
    }

    this.closePlayerProfileModal();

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
    } else if (view === 'replays') {
      this.savedClips = HighlightClipStore.load();
      if (!this.activeReplayId || !this.savedClips.some((c) => c.id === this.activeReplayId)) {
        this.activeReplayId = this.savedClips[0]?.id ?? null;
        this.replayPlayback.frameIdx = 0;
      }
      this.renderReplaysView();
      this.replaysRenderer?.resize();
      this.renderReplaysCanvas();
    } else if (view === 'league') {
      if (this.season.phase === 'OFFSEASON') {
        this.leagueSubTab = 'local';
      } else if (this.leagueSubTab === 'online' && this.isOnlineRuntime() && !this.ladderLoading) {
        void this.fetchLadderStandings(true);
      }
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
    document.title = `${this.season.clubName} · 5v5 AI 足球经理`;

    const homeMonoEl = document.getElementById('crest-home-mono');
    if (homeMonoEl) {
      homeMonoEl.textContent = this.season.clubMonogram || deriveClubMonogram(this.season.clubName);
    }

    const ladderRankEl = document.getElementById('hdr-ladder-rank');
    if (ladderRankEl) {
      ladderRankEl.textContent = `#${rank}`;
    }

    const replayCountEl = document.getElementById('hdr-replay-count');
    if (replayCountEl) {
      replayCountEl.hidden = this.savedClips.length === 0;
      replayCountEl.textContent = String(this.savedClips.length);
    }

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

    const planSummaryEl = document.getElementById('hdr-plan-summary');
    if (planSummaryEl) {
      const plan = this.season.trainingPlan;
      const evalRes = this.getPlanEvaluation();
      const alreadyDone =
        this.season.trainingSettledWeek === this.season.week &&
        this.season.lastTrainingReport?.season === this.season.season;
      const activeCount = this.season.roster.filter((p) => evalRes.playerStatus[p.id] === 'ACTIVE').length;
      const restCount = Math.max(0, this.season.roster.length - activeCount);
      if (alreadyDone) {
        planSummaryEl.textContent = '本轮训练已结算 · 待赛中';
        planSummaryEl.className = 'telemetry-value text-accent';
      } else if (plan.inheritedFromWeek !== null) {
        planSummaryEl.textContent = `沿用第 ${plan.inheritedFromWeek} 轮 · ${activeCount} 人参训`;
        planSummaryEl.className = 'telemetry-value text-gold';
      } else {
        planSummaryEl.textContent = `${activeCount} 人参训 · ${restCount} 人休整`;
        planSummaryEl.className = 'telemetry-value text-accent';
      }
    }

    const coinsEl = document.getElementById('hdr-coins');
    if (coinsEl) {
      coinsEl.textContent = `¥ ${this.season.coins.toLocaleString('en-US')}`;
      coinsEl.classList.toggle('text-danger', this.season.coins < 0);
    }

    this.syncSettingsModalControls();
    this.renderNavDots();
  }

  // --------------------------------------------------------------------------
  // TAB 1: SPATIAL DRAG-AND-DROP DAILY TRAINING BOARD (All 4 Zones Live)
  // --------------------------------------------------------------------------

  private getPlanEvaluation(): DailyTrainingPlanEvaluation {
    return evaluateDailyTrainingPlan(this.season, this.getTrainingConfig());
  }

  private getOrderedPlayersInZone(evalRes: DailyTrainingPlanEvaluation, zone: TrainingZoneId): Player[] {
    const byId = new Map(this.season.roster.map((p) => [p.id, p]));
    const out: Player[] = [];
    for (const pid of evalRes.zoneOrder[zone] ?? []) {
      const pl = byId.get(pid);
      if (pl) out.push(pl);
    }
    return out;
  }

  private renderSlotStatusPillHtml(status: TrainingSlotStatus | undefined, compact = false): string {
    if (!status || status === 'ACTIVE' || status === 'REST') return '';
    const recSuffix = this.settings.staminaEnabled ? ` · 休整 +${Math.round(WEEKLY_REST_RECOVERY * 100)}%` : '';
    if (status === 'LOW_FITNESS') {
      return `<span class="slot-status-pill is-low-fitness">${compact ? '体能不足 · 休整' : `体能不足${recSuffix}`}</span>`;
    }
    if (status === 'OVER_CAP') {
      return `<span class="slot-status-pill">${compact ? '顺位待命' : `顺位待命${recSuffix}`}</span>`;
    }
    return `<span class="slot-status-pill">${compact ? '搭档恢复中' : `搭档恢复中${recSuffix}`}</span>`;
  }

  private handleMovePlayerToZone(playerId: PlayerId, targetZone: TrainingZoneId): void {
    const prevZone = this.season.trainingPlan.assignments[playerId] ?? 'rest';
    if (prevZone === targetZone) {
      this.inspectedPlayerId = playerId;
      this.renderTrainingView();
      return;
    }

    const res = movePlayerToTrainingZone(this.season, playerId, targetZone, this.getTrainingConfig());
    if (!res.ok) {
      this.showToast(res.reason ?? '无法移动到该场地');
      return;
    }

    const movedPlayer = res.state.roster.find((p) => p.id === playerId);
    this.season = res.state;
    this.inspectedPlayerId = playerId;
    this.saveSeason();
    this.refreshTrainingPreview();
    this.renderHeader();
    this.renderTrainingView();

    if (movedPlayer && targetZone !== 'rest') {
      const evalRes = this.getPlanEvaluation();
      const st = evalRes.playerStatus[playerId];
      if (st === 'LOW_FITNESS') {
        this.showToast(`${movedPlayer.name} 已放入${ZONE_LABELS[targetZone]}（体能不足，本轮自动休整 +12%）`);
      } else if (st === 'OVER_CAP') {
        this.showToast(`${movedPlayer.name} 已加入${ZONE_LABELS[targetZone]}顺位队列（本轮休整待命）`);
      } else {
        this.showToast(`${movedPlayer.name} 已分配至${ZONE_LABELS[targetZone]}`);
      }
    }
  }

  private refreshTrainingPreview(force = false): void {
    this.sanitizeTrainingSelections();
    const evalRes = this.getPlanEvaluation();
    const pairPlayers = evalRes.activePlayersByZone.pair;
    if (pairPlayers.length !== 2) {
      this.lastPairPreviewKey = '';
      this.drillPlayback.frames = [];
      this.drillPlayback.events = [];
      this.drillPlayback.playersMeta = [];
      this.drillPlayback.frameIdx = 0;
      this.drillPlayback.playing = false;
      this.updateDrillPlayButton();
      return;
    }

    const [pA, pB] = pairPlayers;
    const key = `${this.season.season}_${this.season.week}_${pA.id}_${pB.id}_${this.season.trainingPlan.pairNudgeTeamwork}`;
    if (!force && key === this.lastPairPreviewKey && this.drillPlayback.frames.length > 0) {
      return;
    }
    this.lastPairPreviewKey = key;

    const preview = previewTrainingSession(
      this.season,
      {
        venue: 'pair_chemistry',
        playerAId: pA.id,
        playerBId: pB.id,
        nudgeTeamwork: this.season.trainingPlan.pairNudgeTeamwork,
      },
      this.getTrainingConfig(),
      BRAIN_OVERRIDES,
    );

    this.loadDrillFrames(
      preview.previewFrames,
      preview.previewEvents,
      preview.previewResult?.finalState.players.map((r) => r.player) ?? [],
    );
  }

  private loadDrillFrames(frames: MatchFrame[], events: MatchEvent[], allSimPlayers: Player[]): void {
    this.drillPlayback.frames = frames;
    this.drillPlayback.events = events;
    this.drillPlayback.frameIdx = Math.min(Math.max(0, frames.length - 1), 12);
    this.drillPlayback.playing = frames.length > 1;
    this.drillPlayback.accumMs = 0;
    this.drillPlayback.playersMeta = allSimPlayers;
    this.updateDrillPlayButton();
  }

  private localizeTrainingHighlight(line: string): string {
    let out = line;
    for (const [k, zh] of Object.entries(STAT_LABELS)) {
      out = out.replace(new RegExp(`\\b${k}\\b`, 'g'), zh);
    }
    for (const [k, zh] of Object.entries(STYLE_LABELS)) {
      out = out.replace(new RegExp(`\\b${k}\\b`, 'g'), zh);
    }
    out = out.replace(/\bdribbleBeat\b/g, '变向过人').replace(/\bwallPass\b/g, '撞墙二过一');
    return out;
  }

  private getPlayerSkills(p: Player): { dribbleBeat: number; wallPass: number } {
    return p.skills ?? getDefaultSkillsForPlayer(p);
  }

  private renderSkillPillsHtml(p: Player): string {
    const sk = this.getPlayerSkills(p);
    const dbLv = getSkillLevel(sk.dribbleBeat);
    const wpLv = getSkillLevel(sk.wallPass);
    return `
      <div class="skill-pills-row">
        <span class="skill-level-pill num">过人 <strong>Lv.${dbLv}</strong></span>
        <span class="skill-level-pill num">二过一 <strong>Lv.${wpLv}</strong></span>
      </div>
    `;
  }

  private handleAdvanceOffseason(): void {
    if (this.season.phase !== 'OFFSEASON') return;
    const { state, summary } = advanceOffseason(this.season, this.getTrainingConfig());
    this.season = state;
    this.matchSession = null;
    this.lastPairPreviewKey = '';
    this.saveSeason();
    this.syncDefaultTrainingSelections();
    this.refreshTrainingPreview(true);
    this.renderAll();
    const move = summary.promoted ? '成功升级！' : summary.relegated ? '降级重整' : '保级留任';
    this.showToast(
      `第 ${summary.previousSeason} 季第 ${summary.finalRank} 名（${move}），排名奖金 ¥${summary.rankBonus}，退役 ${summary.retiredPlayers.length} 人 · 开启第 ${this.season.season} 赛季！`,
    );
  }

  private handleConfirmTrainingAndKickoff(): void {
    if (this.season.phase === 'OFFSEASON') {
      this.handleAdvanceOffseason();
      return;
    }

    const alreadySettled =
      this.season.trainingSettledWeek === this.season.week &&
      this.season.lastTrainingReport?.season === this.season.season;

    if (!alreadySettled) {
      const exec = runDailyTrainingPlan(this.season, this.getTrainingConfig(), BRAIN_OVERRIDES);
      this.season = exec.state;
      this.saveSeason();
      const firstHl = this.localizeTrainingHighlight(exec.report.highlights[0] ?? '今日训练已结算');
      this.showToast(`今日训练结算完成 · ${firstHl}`);
    }

    if (!this.matchSession || this.matchSession.mode === 'exhibition') {
      this.startLeagueMatch();
    }
    this.switchView('match');
  }

  private renderMobileQuickMoveHtml(p: Player, currentZone: TrainingZoneId): string {
    const zones: Array<{ id: TrainingZoneId; label: string; disabled?: boolean }> = [
      { id: 'pair', label: '配合', disabled: p.position === 'GK' },
      { id: 'solo', label: '专项' },
      { id: 'team', label: '合练' },
      { id: 'rest', label: '休整' },
    ];
    return `
      <div class="mobile-quick-move" role="group" aria-label="快捷切换训练场地">
        <span class="quick-move-label">移至</span>
        ${zones
          .map((z) => {
            const isCur = z.id === currentZone;
            const disabled = Boolean(z.disabled || isCur);
            return `<button class="quick-move-btn ${isCur ? 'is-current' : ''}" data-quick-move-player="${p.id}" data-quick-move-zone="${z.id}" type="button" ${disabled ? 'disabled' : ''}>${z.label}</button>`;
          })
          .join('')}
      </div>
    `;
  }

  private renderDraggablePlayerCard(
    p: Player,
    idx: number,
    zone: TrainingZoneId,
    opts: {
      compact?: boolean;
      showRemove?: boolean;
      extraHtml?: string;
      slotStatus?: TrainingSlotStatus;
      slotReason?: string;
    } = {},
  ): string {
    const role = this.getPlayerRole(p);
    const stamPct = Math.round(p.preMatchFitness * 100);
    const inspected = p.id === this.inspectedPlayerId;
    const isCompact = opts.compact ?? false;
    const showRemove = opts.showRemove ?? zone !== 'rest';
    const isInactive =
      zone !== 'rest' &&
      (opts.slotStatus === 'LOW_FITNESS' ||
        opts.slotStatus === 'OVER_CAP' ||
        opts.slotStatus === 'WAITING_PARTNER');
    const titleAttr = opts.slotReason ? `title="${opts.slotReason}"` : '';
    const quickMoveHtml = this.renderMobileQuickMoveHtml(p, zone);
    const newArrivalPill = this.renderNewArrivalPillHtml(p);

    if (zone === 'team') {
      const statusPill = this.renderSlotStatusPillHtml(opts.slotStatus, true);
      return `
        <div class="drag-player-card drag-player-card--team ${inspected ? 'is-inspected' : ''} ${isInactive ? 'is-slot-inactive' : ''}" draggable="true" data-drag-player="${p.id}" data-player-zone="team" data-slot-status="${opts.slotStatus ?? 'ACTIVE'}" ${titleAttr}>
          <div class="drag-card-top">
            <span class="drag-grip" aria-hidden="true"><svg width="9" height="13"><use href="#icon-grip"></use></svg></span>
            <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
            <span class="drag-card-name">${p.name}</span>
            <span class="drag-card-actions">
              <button class="card-remove-btn" data-remove-to-rest="${p.id}" type="button" title="移回休整区" aria-label="移回休整区"><svg width="11" height="11"><use href="#icon-close"></use></svg></button>
            </span>
          </div>
          <div class="drag-card-meta">
            ${statusPill || newArrivalPill || renderSchoolBadgeHtml(p.brainSpecies)}
            ${
              this.settings.staminaEnabled
                ? `<span class="stamina-mini">
                    <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stamPct}%;background:${this.getStaminaColor(stamPct)}"></span></span>
                    <span class="stamina-pct num">${stamPct}%</span>
                  </span>`
                : `<span class="stamina-pct num text-muted">评 ${getPlayerOverall(p)}</span>`
            }
          </div>
          ${quickMoveHtml}
        </div>
      `;
    }

    const statusPill = this.renderSlotStatusPillHtml(opts.slotStatus, false);
    const badgeRowHtml =
      statusPill || newArrivalPill
        ? `<div class="card-status-row">${statusPill}${newArrivalPill}</div>`
        : '';
    return `
      <div class="drag-player-card ${isCompact ? 'drag-player-card--compact' : ''} ${inspected ? 'is-inspected' : ''} ${isInactive ? 'is-slot-inactive' : ''}" draggable="true" data-drag-player="${p.id}" data-player-zone="${zone}" data-slot-status="${opts.slotStatus ?? 'ACTIVE'}" ${titleAttr}>
        <div class="drag-card-top">
          <span class="drag-grip" aria-hidden="true"><svg width="10" height="14"><use href="#icon-grip"></use></svg></span>
          <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
          <span class="drag-card-name">${p.name}</span>
          <span class="roster-num num">#${this.getShirtNumber(p, idx + 1)}</span>
          <span class="drag-card-actions">
            ${renderSchoolBadgeHtml(p.brainSpecies)}
            ${
              showRemove
                ? `<button class="card-remove-btn" data-remove-to-rest="${p.id}" type="button" title="移回休整区" aria-label="移回休整区"><svg width="11" height="11"><use href="#icon-close"></use></svg></button>`
                : ''
            }
          </span>
        </div>
        <div class="drag-card-meta">
          <span class="roster-archetype">${p.archetypeTag}${zone === 'rest' && this.settings.staminaEnabled ? ` · <span class="text-accent">+${Math.round(WEEKLY_REST_RECOVERY * 100)}%</span>` : ''}</span>
          ${
            this.settings.staminaEnabled
              ? `<span class="stamina-mini">
                  <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stamPct}%;background:${this.getStaminaColor(stamPct)}"></span></span>
                  <span class="stamina-pct num">${stamPct}%</span>
                </span>`
              : `<span class="stamina-pct num text-muted">评 ${getPlayerOverall(p)}</span>`
          }
        </div>
        ${badgeRowHtml}
        ${opts.extraHtml ?? ''}
        ${quickMoveHtml}
      </div>
    `;
  }

  private renderSoloFocusSelectHtml(p: Player): string {
    const focus: SoloPlayerFocus = this.season.trainingPlan.soloFocus[p.id] ?? { mode: 'stat' };
    const statKeys = p.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
    const defaultKey = statKeys.find((k) => getAvailableGrowthHeadroom(p, k) > 0) ?? statKeys[0];
    const skills = this.getPlayerSkills(p);

    const currentValue =
      focus.mode === 'skill' && p.position === 'OUTFIELD'
        ? `skill:${focus.skillKey ?? 'dribbleBeat'}`
        : focus.mode === 'style' && p.position === 'OUTFIELD' && focus.styleAxis && focus.styleDirection
          ? `style:${focus.styleAxis}:${focus.styleDirection}`
          : `stat:${focus.targetStat && statKeys.includes(focus.targetStat) ? focus.targetStat : defaultKey}`;

    const skillOptions =
      p.position === 'OUTFIELD'
        ? `<optgroup label="专项技巧突破">
            <option value="skill:dribbleBeat" ${currentValue === 'skill:dribbleBeat' ? 'selected' : ''}>技巧 · 1v1 变向过人 (Lv.${getSkillLevel(skills.dribbleBeat)})</option>
            <option value="skill:wallPass" ${currentValue === 'skill:wallPass' ? 'selected' : ''}>技巧 · 撞墙二过一 (Lv.${getSkillLevel(skills.wallPass)})</option>
          </optgroup>`
        : '';

    const statOptions = statKeys
      .map((k) => {
        const room = getAvailableGrowthHeadroom(p, k);
        const val = `stat:${k}`;
        const label = room > 0 ? `属性 · ${STAT_LABELS[k] ?? k} (+${Math.min(3, room)})` : `属性 · ${STAT_LABELS[k] ?? k} (已上限)`;
        return `<option value="${val}" ${currentValue === val ? 'selected' : ''} ${room <= 0 ? 'disabled' : ''}>${label}</option>`;
      })
      .join('');

    const styleOptions =
      p.position === 'OUTFIELD'
        ? `<optgroup label="球风倾向微调">${SOLO_STYLE_OPTIONS.map((opt) => {
            const val = `style:${opt.axis}:${opt.dir}`;
            return `<option value="${val}" ${currentValue === val ? 'selected' : ''}>${opt.label}</option>`;
          }).join('')}</optgroup>`
        : '';

    return `
      <div class="solo-focus-row">
        <select class="solo-focus-select" data-solo-focus-player="${p.id}" aria-label="${p.name}个人专项方向">
          ${skillOptions}
          <optgroup label="专项属性成长">${statOptions}</optgroup>
          ${styleOptions}
        </select>
      </div>
    `;
  }

  private bindTrainingBoardCardEvents(): void {
    document.querySelectorAll<HTMLElement>('[data-drag-player]').forEach((card) => {
      const pid = card.dataset.dragPlayer!;

      card.addEventListener('dragstart', (ev) => {
        this.draggingPlayerId = pid;
        card.classList.add('is-dragging');
        if (ev.dataTransfer) {
          ev.dataTransfer.setData('text/plain', pid);
          ev.dataTransfer.effectAllowed = 'move';
        }
      });

      card.addEventListener('dragend', () => {
        this.draggingPlayerId = null;
        card.classList.remove('is-dragging');
        document.querySelectorAll<HTMLElement>('[data-drop-zone]').forEach((z) => {
          z.classList.remove('is-drag-over', 'is-drag-invalid');
        });
      });

      card.addEventListener('click', (ev) => {
        const target = ev.target as HTMLElement | null;
        if (
          target?.closest('[data-remove-to-rest]') ||
          target?.closest('[data-quick-move-player]') ||
          target?.closest('select')
        ) {
          return;
        }
        this.inspectedPlayerId = pid;
        this.renderTrainingView();
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-remove-to-rest]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const pid = btn.dataset.removeToRest!;
        this.handleMovePlayerToZone(pid, 'rest');
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-quick-move-player]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const pid = btn.dataset.quickMovePlayer!;
        const targetZone = btn.dataset.quickMoveZone as TrainingZoneId;
        this.inspectedPlayerId = pid;
        this.handleMovePlayerToZone(pid, targetZone);
      });
    });

    document.querySelectorAll<HTMLSelectElement>('[data-solo-focus-player]').forEach((sel) => {
      sel.addEventListener('mousedown', (ev) => ev.stopPropagation());
      sel.addEventListener('click', (ev) => {
        ev.stopPropagation();
        this.inspectedPlayerId = sel.dataset.soloFocusPlayer!;
      });
      sel.addEventListener('change', () => {
        const pid = sel.dataset.soloFocusPlayer!;
        const val = sel.value;
        let nextFocus: SoloPlayerFocus;
        if (val.startsWith('skill:')) {
          const skillKey = (val.replace('skill:', '') === 'wallPass' ? 'wallPass' : 'dribbleBeat') as PlayerSkillKey;
          nextFocus = { mode: 'skill', skillKey };
        } else if (val.startsWith('style:')) {
          const [, axis, dirStr] = val.split(':');
          nextFocus = {
            mode: 'style',
            styleAxis: axis as keyof PlaystyleZ,
            styleDirection: Number(dirStr) === -1 ? -1 : 1,
          };
        } else {
          const statKey = val.replace('stat:', '');
          nextFocus = { mode: 'stat', targetStat: statKey };
        }
        const res = setSoloPlayerFocus(this.season, pid, nextFocus);
        if (!res.ok) {
          this.showToast(res.reason ?? '无法更新专项方向');
          return;
        }
        this.season = res.state;
        this.inspectedPlayerId = pid;
        this.saveSeason();
        this.renderHeader();
        this.renderTrainingView();
      });
    });
  }

  private renderTrainingView(): void {
    this.sanitizeTrainingSelections();
    const plan = this.season.trainingPlan;
    const evalRes = this.getPlanEvaluation();
    const restPlayers = this.getOrderedPlayersInZone(evalRes, 'rest');
    const pairAssigned = this.getOrderedPlayersInZone(evalRes, 'pair');
    const soloAssigned = this.getOrderedPlayersInZone(evalRes, 'solo');
    const teamAssigned = this.getOrderedPlayersInZone(evalRes, 'team');
    const pairActive = evalRes.activePlayersByZone.pair;
    const soloActive = evalRes.activePlayersByZone.solo;
    const teamActive = evalRes.activePlayersByZone.team;

    // 0. Tactics → Training Linkage Recommendation Strip & Subtle Station Highlights
    const curForm = this.season.activeTactics.formation;
    const curMent = this.season.defaultMentality ?? 'BALANCED';
    const rec = getTacticsTrainingRecommendation(curForm, curMent);
    const recBar = document.getElementById('tactics-rec-bar');
    const recBadge = document.getElementById('tactics-rec-badge');
    const recText = document.getElementById('tactics-rec-text');
    if (recBar) recBar.title = rec.reason;
    if (recBadge) recBadge.textContent = `${curForm} · ${MENTALITY_CONFIG[curMent].labelZh}`;
    if (recText) recText.textContent = `战术推荐：${rec.headline}`;

    const recSet = new Set<TrainingZoneId>(rec.recommendedZones);
    for (const z of ['pair', 'solo', 'team'] as const) {
      const zoneEl = document.getElementById(`zone-${z}`);
      const tagEl = document.getElementById(`rec-tag-${z}`);
      const isRec = recSet.has(z);
      zoneEl?.classList.toggle('is-recommended-zone', isRec);
      if (tagEl) tagEl.hidden = !isRec;
    }

    // 1. Left Column: Rest & Recovery Drop-Zone
    const restSub = document.getElementById('rest-zone-sub');
    if (restSub) {
      restSub.textContent = this.settings.staminaEnabled
        ? `拖拽球员到右侧场地 · 休整恢复 +${Math.round(WEEKLY_REST_RECOVERY * 100)}%`
        : '拖拽球员到右侧场地 · 体能模块已关闭';
    }
    const restCount = document.getElementById('rest-zone-count');
    if (restCount) restCount.textContent = `${restPlayers.length} 人`;

    const restList = document.getElementById('training-rest-list');
    if (restList) {
      if (restPlayers.length === 0) {
        restList.innerHTML = `<div class="empty-drop-slot" style="margin-top:8px">全员已分配场地 · 拖回此处或体能不足时自动休整</div>`;
      } else {
        restList.innerHTML = restPlayers
          .map((p, idx) =>
            this.renderDraggablePlayerCard(p, idx, 'rest', {
              showRemove: false,
              slotStatus: evalRes.playerStatus[p.id],
              slotReason: evalRes.playerReasons[p.id],
            }),
          )
          .join('');
      }
    }

    // 2. Hero Station: Pair Chemistry (2v2 + GK) — shows ALL assigned in zoneOrder; only first 2 fit are ACTIVE
    const displayPairA = pairActive[0] ?? pairAssigned[0] ?? null;
    const displayPairB = pairActive[1] ?? pairAssigned[1] ?? null;
    const pairCount = document.getElementById('pair-zone-count');
    if (pairCount) {
      pairCount.textContent =
        pairAssigned.length > ZONE_CAPS.pair
          ? `${pairActive.length}/${ZONE_CAPS.pair} (共${pairAssigned.length})`
          : `${pairActive.length} / ${ZONE_CAPS.pair}`;
    }

    const pairNudgeChk = document.getElementById('chk-pair-nudge-board') as HTMLInputElement | null;
    if (pairNudgeChk) pairNudgeChk.checked = plan.pairNudgeTeamwork;

    const chemBadge = document.getElementById('pair-chem-badge');
    const wpBadge = document.getElementById('pair-wallpass-badge');
    if (chemBadge) {
      if (displayPairA && displayPairB) {
        const chem = getPairChem(this.season.pairChemistry, displayPairA.id, displayPairB.id);
        const lv = getPairChemistryLevel(chem);
        chemBadge.textContent = `默契 Lv.${lv} · ${Math.round(chem * 100)}%`;
      } else {
        chemBadge.textContent = '待配对 2 名外场';
      }
    }
    if (wpBadge) {
      if (displayPairA && displayPairB) {
        const avgWp = (this.getPlayerSkills(displayPairA).wallPass + this.getPlayerSkills(displayPairB).wallPass) / 2;
        wpBadge.hidden = false;
        wpBadge.textContent = `二过一 Lv.${getSkillLevel(avgWp)}`;
      } else {
        wpBadge.hidden = true;
      }
    }

    const pairEmptyOverlay = document.getElementById('pair-canvas-empty');
    if (pairEmptyOverlay) {
      pairEmptyOverlay.hidden = pairActive.length === 2;
      if (pairActive.length < 2) {
        if (pairAssigned.length >= 2) {
          pairEmptyOverlay.innerHTML = `<span>搭档体能恢复中 · 本轮自动休整 +${Math.round(WEEKLY_REST_RECOVERY * 100)}%，下轮自动续训</span>`;
        } else if (pairAssigned.length === 1) {
          pairEmptyOverlay.innerHTML = `<span>已放入 ${pairAssigned[0].name} · 再拖入 1 名外场球员即可开启 2v2 默契演练</span>`;
        } else {
          pairEmptyOverlay.innerHTML = `<span>将 2 名外场球员拖入此处，开启 2v2 默契演练</span>`;
        }
      }
    }

    const pairSlots = document.getElementById('pair-assigned-slots');
    if (pairSlots) {
      const multi = pairAssigned.length > ZONE_CAPS.pair;
      pairSlots.classList.toggle('is-queued-multi', multi);
      if (multi) {
        pairSlots.innerHTML = pairAssigned
          .map((p, i) =>
            this.renderDraggablePlayerCard(p, i + 1, 'pair', {
              compact: true,
              slotStatus: evalRes.playerStatus[p.id],
              slotReason: evalRes.playerReasons[p.id],
            }),
          )
          .join('');
      } else {
        const pA = pairAssigned[0] ?? null;
        const pB = pairAssigned[1] ?? null;
        const slotAHtml = pA
          ? this.renderDraggablePlayerCard(pA, 1, 'pair', {
              compact: true,
              slotStatus: evalRes.playerStatus[pA.id],
              slotReason: evalRes.playerReasons[pA.id],
            })
          : `<div class="empty-drop-slot">拖入外场搭档 A</div>`;
        const slotBHtml = pB
          ? this.renderDraggablePlayerCard(pB, 2, 'pair', {
              compact: true,
              slotStatus: evalRes.playerStatus[pB.id],
              slotReason: evalRes.playerReasons[pB.id],
            })
          : `<div class="empty-drop-slot">拖入外场搭档 B</div>`;
        pairSlots.innerHTML = `${slotAHtml}<div class="pair-connector"></div>${slotBHtml}`;
      }
    }

    // 3. Station 2: Solo Drill (max 2 active; overflow stays queued & auto-steps up when someone rests)
    const soloCount = document.getElementById('solo-zone-count');
    if (soloCount) {
      soloCount.textContent =
        soloAssigned.length > ZONE_CAPS.solo
          ? `${soloActive.length}/${ZONE_CAPS.solo} (共${soloAssigned.length})`
          : `${soloActive.length} / ${ZONE_CAPS.solo}`;
    }
    const soloCostTag = document.getElementById('solo-cost-tag');
    if (soloCostTag) {
      soloCostTag.textContent = this.settings.staminaEnabled
        ? `体力 -${Math.round(VENUE_FITNESS_COST.solo_drill * 100)}%`
        : '专项打磨';
    }

    const soloSlots = document.getElementById('solo-assigned-slots');
    if (soloSlots) {
      const cards: string[] = soloAssigned.map((p, i) =>
        this.renderDraggablePlayerCard(p, i + 4, 'solo', {
          compact: true,
          slotStatus: evalRes.playerStatus[p.id],
          slotReason: evalRes.playerReasons[p.id],
          extraHtml: this.renderSoloFocusSelectHtml(p),
        }),
      );
      while (cards.length < ZONE_CAPS.solo) {
        cards.push(`<div class="empty-drop-slot">拖入球员进行个人专项打磨</div>`);
      }
      soloSlots.innerHTML = cards.join('');
    }

    // 4. Station 3: Team Scrimmage (up to 5 active; overflow/low-fitness stays queued in place)
    const teamCount = document.getElementById('team-zone-count');
    if (teamCount) {
      teamCount.textContent =
        teamAssigned.length > ZONE_CAPS.team
          ? `${teamActive.length}/${ZONE_CAPS.team} (共${teamAssigned.length})`
          : `${teamActive.length} / ${ZONE_CAPS.team}`;
    }

    const curTeamForm = plan.teamFormation;
    const curMasteryPct = Math.round((this.season.formationMastery[curTeamForm] ?? 0) * 100);
    const teamMasteryTag = document.getElementById('team-mastery-tag');
    if (teamMasteryTag) {
      teamMasteryTag.textContent = `${curTeamForm} 熟练度 ${curMasteryPct}%`;
    }

    const formBar = document.getElementById('team-formation-pills');
    if (formBar) {
      formBar.innerHTML = (['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
        .map((fid) => {
          const m = Math.round((this.season.formationMastery[fid] ?? 0) * 100);
          return `<button class="team-form-pill num ${curTeamForm === fid ? 'is-active' : ''}" data-team-form="${fid}" type="button">${fid} · ${m}%</button>`;
        })
        .join('');
      formBar.querySelectorAll<HTMLButtonElement>('[data-team-form]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const fid = btn.dataset.teamForm as FormationId;
          this.season = setTeamTrainingFormation(this.season, fid);
          this.saveSeason();
          this.renderHeader();
          this.renderTrainingView();
        });
      });
    }

    const teamSlots = document.getElementById('team-assigned-slots');
    if (teamSlots) {
      if (teamAssigned.length === 0) {
        teamSlots.innerHTML = `<div class="empty-drop-slot empty-drop-slot--wide">拖入 2~5 名球员合练阵型（不足 5 人自动陪练补齐），或点右上「一键拉入首发」</div>`;
      } else {
        const cardsHtml = teamAssigned
          .map((p, i) =>
            this.renderDraggablePlayerCard(p, i + 10, 'team', {
              compact: true,
              slotStatus: evalRes.playerStatus[p.id],
              slotReason: evalRes.playerReasons[p.id],
            }),
          )
          .join('');
        const hintSlot =
          teamAssigned.length < ZONE_CAPS.team
            ? `<div class="empty-drop-slot">${teamAssigned.length < 2 ? '至少再拖入 1 人开练' : `还可拖入 ${ZONE_CAPS.team - teamAssigned.length} 人（不足自动陪练）`}</div>`
            : '';
        teamSlots.innerHTML = `${cardsHtml}${hintSlot}`;
      }
    }

    this.bindTrainingBoardCardEvents();
    this.renderTrainingInspector(evalRes);
    this.renderTrainingCanvas();
    this.updateDrillScrubberDom();
  }

  private renderTrainingInspector(evalResInput?: DailyTrainingPlanEvaluation): void {
    const plan = this.season.trainingPlan;
    const evalRes = evalResInput ?? this.getPlanEvaluation();
    const pairActive = evalRes.activePlayersByZone.pair;
    const pairAssigned = this.getOrderedPlayersInZone(evalRes, 'pair');
    const soloActive = evalRes.activePlayersByZone.solo;
    const teamActive = evalRes.activePlayersByZone.team;

    const primary =
      this.season.roster.find((p) => p.id === this.inspectedPlayerId) ??
      pairActive[0] ??
      pairAssigned[0] ??
      this.season.roster[0];
    if (!primary) return;

    const primaryZone: TrainingZoneId = plan.assignments[primary.id] ?? 'rest';
    const pairPool = pairActive.length === 2 ? pairActive : pairAssigned.slice(0, 2);
    const partner =
      primaryZone === 'pair' && pairPool.length === 2
        ? pairPool.find((p) => p.id !== primary.id) ?? null
        : null;

    // Top player header with compact 过人 / 二过一 skill pills
    const headEl = document.getElementById('inspector-player-head');
    if (headEl) {
      const role = this.getPlayerRole(primary);
      headEl.innerHTML = `
        <div style="display:flex;align-items:center;gap:6px;min-width:0">
          <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
          <strong style="font-size:14px;white-space:nowrap">${primary.name}</strong>
          ${renderSchoolBadgeHtml(primary.brainSpecies)}
        </div>
        ${this.renderSkillPillsHtml(primary)}
      `;
    }

    const budgetEl = document.getElementById('inspector-budget');
    if (budgetEl) {
      const sum = getPlayerStatSum(primary);
      budgetEl.innerHTML = `${primary.archetypeTag} · <strong class="num text-ink">${sum}/${primary.initialBudget + 18}</strong>`;
    }

    // 6-Axis Zero-Sum Radar (dual overlay in 'pair', +2 preview in 'solo')
    const radarMount = document.getElementById('training-radar-mount');
    if (radarMount) {
      const deltaPreview: Record<string, number> = {};
      if (primaryZone === 'solo') {
        const focus = plan.soloFocus[primary.id];
        const statKeys =
          primary.position === 'GK' ? (GK_STAT_KEYS as readonly string[]) : (OUTFIELD_STAT_KEYS as readonly string[]);
        const targetKey =
          focus?.mode !== 'style' && focus?.mode !== 'skill'
            ? (focus?.targetStat ?? statKeys.find((k) => getAvailableGrowthHeadroom(primary, k) > 0))
            : undefined;
        if (targetKey) {
          const room = getAvailableGrowthHeadroom(primary, targetKey);
          if (room > 0) deltaPreview[targetKey] = Math.min(2, room);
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

    // 4D Playstyle Spectrum
    const playMount = document.getElementById('training-playstyle-mount');
    if (playMount) {
      if (primary.position === 'OUTFIELD') {
        const previewStyle: Partial<PlaystyleZ> = {};
        if (primaryZone === 'pair' && plan.pairNudgeTeamwork && primary.style.teamwork < 0) {
          previewStyle.teamwork = Math.min(0, +(primary.style.teamwork + 0.08).toFixed(2));
        } else if (primaryZone === 'solo') {
          const focus = plan.soloFocus[primary.id];
          if (focus?.mode === 'style' && focus.styleAxis && focus.styleDirection) {
            previewStyle[focus.styleAxis] = Math.max(
              -1,
              Math.min(1, +(primary.style[focus.styleAxis] + focus.styleDirection * 0.12).toFixed(2)),
            );
          }
        }
        mountPlaystyleSpectrum(playMount, {
          current: primary.style,
          preview: previewStyle,
        });
      } else {
        playMount.innerHTML = `<div class="text-muted" style="padding:14px 0;text-align:center">门将使用专用 6 态扑救与出球模型</div>`;
      }
    }

    // Daily Plan Digest + Inherited Badge + Auto-Rested Notes + Unified CTA
    const inheritedEl = document.getElementById('plan-inherited-badge');
    if (inheritedEl) {
      if (plan.inheritedFromWeek !== null) {
        inheritedEl.hidden = false;
        inheritedEl.textContent = `已沿用第 ${plan.inheritedFromWeek} 轮训练安排`;
      } else {
        inheritedEl.hidden = true;
      }
    }

    const activeCount = this.season.roster.filter((p) => evalRes.playerStatus[p.id] === 'ACTIVE').length;
    const restTotalCount = Math.max(0, this.season.roster.length - activeCount);
    const inZoneRestingCount = this.season.roster.filter((p) => {
      const st = evalRes.playerStatus[p.id];
      return st === 'LOW_FITNESS' || st === 'OVER_CAP' || st === 'WAITING_PARTNER';
    }).length;

    const summaryLines: string[] = [];
    if (pairActive.length === 2) {
      const chem = getPairChem(this.season.pairChemistry, pairActive[0].id, pairActive[1].id);
      summaryLines.push(
        `<span class="text-gold">双人配合</span> ${pairActive[0].name}×${pairActive[1].name}（Lv.${getPairChemistryLevel(chem)}）`,
      );
    }
    if (soloActive.length > 0) {
      summaryLines.push(`<span class="text-accent">个人专项</span> ${soloActive.map((p) => p.name).join('、')}`);
    }
    if (teamActive.length >= 2) {
      summaryLines.push(`<span class="text-accent">全队合练</span> ${plan.teamFormation}（${teamActive.length}人）`);
    }
    if (inZoneRestingCount > 0) {
      summaryLines.push(`<span class="text-muted">场内自动休整/顺位待命 ${inZoneRestingCount} 人</span>`);
    }
    if (summaryLines.length === 0) {
      summaryLines.push(`<span class="text-muted">全员休整蓄力，直接迎战本轮联赛</span>`);
    }

    const digestEl = document.getElementById('daily-plan-digest');
    if (digestEl) {
      digestEl.innerHTML = `
        <div class="outcome-hero">
          <span class="outcome-hero-label">生效参训 <strong class="num text-accent">${activeCount} 人</strong> · 休整 <strong class="num text-ink">${restTotalCount} 人</strong></span>
          <span class="text-muted num" style="font-size:11.5px">${this.settings.staminaEnabled ? '休整 +12%' : '体能关闭'}</span>
        </div>
        <div class="digest-pills">${summaryLines.join('<span class="text-muted"> · </span>')}</div>
      `;
    }

    const autoRestEl = document.getElementById('daily-autorest-notes');
    if (autoRestEl) {
      if (plan.autoRestedNotes.length > 0) {
        autoRestEl.hidden = false;
        autoRestEl.textContent = plan.autoRestedNotes.join('；');
      } else {
        autoRestEl.hidden = true;
        autoRestEl.textContent = '';
      }
    }

    // Compact Pre-Match Formation + 3-Mentality selector right above CTA
    const prematchStrip = document.getElementById('prematch-tactics-strip');
    if (prematchStrip) {
      const curForm = this.season.activeTactics.formation;
      const curMent = this.season.defaultMentality ?? 'BALANCED';
      prematchStrip.innerHTML = `
        <div class="prematch-tactics-row">
          <span class="prematch-row-label">首发阵型</span>
          <div class="prematch-pills prematch-pills--4">
            ${(['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
              .map(
                (fid) =>
                  `<button class="tactic-mini-pill num ${curForm === fid ? 'is-active' : ''}" data-prematch-form="${fid}" type="button">${fid}</button>`,
              )
              .join('')}
          </div>
        </div>
        <div class="prematch-tactics-row">
          <span class="prematch-row-label">攻防策略</span>
          <div class="prematch-pills prematch-pills--3">
            ${MENTALITY_ORDER.map(
              (m) =>
                `<button class="tactic-mini-pill ${MENTALITY_UI[m].cls} ${curMent === m ? 'is-active' : ''}" data-prematch-mentality="${m}" type="button" title="${MENTALITY_CONFIG[m].shortDescZh}">${MENTALITY_UI[m].title}</button>`,
            ).join('')}
          </div>
        </div>
      `;
      prematchStrip.querySelectorAll<HTMLButtonElement>('[data-prematch-form]').forEach((b) => {
        b.addEventListener('click', () => this.changeClubFormation(b.dataset.prematchForm as FormationId));
      });
      prematchStrip.querySelectorAll<HTMLButtonElement>('[data-prematch-mentality]').forEach((b) => {
        b.addEventListener('click', () => this.changeDefaultMentality(b.dataset.prematchMentality as MentalityId));
      });
    }

    const ctaBtn = document.getElementById('btn-start-training') as HTMLButtonElement | null;
    const ctaLabel = document.getElementById('btn-start-training-label');
    const ctaFoot = document.getElementById('training-cta-footnote');
    const opp = this.getNextOpponent();
    const alreadySettled =
      this.season.trainingSettledWeek === this.season.week &&
      this.season.lastTrainingReport?.season === this.season.season;

    if (ctaBtn) {
      ctaBtn.disabled = false;
      ctaBtn.classList.toggle('is-offseason-cta', this.season.phase === 'OFFSEASON');
    }
    if (this.season.phase === 'OFFSEASON') {
      if (ctaLabel) ctaLabel.textContent = `休赛期结算 · 开启第 ${this.season.season + 1} 赛季`;
      if (ctaFoot) ctaFoot.textContent = `第 ${this.season.season} 赛季 14 轮已完结 · 点击立即结算开启新赛季`;
    } else if (alreadySettled) {
      if (ctaLabel) ctaLabel.textContent = '继续本轮比赛';
      if (ctaFoot) {
        ctaFoot.textContent = opp
          ? `第 ${this.season.week} 轮训练已结算 · 对阵 ${opp.name}（${FORMATION_LABELS[opp.formation]}）`
          : `第 ${this.season.week} 轮训练已结算`;
      }
    } else {
      if (ctaLabel) ctaLabel.textContent = '确认今日训练 · 立即开赛';
      if (ctaFoot) {
        ctaFoot.textContent = opp
          ? `一次结算所有场地，随即开打第 ${this.season.week} 轮 vs ${opp.name}`
          : '一次结算所有已分配场地并进入本轮 5v5 联赛';
      }
    }
  }

  private renderTrainingCanvas(): void {
    if (!this.trainingRenderer) return;
    const frames = this.drillPlayback.frames;

    if (frames.length === 0) {
      this.trainingRenderer.render({
        layout: 'training_half',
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
      if ((isHome && fp.slot === 0 && pl?.id.startsWith('pair_hgk')) || (isHome && pl?.id.startsWith('drill_h_gk'))) {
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
      layout: 'training_half',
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
      ? '<svg width="12" height="12" aria-hidden="true"><use href="#icon-pause"></use></svg>'
      : '<svg width="12" height="12" aria-hidden="true"><use href="#icon-play"></use></svg>';
  }

  private updateDrillScrubberDom(): void {
    const curFrame = this.drillPlayback.frames[this.drillPlayback.frameIdx];
    const lastFrame = this.drillPlayback.frames[this.drillPlayback.frames.length - 1];
    const timeEl = document.getElementById('training-pitch-time');
    if (!timeEl) return;
    if (!curFrame || !lastFrame) {
      timeEl.textContent = '2v2 默契演练';
      return;
    }
    const curSec = (curFrame.activeTick / 60).toFixed(1);
    const maxSec = (lastFrame.activeTick / 60).toFixed(1);
    timeEl.textContent = `2v2 预演 ${curSec}s / ${maxSec}s`;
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

    const userMentality: MentalityId = this.season.defaultMentality ?? 'BALANCED';
    const rivalMentality: MentalityId = getRivalMentality(rival.formation);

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
      homeMentality: userIsHome ? userMentality : rivalMentality,
      awayMentality: userIsHome ? rivalMentality : userMentality,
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
    if (this.season.phase === 'OFFSEASON') {
      this.showToast('请先完成休赛期结算开启新赛季');
      return;
    }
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
      homeMentality: 'BALANCED',
      awayMentality: 'BALANCED',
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
    mode: 'league' | 'exhibition' | 'ladder';
    scenario: Scenario;
    seed: number;
    userSide: TeamId;
    homeName: string;
    awayName: string;
    roundLabel: string;
    benchPool: Player[];
    ladderMeta?: ChallengeResponse;
  }): void {
    // Authoritative ladder matches always start fresh (fitnessCostEnabled = false) for 100% Worker parity
    const fitnessCostEnabled = opts.mode === 'ladder' ? false : this.settings.staminaEnabled;
    const state = createMatchState(opts.scenario, fitnessCostEnabled);
    state.seed = opts.seed | 0;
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
      recentSkillCallout: null,
      ladderMeta: opts.ladderMeta,
      lastEventCount: 0,
      highlightBuffer: [captureHighlightFrameSnap(state)],
      pendingHighlight: null,
      replayPrompt: null,
      lastPromptShotTick: -999,
      activeSlowMo: null,
      matchHighlightIds: [],
    };

    this.matchRenderer?.clearImpacts();
    const slowHud = document.getElementById('match-slowmo-hud');
    if (slowHud) slowHud.hidden = true;
    this.hideReplayPrompt();
    const overlay = document.getElementById('match-settlement-overlay');
    if (overlay) overlay.hidden = true;

    this.sound.play('kickoff_whistle', { force: true });
    this.sound.startAmbience();
  }

  private triggerUserFormationSwitch(formation: FormationId): void {
    if (!this.matchSession || this.matchSession.state.finished || this.matchSession.mode === 'ladder') return;
    const teamState = this.matchSession.userSide === 'HOME' ? this.matchSession.state.home : this.matchSession.state.away;
    teamState.mastery = this.season.formationMastery[formation] ?? 0.5;
    const changed = setTeamFormation(this.matchSession.state, this.matchSession.userSide, formation);
    if (!changed) return;
    this.renderMatchHeader();
    this.renderMatchDock();
    this.renderMatchTimeline();
    this.showToast(`实时切换阵型：${FORMATION_LABELS[formation]}`);
  }

  private triggerUserMentalitySwitch(mentality: MentalityId): void {
    if (!this.matchSession || this.matchSession.state.finished || this.matchSession.mode === 'ladder') return;
    const changed = setTeamMentality(this.matchSession.state, this.matchSession.userSide, mentality);
    if (!changed) return;
    this.renderMatchHeader();
    this.renderMatchDock();
    this.renderMatchTimeline();
    this.showToast(`攻防策略已切换：${MENTALITY_CONFIG[mentality].labelZh}`);
  }

  private triggerUserShout(shoutId: ShoutId): void {
    if (!this.matchSession || this.matchSession.state.finished || this.matchSession.mode === 'ladder') return;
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
    if (!sess || sess.state.finished || sess.mode === 'ladder') return;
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
    sess.pendingHighlight = null;
    sess.activeSlowMo = null;
    this.hideReplayPrompt();
    const slowHud = document.getElementById('match-slowmo-hud');
    if (slowHud) slowHud.hidden = true;
    const maxRaw = sess.state.config.durationTicks * 3 + 2000;
    while (!sess.state.finished && sess.state.tick < maxRaw) {
      stepMatchTick(sess.state, sess.brains, sess.diag);
    }
    sess.paused = true;
    sess.lastEventCount = sess.state.events.length;
    this.sound.stopAmbience();
    this.sound.play('fulltime_whistle', { force: true });
    this.renderMatchAll();
    this.showPostMatchSettlement();
  }

  private showReplayPrompt(clip: HighlightClip): void {
    const sess = this.matchSession;
    if (!sess || sess.state.finished || sess.activeSlowMo) return;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    sess.replayPrompt = { clip, expiresAtMs: now + 4500 };

    const pill = document.getElementById('match-replay-prompt');
    const txt = document.getElementById('match-replay-prompt-text');
    if (!pill || !txt) return;
    const isGoal = clip.triggerType === 'GOAL';
    const isSave = clip.triggerType === 'SAVE';
    txt.textContent = isGoal
      ? '精彩进球 · 点击慢放回放 ▶'
      : isSave
        ? '精彩扑救 · 点击慢放回放 ▶'
        : '精彩射门 · 点击慢放回放 ▶';
    pill.classList.toggle('is-goal', isGoal);
    pill.classList.toggle('is-action', !isGoal);
    // Retrigger subtle entrance animation cleanly
    pill.hidden = true;
    void pill.offsetWidth;
    pill.hidden = false;
  }

  private hideReplayPrompt(): void {
    if (this.matchSession) {
      this.matchSession.replayPrompt = null;
    }
    const pill = document.getElementById('match-replay-prompt');
    if (pill) pill.hidden = true;
  }

  private startSlowMoFromPrompt(): void {
    const sess = this.matchSession;
    if (!sess || !sess.replayPrompt || sess.state.finished) return;
    const clip = sess.replayPrompt.clip;
    this.hideReplayPrompt();
    if (clip.frames.length < 4) return;

    sess.activeSlowMo = {
      clip,
      frameIdx: 0,
      accumMs: 0,
      holdMs: 0,
      speed: 0.4,
    };
    const slowHud = document.getElementById('match-slowmo-hud');
    const slowCap = document.getElementById('match-slowmo-caption');
    const slowLabel = document.getElementById('match-slowmo-label');
    if (slowLabel) slowLabel.textContent = '慢放回放 · 0.4×';
    if (slowCap) slowCap.textContent = clip.title;
    if (slowHud) slowHud.hidden = false;
    this.renderMatchCanvas();
  }

  private pulseScorebugGoal(team: 'HOME' | 'AWAY'): void {
    const el = document.getElementById(team === 'HOME' ? 'bug-score-home' : 'bug-score-away');
    if (!el) return;
    el.classList.remove('is-score-pop');
    void el.offsetWidth;
    el.classList.add('is-score-pop');
    window.setTimeout(() => el.classList.remove('is-score-pop'), 580);
  }

  private buildHighlightPlayersMeta(sess: LiveMatchSession): HighlightPlayerMeta[] {
    return sess.state.players.map((rt, idx) => ({
      id: rt.player.id,
      slotIndex: rt.slotIndex,
      team: rt.team,
      name: rt.player.name,
      jerseyNumber: rt.phys.isGk ? 1 : this.getShirtNumber(rt.player, idx + 1),
      role: rt.role,
      brainSpecies: rt.player.brainSpecies,
      isGk: rt.phys.isGk,
    }));
  }

  private finishActiveSlowMo(): void {
    const sess = this.matchSession;
    if (!sess) return;
    sess.activeSlowMo = null;
    const slowHud = document.getElementById('match-slowmo-hud');
    if (slowHud) slowHud.hidden = true;
    this.renderMatchCanvas();
  }

  private stepLiveMatchFrame(dtMs: number): void {
    const sess = this.matchSession;
    if (!sess || sess.state.finished) return;

    // If an auto slow-motion replay is playing right on the match pitch, advance it smoothly
    if (sess.activeSlowMo) {
      const sm = sess.activeSlowMo;
      const msPerFrame = (1000 / 30) / sm.speed;
      sm.accumMs += dtMs;
      if (sm.accumMs >= msPerFrame) {
        const adv = Math.floor(sm.accumMs / msPerFrame);
        sm.accumMs -= adv * msPerFrame;
        if (sm.frameIdx + adv < sm.clip.frames.length) {
          sm.frameIdx += adv;
        } else {
          sm.frameIdx = Math.max(0, sm.clip.frames.length - 1);
          sm.holdMs += dtMs;
          if (sm.holdMs >= 360) {
            this.finishActiveSlowMo();
            return;
          }
        }
      }
      this.renderMatchCanvas();
      return;
    }

    if (sess.paused) return;

    // Auto-dismiss opt-in replay prompt pill cleanly after 4.5s if user ignores it
    if (sess.replayPrompt) {
      const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (nowMs >= sess.replayPrompt.expiresAtMs) {
        this.hideReplayPrompt();
      }
    }

    const ticksPerFrame = sess.speed; // 1x = 60Hz, 2x = 120Hz, 4x = 240Hz
    for (let k = 0; k < ticksPerFrame; k++) {
      if (sess.state.finished) break;
      stepMatchTick(sess.state, sess.brains, sess.diag);
      if (sess.state.tick % 2 === 0) {
        sess.highlightBuffer.push(captureHighlightFrameSnap(sess.state));
        if (sess.highlightBuffer.length > 210) {
          sess.highlightBuffer.shift();
        }
      }
    }

    // Track short ball trail
    sess.ballTrail.push({ x: sess.state.ball.x, y: sess.state.ball.y });
    if (sess.ballTrail.length > 10) sess.ballTrail.shift();

    // Detect newly scored goals, saves, shots, tackles, skills -> trigger audio + 60fps canvas juice!
    if (sess.state.events.length > sess.lastEventCount) {
      for (let i = sess.lastEventCount; i < sess.state.events.length; i++) {
        const ev = sess.state.events[i];
        const actorRt = ev.actorId ? sess.state.players.find((p) => p.player.id === ev.actorId) : undefined;
        const wx = actorRt ? actorRt.x : sess.state.ball.x;
        const wy = actorRt ? actorRt.y : sess.state.ball.y;

        if (ev.type === 'GOAL') {
          this.sound.play('goal_roar', { force: true });
          const scorer = actorRt?.player.name ?? '破门';
          const assister = ev.targetId
            ? sess.state.players.find((p) => p.player.id === ev.targetId)?.player.name
            : undefined;
          const scoringTeam = ev.team ?? 'HOME';
          const isOurs = scoringTeam === sess.userSide;
          const goalX = scoringTeam === 'HOME' ? 19.6 : -19.6;
          this.matchRenderer?.triggerImpact('GOAL', goalX, sess.state.ball.y, isOurs ? '#34D37E' : '#3B82C4');
          this.pulseScorebugGoal(scoringTeam);
          sess.goalFlash = {
            scorerName: scorer,
            team: scoringTeam,
            assistText: assister ? `助攻：${assister}` : undefined,
            progress: 1.0,
          };
          // Capture goal highlight after ~0.6s (always highest priority over pending SHOT/SAVE)
          sess.pendingHighlight = {
            triggerEvent: ev,
            triggerType: 'GOAL',
            fireAtTick: sess.state.tick + 36,
          };
          sess.lastPromptShotTick = sess.state.tick;
        } else if (ev.type === 'SAVE') {
          this.sound.play('gk_save');
          this.matchRenderer?.triggerImpact('SAVE', sess.state.ball.x, sess.state.ball.y);
          if (!sess.pendingHighlight || sess.pendingHighlight.triggerType === 'SHOT') {
            sess.pendingHighlight = {
              triggerEvent: ev,
              triggerType: 'SAVE',
              fireAtTick: sess.state.tick + 28,
            };
            sess.lastPromptShotTick = sess.state.tick;
          }
        } else if (ev.type === 'TACKLE') {
          this.matchRenderer?.triggerImpact('TACKLE', wx, wy);
        } else if (ev.type === 'DRIBBLE_BEAT') {
          this.sound.play('ball_kick', { volumeScale: 0.72 });
          this.matchRenderer?.triggerImpact('DRIBBLE_BEAT', wx, wy);
          if (actorRt) {
            sess.recentSkillCallout = {
              text: `${actorRt.player.name} · 变向过人！`,
              x: actorRt.x,
              y: actorRt.y - 2.3,
              expiresAtTick: sess.state.tick + 78,
            };
          }
        } else if (ev.type === 'WALL_PASS') {
          this.sound.play('ball_kick', { volumeScale: 0.85 });
          this.matchRenderer?.triggerImpact('DRIBBLE_BEAT', wx, wy, '#34D37E');
          if (actorRt) {
            sess.recentSkillCallout = {
              text: `${actorRt.player.name} · 撞墙二过一！`,
              x: actorRt.x,
              y: actorRt.y - 2.3,
              expiresAtTick: sess.state.tick + 84,
            };
          }
        } else if (ev.type === 'SHOT') {
          this.sound.play('ball_kick', { volumeScale: 1.0 });
          this.matchRenderer?.triggerImpact('SHOT', wx, wy);
          if (!sess.pendingHighlight && sess.state.tick - sess.lastPromptShotTick >= 150) {
            sess.pendingHighlight = {
              triggerEvent: ev,
              triggerType: 'SHOT',
              fireAtTick: sess.state.tick + 30,
            };
            sess.lastPromptShotTick = sess.state.tick;
          }
        } else if (ev.type === 'PASS') {
          this.sound.play('ball_kick', { volumeScale: 0.62 });
        }
      }
      sess.lastEventCount = sess.state.events.length;
      this.renderMatchTimeline();
    }

    // Extract highlight silently & show non-blocking opt-in prompt pill (NEVER auto-interrupt live match!)
    if (sess.pendingHighlight && (sess.state.tick >= sess.pendingHighlight.fireAtTick || sess.state.finished)) {
      const pend = sess.pendingHighlight;
      sess.pendingHighlight = null;
      const clip = extractHighlightClip({
        frames: sess.highlightBuffer,
        recentEvents: sess.state.events,
        playersMeta: this.buildHighlightPlayersMeta(sess),
        triggerEvent: pend.triggerEvent,
        triggerType: pend.triggerType,
        userTeam: sess.mode === 'exhibition' ? null : sess.userSide,
        homeName: sess.homeName,
        awayName: sess.awayName,
        homeMono:
          sess.userSide === 'HOME'
            ? this.season.clubMonogram || deriveClubMonogram(sess.homeName)
            : deriveClubMonogram(sess.homeName),
        awayMono:
          sess.userSide === 'AWAY'
            ? this.season.clubMonogram || deriveClubMonogram(sess.awayName)
            : deriveClubMonogram(sess.awayName),
        homeScore: sess.state.home.score,
        awayScore: sess.state.away.score,
        staminaEnabled: sess.state.config.stamina.enabled,
        durationTicks: sess.state.config.durationTicks,
      });

      this.savedClips = HighlightClipStore.save(clip);
      this.activeReplayId = clip.id;
      sess.matchHighlightIds.push(clip.id);
      this.renderHeader();

      if (this.settings.autoSlowMoReplay && !sess.state.finished && clip.frames.length >= 6) {
        this.showReplayPrompt(clip);
      }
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
      this.hideReplayPrompt();
      this.sound.stopAmbience();
      this.sound.play('fulltime_whistle', { force: true });
      this.renderMatchAll();
      this.showPostMatchSettlement();
    }
  }

  private showPostMatchSettlement(): void {
    const sess = this.matchSession;
    const overlay = document.getElementById('match-settlement-overlay');
    if (!sess || !overlay) return;

    const st = sess.state;
    const userIsHome = sess.userSide === 'HOME';
    const userGF = userIsHome ? st.home.score : st.away.score;
    const userGA = userIsHome ? st.away.score : st.home.score;
    const diff = userGF - userGA;
    const isWin = diff > 0;
    const isDraw = diff === 0;
    const stateCls = isWin ? 'is-win' : isDraw ? 'is-draw' : 'is-loss';
    const heroIcon = isWin ? '#icon-trophy' : isDraw ? '#icon-shield-draw' : '#icon-shield-loss';
    const heroTitle = isWin ? (diff >= 3 ? '大胜！' : '胜利！') : isDraw ? '平局' : '惜败';
    const ptsPill = isWin ? '+3 积分' : isDraw ? '+1 积分' : '0 积分';
    const sideLabel = userIsHome ? '我方 · 主场' : '我方 · 客场';

    const homeCrestHref = userIsHome ? '#icon-crest-home' : '#icon-crest-away';
    const awayCrestHref = userIsHome ? '#icon-crest-away' : '#icon-crest-home';
    const scoreBlockHtml = `
      <div class="settlement-score">
        <div class="settle-team settle-team--home">
          <svg width="30" height="34" aria-hidden="true"><use href="${homeCrestHref}"></use></svg>
          <div class="settle-team-meta">
            <strong class="settle-team-name">${sess.homeName}</strong>
            ${userIsHome ? `<span class="user-side-pill">${sideLabel}</span>` : `<span class="text-muted" style="font-size:11px">主队</span>`}
          </div>
        </div>
        <div class="settle-score-core">
          <span class="settle-score-num num-condensed ${userIsHome ? 'is-ours' : ''}">${st.home.score}</span>
          <span class="settle-score-sep">:</span>
          <span class="settle-score-num num-condensed ${!userIsHome ? 'is-ours' : ''}">${st.away.score}</span>
        </div>
        <div class="settle-team settle-team--away">
          <div class="settle-team-meta">
            <strong class="settle-team-name">${sess.awayName}</strong>
            ${!userIsHome ? `<span class="user-side-pill">${sideLabel}</span>` : `<span class="text-muted" style="font-size:11px">客队</span>`}
          </div>
          <svg width="30" height="34" aria-hidden="true"><use href="${awayCrestHref}"></use></svg>
        </div>
      </div>
    `;

    if (sess.mode === 'ladder' && sess.ladderMeta) {
      const lm = sess.ladderMeta;
      const deltaSign = lm.eloDelta >= 0 ? '+' : '';
      const eloBadge = `Elo ${deltaSign}${Math.round(lm.eloDelta)}`;
      if (isWin) {
        this.navDots.league = true;
        this.saveNavDots();
        this.renderNavDots();
      } else if (!isDraw) {
        this.navDots.training = true;
        this.navDots.market = true;
        this.saveNavDots();
        this.renderNavDots();
      }
      const coachGuideHtml = isWin
        ? `<div class="settle-coach-guide is-win">状态火热！全服天梯积分有增有减，去「联赛天梯」挑战真人冲榜吧！</div>`
        : !isDraw
          ? `<div class="settle-coach-guide is-loss">遇到强敌了？去「训练场」打磨过人/二过一与阵型，或去「转会市场」签下强援补齐短板！</div>`
          : '';
      const lossSecondaryHtml =
        !isWin && !isDraw
          ? `<div class="settle-secondary-actions">
               <button id="btn-ladder-go-training" class="btn-secondary" type="button">去训练场提升</button>
               <button id="btn-ladder-go-market" class="btn-secondary" type="button">去转会市场找人</button>
             </div>`
          : '';
      overlay.innerHTML = `
        <div class="settlement-card ${stateCls}">
          <div class="settle-hero">
            <div class="settle-hero-left">
              <span class="settle-hero-icon"><svg width="22" height="22" aria-hidden="true"><use href="${heroIcon}"></use></svg></span>
              <div>
                <h3 class="settle-hero-title">${heroTitle}</h3>
                <div class="settle-hero-sub">全服异步天梯权威实况 · ${userIsHome ? '主场' : '客场'}完赛${isWin && userGA === 0 ? ' · 零封对手' : ''}</div>
              </div>
            </div>
            <span class="settle-pts-pill num">${eloBadge}</span>
          </div>
          <div class="settle-body">
            ${scoreBlockHtml}
            <div class="settlement-rows">
              <div class="settlement-row settlement-row--total" style="padding-top:0;margin-top:0;border-top:0">
                <span>Elo 积分变动</span>
                <span class="num ${lm.eloDelta >= 0 ? 'text-accent' : 'text-danger'}">${Math.round(lm.eloBefore)} → ${Math.round(lm.eloAfter)}（${deltaSign}${Math.round(lm.eloDelta)}）</span>
              </div>
              <div class="settlement-row">
                <span class="text-muted">最新全服排名</span>
                <strong class="num text-gold">全服第 #${lm.newRank} 名</strong>
              </div>
              <div class="settlement-row">
                <span class="text-muted">60Hz 边缘权威校验</span>
                <span class="num text-sec">完全一致（${lm.authoritative.homeScore} : ${lm.authoritative.awayScore}）</span>
              </div>
            </div>
            ${coachGuideHtml}
            <button id="btn-ladder-return" class="btn-primary-cta" type="button">返回全服天梯榜</button>
            ${lossSecondaryHtml}
          </div>
        </div>
      `;
      overlay.hidden = false;
      document.getElementById('btn-ladder-return')?.addEventListener('click', () => {
        this.matchSession = null;
        overlay.hidden = true;
        this.leagueSubTab = 'online';
        void this.fetchLadderStandings(true);
        this.switchView('league');
      });
      document.getElementById('btn-ladder-go-training')?.addEventListener('click', () => {
        this.matchSession = null;
        overlay.hidden = true;
        this.switchView('training');
      });
      document.getElementById('btn-ladder-go-market')?.addEventListener('click', () => {
        this.matchSession = null;
        overlay.hidden = true;
        this.switchView('market');
      });
      return;
    }

    if (sess.mode === 'exhibition') {
      overlay.innerHTML = `
        <div class="settlement-card ${stateCls}">
          <div class="settle-hero">
            <div class="settle-hero-left">
              <span class="settle-hero-icon"><svg width="22" height="22" aria-hidden="true"><use href="${heroIcon}"></use></svg></span>
              <div>
                <h3 class="settle-hero-title">${heroTitle}</h3>
                <div class="settle-hero-sub">跨算法流派对抗赛 · 终场哨响</div>
              </div>
            </div>
            <span class="settle-pts-pill">展示赛</span>
          </div>
          <div class="settle-body">
            ${scoreBlockHtml}
            <div class="settlement-rows">
              <div class="settlement-row"><span class="text-muted">比赛性质</span><span>同物理引擎展示赛 · 不计入联赛积分与金币</span></div>
            </div>
            <button id="btn-exh-return" class="btn-primary-cta" type="button">返回联赛天梯与流派榜</button>
          </div>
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

    const div = this.season.division;
    const matchPrize = isWin ? MATCH_PRIZES[div].win : isDraw ? MATCH_PRIZES[div].draw : MATCH_PRIZES[div].loss;
    const goalBonus = Math.min(userGF, GOAL_BONUS_CAP) * GOAL_BONUS_PER_GOAL;
    const sponsor = SPONSOR_INCOME[div];
    const grossIncome = matchPrize + goalBonus + sponsor;
    const wages = this.season.weeklyWageLiability;
    const netCash = grossIncome - wages;
    const netStr = netCash >= 0 ? `+¥${netCash.toLocaleString('en-US')}` : `-¥${Math.abs(netCash).toLocaleString('en-US')}`;
    const prizeDetail = `${isWin ? '胜场' : isDraw ? '平局' : '参赛'} ¥${matchPrize}${goalBonus > 0 ? ` + 进球 ¥${goalBonus}` : ''} + 赞助 ¥${sponsor}`;
    const heroSub = `${DIVISION_NAMES[div]} · 第 ${this.season.week} 轮 · ${userIsHome ? '主场' : '客场'}完赛${isWin && userGA === 0 ? ' · 零封对手' : ''}`;

    if (isWin) {
      this.navDots.league = true;
      this.saveNavDots();
      this.renderNavDots();
    } else if (!isDraw) {
      this.navDots.training = true;
      this.navDots.market = true;
      this.saveNavDots();
      this.renderNavDots();
    }

    const isSeasonEnd = this.season.week >= LEAGUE_ROUNDS_PER_SEASON;
    const coachGuideHtml = isWin
      ? `<div class="settle-coach-guide is-win">状态火热！全服天梯积分有增有减，去「联赛天梯」挑战真人冲榜吧！</div>`
      : !isDraw
        ? `<div class="settle-coach-guide is-loss">遇到强敌了？去「训练场」打磨过人/二过一与阵型，或去「转会市场」签下强援补齐短板！</div>`
        : '';

    const secondaryActionsHtml = isSeasonEnd
      ? ''
      : isWin
        ? `<div class="settle-secondary-actions settle-secondary-actions--single">
             <button id="btn-settle-go-league" class="btn-secondary" type="button">结算并去冲天梯</button>
           </div>`
        : !isDraw
          ? `<div class="settle-secondary-actions">
               <button id="btn-settle-go-training" class="btn-secondary" type="button">去训练场提升</button>
               <button id="btn-settle-go-market" class="btn-secondary" type="button">去转会市场找人</button>
             </div>`
          : '';

    const replayBtnHtml =
      sess.matchHighlightIds.length > 0
        ? `<div class="settle-secondary-actions settle-secondary-actions--single">
             <button id="btn-settle-view-replays" class="btn-secondary" type="button">本场精彩回放 (${sess.matchHighlightIds.length})</button>
           </div>`
        : '';

    overlay.innerHTML = `
      <div class="settlement-card ${stateCls}">
        <div class="settle-hero">
          <div class="settle-hero-left">
            <span class="settle-hero-icon"><svg width="22" height="22" aria-hidden="true"><use href="${heroIcon}"></use></svg></span>
            <div>
              <h3 class="settle-hero-title">${heroTitle}</h3>
              <div class="settle-hero-sub">${heroSub}</div>
            </div>
          </div>
          <span class="settle-pts-pill num">${ptsPill}</span>
        </div>
        <div class="settle-body">
          ${scoreBlockHtml}
          <div class="settlement-rows">
            <div class="settlement-row">
              <span class="text-muted">本轮奖金（${prizeDetail}）</span>
              <span class="num text-accent fw-700">+¥${grossIncome.toLocaleString('en-US')}</span>
            </div>
            <div class="settlement-row">
              <span class="text-muted">本周球队薪资</span>
              <span class="num text-danger">-¥${wages.toLocaleString('en-US')}</span>
            </div>
            <div class="settlement-row settlement-row--total">
              <span>预计本轮净收益</span>
              <span class="num ${netCash >= 0 ? 'text-accent' : 'text-danger'}">${netStr}</span>
            </div>
            <div class="settlement-row">
              <span class="text-muted">首发默契 & 下轮训练站位</span>
              <span class="text-gold">默契 +2%~8% · 自动沿用</span>
            </div>
          </div>
          ${coachGuideHtml}
          <button id="btn-settle-week" class="btn-primary-cta" type="button">${isSeasonEnd ? '结算本轮 · 进入休赛期' : '结算本轮 · 备战下一轮'}</button>
          ${secondaryActionsHtml}
          ${replayBtnHtml}
        </div>
      </div>
    `;
    overlay.hidden = false;

    const finalizeLeagueSettlement = (destView: NavViewId, openOnlineLadder = false): void => {
      if (sess.settled) return;
      sess.settled = true;
      const latestClipId = sess.matchHighlightIds[sess.matchHighlightIds.length - 1] ?? null;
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
      this.lastPairPreviewKey = '';
      this.refreshTrainingPreview(true);
      const nextView: NavViewId = this.season.phase === 'OFFSEASON' ? 'league' : destView;
      if (destView === 'replays' && latestClipId) {
        this.activeReplayId = latestClipId;
        this.replayPlayback.frameIdx = 0;
        this.replayPlayback.playing = true;
      }
      if (openOnlineLadder && nextView === 'league' && this.isOnlineRuntime() && this.season.phase !== 'OFFSEASON') {
        this.leagueSubTab = 'online';
      }
      this.switchView(nextView);
      if (shouldPromptClubRename(this.season)) {
        this.openClubRenameModal(true);
      }
    };

    document.getElementById('btn-settle-week')?.addEventListener('click', () => {
      finalizeLeagueSettlement('squad', false);
    });
    document.getElementById('btn-settle-go-league')?.addEventListener('click', () => {
      finalizeLeagueSettlement('league', true);
    });
    document.getElementById('btn-settle-go-training')?.addEventListener('click', () => {
      finalizeLeagueSettlement('training', false);
    });
    document.getElementById('btn-settle-go-market')?.addEventListener('click', () => {
      finalizeLeagueSettlement('market', false);
    });
    document.getElementById('btn-settle-view-replays')?.addEventListener('click', () => {
      finalizeLeagueSettlement('replays', false);
    });
  }

  private renderMatchAll(): void {
    this.renderMatchHeader();
    this.renderMatchTrainingBanner();
    this.renderMatchTimeline();
    this.renderMatchSpeciesDigest();
    this.renderMatchDock();
    this.renderMatchCanvas();
  }

  private renderMatchTrainingBanner(): void {
    const bannerEl = document.getElementById('match-training-banner');
    if (!bannerEl) return;
    const sess = this.matchSession;
    const rep = this.season.lastTrainingReport;
    if (
      !sess ||
      sess.mode !== 'league' ||
      !rep ||
      rep.season !== this.season.season ||
      rep.week !== this.season.week ||
      rep.highlights.length === 0
    ) {
      bannerEl.hidden = true;
      bannerEl.innerHTML = '';
      return;
    }
    bannerEl.hidden = false;
    bannerEl.innerHTML = `
      <div class="match-training-banner-title">今日训练生效 · 第 ${rep.week} 轮（${rep.totalActivePlayers} 人参训）</div>
      ${rep.highlights
        .slice(0, 3)
        .map((line) => `<div class="match-training-banner-line">${this.localizeTrainingHighlight(line)}</div>`)
        .join('')}
    `;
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
    if (hForm) hForm.textContent = `${FORMATION_LABELS[st.home.formation]} · ${MENTALITY_CONFIG[st.home.mentality].labelZh}`;
    if (aForm) aForm.textContent = `${FORMATION_LABELS[st.away.formation]} · ${MENTALITY_CONFIG[st.away.mentality].labelZh}`;
    if (hScore) hScore.textContent = String(st.home.score);
    if (aScore) aScore.textContent = String(st.away.score);
    if (clockEl) clockEl.textContent = `${mm}:${ss}`;
    if (halfEl) halfEl.textContent = st.finished ? '终场' : st.half === 1 ? '上半场' : '下半场';

    const isUserHome = sess.userSide === 'HOME';
    const isManagedSide = sess.mode === 'league' || sess.mode === 'ladder';
    const bugEl = document.getElementById('broadcast-bug');
    if (bugEl) bugEl.dataset.userSide = isManagedSide ? sess.userSide : 'HOME';

    const homeBlock = document.getElementById('bug-home-block');
    const awayBlock = document.getElementById('bug-away-block');
    homeBlock?.classList.toggle('is-user-team', isManagedSide && isUserHome);
    awayBlock?.classList.toggle('is-user-team', isManagedSide && !isUserHome);

    const homeSideTag = document.getElementById('bug-home-side-tag');
    const awaySideTag = document.getElementById('bug-away-side-tag');
    if (homeSideTag) {
      homeSideTag.hidden = !(isManagedSide && isUserHome);
      homeSideTag.textContent = '我方 · 主场';
    }
    if (awaySideTag) {
      awaySideTag.hidden = !(isManagedSide && !isUserHome);
      awaySideTag.textContent = '我方 · 客场';
    }

    // Place Red User Crest (#icon-crest-home) on OUR club side and Blue Rival Crest (#icon-crest-away) on Opponent side
    const homeCrestUse = document.getElementById('bug-home-crest-use');
    const awayCrestUse = document.getElementById('bug-away-crest-use');
    const homeCrestHref = !isManagedSide || isUserHome ? '#icon-crest-home' : '#icon-crest-away';
    const awayCrestHref = !isManagedSide || isUserHome ? '#icon-crest-away' : '#icon-crest-home';
    homeCrestUse?.setAttribute('href', homeCrestHref);
    awayCrestUse?.setAttribute('href', awayCrestHref);

    const homeMonoEl = document.getElementById('crest-home-mono');
    const awayMonoEl = document.getElementById('crest-away-mono');
    if (homeMonoEl) {
      homeMonoEl.textContent = isManagedSide
        ? (sess.mode === 'ladder' && sess.ladderMeta
            ? (isUserHome ? sess.ladderMeta.homeSnapshot.clubMonogram : sess.ladderMeta.awaySnapshot.clubMonogram)
            : this.season.clubMonogram)
        : deriveClubMonogram(sess.homeName);
    }
    if (awayMonoEl) {
      const oppName = isUserHome ? sess.awayName : sess.homeName;
      awayMonoEl.textContent =
        sess.mode === 'ladder' && sess.ladderMeta
          ? (isUserHome ? sess.ladderMeta.awaySnapshot.clubMonogram : sess.ladderMeta.homeSnapshot.clubMonogram)
          : deriveClubMonogram(isManagedSide ? oppName : sess.awayName);
    }

    const matchSoundBtn = document.getElementById('btn-match-sound-toggle');
    if (matchSoundBtn) {
      matchSoundBtn.textContent = `音效：${this.settings.soundEnabled ? '开' : '关'}`;
      matchSoundBtn.classList.toggle('is-on', this.settings.soundEnabled);
    }

    // Compact live stats (flank progression reflects OUR team in both Home and Away games!)
    const hTouch = Math.max(1, sess.diag.homeTotalTouches);
    const aTouch = Math.max(1, sess.diag.awayTotalTouches);
    const hPoss = Math.round((hTouch / (hTouch + aTouch)) * 100);
    const hShotsOn = st.players.filter((p) => p.team === 'HOME').reduce((s, p) => s + p.shotsOnTarget, 0);
    const aShotsOn = st.players.filter((p) => p.team === 'AWAY').reduce((s, p) => s + p.shotsOnTarget, 0);
    const flankPct =
      sess.userSide === 'HOME'
        ? Math.round((sess.diag.homeWingTouches / hTouch) * 100)
        : Math.round((sess.diag.awayWingTouches / aTouch) * 100);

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
      .filter(
        (e) =>
          e.type === 'GOAL' ||
          e.type === 'SAVE' ||
          e.type === 'DRIBBLE_BEAT' ||
          e.type === 'WALL_PASS' ||
          e.type === 'SHOUT' ||
          e.type === 'TACTIC' ||
          e.type === 'SUB' ||
          e.type === 'HALFTIME',
      )
      .slice(-16)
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
      } else if (ev.type === 'DRIBBLE_BEAT') {
        const actor = nameOf(ev.actorId);
        const victim = ev.targetId ? nameOf(ev.targetId) : null;
        rows.push(`
          <div class="timeline-item timeline-item--skill">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline"><svg width="12" height="12" style="color:#EAB348"><use href="#icon-star"></use></svg>${actor} · 1v1 变向过人</span>
              <span class="timeline-sub">${victim ? `加速晃开 ${victim} 撕开防线` : '节奏变化突破防线'}</span>
            </div>
          </div>
        `);
      } else if (ev.type === 'WALL_PASS') {
        const passer = nameOf(ev.actorId);
        const partner = ev.targetId ? nameOf(ev.targetId) : null;
        rows.push(`
          <div class="timeline-item timeline-item--skill">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline"><svg width="12" height="12" style="color:#34D37E"><use href="#icon-star"></use></svg>${partner ? `${passer} × ${partner}` : passer} · 撞墙二过一</span>
              <span class="timeline-sub">一脚斜传穿透防线直插空当</span>
            </div>
          </div>
        `);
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
      } else if (ev.type === 'SHOUT' || ev.type === 'TACTIC') {
        const isForm = ev.detail?.startsWith('FORMATION:');
        const isMent = ev.detail?.startsWith('MENTALITY:');
        const label = isForm
          ? `变阵 ${FORMATION_LABELS[ev.detail!.replace('FORMATION:', '') as FormationId]}`
          : isMent
            ? `策略 ${MENTALITY_CONFIG[ev.detail!.replace('MENTALITY:', '') as MentalityId]?.labelZh ?? ev.detail}`
            : `启动「${SHOUT_META.find((s) => s.id === ev.detail)?.title ?? ev.detail}」`;
        rows.push(`
          <div class="timeline-item">
            <span class="timeline-min num">${min}'</span>
            <div class="timeline-body">
              <span class="timeline-headline">主帅指令：${label}</span>
              <span class="timeline-sub">即时调整场上阵型与攻防策略</span>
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
    const isLockedLadder = sess.mode === 'ladder';
    const dockEl = document.querySelector('.touchline-dock');
    dockEl?.classList.toggle('is-ladder-locked', isLockedLadder);

    // 1. Live Formation + 3 Tactical Mentalities switcher
    const curFormEl = document.getElementById('dock-current-formation');
    if (curFormEl) {
      curFormEl.innerHTML = isLockedLadder
        ? `<span class="ladder-lock-pill">全服天梯权威实况 · 赛前战术已锁定</span>`
        : `${userTeam.formation} · ${MENTALITY_CONFIG[userTeam.mentality].labelZh}`;
    }

    const formGrid = document.getElementById('dock-formation-grid');
    if (formGrid) {
      formGrid.innerHTML = (['1-2-1', '2-2', '2-1-1', '3-1'] as FormationId[])
        .map((fid) => {
          const sel = userTeam.formation === fid;
          return `
            <button class="formation-btn ${sel ? 'is-selected' : ''}" data-live-form="${fid}" ${isLockedLadder ? 'disabled' : ''} type="button">
              <span class="formation-code num">${fid}</span>
              <span class="formation-name">${FORMATION_SHORT_DESC[fid]}</span>
            </button>
          `;
        })
        .join('');
      if (!isLockedLadder) {
        formGrid.querySelectorAll<HTMLButtonElement>('[data-live-form]').forEach((b) => {
          b.addEventListener('click', () => this.triggerUserFormationSwitch(b.dataset.liveForm as FormationId));
        });
      }
    }

    const mentGrid = document.getElementById('dock-mentality-grid');
    if (mentGrid) {
      mentGrid.innerHTML = MENTALITY_ORDER.map((m) => {
        const sel = userTeam.mentality === m;
        const ui = MENTALITY_UI[m];
        return `
          <button class="mentality-btn ${ui.cls} ${sel ? 'is-selected' : ''}" data-live-mentality="${m}" ${isLockedLadder ? 'disabled' : ''} type="button" title="${MENTALITY_CONFIG[m].shortDescZh}">
            <span class="mentality-btn-title">${ui.title}</span>
            <span class="mentality-btn-sub">${ui.sub}</span>
          </button>
        `;
      }).join('');
      if (!isLockedLadder) {
        mentGrid.querySelectorAll<HTMLButtonElement>('[data-live-mentality]').forEach((b) => {
          b.addEventListener('click', () => this.triggerUserMentalitySwitch(b.dataset.liveMentality as MentalityId));
        });
      }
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
          <button class="shout-card ${isAct ? 'is-active' : ''}" data-live-shout="${sh.id}" ${isLockedLadder ? 'disabled' : ''} type="button">
            <div class="shout-head"><span class="keycap num">${sh.key}</span><span class="shout-name">${sh.title}</span></div>
            <div class="shout-eff">${sh.eff}</div>
            ${
              isAct
                ? `<div class="shout-progress-row">
                    <div class="progress-track"><div class="progress-fill progress-fill--accent" style="width:${progPct}%"></div></div>
                    <span class="num text-accent fw-700" style="font-size:11.5px">${remSec}s</span>
                  </div>
                  <div class="shout-foot">生效中 · 剩余 ${userTeam.shoutsLeft}/3</div>`
                : `<div class="shout-foot">${isLockedLadder ? '权威实况已锁定' : `${onCd ? `冷却 ${cdSec}s · ` : ''}剩余 ${userTeam.shoutsLeft}/3`}</div>`
            }
          </button>
        `;
      }).join('');

      if (!isLockedLadder) {
        shoutGrid.querySelectorAll<HTMLButtonElement>('[data-live-shout]').forEach((b) => {
          b.addEventListener('click', () => this.triggerUserShout(b.dataset.liveShout as ShoutId));
        });
      }
    }

    // 3. Generalized Live Substitution Bench
    const targetChip = document.getElementById('sub-selected-chip');
    const targetText = document.getElementById('sub-target-text');
    const remEl = document.getElementById('sub-remaining-count');
    if (remEl) remEl.textContent = isLockedLadder ? '已锁定' : `${Math.max(0, 3 - userTeam.subsUsed)}/3`;

    const selectedRt =
      !isLockedLadder && sess.selectedSubOutId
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
        subList.innerHTML = `<div class="text-muted" style="padding:14px 4px;font-size:12px">${
          sess.mode === 'ladder'
            ? '全服天梯权威实况：赛前阵容与战术已锁定，支持 1×/2×/4×、暂停、视角切换与踢完本场'
            : sess.mode === 'exhibition'
              ? '展示赛模式不设替补换人'
              : '替补席已全部登场'
        }</div>`;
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
    if (sess.activeSlowMo) {
      this.matchRenderer.renderReplayClip(sess.activeSlowMo.clip, sess.activeSlowMo.frameIdx, {
        speedLabel: `${sess.activeSlowMo.speed}×`,
        showSlowMoBadge: true,
      });
      return;
    }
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

    // Build tactical overlay vectors from active commitments & pending passes
    const overlays: TacticalOverlayVector[] = [];
    let skillCallout: { text: string; x: number; y: number } | null = null;

    if (sess.recentSkillCallout) {
      if (st.tick <= sess.recentSkillCallout.expiresAtTick) {
        skillCallout = {
          text: sess.recentSkillCallout.text,
          x: sess.recentSkillCallout.x,
          y: sess.recentSkillCallout.y,
        };
      } else {
        sess.recentSkillCallout = null;
      }
    }

    if (sess.displayMode !== 'live') {
      for (const rt of st.players) {
        if (rt.pendingPass) {
          const act = rt.pendingPass.action;
          overlays.push({
            kind: 'pass_predict',
            from: { x: st.ball.x, y: st.ball.y },
            to: { x: act.targetX, y: act.targetY },
          });
          if (!skillCallout) {
            skillCallout = {
              text: '高速斜塞 · 触发',
              x: (st.ball.x + act.targetX) / 2,
              y: (st.ball.y + act.targetY) / 2 - 2.0,
            };
          }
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
      staminaEnabled: sess.state.config.stamina.enabled,
      userTeam: sess.mode === 'league' || sess.mode === 'ladder' ? sess.userSide : null,
      showSchoolTrim: true,
      players: tokens,
      ball: { x: st.ball.x, y: st.ball.y, trail: sess.ballTrail },
      overlays,
      skillCallout,
      goalFlash: sess.goalFlash,
    });
  }

  // --------------------------------------------------------------------------
  // TAB 3: SQUAD & TACTICS (DRAG-ONLY SWAPS, SHARED PLAYER PROFILE MODAL)
  // --------------------------------------------------------------------------

  private getPlayerSellEligibility(player: Player): {
    canSell: boolean;
    saleValue: number;
    reason: string | null;
    shortReason: string | null;
  } {
    const saleValue = computeSaleValue(player);
    if (player.academyRescue) {
      return { canSell: false, saleValue, reason: '青训应急球员不可出售', shortReason: '青训保护' };
    }
    if (this.season.roster.length <= MIN_SQUAD_SIZE) {
      return {
        canSell: false,
        saleValue,
        reason: `阵容至少保留 ${MIN_SQUAD_SIZE} 名球员，无法出售`,
        shortReason: `至少保留 ${MIN_SQUAD_SIZE} 人`,
      };
    }
    const gkCount = this.season.roster.filter((p) => p.position === 'GK').length;
    const ofCount = this.season.roster.filter((p) => p.position === 'OUTFIELD').length;
    if (player.position === 'GK' && gkCount <= MIN_GK_COUNT) {
      return { canSell: false, saleValue, reason: '至少需要保留 1 名门将，无法出售', shortReason: '唯一门将' };
    }
    if (player.position === 'OUTFIELD' && ofCount <= MIN_OUTFIELD_COUNT) {
      return {
        canSell: false,
        saleValue,
        reason: `至少需要保留 ${MIN_OUTFIELD_COUNT} 名外场球员，无法出售`,
        shortReason: `至少保留 ${MIN_OUTFIELD_COUNT} 名外场`,
      };
    }
    return { canSell: true, saleValue, reason: null, shortReason: null };
  }

  private openPlayerProfileModal(playerId: PlayerId): void {
    const player = this.season.roster.find((p) => p.id === playerId);
    if (!player) return;
    this.profileModalPlayerId = playerId;
    const modal = document.getElementById('player-profile-modal');
    if (modal) modal.hidden = false;
    this.renderPlayerProfileModal();
    this.syncSquadModalHighlight();
  }

  private closePlayerProfileModal(): void {
    this.profileModalPlayerId = null;
    const modal = document.getElementById('player-profile-modal');
    if (modal) modal.hidden = true;
    this.syncSquadModalHighlight();
  }

  private syncSquadModalHighlight(): void {
    document.querySelectorAll<HTMLElement>('#view-squad [data-squad-card]').forEach((el) => {
      const pid = el.getAttribute('data-squad-card');
      el.classList.toggle('is-modal-open', Boolean(this.profileModalPlayerId && pid === this.profileModalPlayerId));
    });
  }

  private renderPlayerProfileModal(): void {
    const headerInfo = document.getElementById('player-profile-modal-header-info');
    const body = document.getElementById('player-profile-modal-body');
    if (!headerInfo || !body) return;
    const pid = this.profileModalPlayerId;
    const selPlayer = pid ? this.season.roster.find((p) => p.id === pid) : null;
    if (!selPlayer) {
      this.closePlayerProfileModal();
      return;
    }

    const starters = getActiveStarters(this.season);
    const lineupMap = this.season.activeTactics.lineup as Record<string, PlayerId>;
    let roleLabel = selPlayer.position === 'GK' ? 'GK' : '替补';
    for (const [role, mappedId] of Object.entries(lineupMap)) {
      if (mappedId === selPlayer.id) {
        roleLabel = role;
        break;
      }
    }
    const isStarter = starters.some((p) => p.id === selPlayer.id);
    const badgeLabel = isStarter ? roleLabel : selPlayer.position === 'GK' ? 'GK 替补' : '替补';
    const badgeCls = this.getPosBadgeClass(selPlayer.position === 'GK' ? 'GK' : roleLabel);
    const stam = Math.round(selPlayer.preMatchFitness * 100);
    const sellElig = this.getPlayerSellEligibility(selPlayer);

    const pairs = this.season.roster
      .filter((o) => o.id !== selPlayer.id && o.position === 'OUTFIELD')
      .map((o) => ({ o, c: getPairChem(this.season.pairChemistry, selPlayer.id, o.id) }))
      .filter((x) => x.c > 0)
      .sort((a, b) => b.c - a.c)
      .slice(0, 2);

    headerInfo.innerHTML = `
      <div class="player-profile-title-row">
        <span class="pos-badge ${badgeCls}">${badgeLabel}</span>
        <h3 id="player-profile-modal-title" class="panel-title">${selPlayer.name} · ${selPlayer.archetypeTag}</h3>
        ${renderSchoolBadgeHtml(selPlayer.brainSpecies)}
      </div>
      <div class="player-profile-meta-row">
        <span>总评 <strong class="num text-ink">${getPlayerOverall(selPlayer)}</strong></span>
        <span>${selPlayer.age} 岁</span>
        <span>合同 <strong class="num text-ink">¥${selPlayer.contractValue}</strong></span>
        <span>周薪 <strong class="num">¥${selPlayer.weeklyWage}</strong></span>
        ${
          this.settings.staminaEnabled
            ? `<span class="stamina-mini">体能
                 <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stam}%;background:${this.getStaminaColor(stam)}"></span></span>
                 <span class="stamina-pct num">${stam}%</span>
               </span>`
            : ''
        }
        ${this.renderNewArrivalPillHtml(selPlayer)}
        ${this.renderSkillPillsHtml(selPlayer)}
      </div>
    `;

    body.innerHTML = `
      <div class="player-profile-grid">
        <div class="player-profile-radar-col">
          <div class="section-head" style="width:100%;margin-bottom:2px">
            <h4 class="section-title">六维能力画像</h4>
            <span class="num text-muted" style="font-size:11.5px">总和 ${getPlayerStatSum(selPlayer)}</span>
          </div>
          <div id="profile-modal-radar-box" class="radar-mount"></div>
        </div>
        <div class="player-profile-details-col">
          ${
            selPlayer.position === 'OUTFIELD'
              ? `<div>
                   <div class="section-head" style="margin-bottom:6px">
                     <h4 class="section-title">四维球风倾向</h4>
                   </div>
                   <div id="profile-modal-playstyle-box" class="playstyle-mount"></div>
                 </div>`
              : `<div class="player-profile-gk-note">
                   门将专注于扑救反应、出击覆盖、手控球与发球组织；可通过「个人专项场」或「全队合练场」继续提升关键属性。
                 </div>`
          }
          <div>
            <div class="section-head" style="margin-bottom:6px">
              <h4 class="section-title">切换 AI 决策流派（实时实验）</h4>
            </div>
            <div class="species-picker">
              ${PHASE1_SPECIES.map(
                (sp) => `
                <button class="species-opt ${selPlayer.brainSpecies === sp ? 'is-active' : ''}" data-profile-set-species="${sp}" type="button">
                  ${SCHOOL_META[sp].label}
                </button>
              `,
              ).join('')}
            </div>
          </div>
          ${
            pairs.length > 0
              ? `<div class="digest-rows">
                   ${pairs
                     .map(
                       ({ o, c }) =>
                         `<div class="digest-row"><span class="text-muted">默契 · ${o.name}</span><strong class="text-gold num">Lv.${getPairChemistryLevel(c)} (${Math.round(c * 100)}%)</strong></div>`,
                     )
                     .join('')}
                 </div>`
              : ''
          }
        </div>
      </div>
      <div class="player-profile-sell-bar">
        <span class="player-profile-sell-note ${sellElig.canSell ? '' : 'is-blocked'}">
          ${
            sellElig.canSell
              ? `按合同价 65% 回收（¥${sellElig.saleValue}）· 本周薪资需至周末结算`
              : sellElig.reason
          }
        </span>
        <div class="player-profile-sell-actions">
          <button id="btn-player-profile-sell" class="btn-profile-sell" type="button" ${sellElig.canSell ? '' : `disabled title="${sellElig.reason ?? ''}"`}>
            ${sellElig.canSell ? `出售球员 · 回收 ¥${sellElig.saleValue}` : `无法出售 · ${sellElig.shortReason ?? '不可出售'}`}
          </button>
          <button id="btn-player-profile-footer-close" class="btn-secondary" style="height:36px" type="button">关闭</button>
        </div>
      </div>
    `;

    const rBox = document.getElementById('profile-modal-radar-box');
    if (rBox) {
      mountRadar(rBox, {
        position: selPlayer.position,
        primary: selPlayer.stats,
        width: 266,
        height: 196,
        staminaEnabled: this.settings.staminaEnabled,
      });
    }
    const pBox = document.getElementById('profile-modal-playstyle-box');
    if (pBox && selPlayer.position === 'OUTFIELD') {
      mountPlaystyleSpectrum(pBox, { current: selPlayer.style });
    }

    body.querySelectorAll<HTMLButtonElement>('[data-profile-set-species]').forEach((b) => {
      b.addEventListener('click', () => {
        const sp = b.dataset.profileSetSpecies as BrainSpeciesId;
        const idx = this.season.roster.findIndex((p) => p.id === selPlayer.id);
        if (idx >= 0) {
          this.season.roster[idx] = { ...this.season.roster[idx], brainSpecies: sp };
          this.saveSeason();
          this.refreshTrainingPreview();
          if (this.activeView === 'squad') this.renderSquadView();
          else if (this.activeView === 'market') this.renderMarketView();
          this.renderPlayerProfileModal();
          this.showToast(`${selPlayer.name} 已切换至「${SCHOOL_META[sp].label}」流派`);
        }
      });
    });

    document.getElementById('btn-player-profile-sell')?.addEventListener('click', () => {
      this.handleSellRosterPlayer(selPlayer.id, true);
    });
    document.getElementById('btn-player-profile-footer-close')?.addEventListener('click', () => {
      this.closePlayerProfileModal();
    });
  }

  private handleSellRosterPlayer(playerId: PlayerId, fromModal: boolean): void {
    const res = sellRosterPlayer(this.season, playerId);
    if (!res.ok) {
      this.showToast(res.error ?? '无法出售');
      return;
    }
    this.season = res.state;
    this.saveSeason();
    this.syncDefaultTrainingSelections();
    this.refreshTrainingPreview();
    if (fromModal || this.profileModalPlayerId === playerId) {
      this.closePlayerProfileModal();
    }
    this.renderHeader();
    if (this.activeView === 'squad') {
      this.renderSquadView();
    } else if (this.activeView === 'market') {
      this.renderMarketView();
    } else {
      this.renderSquadView();
      this.renderMarketView();
    }
    this.showToast(`已出售 ${res.data?.player.name}，回收 ¥${res.data?.saleValue ?? 0}`);
  }

  private renderSquadTacticalPitchHtml(
    starters: readonly Player[],
    formation: FormationId,
    mentality: MentalityId,
  ): string {
    const W = 680;
    const H = 340;
    const padX = 28;
    const padY = 20;
    const fw = W - padX * 2;
    const fh = H - padY * 2;
    const tpl = FORMATION_TEMPLATES[formation];
    const mSpec = MENTALITY_CONFIG[mentality];
    const lineupMap = this.season.activeTactics.lineup as Record<string, PlayerId>;

    const xScale = mentality === 'PARK_THE_BUS' ? 0.86 : mentality === 'ALL_OUT_ATTACK' ? 1.05 : 1.0;
    const mapX = (wx: number) => padX + ((Math.max(-18.5, Math.min(18.0, wx)) + 20) / 40) * fw;
    const mapY = (wy: number) => padY + ((Math.max(-10.2, Math.min(10.2, wy)) + 12) / 24) * fh;

    interface PitchNode {
      player: Player;
      role: string;
      sx: number;
      sy: number;
      num: number;
    }

    const nodes: PitchNode[] = [];
    const gk = starters.find((p) => p.position === 'GK') ?? starters[0];
    if (gk) {
      const gkX = mentality === 'ALL_OUT_ATTACK' ? -15.8 : mentality === 'PARK_THE_BUS' ? -17.6 : -16.8;
      nodes.push({
        player: gk,
        role: 'GK',
        sx: mapX(gkX),
        sy: mapY(0),
        num: this.getShirtNumber(gk, 1),
      });
    }

    const usedIds = new Set<PlayerId>(gk ? [gk.id] : []);
    const remainingOutfield = starters.filter((p) => p.position === 'OUTFIELD');
    let fallbackIdx = 0;

    for (let i = 0; i < tpl.outfieldAnchors.length; i++) {
      const anc = tpl.outfieldAnchors[i];
      const mappedId = lineupMap[anc.role];
      let pl = starters.find((p) => p.id === mappedId && !usedIds.has(p.id));
      if (!pl) {
        while (fallbackIdx < remainingOutfield.length && usedIds.has(remainingOutfield[fallbackIdx].id)) {
          fallbackIdx++;
        }
        pl = remainingOutfield[fallbackIdx++];
      }
      if (!pl) continue;
      usedIds.add(pl.id);
      const wx = anc.x * xScale + mSpec.offsetX;
      const wy = anc.y;
      nodes.push({
        player: pl,
        role: anc.role,
        sx: mapX(wx),
        sy: mapY(wy),
        num: this.getShirtNumber(pl, i + 2),
      });
    }

    // Formation skeleton lines (connecting outfielders in shape order)
    const outfieldNodes = nodes.slice(1);
    const skeletonLines: string[] = [];
    for (let i = 0; i < outfieldNodes.length; i++) {
      for (let j = i + 1; j < outfieldNodes.length; j++) {
        const a = outfieldNodes[i];
        const b = outfieldNodes[j];
        skeletonLines.push(
          `<line x1="${a.sx.toFixed(1)}" y1="${a.sy.toFixed(1)}" x2="${b.sx.toFixed(1)}" y2="${b.sy.toFixed(1)}" stroke="rgba(238,246,240,0.18)" stroke-width="1.3" stroke-dasharray="5 5" />`,
        );
      }
    }

    // Warm gold pair-chemistry link arcs between starters with Lv.2+ chemistry (curved away from center to avoid CAM overlap)
    const chemLinks: string[] = [];
    for (let i = 0; i < outfieldNodes.length; i++) {
      for (let j = i + 1; j < outfieldNodes.length; j++) {
        const a = outfieldNodes[i];
        const b = outfieldNodes[j];
        const chem = getPairChem(this.season.pairChemistry, a.player.id, b.player.id);
        const lv = getPairChemistryLevel(chem);
        if (lv >= 2) {
          const mx = (a.sx + b.sx) / 2;
          const my = (a.sy + b.sy) / 2;
          const bowY = my >= padY + fh / 2 ? 32 : -32;
          const cx = mx;
          const cy = Math.max(padY + 26, Math.min(padY + fh - 20, my + bowY));
          const lx = (a.sx + 2 * cx + b.sx) / 4;
          const ly = (a.sy + 2 * cy + b.sy) / 4;
          chemLinks.push(`
            <path d="M ${a.sx.toFixed(1)} ${a.sy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b.sx.toFixed(1)} ${b.sy.toFixed(1)}" fill="none" stroke="#EAB348" stroke-width="2.1" stroke-dasharray="6 4" stroke-opacity="0.88" />
            <rect x="${(lx - 26).toFixed(1)}" y="${(ly - 9).toFixed(1)}" width="52" height="18" rx="9" fill="rgba(22,19,11,0.92)" stroke="rgba(234,179,72,0.72)" stroke-width="1" />
            <text x="${lx.toFixed(1)}" y="${(ly + 3.5).toFixed(1)}" text-anchor="middle" fill="#F4C760" font-size="10" font-weight="700" font-family="'DIN Alternate','SF Pro Display',sans-serif">默契 Lv.${lv}</text>
          `);
        }
      }
    }

    // Mowed turf stripes
    const stripes = Array.from({ length: 10 })
      .map((_, i) => {
        const sw = fw / 10;
        const fill = i % 2 === 0 ? '#1B5235' : '#1E593A';
        return `<rect x="${(padX + i * sw).toFixed(1)}" y="${padY}" width="${(sw + 0.5).toFixed(1)}" height="${fh}" fill="${fill}" />`;
      })
      .join('');

    const midX = padX + fw / 2;
    const midY = padY + fh / 2;
    const pbW = (5.5 / 40) * fw;
    const pbH = (10 / 24) * fh;
    const gbW = (2.2 / 40) * fw;
    const gbH = (5.6 / 24) * fh;

    // Interactive Starter Tokens rendered as HTML overlays for reliable HTML5 DnD across all browsers
    const tokensHtml = nodes
      .map((n) => {
        const isModalOpen = n.player.id === this.profileModalPlayerId;
        const meta = SCHOOL_META[n.player.brainSpecies];
        const leftPct = (n.sx / W) * 100;
        const topPct = (n.sy / H) * 100;
        return `
          <div class="squad-pitch-token ${isModalOpen ? 'is-modal-open' : ''}" draggable="true" data-squad-card="${n.player.id}" data-squad-role="${n.role}" data-squad-pos="${n.player.position}" data-squad-zone="starter" role="button" tabindex="0" aria-label="${n.player.name} ${n.role}" title="点击查看 ${n.player.name} 档案 · 拖拽交换位置" style="left:${leftPct.toFixed(2)}%;top:${topPct.toFixed(2)}%">
            <div class="squad-token-disc">
              <span class="squad-token-num num">${n.role === 'GK' ? 'GK' : n.num}</span>
              <span class="squad-token-species-dot" style="background:${meta.accentHex}"></span>
            </div>
            <span class="squad-token-label">${n.player.name} · ${n.role}</span>
          </div>
        `;
      })
      .join('');

    return `
      <div class="squad-pitch-wrap">
        <svg class="squad-pitch-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" aria-label="5v5 战术站位图">
          <rect x="0" y="0" width="${W}" height="${H}" fill="#123724" />
          ${stripes}
          <rect x="${padX}" y="${padY}" width="${fw}" height="${fh}" fill="none" stroke="rgba(238,246,240,0.52)" stroke-width="1.8" />
          <line x1="${midX}" y1="${padY}" x2="${midX}" y2="${padY + fh}" stroke="rgba(238,246,240,0.5)" stroke-width="1.6" />
          <circle cx="${midX}" cy="${midY}" r="${(fh * 0.145).toFixed(1)}" fill="none" stroke="rgba(238,246,240,0.5)" stroke-width="1.6" />
          <circle cx="${midX}" cy="${midY}" r="3.2" fill="rgba(238,246,240,0.65)" />
          <rect x="${padX}" y="${(midY - pbH / 2).toFixed(1)}" width="${pbW.toFixed(1)}" height="${pbH.toFixed(1)}" fill="none" stroke="rgba(238,246,240,0.5)" stroke-width="1.6" />
          <rect x="${padX}" y="${(midY - gbH / 2).toFixed(1)}" width="${gbW.toFixed(1)}" height="${gbH.toFixed(1)}" fill="none" stroke="rgba(238,246,240,0.48)" stroke-width="1.4" />
          <rect x="${(padX + fw - pbW).toFixed(1)}" y="${(midY - pbH / 2).toFixed(1)}" width="${pbW.toFixed(1)}" height="${pbH.toFixed(1)}" fill="none" stroke="rgba(238,246,240,0.5)" stroke-width="1.6" />
          <rect x="${(padX + fw - gbW).toFixed(1)}" y="${(midY - gbH / 2).toFixed(1)}" width="${gbW.toFixed(1)}" height="${gbH.toFixed(1)}" fill="none" stroke="rgba(238,246,240,0.48)" stroke-width="1.4" />
          <rect x="${(midX - 118).toFixed(1)}" y="${(padY + 6).toFixed(1)}" width="236" height="22" rx="11" fill="rgba(11,20,15,0.86)" stroke="rgba(220,76,62,0.52)" stroke-width="1" />
          <circle cx="${(midX - 104).toFixed(1)}" cy="${(padY + 17).toFixed(1)}" r="4" fill="#DC4C3E" stroke="#FAF4E8" stroke-width="1" />
          <text x="${(midX + 6).toFixed(1)}" y="${(padY + 20.5).toFixed(1)}" text-anchor="middle" fill="#F5EFE6" font-size="11" font-weight="600" font-family="'PingFang SC','SF Pro Display',sans-serif">${FORMATION_LABELS[formation]} · ${mSpec.labelZh} · 进攻方向 →</text>
          ${skeletonLines.join('')}
          ${chemLinks.join('')}
        </svg>
        <div class="squad-pitch-tokens-layer">${tokensHtml}</div>
      </div>
    `;
  }

  private renderSquadView(): void {
    const formPills = document.getElementById('squad-formation-pills');
    const curForm = this.season.activeTactics.formation;
    const curMent = this.season.defaultMentality ?? 'BALANCED';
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

    const benchCardHtml = (p: Player, idx: number): string => {
      const role = p.position === 'GK' ? 'GK' : '替补';
      const isModalOpen = p.id === this.profileModalPlayerId;
      const stam = Math.round(p.preMatchFitness * 100);
      const newArrivalPill = this.renderNewArrivalPillHtml(p);
      return `
        <div class="squad-bench-card ${isModalOpen ? 'is-modal-open' : ''}" draggable="true" data-squad-card="${p.id}" data-squad-pos="${p.position}" data-squad-zone="bench" role="button" tabindex="0" aria-label="${p.name} ${role}" title="点击查看 ${p.name} 档案 · 拖拽到首发位置上场">
          <div class="roster-row-top">
            <svg class="drag-grip" width="10" height="14" aria-hidden="true"><use href="#icon-grip"></use></svg>
            <span class="pos-badge ${this.getPosBadgeClass(role)}">${role}</span>
            <span class="roster-name">${p.name}</span>
            <span class="roster-num num">#${this.getShirtNumber(p, idx + 1)}</span>
            <span class="roster-row-right">${renderSchoolBadgeHtml(p.brainSpecies)}</span>
          </div>
          <div class="roster-row-bottom">
            <span class="roster-archetype">${p.archetypeTag} · 总评 ${getPlayerOverall(p)}</span>
            ${
              this.settings.staminaEnabled
                ? `<span class="stamina-mini">
                    <span class="stamina-bar"><span class="stamina-bar-fill" style="width:${stam}%;background:${this.getStaminaColor(stam)}"></span></span>
                    <span class="stamina-pct num">${stam}%</span>
                  </span>`
                : `<span class="text-muted num">¥${p.weeklyWage}/周</span>`
            }
          </div>
          ${newArrivalPill}
        </div>
      `;
    };

    if (board) {
      const pitchHtml = this.renderSquadTacticalPitchHtml(starters, curForm, curMent);
      const showFirstMatchGuide = this.season.matchesCompleted === 0 && this.season.phase !== 'OFFSEASON';
      const baseMasteryPct = Math.round((this.season.formationMastery['1-2-1'] ?? 0.68) * 100);
      const onboardingBannerHtml = showFirstMatchGuide
        ? `
          <div id="squad-onboarding-banner" class="squad-onboarding-banner">
            <span class="onboarding-badge">首战指引</span>
            <span class="onboarding-text">初始阵容已完成基础磨合（1-2-1 熟练度 ${baseMasteryPct}% · 主力默契 Lv.3），挑好阵型与攻防策略后，直接点「确认阵容战术 · 立即开赛」开踢首战！</span>
          </div>
        `
        : '';
      board.innerHTML = `
        ${onboardingBannerHtml}
        <div>
          <div class="section-head" style="margin-bottom:6px">
            <h3 class="section-title">攻防策略（全 4 种 AI 流派统一遵循阵型纪律）</h3>
            <span class="text-muted">切换阵型自动同步至「训练场 · 全队合练场」</span>
          </div>
          <div class="squad-mentality-bar">
            ${MENTALITY_ORDER.map((m) => {
              const spec = MENTALITY_CONFIG[m];
              const ui = MENTALITY_UI[m];
              return `
                <button class="squad-mentality-btn ${ui.cls} ${curMent === m ? 'is-active' : ''}" data-squad-mentality="${m}" type="button">
                  <span class="squad-mentality-title">${spec.labelZh}</span>
                  <span class="squad-mentality-desc">${spec.shortDescZh}</span>
                </button>
              `;
            }).join('')}
          </div>
        </div>
        <div class="squad-content-grid">
          <div class="squad-pitch-section">
            <div class="section-head" style="margin-bottom:6px">
              <h3 class="section-title">5v5 首发阵型图（${FORMATION_LABELS[curForm]} · 熟练度 ${Math.round((this.season.formationMastery[curForm] ?? 0) * 100)}%）</h3>
              <span class="text-muted">点击球员查看完整档案 · 拖拽球员交换位置</span>
            </div>
            ${pitchHtml}
          </div>
          <div class="squad-bench-section">
            <div class="section-head" style="margin-bottom:6px">
              <h3 class="section-title">替补席（${bench.length} 人）</h3>
              <span class="text-muted">拖拽到首发换人 · 点击查看档案</span>
            </div>
            <div class="squad-bench-strip">
              ${
                bench.length > 0
                  ? bench.map((p, i) => benchCardHtml(p, i + 10)).join('')
                  : `<div class="squad-bench-empty">当前暂无替补球员 · 可前往「转会市场」引援补强</div>`
              }
            </div>
          </div>
        </div>
      `;

      board.querySelectorAll<HTMLButtonElement>('[data-squad-mentality]').forEach((b) => {
        b.addEventListener('click', () => this.changeDefaultMentality(b.dataset.squadMentality as MentalityId));
      });

      const squadCards = board.querySelectorAll<HTMLElement>('[data-squad-card]');
      squadCards.forEach((el) => {
        const pid = el.getAttribute('data-squad-card')!;
        const zone = el.getAttribute('data-squad-zone');

        // Click ONLY opens the shared Player Profile Modal (never swaps/substitutes)
        el.addEventListener('click', () => {
          this.openPlayerProfileModal(pid);
        });
        el.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            this.openPlayerProfileModal(pid);
          }
        });

        // HTML5 Drag-and-Drop is the ONLY way to swap starters or substitute bench <-> starter
        el.addEventListener('dragstart', (ev) => {
          this.draggingSquadPlayerId = pid;
          el.classList.add('is-dragging');
          if (ev.dataTransfer) {
            ev.dataTransfer.setData('text/plain', pid);
            ev.dataTransfer.effectAllowed = 'move';
          }
        });

        el.addEventListener('dragover', (ev) => {
          ev.preventDefault();
          const srcId = this.draggingSquadPlayerId;
          if (!srcId || srcId === pid) return;
          const srcPlayer = this.season.roster.find((p) => p.id === srcId);
          const dstPlayer = this.season.roster.find((p) => p.id === pid);
          const srcIsStarter = starterIds.has(srcId);
          const dstIsStarter = zone === 'starter' || starterIds.has(pid);
          const invalid =
            !srcPlayer ||
            !dstPlayer ||
            srcPlayer.position !== dstPlayer.position ||
            (!srcIsStarter && !dstIsStarter);
          el.classList.toggle('is-drag-invalid', invalid);
          el.classList.toggle('is-drag-over', !invalid);
          if (ev.dataTransfer) {
            ev.dataTransfer.dropEffect = invalid ? 'none' : 'move';
          }
        });

        el.addEventListener('dragleave', (ev) => {
          const rel = ev.relatedTarget as Node | null;
          if (rel && el.contains(rel)) return;
          el.classList.remove('is-drag-over', 'is-drag-invalid');
        });

        el.addEventListener('drop', (ev) => {
          ev.preventDefault();
          el.classList.remove('is-drag-over', 'is-drag-invalid');
          const srcId = ev.dataTransfer?.getData('text/plain') || this.draggingSquadPlayerId;
          this.draggingSquadPlayerId = null;
          if (!srcId || srcId === pid) return;
          this.trySwapSquadPlayers(srcId, pid);
        });

        el.addEventListener('dragend', () => {
          this.draggingSquadPlayerId = null;
          squadCards.forEach((c) => c.classList.remove('is-dragging', 'is-drag-over', 'is-drag-invalid'));
        });
      });
    }

    // Bottom Action Bar Kickoff CTA & Training Sync Note
    const syncNote = document.getElementById('squad-training-sync-note');
    const kickBtn = document.getElementById('btn-squad-kickoff');
    const kickLabel = document.getElementById('btn-squad-kickoff-label');
    const alreadySettled =
      this.season.trainingSettledWeek === this.season.week &&
      this.season.lastTrainingReport?.season === this.season.season;
    const squadEval = this.getPlanEvaluation();
    const activeTrainees = this.season.roster.filter((p) => squadEval.playerStatus[p.id] === 'ACTIVE').length;

    kickBtn?.classList.toggle('is-offseason-cta', this.season.phase === 'OFFSEASON');
    if (syncNote) {
      if (this.season.phase === 'OFFSEASON') {
        syncNote.textContent = `第 ${this.season.season} 赛季 14 轮已完结 · 点击立即结算开启新赛季`;
      } else if (alreadySettled) {
        syncNote.textContent = `第 ${this.season.week} 轮今日训练已结算 · 可直接回到比赛`;
      } else {
        syncNote.textContent = `将同步执行今日训练 · ${activeTrainees} 人参训（${FORMATION_LABELS[curForm]} · ${MENTALITY_CONFIG[curMent].labelZh}）`;
      }
    }
    if (kickLabel) {
      kickLabel.textContent =
        this.season.phase === 'OFFSEASON'
          ? `休赛期结算 · 开启第 ${this.season.season + 1} 赛季`
          : alreadySettled
            ? '继续本轮比赛'
            : '确认阵容战术 · 立即开赛';
    }
  }

  private changeClubFormation(nextForm: FormationId): void {
    this.season = setDefaultFormation(this.season, nextForm);
    repairLineupAndBench(this.season);
    this.saveSeason();
    this.renderHeader();
    if (this.activeView === 'training') this.renderTrainingView();
    else if (this.activeView === 'squad') this.renderSquadView();
    this.showToast(`默认阵型已切换为 ${FORMATION_LABELS[nextForm]}（已同步全队合练场）`);
  }

  private trySwapSquadPlayers(idA: PlayerId, idB: PlayerId): void {
    const pA = this.season.roster.find((p) => p.id === idA);
    const pB = this.season.roster.find((p) => p.id === idB);
    if (!pA || !pB) return;

    if (pA.position !== pB.position) {
      this.showToast('门将与外场球员不能互换位置');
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
      // Bench <-> bench has no lineup change
      return;
    }

    this.season.activeTactics = {
      formation: this.season.activeTactics.formation,
      lineup,
    } as FormationSelection;
    repairLineupAndBench(this.season);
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
              ${
                p.position === 'OUTFIELD'
                  ? `<div class="market-zero-note">入队后需从 0 磨合过人/二过一与默契</div>`
                  : `<div class="market-zero-note">新援门将 · 入队后可进专项/合练场提升</div>`
              }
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
          const sellElig = this.getPlayerSellEligibility(p);
          return `
            <div class="sell-chip" data-profile-player="${p.id}" role="button" tabindex="0" title="点击查看 ${p.name} 完整档案">
              <strong>${p.name}</strong>
              ${renderSchoolBadgeHtml(p.brainSpecies)}
              <span class="num text-muted">¥${sellElig.saleValue}</span>
              <button class="stat-chip" data-sell-id="${p.id}" ${sellElig.canSell ? '' : `disabled title="${sellElig.reason ?? ''}"`} type="button">${p.academyRescue ? '青训' : '出售'}</button>
            </div>
          `;
        })
        .join('');

      sellEl.querySelectorAll<HTMLElement>('[data-profile-player]').forEach((chip) => {
        const pid = chip.dataset.profilePlayer!;
        chip.addEventListener('click', () => {
          this.openPlayerProfileModal(pid);
        });
        chip.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            this.openPlayerProfileModal(pid);
          }
        });
      });

      sellEl.querySelectorAll<HTMLButtonElement>('[data-sell-id]').forEach((b) => {
        b.addEventListener('click', (ev) => {
          ev.stopPropagation();
          this.handleSellRosterPlayer(b.dataset.sellId!, false);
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
  // TAB 5: LEAGUE STANDINGS + GLOBAL ONLINE ASYNC LADDER + CROSS-ALGORITHM ARENA
  // --------------------------------------------------------------------------

  private renderLeagueView(): void {
    const titleEl = document.getElementById('league-title');
    const metaEl = document.getElementById('league-season-meta');
    const isOffseason = this.season.phase === 'OFFSEASON';
    const isOnlineTab = this.leagueSubTab === 'online';

    // Sync 2-mode pill tabs
    document.querySelectorAll<HTMLButtonElement>('#league-mode-tabs [data-league-mode]').forEach((btn) => {
      const act = btn.dataset.leagueMode === this.leagueSubTab;
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-selected', String(act));
    });

    const sortedLocal = getSortedStandings(this.season);
    const userIdx = sortedLocal.findIndex((s) => s.teamId === USER_CLUB_ID);
    const userRank = Math.max(1, userIdx + 1);
    const userRow = sortedLocal[userIdx] ?? sortedLocal[0];

    const headAct = document.getElementById('league-head-actions');
    const bannerEl = document.getElementById('league-offseason-banner');
    const onlineHeroEl = document.getElementById('league-online-hero');
    const standingsMount = document.getElementById('league-standings-mount');
    const fixMount = document.getElementById('league-fixtures-mount');

    // Always surface Local Season-End Offseason Banner if local season finished so user never misses settlement
    if (isOffseason && bannerEl && userRow) {
      const gd = userRow.gf - userRow.ga;
      const gdStr = gd >= 0 ? `+${gd}` : `${gd}`;
      const canPromote = this.season.division > 1 && userRank <= 2;
      const willRelegate = this.season.division < 3 && userRank >= 7;
      const badgeText =
        userRank === 1
          ? this.season.division === 1
            ? '超级联赛冠军！'
            : '冠军 · 升级！'
          : canPromote
            ? '前二升级区'
            : willRelegate
              ? '降级重整区'
              : '保级完赛';
      const badgeCls = userRank === 1 ? 'is-gold' : willRelegate ? 'is-danger' : '';
      const iconHref = userRank <= 2 ? '#icon-trophy' : '#icon-star';
      bannerEl.hidden = false;
      bannerEl.innerHTML = `
        <div class="offseason-banner-left">
          <span class="offseason-banner-icon"><svg width="22" height="22" aria-hidden="true"><use href="${iconHref}"></use></svg></span>
          <div>
            <div class="offseason-banner-head">
              <h3 class="offseason-banner-title">第 ${this.season.season} 赛季完结 · 最终第 ${userRank} 名</h3>
              <span class="offseason-rank-badge ${badgeCls}">${badgeText}</span>
            </div>
            <div class="offseason-banner-sub num">${DIVISION_NAMES[this.season.division]} · ${userRow.pts} 积分 · 进 ${userRow.gf} 失 ${userRow.ga} · 净胜球 ${gdStr}</div>
          </div>
        </div>
        <button id="btn-advance-offseason" class="btn-primary-cta btn-offseason-settle" type="button">
          <span>休赛期结算 · 开启第 ${this.season.season + 1} 赛季</span>
          <svg width="14" height="14" aria-hidden="true"><use href="#icon-play"></use></svg>
        </button>
      `;
      document.getElementById('btn-advance-offseason')?.addEventListener('click', () => {
        this.handleAdvanceOffseason();
      });
    } else if (bannerEl) {
      bannerEl.hidden = true;
      bannerEl.innerHTML = '';
    }

    if (isOnlineTab) {
      // ---------------------- ONLINE GLOBAL ASYNC LADDER ----------------------
      if (titleEl) titleEl.textContent = '全服异步在线天梯';
      if (metaEl) {
        metaEl.textContent = this.ladderStandings
          ? `共 ${this.ladderStandings.clubs.length} 支战队（${this.ladderStandings.totalHumanClubs} 支真人）· 累计 ${this.ladderStandings.totalMatches} 场权威 60Hz 实测`
          : this.isOnlineRuntime()
            ? 'Cloudflare 全球边缘 60Hz 权威演算 · 异步挑战全服真人与 AI 战队'
            : '本地离线模式 · 线上部署自动开启全服天梯';
      }
      if (headAct) {
        headAct.innerHTML = this.isOnlineRuntime()
          ? `<button id="btn-ladder-refresh" class="btn-secondary" ${this.ladderLoading ? 'disabled' : ''} type="button">${this.ladderLoading ? '刷新中…' : '刷新榜单'}</button>`
          : '';
        document.getElementById('btn-ladder-refresh')?.addEventListener('click', () => {
          void this.fetchLadderStandings(false);
        });
      }

      if (!this.isOnlineRuntime() || (!this.ladderStandings && this.ladderOfflineReason)) {
        if (onlineHeroEl) {
          onlineHeroEl.hidden = true;
          onlineHeroEl.innerHTML = '';
        }
        if (standingsMount) {
          standingsMount.innerHTML = `
            <div class="ladder-offline-card">
              <span class="ladder-offline-badge">本地离线模式</span>
              <h3 class="panel-title">${this.ladderOfflineReason ?? '本地离线模式 · 线上部署自动开启全服天梯'}</h3>
              <p class="text-sec" style="margin:0;font-size:12.5px;line-height:1.5">
                本地 14 轮生涯、训练场、阵容战术与 60Hz 比赛引擎均完全支持离线游玩；访问线上站点即可自动连接全服异步天梯与 Elo 排行榜。
              </p>
              <button id="btn-switch-local-career" class="btn-primary-cta" style="width:auto;height:36px;padding:0 18px;font-size:13px" type="button">切换至本地 14 轮生涯</button>
            </div>
          `;
          document.getElementById('btn-switch-local-career')?.addEventListener('click', () => {
            this.leagueSubTab = 'local';
            this.renderLeagueView();
          });
        }
        if (fixMount) fixMount.innerHTML = '';
      } else {
        const stData = this.ladderStandings;
        const clubs = stData?.clubs ?? [];
        const myIdx = clubs.findIndex((c) => c.clubId === this.ladderIdentity.clubId);
        const myClub = myIdx >= 0 ? clubs[myIdx] : null;
        const myRank = myIdx >= 0 ? myIdx + 1 : null;

        if (onlineHeroEl) {
          onlineHeroEl.hidden = false;
          onlineHeroEl.innerHTML = `
            <div class="ladder-hero-stats">
              <div class="ladder-hero-main">
                <span class="ladder-mono-chip is-self">${this.season.clubMonogram || deriveClubMonogram(this.season.clubName)}</span>
                <span>${this.season.clubName}</span>
                ${
                  myClub && myRank
                    ? `<span class="text-gold num">全服 #${myRank} / ${clubs.length}</span>
                       <span class="text-accent num">Elo ${Math.round(myClub.elo)}</span>`
                    : `<span class="text-muted">尚未上榜</span>`
                }
              </div>
              <div class="ladder-hero-sub num">
                ${
                  myClub
                    ? `战绩 ${myClub.wins}胜 ${myClub.draws}平 ${myClub.losses}负 · 进 ${myClub.goalsFor} 失 ${myClub.goalsAgainst} · 阵型 ${myClub.formation} ${MENTALITY_CONFIG[myClub.mentality]?.labelZh ?? ''}`
                    : `同步当前首发（${this.season.activeTactics.formation} · ${MENTALITY_CONFIG[this.season.defaultMentality ?? 'BALANCED'].labelZh}）即可加入全服 Elo 排行榜`
                }
              </div>
            </div>
            <div class="ladder-hero-actions">
              <button id="btn-ladder-sync" class="btn-secondary" ${this.ladderBusy ? 'disabled' : ''} type="button">${this.ladderBusy ? '处理中…' : myClub ? '同步当前战队' : '同步战队上榜'}</button>
              <button id="btn-ladder-quickmatch" class="btn-primary-cta btn-ladder-match" ${this.ladderBusy ? 'disabled' : ''} type="button">
                <span>${this.ladderBusy ? '边缘演算中…' : '匹配相近 Elo 对手开打'}</span>
                <svg width="13" height="13" aria-hidden="true"><use href="#icon-play"></use></svg>
              </button>
            </div>
          `;
          document.getElementById('btn-ladder-sync')?.addEventListener('click', () => {
            void this.syncClubToLadder(false);
          });
          document.getElementById('btn-ladder-quickmatch')?.addEventListener('click', () => {
            void this.challengeLadderOpponent();
          });
        }

        if (standingsMount) {
          if (this.ladderLoading && clubs.length === 0) {
            standingsMount.innerHTML = `<div class="text-muted" style="padding:28px;text-align:center">正在连接 Cloudflare 边缘节点加载全服天梯榜…</div>`;
          } else {
            standingsMount.innerHTML = `
              <table class="data-table data-table--ladder">
                <thead>
                  <tr><th>#</th><th>战队</th><th class="col-desktop-only">阵型 / 策略</th><th class="col-desktop-only">主流派</th><th>胜-平-负</th><th class="col-desktop-only">净胜</th><th>Elo</th><th style="text-align:right">对战</th></tr>
                </thead>
                <tbody>
                  ${clubs
                    .map((c, idx) => {
                      const isSelf = c.clubId === this.ladderIdentity.clubId;
                      const gd = c.goalsFor - c.goalsAgainst;
                      const mentLabel = MENTALITY_CONFIG[c.mentality]?.labelZh ?? c.mentality;
                      const schoolLabel = SCHOOL_META[c.primarySpecies]?.label ?? c.primarySpecies;
                      return `
                        <tr class="${isSelf ? 'is-user-club' : ''}">
                          <td class="num">${idx + 1}</td>
                          <td>
                            <div class="ladder-club-wrap">
                              <span class="ladder-club-cell">
                                <span class="ladder-mono-chip ${isSelf ? 'is-self' : ''}">${c.clubMonogram}</span>
                                <span class="ladder-club-name">${c.clubName}</span>
                                <span class="ladder-type-pill ${c.isBot ? 'is-bot' : 'is-human'}">${c.isBot ? 'AI' : '真人'}</span>
                              </span>
                              <div class="mobile-club-sub num">${c.formation} · ${mentLabel} · ${schoolLabel}</div>
                            </div>
                          </td>
                          <td class="num text-sec col-desktop-only">${c.formation} · ${mentLabel}</td>
                          <td class="col-desktop-only">${renderSchoolBadgeHtml(c.primarySpecies)}</td>
                          <td class="num">${c.wins}-${c.draws}-${c.losses}</td>
                          <td class="num col-desktop-only">${gd >= 0 ? '+' : ''}${gd}</td>
                          <td class="num text-gold fw-700">${Math.round(c.elo)}</td>
                          <td style="text-align:right">
                            ${
                              isSelf
                                ? `<span class="text-accent" style="font-size:11px;font-weight:700">我方</span>`
                                : `<button class="btn-ladder-challenge" data-challenge-club="${c.clubId}" ${this.ladderBusy ? 'disabled' : ''} type="button">挑战 ▶</button>`
                            }
                          </td>
                        </tr>
                      `;
                    })
                    .join('')}
                </tbody>
              </table>
            `;
            standingsMount.querySelectorAll<HTMLButtonElement>('[data-challenge-club]').forEach((b) => {
              b.addEventListener('click', () => {
                void this.challengeLadderOpponent(b.dataset.challengeClub!);
              });
            });
          }
        }

        if (fixMount) {
          const recent = stData?.recentMatches ?? [];
          fixMount.innerHTML = `
            <div class="section-head"><h3 class="section-title">最近全服战报</h3><span class="text-muted">边缘 60Hz 权威实测</span></div>
            ${
              recent.length === 0
                ? `<div class="text-muted" style="font-size:12px">暂无全服对战记录，点击上方「匹配相近 Elo 对手开打」打响第一战！</div>`
                : `<div class="fixture-list">
                    ${recent
                      .slice(0, 6)
                      .map((m) => {
                        const isMine =
                          m.homeClubId === this.ladderIdentity.clubId || m.awayClubId === this.ladderIdentity.clubId;
                        const hDelta = `${m.homeEloDelta >= 0 ? '+' : ''}${Math.round(m.homeEloDelta)}`;
                        const aDelta = `${m.awayEloDelta >= 0 ? '+' : ''}${Math.round(m.awayEloDelta)}`;
                        return `
                          <div class="fixture-item ${isMine ? 'is-user' : ''}">
                            <span>${m.homeClubName} <small class="num text-muted">(${hDelta})</small></span>
                            <strong class="num">${m.homeScore} : ${m.awayScore}</strong>
                            <span><small class="num text-muted">(${aDelta})</small> ${m.awayClubName}</span>
                          </div>
                        `;
                      })
                      .join('')}
                  </div>`
            }
          `;
        }
      }
    } else {
      // ---------------------- LOCAL 14-ROUND CAREER ----------------------
      if (titleEl) titleEl.textContent = `${DIVISION_NAMES[this.season.division]}积分榜`;
      if (metaEl) {
        metaEl.textContent = isOffseason
          ? `第 ${this.season.season} 赛季已完结 · 共 ${LEAGUE_ROUNDS_PER_SEASON} 轮`
          : `第 ${this.season.season} 赛季 · 第 ${this.season.week}/${LEAGUE_ROUNDS_PER_SEASON} 轮`;
      }
      if (onlineHeroEl) {
        onlineHeroEl.hidden = true;
        onlineHeroEl.innerHTML = '';
      }
      if (headAct) {
        if (isOffseason) {
          headAct.innerHTML = '';
        } else {
          headAct.innerHTML = `<button id="btn-go-matchday" class="btn-secondary" type="button">进入第 ${this.season.week} 轮比赛</button>`;
          document.getElementById('btn-go-matchday')?.addEventListener('click', () => this.handleConfirmTrainingAndKickoff());
        }
      }

      if (standingsMount) {
        standingsMount.innerHTML = `
          <table class="data-table">
            <thead>
              <tr><th>#</th><th>俱乐部</th><th>赛</th><th class="col-desktop-only">进/失</th><th>净胜</th><th>积分</th></tr>
            </thead>
            <tbody>
              ${sortedLocal
                .map(
                  (s, i) => `
                  <tr class="${s.teamId === USER_CLUB_ID ? 'is-user-club' : ''}">
                    <td class="num">${i + 1}</td>
                    <td>${s.name}</td>
                    <td class="num">${s.played}</td>
                    <td class="num col-desktop-only">${s.gf} / ${s.ga}</td>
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
          <select id="sel-exh-home" class="select-input" ${isOffseason ? 'disabled' : ''}>${renderOpts(this.exhibitionHomeSpecies)}</select>
          <span class="text-muted" style="text-align:center">VS</span>
          <select id="sel-exh-away" class="select-input" ${isOffseason ? 'disabled' : ''}>${renderOpts(this.exhibitionAwaySpecies)}</select>
        </div>
        <button id="btn-launch-exhibition" class="btn-primary-cta ${isOffseason ? 'is-disabled-offseason' : ''}" style="height:38px;font-size:13.5px" type="button" ${isOffseason ? 'disabled' : ''}>${isOffseason ? '休赛期结算后开放' : '立即开打流派对抗赛'}</button>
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

    // Right Arena Species Leaderboard (Live Global DO Stats vs 144-Match Baseline)
    const hasGlobalSpecies = Boolean(
      this.ladderStandings &&
        this.ladderStandings.totalMatches > 0 &&
        this.ladderStandings.speciesLeaderboard.length > 0,
    );
    const modePillsEl = document.getElementById('arena-species-mode');
    if (modePillsEl) {
      if (hasGlobalSpecies) {
        modePillsEl.hidden = false;
        modePillsEl.innerHTML = `
          <button class="arena-mode-btn ${this.arenaSpeciesMode === 'live' ? 'is-active' : ''}" data-arena-mode="live" type="button">全服实战</button>
          <button class="arena-mode-btn ${this.arenaSpeciesMode === 'baseline' ? 'is-active' : ''}" data-arena-mode="baseline" type="button">144场基线</button>
        `;
        modePillsEl.querySelectorAll<HTMLButtonElement>('[data-arena-mode]').forEach((b) => {
          b.addEventListener('click', () => {
            this.arenaSpeciesMode = b.dataset.arenaMode === 'baseline' ? 'baseline' : 'live';
            this.renderLeagueView();
          });
        });
      } else {
        modePillsEl.hidden = true;
        modePillsEl.innerHTML = '';
      }
    }

    const arenaMount = document.getElementById('arena-species-mount');
    if (arenaMount) {
      if (hasGlobalSpecies && this.arenaSpeciesMode === 'live' && this.ladderStandings) {
        const liveRows = this.ladderStandings.speciesLeaderboard;
        arenaMount.innerHTML = `
          <div class="text-muted" style="font-size:11.5px;margin-bottom:10px">
            全服实战跨算法流派榜（累计 ${this.ladderStandings.totalMatches} 场边缘 60Hz 实测）
          </div>
          ${liveRows
            .map((s, i) => {
              const wr = s.matches > 0 ? ((s.wins / s.matches) * 100).toFixed(1) : '0.0';
              const gPm = s.matches > 0 ? (s.goalsFor / s.matches).toFixed(2) : '0.00';
              return `
                <div class="species-card">
                  <div class="species-card-top">
                    <div style="display:flex;align-items:center;gap:8px">
                      <span class="num text-muted">#${i + 1}</span>
                      ${renderSchoolBadgeHtml(s.species)}
                      <span class="text-muted num">${s.matches} 场</span>
                    </div>
                    <strong class="num text-gold" style="font-size:15px">均 Elo ${Math.round(s.avgElo)}</strong>
                  </div>
                  <div class="species-card-stats num">
                    <span>胜率 ${wr}%</span>
                    <span>场均 ${gPm} 球</span>
                    <span>${s.wins}胜 ${s.draws}平 ${s.losses}负</span>
                  </div>
                </div>
              `;
            })
            .join('')}
        `;
      } else {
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
  }

  // --------------------------------------------------------------------------
  // TAB 6: STANDALONE MATCH HIGHLIGHTS & HD VIDEO EXPORT
  // --------------------------------------------------------------------------

  private getFilteredReplayClips(): HighlightClip[] {
    if (this.replayFilter === 'GOAL') {
      return this.savedClips.filter((c) => c.triggerType === 'GOAL');
    }
    if (this.replayFilter === 'ACTION') {
      return this.savedClips.filter((c) => c.triggerType === 'SAVE' || c.triggerType === 'SHOT');
    }
    return this.savedClips;
  }

  private getActiveReplayClip(): HighlightClip | null {
    const list = this.getFilteredReplayClips();
    if (list.length === 0) return null;
    const found = list.find((c) => c.id === this.activeReplayId);
    if (found) return found;
    this.activeReplayId = list[0].id;
    return list[0];
  }

  private renderReplaysView(): void {
    const filtered = this.getFilteredReplayClips();
    const activeClip = this.getActiveReplayClip();

    // Sync filter pills
    document.querySelectorAll<HTMLButtonElement>('[data-replay-filter]').forEach((btn) => {
      const act = btn.dataset.replayFilter === this.replayFilter;
      btn.classList.toggle('is-active', act);
      btn.setAttribute('aria-selected', String(act));
    });

    const libCount = document.getElementById('replay-lib-count');
    if (libCount) {
      libCount.textContent = `已保存 ${this.savedClips.length} 段 · 本地持久保存`;
    }
    const clearBtn = document.getElementById('btn-replay-clear-all');
    if (clearBtn) {
      clearBtn.hidden = this.savedClips.length === 0;
    }

    const titleEl = document.getElementById('replay-active-title');
    const subEl = document.getElementById('replay-active-subtitle');
    const dlBtn = document.getElementById('btn-replay-download') as HTMLButtonElement | null;
    const playerBody = document.getElementById('replay-player-body');
    const emptyStage = document.getElementById('replay-empty-stage');

    if (activeClip) {
      if (playerBody) playerBody.hidden = false;
      if (emptyStage) emptyStage.hidden = true;
      if (titleEl) titleEl.textContent = activeClip.title;
      if (subEl) subEl.textContent = activeClip.subtitle;
      if (dlBtn) dlBtn.disabled = this.replayExporting || !isVideoExportSupported();
      this.updateReplayTransportDom();
      this.renderReplaysCanvas();
    } else {
      if (playerBody) playerBody.hidden = true;
      if (emptyStage) emptyStage.hidden = false;
      if (titleEl) titleEl.textContent = '精彩瞬间回放室';
      if (subEl) {
        subEl.textContent =
          this.savedClips.length > 0
            ? '当前筛选分类下暂无片段，请切换至「全部」查看'
            : '自动捕捉进球前 2–4 脚快速传切与关键扑救 · 支持慢放复盘与高清视频导出';
      }
      if (dlBtn) dlBtn.disabled = true;
    }

    const listEl = document.getElementById('replay-library-list');
    if (listEl) {
      if (filtered.length === 0) {
        listEl.innerHTML = `<div class="text-muted" style="padding:24px 10px;text-align:center;font-size:12px">${
          this.savedClips.length === 0 ? '完成比赛进球或神扑后，片段将自动收录于此' : '该分类下暂无片段'
        }</div>`;
      } else {
        listEl.innerHTML = filtered
          .map((c) => {
            const isAct = activeClip?.id === c.id;
            const typeText = c.triggerType === 'GOAL' ? '进球' : c.triggerType === 'SAVE' ? '神扑' : '射门';
            const durSec = (c.frames.length / 30).toFixed(1);
            const passTag = c.buildupPassCount >= 2 ? `${c.buildupPassCount} 脚快传` : `${c.buildupLinks.length} 段连线`;
            return `
              <div class="replay-clip-card ${isAct ? 'is-active' : ''}" data-select-replay="${c.id}">
                <div class="replay-clip-top">
                  <span class="replay-clip-title">${c.title}</span>
                  <span class="replay-type-badge replay-type-badge--${c.triggerType}">${typeText}</span>
                </div>
                <div class="replay-clip-sub">${c.subtitle}</div>
                <div class="replay-clip-foot">
                  <span class="num">${passTag} · ${durSec}s</span>
                  <button class="card-remove-btn" data-delete-replay="${c.id}" type="button" title="删除此片段" aria-label="删除此片段">
                    <svg width="11" height="11" aria-hidden="true"><use href="#icon-close"></use></svg>
                  </button>
                </div>
              </div>
            `;
          })
          .join('');

        listEl.querySelectorAll<HTMLElement>('[data-select-replay]').forEach((card) => {
          card.addEventListener('click', (ev) => {
            if ((ev.target as HTMLElement | null)?.closest('[data-delete-replay]')) return;
            const id = card.dataset.selectReplay!;
            this.activeReplayId = id;
            this.replayPlayback.frameIdx = 0;
            this.replayPlayback.accumMs = 0;
            this.replayPlayback.playing = true;
            this.renderReplaysView();
          });
        });

        listEl.querySelectorAll<HTMLButtonElement>('[data-delete-replay]').forEach((btn) => {
          btn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            const id = btn.dataset.deleteReplay!;
            this.savedClips = HighlightClipStore.delete(id);
            if (this.activeReplayId === id) {
              this.activeReplayId = this.savedClips[0]?.id ?? null;
              this.replayPlayback.frameIdx = 0;
            }
            this.renderHeader();
            this.renderReplaysView();
          });
        });
      }
    }
  }

  private updateReplayTransportDom(): void {
    const clip = this.getActiveReplayClip();
    const playIcon = document.getElementById('replay-play-icon-use');
    if (playIcon) {
      playIcon.setAttribute('href', this.replayPlayback.playing ? '#icon-pause' : '#icon-play');
    }
    const loopBtn = document.getElementById('btn-replay-loop');
    if (loopBtn) {
      loopBtn.textContent = `循环：${this.replayPlayback.loop ? '开' : '关'}`;
      loopBtn.classList.toggle('is-on', this.replayPlayback.loop);
    }
    document.querySelectorAll<HTMLButtonElement>('[data-replay-speed]').forEach((btn) => {
      btn.classList.toggle('is-active', Math.abs(Number(btn.dataset.replaySpeed) - this.replayPlayback.speed) < 0.01);
    });
    if (!clip) return;
    const maxIdx = Math.max(1, clip.frames.length - 1);
    const pct = Math.round((this.replayPlayback.frameIdx / maxIdx) * 100);
    const scrub = document.getElementById('replay-scrubber') as HTMLInputElement | null;
    if (scrub) scrub.value = String(pct);
    const timeEl = document.getElementById('replay-time-cur');
    if (timeEl) {
      timeEl.textContent = `${(this.replayPlayback.frameIdx / 30).toFixed(1)}s / ${(clip.frames.length / 30).toFixed(1)}s`;
    }
    const buildEl = document.getElementById('replay-buildup-summary');
    if (buildEl) {
      buildEl.textContent =
        clip.buildupPassCount >= 2
          ? `${clip.buildupPassCount} 脚快速传递配合`
          : clip.assisterName
            ? `助攻：${clip.assisterName}`
            : `${clip.buildupLinks.length} 段战术轨迹`;
    }
  }

  private renderReplaysCanvas(): void {
    const clip = this.getActiveReplayClip();
    if (!clip || !this.replaysRenderer) return;
    const spLabel = `${this.replayPlayback.speed}×`;
    this.replaysRenderer.renderReplayClip(clip, this.replayPlayback.frameIdx, {
      speedLabel: spLabel,
      showSlowMoBadge: true,
    });
  }

  private async handleExportActiveReplay(): Promise<void> {
    const clip = this.getActiveReplayClip();
    if (!clip || this.replayExporting) return;
    if (!isVideoExportSupported()) {
      this.showToast('当前浏览器不支持 MediaRecorder 视频录制导出');
      return;
    }
    this.replayExporting = true;
    const dlBtn = document.getElementById('btn-replay-download') as HTMLButtonElement | null;
    const dlLabel = document.getElementById('btn-replay-download-label');
    const banner = document.getElementById('replay-export-banner');
    const expText = document.getElementById('replay-export-text');
    const expBar = document.getElementById('replay-export-bar');
    if (dlBtn) dlBtn.disabled = true;
    if (dlLabel) dlLabel.textContent = '正在生成视频…';
    if (banner) banner.hidden = false;

    const exportSpeed = Math.min(0.7, Math.max(0.35, this.replayPlayback.speed));
    try {
      const { blob, filename } = await exportHighlightVideo(clip, {
        speed: exportSpeed,
        width: 1280,
        height: 720,
        fps: 30,
        renderPitchFrame: (ctx, rect, c, frameIndex) => {
          renderReplayFrameOnContext(ctx, rect, c, frameIndex, {
            speedLabel: `${exportSpeed}×`,
            showSlowMoBadge: false,
          });
        },
        onProgress: (ratio) => {
          const pct = Math.min(100, Math.round(ratio * 100));
          if (expText) expText.textContent = `正在生成 720p 慢放视频 ${pct}%...`;
          if (expBar) expBar.style.width = `${pct}%`;
        },
      });
      triggerBlobDownload(blob, filename);
      this.showToast(`视频已导出：${filename}（${(blob.size / 1024).toFixed(0)} KB）`);
    } catch (err) {
      this.showToast(`视频导出失败：${err instanceof Error ? err.message : '未知错误'}`);
    } finally {
      this.replayExporting = false;
      if (banner) banner.hidden = true;
      if (dlBtn) dlBtn.disabled = false;
      if (dlLabel) dlLabel.textContent = '下载视频 (MP4/WebM)';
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
    else if (this.activeView === 'replays') this.renderReplaysView();
    else if (this.activeView === 'league') this.renderLeagueView();
  }

  private renderActiveCanvas(): void {
    if (this.activeView === 'training') this.renderTrainingCanvas();
    else if (this.activeView === 'match') this.renderMatchCanvas();
    else if (this.activeView === 'replays') this.renderReplaysCanvas();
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
        this.stepLiveMatchFrame(dtMs);
      } else if (this.activeView === 'replays' && this.replayPlayback.playing) {
        const clip = this.getActiveReplayClip();
        if (clip && clip.frames.length > 1) {
          const msPerFrame = (1000 / 30) / this.replayPlayback.speed;
          this.replayPlayback.accumMs += dtMs;
          if (this.replayPlayback.accumMs >= msPerFrame) {
            const adv = Math.floor(this.replayPlayback.accumMs / msPerFrame);
            this.replayPlayback.accumMs -= adv * msPerFrame;
            if (this.replayPlayback.frameIdx + adv < clip.frames.length) {
              this.replayPlayback.frameIdx += adv;
            } else if (this.replayPlayback.loop) {
              this.replayPlayback.frameIdx = 0;
            } else {
              this.replayPlayback.frameIdx = clip.frames.length - 1;
              this.replayPlayback.playing = false;
            }
            this.renderReplaysCanvas();
            this.updateReplayTransportDom();
          }
        }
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
