/**
 * Zero-dependency, file://-safe HTMLAudioElement sound controller for 5v5 Football Sim.
 *
 * Uses pooled HTMLAudioElement instances (no fetch/XHR/AudioContext decodeAudioData)
 * so every clip works identically when opened directly via file:// or over HTTP.
 * Fails silently if browser autoplay blocks playback or an audio asset is unavailable.
 */

export type SfxId =
  | 'kickoff_whistle'
  | 'fulltime_whistle'
  | 'goal_roar'
  | 'ball_kick'
  | 'gk_save';

export type AudioAssetId = SfxId | 'crowd_ambience';

export interface SfxConfig {
  readonly file: string;
  /** Pool size to allow clean overlapping tails without cutting off previous hits. */
  readonly poolSize: number;
  /** Minimum milliseconds between triggers of the same SFX (prevents rapid-fire clipping). */
  readonly cooldownMs: number;
  /** Relative gain multiplier against master volume [0..1]. */
  readonly gain: number;
  /** Optional symmetric playbackRate jitter around 1.0 (e.g. 0.05 -> 0.95..1.05). */
  readonly rateJitter?: number;
}

export interface PlayOptions {
  /** Additional per-call gain scale [0..1], e.g. soft pass vs. power shot. */
  volumeScale?: number;
  /** Override cooldown check if true (default false). */
  force?: boolean;
}

export interface SoundEngineOptions {
  /** Base path to the audio directory (default './audio'). */
  basePath?: string;
  /** Initial master volume in [0..1] (default 0.75). */
  volume?: number;
  /** Initial mute state (default false). */
  muted?: boolean;
  /** Relative ambience bed gain against master volume (default 0.28). */
  ambienceGain?: number;
}

export const SFX_MANIFEST: Readonly<Record<SfxId, SfxConfig>> = {
  // Calibrated overlap-safe gains: even worst-case in-phase simultaneous
  // ball_kick + gk_save + crowd_ambience (or ball_kick + goal_roar + crowd_ambience)
  // stays strictly below 0 dBFS at master volume = 1.0 (0 clipping).
  kickoff_whistle: {
    file: 'kickoff_whistle.mp3',
    poolSize: 2,
    cooldownMs: 450,
    gain: 0.56,
  },
  fulltime_whistle: {
    file: 'fulltime_whistle.mp3',
    poolSize: 1,
    cooldownMs: 1200,
    gain: 0.58,
  },
  goal_roar: {
    file: 'goal_roar.mp3',
    poolSize: 2,
    cooldownMs: 900,
    gain: 0.64,
  },
  ball_kick: {
    file: 'ball_kick.mp3',
    poolSize: 5,
    cooldownMs: 85,
    gain: 0.52,
    rateJitter: 0.05,
  },
  gk_save: {
    file: 'gk_save.mp3',
    poolSize: 2,
    cooldownMs: 260,
    gain: 0.56,
  },
};

export const AMBIENCE_FILE = 'crowd_ambience.mp3';

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

interface AudioPool {
  readonly elements: HTMLAudioElement[];
  cursor: number;
  lastPlayedMs: number;
}

export class FootballSoundEngine {
  private readonly basePath: string;
  private readonly ambienceGain: number;
  private readonly pools = new Map<SfxId, AudioPool>();
  private readonly unavailable = new Set<AudioAssetId>();
  private ambienceEl: HTMLAudioElement | null = null;
  private ambienceActive = false;
  private unlocked = false;
  private muted: boolean;
  private volume: number;
  private disposed = false;

  constructor(options: SoundEngineOptions = {}) {
    const rawBase = options.basePath ?? './audio';
    this.basePath = rawBase.endsWith('/') ? rawBase.slice(0, -1) : rawBase;
    this.volume = clamp01(options.volume ?? 0.75);
    this.muted = Boolean(options.muted ?? false);
    this.ambienceGain = clamp01(options.ambienceGain ?? 0.28);

    if (typeof Audio !== 'undefined') {
      this.initPools();
      this.initAmbience();
    }
  }

  private assetUrl(file: string): string {
    return `${this.basePath}/${file}`;
  }

  private createAudioElement(id: AudioAssetId, file: string, loop = false): HTMLAudioElement | null {
    if (typeof Audio === 'undefined') return null;
    try {
      const el = new Audio(this.assetUrl(file));
      el.preload = 'auto';
      el.loop = loop;
      el.muted = this.muted;
      el.addEventListener('error', () => {
        this.unavailable.add(id);
      });
      return el;
    } catch {
      this.unavailable.add(id);
      return null;
    }
  }

  private initPools(): void {
    (Object.keys(SFX_MANIFEST) as SfxId[]).forEach((id) => {
      const cfg = SFX_MANIFEST[id];
      const elements: HTMLAudioElement[] = [];
      for (let i = 0; i < cfg.poolSize; i++) {
        const el = this.createAudioElement(id, cfg.file, false);
        if (el) {
          el.volume = clamp01(this.volume * cfg.gain);
          elements.push(el);
        }
      }
      this.pools.set(id, {
        elements,
        cursor: 0,
        lastPlayedMs: -Infinity,
      });
    });
  }

  private initAmbience(): void {
    const el = this.createAudioElement('crowd_ambience', AMBIENCE_FILE, true);
    if (el) {
      el.volume = clamp01(this.volume * this.ambienceGain);
      this.ambienceEl = el;
    }
  }

  /**
   * Call inside the first user gesture (click / keydown / pointerdown)
   * to unlock browser autoplay restrictions without audible glitches.
   */
  public unlock(): void {
    if (this.disposed || this.unlocked || typeof Audio === 'undefined') return;
    this.unlocked = true;

    // Quietly prime one element from each pool + ambience so subsequent calls play with zero delay.
    this.pools.forEach((pool, id) => {
      if (this.unavailable.has(id) || pool.elements.length === 0) return;
      const el = pool.elements[0];
      this.primeElement(el);
    });

    if (this.ambienceEl && !this.unavailable.has('crowd_ambience')) {
      if (this.ambienceActive && !this.muted) {
        this.safePlay(this.ambienceEl);
      } else {
        this.primeElement(this.ambienceEl);
      }
    }
  }

  private primeElement(el: HTMLAudioElement): void {
    try {
      const prevMuted = el.muted;
      el.muted = true;
      const p = el.play();
      if (p && typeof p.then === 'function') {
        p.then(() => {
          try {
            el.pause();
            el.currentTime = 0;
            el.muted = this.muted || prevMuted;
          } catch {
            // Ignore playback cleanup errors
          }
        }).catch(() => {
          el.muted = this.muted;
        });
      } else {
        el.pause();
        el.currentTime = 0;
        el.muted = this.muted;
      }
    } catch {
      el.muted = this.muted;
    }
  }

  private safePlay(el: HTMLAudioElement): void {
    try {
      const p = el.play();
      if (p && typeof p.catch === 'function') {
        p.catch(() => {
          // Silently ignore autoplay / missing-file rejections
        });
      }
    } catch {
      // Silently ignore synchronous play errors
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(muted: boolean): void {
    if (this.disposed) return;
    this.muted = Boolean(muted);
    this.pools.forEach((pool) => {
      for (const el of pool.elements) {
        el.muted = this.muted;
      }
    });
    if (this.ambienceEl) {
      this.ambienceEl.muted = this.muted;
      if (!this.muted && this.ambienceActive && this.ambienceEl.paused && !this.unavailable.has('crowd_ambience')) {
        this.safePlay(this.ambienceEl);
      }
    }
  }

  public getVolume(): number {
    return this.volume;
  }

  public setVolume(volume: number): void {
    if (this.disposed) return;
    this.volume = clamp01(volume);
    this.pools.forEach((pool, id) => {
      const gain = SFX_MANIFEST[id].gain;
      const v = clamp01(this.volume * gain);
      for (const el of pool.elements) {
        el.volume = v;
      }
    });
    if (this.ambienceEl) {
      this.ambienceEl.volume = clamp01(this.volume * this.ambienceGain);
    }
  }

  /**
   * Play a one-shot football SFX with per-SFX cooldown throttling and optional pitch jitter.
   * Returns true if playback was initiated, false if muted, throttled, or unavailable.
   */
  public play(sfxId: SfxId, options: PlayOptions = {}): boolean {
    if (this.disposed || this.muted || this.volume <= 0) return false;
    if (this.unavailable.has(sfxId)) return false;

    const cfg = SFX_MANIFEST[sfxId];
    const pool = this.pools.get(sfxId);
    if (!cfg || !pool || pool.elements.length === 0) return false;

    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (!options.force && now - pool.lastPlayedMs < cfg.cooldownMs) {
      return false;
    }
    pool.lastPlayedMs = now;

    // Prefer a paused/ended element from the pool; otherwise steal the oldest cursor slot.
    let chosen: HTMLAudioElement | null = null;
    for (let i = 0; i < pool.elements.length; i++) {
      const idx = (pool.cursor + i) % pool.elements.length;
      const candidate = pool.elements[idx];
      if (candidate.paused || candidate.ended) {
        chosen = candidate;
        pool.cursor = (idx + 1) % pool.elements.length;
        break;
      }
    }
    if (!chosen) {
      chosen = pool.elements[pool.cursor];
      pool.cursor = (pool.cursor + 1) % pool.elements.length;
    }

    const scale = options.volumeScale !== undefined ? clamp01(options.volumeScale) : 1;
    chosen.muted = this.muted;
    chosen.volume = clamp01(this.volume * cfg.gain * scale);

    if (cfg.rateJitter && cfg.rateJitter > 0) {
      const jitter = (Math.random() * 2 - 1) * cfg.rateJitter;
      const rate = 1 + jitter;
      try {
        chosen.playbackRate = rate;
      } catch {
        // Some runtimes restrict playbackRate; fall back to 1.0 silently.
      }
    } else {
      try {
        chosen.playbackRate = 1.0;
      } catch {
        // Ignore
      }
    }

    try {
      chosen.currentTime = 0;
    } catch {
      // Element may not have loaded metadata yet; play() will start from 0.
    }

    this.safePlay(chosen);
    return true;
  }

  /** Start looping floodlit 5v5 evening crowd ambience bed. */
  public startAmbience(): void {
    if (this.disposed) return;
    this.ambienceActive = true;
    if (!this.ambienceEl || this.unavailable.has('crowd_ambience')) return;
    this.ambienceEl.loop = true;
    this.ambienceEl.muted = this.muted;
    this.ambienceEl.volume = clamp01(this.volume * this.ambienceGain);
    if (!this.muted && this.ambienceEl.paused) {
      this.safePlay(this.ambienceEl);
    }
  }

  /** Pause and reset the crowd ambience bed. */
  public stopAmbience(): void {
    this.ambienceActive = false;
    if (!this.ambienceEl) return;
    try {
      this.ambienceEl.pause();
      this.ambienceEl.currentTime = 0;
    } catch {
      // Ignore
    }
  }

  /** Stop all active audio and release references. */
  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stopAmbience();
    this.pools.forEach((pool) => {
      for (const el of pool.elements) {
        try {
          el.pause();
          el.src = '';
        } catch {
          // Ignore
        }
      }
    });
    this.pools.clear();
    if (this.ambienceEl) {
      try {
        this.ambienceEl.src = '';
      } catch {
        // Ignore
      }
      this.ambienceEl = null;
    }
  }
}

export default FootballSoundEngine;
