# 5v5 Football Sim — Seed Audio 1.5 Sound Pack Review (`AUDIO_REVIEW.md`)

## 1. Production & Mastering Pipeline
- **Synthesis Engine**: ByteDance **Seed Audio 1.5** (`全能配音` mode via Jimeng AI Web Studio using `seed-audio-director` sound-storyboard prompting + SRT-guided pure-foley extraction).
- **Zero Voice/Music Bleed**: Every one-shot SFX placed its mandatory Jimeng anchor dialogue strictly at the tail (`~10–11 s`), verified against exported `.srt` timestamps; `crowd_ambience` placed its anchor dialogue at `0.00–2.60 s` and sliced purely from `5.50–14.30 s`.
- **Mastering Chain**: Decoded raw 24 kHz Seed Audio 1.5 MP3s to 48 kHz 32-bit float stereo PCM → sample-accurate onset trimming (`<5 ms` attack latency) → equal-power crossfades & circular loop rotation → minimum-phase biquad EQ & soft peak limiting → single-pass 44.1 kHz stereo MP3 (`libmp3lame`, `96–112 kbps`, Xing header) for zero-dependency `file://` playback via `HTMLAudioElement` pools (`sound_engine.ts`).

---

## 2. Final Asset Inventory (`football_sim/web/audio/`)

| File | Size | Duration | Attack (-20 dB) | Integrated LUFS | True Peak | Crest | Clipping | Centroid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kickoff_whistle.mp3` | 14.4 KB | 1.159 s | 4.44 ms | -15.8 LUFS | -13.2 dBFS | 9.40 dB | 0 | 3,988 Hz |
| `fulltime_whistle.mp3` | 38.0 KB | 3.181 s | 4.00 ms | -15.5 LUFS | -10.9 dBFS | 11.34 dB | 0 | 3,630 Hz |
| `goal_roar.mp3` | 45.0 KB | 3.223 s | 4.00 ms | -14.7 LUFS | -2.1 dBFS | 16.00 dB | 0 | 2,226 Hz |
| `ball_kick.mp3` | 5.9 KB | 0.421 s | 1.42 ms | -18.5 LUFS | -3.1 dBFS | 17.44 dB | 0 | 1,922 Hz |
| `gk_save.mp3` | 16.0 KB | 1.296 s | 3.00 ms | -15.6 LUFS | -2.0 dBFS | 17.14 dB | 0 | 2,124 Hz |
| `crowd_ambience.mp3` | 94.6 KB | 8.000 s | 0.10 ms | -23.0 LUFS | -10.2 dBFS | 15.74 dB | 0 | 1,503 Hz |
| **Total (6 MP3s)** | **213.9 KB** | **17.280 s** | **1.4–4.4 ms (SFX)** | **Balanced** | **≤ -2.0 dBFS** | — | **0** | — |

---

## 3. Dual-Review Gate Scorecard (Round 1 → Round 2)

Every clip was independently audited through:
- **Gate A**: Direct audio listening audit (`read_file` with `AudioOptions`, including a 2× concatenated `crowd_ambience` loop seam audition across the `8.0 s` boundary).
- **Gate B**: Brutal acoustic & spectrogram contact-sheet critique by Codex **`gpt-6.3-astra`** (`-s read-only -i contact_sheet.png`).

| Clip | R1 Gate A (Listening) | R1 Gate B (`gpt-6.3-astra`) | R1 Verdict & Defect Identified | R2 Gate A (Listening) | R2 Gate B (`gpt-6.3-astra`) | Final Status |
|---|---:|---:|---|---:|---:|---|
| `kickoff_whistle.mp3` | 8.8/10 | **9.2/10** | PASS — crisp outdoor pea-whistle, natural pitch onset & tail | 8.8/10 | **9.2/10** | **PASS (unchanged)** |
| `fulltime_whistle.mp3` | 8.5/10 | **8.4/10** | PASS (P2 note: 2nd gap tight at 110 ms, short applause tail) | 8.9/10 | **9.0/10** | **PASS (+0.6)** |
| `goal_roar.mp3` | 8.9/10 | **8.5/10** | PASS (P2 note: trail50ms RMS `-36.5 dBFS` slightly abrupt) | 9.1/10 | **8.8/10** | **PASS (+0.3)** |
| `ball_kick.mp3` | 8.6/10 | **7.2/10** | P1 REWORK — 97.4% energy <800 Hz risked dullness on mobile speakers | 9.0/10 | **8.2/10** | **PASS (+1.0)** |
| `gk_save.mp3` | 8.7/10 | **8.7/10** | PASS (runtime headroom note for kick+save overlap) | 8.8/10 | **8.8/10** | **PASS (+0.1)** |
| `crowd_ambience.mp3` | 8.4/10 | **6.0/10** | **P0 BLOCK** — baked 90 ms edge fades caused `-5.8 dB` periodic loop dip | 9.0/10 | **9.0/10** | **PASS (+3.0)** |
| **Pack Average** | **8.65/10** | **8.00/10** | Conditional Pass (1 clip ≤ 6.0) | **8.93/10** | **8.83/10** | **APPROVED FOR SHIP (6/6 > 6/10)** |

---

## 4. Round 2 Remediation Log
1. **P0 — `crowd_ambience.mp3` Loop Dip Eliminated**:
   - Removed the baked 90 ms symmetrical edge fade-in/fade-out entirely.
   - Built an `8.000 s` seamless circular loop using a `0.80 s` equal-power crossfade and rotated the crossfade seam to `t = 4.0 s` (interior of file) so `t = 0.000 s` and `t = 8.000 s` are contiguous original samples snapped to a minimum-energy stereo zero crossing.
   - Measured result: `lead50ms = -23.9 dBFS`, `trail50ms = -24.4 dBFS`, `loop_edge_rms_diff_db = 0.44 dB`, **0 dB periodic dip**; verified completely invisible in 2× back-to-back MP3 listening across the `8.0 s` seam.
2. **P0 — Runtime Overlap Headroom in `sound_engine.ts`**:
   - Calibrated `SFX_MANIFEST` per-SFX gains (`kickoff_whistle: 0.56`, `fulltime_whistle: 0.58`, `goal_roar: 0.64`, `ball_kick: 0.52`, `gk_save: 0.56`, `ambienceGain: 0.28`) so worst-case in-phase `ball_kick + gk_save + crowd_ambience` overlap at `master volume = 1.0` stays below `-0.95 dBFS` (0 clipping).
3. **P1 — `ball_kick.mp3` Small-Speaker Clarity**:
   - Applied minimum-phase biquad mastering EQ on the 48 kHz lossless master (HP 55 Hz, low-shelf 130 Hz `-2.5 dB`, presence bell 2.2 kHz `+2.8 dB` Q=1.0, leather snap bell 4.5 kHz `+1.6 dB` Q=0.8) with `-3.1 dBTP` ceiling. Spectral centroid shifted `1,630 Hz → 1,922 Hz`; `>800 Hz` energy more than doubled (`2.59% → 5.68%`) while keeping tight, natural turf thump.
4. **P2 — `goal_roar.mp3` & `fulltime_whistle.mp3` Polish**:
   - Deepened `goal_roar.mp3` final `520 ms` cosine-squared fade-out (`trail50ms` `-36.5 dBFS → -56.3 dBFS`).
   - Widened `fulltime_whistle.mp3` 2nd whistle gap (`110 ms → ~190 ms`) and extended warm applause tail cleanly within `3.181 s` (`trail50ms = -65.1 dBFS`).
   - Lowered `gk_save.mp3` peak ceiling (`-1.4 → -2.0 dBTP`) for cleaner overlap with shots.
