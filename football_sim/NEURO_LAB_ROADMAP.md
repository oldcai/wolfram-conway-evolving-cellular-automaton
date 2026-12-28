# `football_sim` v2.0 – v2.5 Roadmap: Per-Player Neuro-Evolution & Neuro-Card Lab

> **Document Scope**: Future-version technical & game-design specification for **v2.0 (Per-Player Browser Neuro-Evolution)** and **v2.5 (「神经重构室」Neuro-Card Surgery Lab & Deterministic Twin-Pitch A/B Preview Sandbox)**.
> **Status**: Planned roadmap (explicitly deferred from v1.0 so v1 ships clean on M0–M6).
> **v1.0 Baseline Anchors**:
> - Deterministic 60 Hz 5v5 physics & stateless CRN PRNG: `engine/simulator.ts`, `engine/physics.ts`, `engine/prng.ts` (`RandomKey` / SplitMix32).
> - Pluggable multi-algorithm brains: `engine/brains/{interface,utility,sparse_rnn,nca_field,registry}.ts`.
> - Zero-hexagon-warrior asymmetric players & career economy: `club/{generator,training,economy}.ts` (already reserving `PlayerBase.brainGenomeId?: string` and `BrainSpeciesId: 'cmaes_mlp'`).
> - Zero-dependency browser runtime (`web/bundle.js` IIFE, directly runnable over `file://` and static HTTP).

---

## 1. Progressive Disclosure Philosophy: Act I vs Act II

The core UX risk of combining a **Championship Manager–style football game** with **real neuroevolution & neural topology editing** is front-loading ML jargon onto players who just want to pick a lineup, run drills, and win a 14-round league. To keep the opening hours effortless while rewarding deep mastery later, the game strictly splits its lifecycle into two narrative and mechanical acts:

### 1.1 Act I — Pure Football Manager Experience (Season 1 / 常规执教期)

- **Zero Computation Graphs & Zero Raw Loss Numbers**: During Season 1, players never see node/edge diagrams, `tanh` activations, parameter counts, or optimizer fitness curves.
- **Hidden Real Evolution Underneath (v2.0)**: Every player still owns an independent persistent neural genome (`PlayerBrainGenome` linked via `PlayerBase.brainGenomeId`). When the manager runs a `solo_drill`, `pair_chemistry`, or `team_scrimmage` session, a background browser Web Worker evolves that player's actual weights/synapses across ~1,000 fast micro-scenario rollouts (`2–4s`).
- **Football-Native Progress Presentation**: The UI translates evolution purely into coaching telemetry:
  - Evolution generation badge: `训练代次 Gen 1 → Gen 4`
  - Concrete on-pitch drill conversion: `单刀破门率 18% → 62%`、`反跑直塞成功率 24% → 58%`
  - Best-of-drill animated highlight clip replayed on `PitchRenderer` (no loss plots, no mutation logs).
- **Onboarding Goal**: Players intuitively feel that *"putting Lin Feng in finishing drills actually made him pick far-post angles smarter"* before they ever learn how his neural circuit works internally.

### 1.2 Act II — Post-Season 1 Story Unlock: 「神经操作资格证」(Neuro-Operation License)

- **Unlock Trigger (User Requirement #1)**:
  - Occurs cleanly inside `advanceOffseason()` after the club finishes **Season 1** (all 14 rounds settled) and meets the club milestone threshold (completing Season 1 with non-bankrupt standing — or achieving Top-4 / Promotion Tier, tunable via `NeuroLicenseState.requiredSeasonFinish`).
  - Triggers a compact, skippable **Story Sequence** from the **体育神经联邦 (Sports-Neuro Federation)**:
    1. *Federation Scouts' Dossier*: Highlights a real clip/stat from the player's own Season 1 squad (e.g., top scorer's evolved habit or a veteran's repeated turnover).
    2. *License Conferral*: The manager receives the **「神经操作资格证」(Neuro-Operation License)** and a starter pack of 3 Neuro-Cards (`1× 扩容卡`, `1× 精准剪枝卡`, `1× 锁核卡`).
    3. *Tab Unlock*: Permanently unlocks the 6th navigation tab — **「神经重构室」(Neuro-Lab)** — and enables weekly Neuro-Card drops from league wins, cup milestones, and veteran retirements.
- **Early Sandbox / Developer Unlock**:
  - Header Settings includes an explicit opt-in toggle: **`沙盒模式：提前解锁神经重构室`** (`NeuroLicenseState.sandboxEarlyUnlock = true`).
  - Keeps first-time players safely in Act I by default, while letting returning managers, researchers, and QA engineers inspect the Neuro-Lab from Week 1.

---

## 2. v2.0 Foundation — Per-Player Real Neuron / NCA / CMA Evolution

In v1.0, players share species-level weights (`weights_default.json`, `DEFAULT_FOOTBALL_SPARSE_GENOME`, `DEFAULT_NCA_RULE`) modulated by their 6-axis physical stats (`OutfieldStats` / `GkStats`) and 4D playstyle (`PlaystyleZ`). In **v2.0**, every player gets an **individual persistent brain genome** that co-evolves with their specific asymmetric body.

### 2.1 Decoupling Innate Body vs Learned Mind

| Layer | Stored On | Governed By | Mutability |
|---|---|---|---|
| **Innate Physical Body** (`pace`, `stamina`, `agility`, `control`, `power`, `accuracy` / GK 6-axis) | `Player.stats` & `Player.potentialCap` | Transfer market generation + `canApplyGrowth()` zero-hexagon-warrior invariant (`CAREER_GROWTH_MAX = 18`, `MIN_CAREER_SPREAD = 35`, `MAX_HIGH_STATS = 2`) | Slow career growth; flaws **cannot** be erased |
| **Individual Neural Mind** (weights, sparse topology, NCA diffusion kernel, frozen locks) | `ClubSeasonState.brainGenomes[player.brainGenomeId]` | Per-player Web Worker evolution drills (v2.0) + Neuro-Card surgery (v2.5) | Adapts continuously to compensate for physical flaws or amplify peaks |
| **Training Provenance** | `PlayerBrainGenome.trainingHistory[]` | Append-only audit log of drills, generation deltas, and applied cards | Explains *why* a veteran plays differently from a fresh signing with identical stats |

**Why this matters mechanically**: Signing a `pace=88, control=36` winger starts them with a generic rookie genome that frequently overruns the ball. After 3–4 weeks of real per-player evolution drills, their individual genome learns earlier touch-and-pass triggers and wider cut-in angles specifically calibrated to `control=36` — turning the club's training ground into genuine co-adaptation between mind and body.

### 2.2 Browser Web Worker Evolution Loop (`2–4s` Real-Time Drills)

- **Throughput Budget**:
  - From v1.0 benchmarks (`engine/simulator.ts`), a full 7,200-tick (120s) 5v5 match runs at `~26.5 matches/s/core` (`~38ms` per full match).
  - An **8-second (480-tick)** micro-scenario drill (`1v0`, `2v1`, `2v2+GK`) has `15×` fewer ticks and fewer active actors, executing in **`~1.5–2.5 ms`** per rollout in JS/TS.
  - Running **~800–1,200 rollouts** (`popSize = 16`, `10–15 generations`, `5` CRN-paired scenarios/gen) inside a dedicated Web Worker completes in **`2.0–3.5 seconds`** while keeping the main thread at a locked 60 fps (displaying a live mini-pitch drill animation while the worker searches).
- **`file://` Compatibility Constraint**:
  - v1.0 ships as a zero-dependency IIFE (`web/bundle.js`) verified directly over `file://`. Because `new Worker('./worker.js')` fails under `file://` CORS rules in Chromium/Safari, v2.0 MUST instantiate the worker from an **inline `Blob` URL** (`URL.createObjectURL(new Blob([WORKER_SOURCE], { type: 'application/javascript' }))`), with an automatic main-thread time-sliced `requestIdleCallback` / `setTimeout(0)` fallback if `Worker` creation is blocked by host policy.

### 2.3 Species-Specific Evolution Operators

Every player evolves within the mathematical family of their `BrainSpeciesId`:

1. **`sparse_growth_rnn` (`生长 RNN`, v1 baseline: `14 in → 4H / 26C → 5 out`, `35` floats)**:
   - **Weight Drift**: Gaussian perturbation `w' = clamp(w + N(0, σ), -4, 4)` on all unlocked synapses & biases.
   - **Structural Growth (small probability in v2.0 drills; deterministic via cards in v2.5)**:
     - *Add Synapse*: Insert a new sparse edge `(in:i | h:i) → (h:j | out:j)` with near-zero init `U[-0.05, +0.05]`.
     - *Split Hidden Node* (NEAT-style / repo `evolve_jepa_v2.py` lineage): Split an existing edge `u → v` (weight `w`) into `u → h_new (1.0)` and `h_new → v (w)` up to `MAX_HIDDEN = 8`.
   - **Recurrent Self/Cross Links**: `h:i → h:j` enabling short-horizon tactical memory (e.g., remembering recent defender press direction across 15 Hz ticks).
2. **`nca_local_field` (`元胞 NCA`, v1 baseline: `9×9 × 8ch × T=4`, `16` floats in `NcaRuleParams`)**:
   - **Kernel Evolution**: Separable ES / `(1+λ)` CMA perturbation over diffusion weights (`w6_self`, `w6_cardMax`, `w6_diagMax`, `w6_goalSrc`, `w6_mateSrc`, `w6_oppBlock`, `w6_wallBlock`, `w7_*`, `kickThreshold`, `gradGain`).
   - **Insulator & Source Polarity Guard**: Preserve sign invariants (`w6_oppBlock <= -0.2`, `w6_wallBlock <= -0.2`, `w7_wallBlock <= -0.2`) so opponents and touchlines remain chemical wave insulators rather than turning into attractors.
3. **`cmaes_linear` → `cmaes_hybrid` (`演化 CMA` / `深度演化`, v1 baseline: `67` floats)**:
   - **v2.0 Base**: Low-rank / diagonal per-player ES fine-tuning around the club's baseline 67-float linear scorer (`weights_default.json`), respecting the v1 urgency polarity floor (`w_u >= 0.35`, index 54) so late trailing urgency never collapses.
   - **v2.5 Extension (`cmaes_hybrid` / `cmaes_mlp`)**: Linear 67-float skip backbone + `0..6` insertable nonlinear residual hidden neurons (`tanh`) over action-group features, giving CMA players a visual, editable hidden layer in the Neuro-Lab while keeping linear stability intact.

### 2.4 Pure Outcome-Only Fitness & Held-Out Elitism Gate

Learning directly from M5's Gate 2 discovery (where pure zero-sum win/draw optimization converged to 0–0 lockdown football in mirror self-play), per-player evolution drills enforce three strict rules:

1. **Pure Outcome-Only Drill Fitness (Zero Dense Reward Hacking)**:
   - `solo_drill` (finishing / 1v1 carry): scored solely by `goalsScored`, `shotsOnTarget` (tie-breaker only), and zero out-of-bounds turnovers.
   - `pair_chemistry` (`2v2 + GK`): scored solely by **assisted goals** passing v1's strict sequence validator (`club/training.ts`: clean pass → uninterrupted trap → goal within window, zero opponent touch).
   - `team_scrimmage` (`5v5`): scored by match goal difference + minimum attack tempo constraint (`goalsFor >= baselineGoalsFor` on validation set) to prevent Catenaccio 0–0 lockdown drift.
2. **Held-Out Validation Elitism Gate (Zero-Regression Invariant)**:
   - Training evolution runs on `N_train` micro-scenario seeds (e.g., 5 seeds/gen).
   - Before promoting the best candidate genome `θ_cand` over the player's current genome `θ_curr`, the worker evaluates **both** on a **disjoint held-out validation set** (`N_val = 24` CRN-mirrored micro-scenarios, identical seeds).
   - Promotion rule:
     $$\text{Promote}(\theta_{\text{cand}}) \iff J_{\text{val}}(\theta_{\text{cand}}) > J_{\text{val}}(\theta_{\text{curr}}) \;\wedge\; \text{cornerDwell}(\theta_{\text{cand}}) \le 2\% \;\wedge\; \text{deadlocks} = 0$$
   - If no candidate strictly beats `θ_curr` on held-out scenarios, the player keeps `θ_curr` intact (never regresses!) and receives a small consolation tactical insight / card shard.

---

## 3. v2.5 Neuro-Card Surgery System (「神经重构室」)

Once the manager earns the **「神经操作资格证」** in Act II, the **「神经重构室」** tab lets them directly inspect and surgically modify any squad player's neural architecture using collectible **Neuro-Cards**.

### 3.1 Unified Layer/Slot Graph Model Across All 3 Species

To keep UI mental models crisp while staying 100% mathematically faithful to each algorithm, all three AI schools map onto one clean **3-Zone Interactive Computation Graph** (`Input / Sensory` → `Hidden / Field Core` → `Output / Readout`):

| Species | Left Zone (Sensory Inputs) | Middle Zone (Editable Core Slots) | Right Zone (Readout / Action) | Slot Cap |
|---|---|---|---|---|
| **`sparse_growth_rnn`** (`生长 RNN`) | 14 team-local sensors (`ball_dx/dy/dist`, `has_ball`, `team_has_ball`, `goal_dx/dy`, `anchor_dx/dy`, `mate_dx/dy`, `opp_dx/dy`, `bias`) | Hidden neurons **`H0..H7`** (`tanh` units + sparse synapses + optional self-loops) | 5 direct outputs (`moveX`, `moveY`, `kickTrigger`, `kickAimY`, `kickPower`) | `1..8` hidden neurons, `<= 64` synapses |
| **`cmaes_linear` → `cmaes_hybrid`** (`演化 CMA`) | Action-group objective features (Shot/Pass/Dribble/Defend) + urgency & playstyle | Linear Skip Backbone (67 floats) + **`R0..R5`** insertable nonlinear residual hidden neurons (`tanh`) | Action-group utility margins `Q(a)` (10 outfield / 3 GK action groups) | `0..6` residual hidden neurons |
| **`nca_local_field`** (`元胞 NCA`) | 6 sensory grid channels on `9×9` (`ch0` ball, `ch1` mates, `ch2` opps, `ch3` goal, `ch4` anchor, `ch5` walls) | Diffusing chemical wave channels (**`ch6` Attack**, **`ch7` Threat**, optional **`ch8` Support**) + Diffusion Depth **`T ∈ [3..6]`** + 16–24 kernel weights | Central finite-difference gradients `∇ch6, ∇ch7` + `kickThreshold` / `gradGain` | `2..3` wave channels, `T ∈ [3..6]` steps |

> Note: `rule_utility` (`学院规则`) represents an unedited academy textbook baseline. In the Neuro-Lab, applying any Neuro-Card to a `rule_utility` player prompts a clean one-click conversion into `cmaes_hybrid` seeded identically with their 67-float weights.

### 3.2 Neuro-Card Taxonomy & Strategic Tradeoffs

A common pitfall in "upgrade tree" games is making "bigger network = always better." In `football_sim`, **both adding AND pruning are first-class strategic tools** because:
- Every extra hidden neuron / wave channel **raises representational ceiling** (allowing conditional plays like *"cut inside when defender is on the left, cross when defender is on the right"*), **but** increases search dimensionality `d` (slower drill convergence per weekly training slot) and consumes finite **Neural Slot Budget** (`maxHiddenSlots`).
- Conversely, **pruning** cuts search dimensionality (making future drills converge faster on remaining circuits) AND **surgically excises evolved bad habits** (e.g., a noisy hidden unit `H3` that fires prematurely under press and causes wild turnovers).

| Card | Chinese Name | Applicable Species | Exact Structural Mutation | Strategic Tradeoff / Best Use Case |
|---|---|---|---|---|
| **Expansion Card** | **扩容卡** | All 3 (`RNN`: `+1 H_k`; `CMA`: `+1 R_k`; `NCA`: `T + 1` or `+ch8`) | Inserts 1 new hidden neuron (`Near-Zero Init`) with 2–3 sparse taps, or increments NCA diffusion horizon `T → T+1` (up to `6`). | Raises tactical ceiling for high-potential youngsters; enters **「待驯化」** state until trained in drills. |
| **Precision Prune Card** | **精准剪枝卡** | All 3 (`RNN`/`CMA`: remove 1 hidden node or bottom-k weak edges; `NCA`: `T - 1` or zero noisy cross-term) | Deletes the selected neuron & all incident synapses (or prunes weak edges `|w| < ε`). | Excises bad habits spotted in Twin-Pitch slow-mo; frees slot cap & speeds up future drill convergence. |
| **Recurrent Loop Card** | **自循环卡** | `RNN` (`h_i → h_i` / `h_i → h_j`), `CMA` (1-tick action-hysteresis memory tap), `NCA` (`ch6 ↔ ch7` cross-wave feedback) | Adds a temporal feedback synapse initialized near zero (`+0.15`), giving the neuron multi-tick memory. | Enables feints, delayed runs, and sustained press commitments; risks oscillation if over-applied. |
| **Synapse Lock Card** | **锁核卡** | All 3 | Marks up to 3 synapses (or 1 hidden neuron's fan-in/fan-out, or 2 NCA kernel terms) as `locked: true`. | Protects a proven clutch circuit (e.g., far-post finishing neuron) from weight drift during future drills. |
| **Veteran Graft Card** | **名宿嫁接卡** | Same-species Donor (`age >= 30` or retiring) → Recipient (`age <= 24`, free slot) | Copies one hidden neuron (fan-in, bias, self-loop, fan-out scaled by `0.5×` safety dampener) or NCA attack-wave subkernel from Donor to Recipient. | Preserves club tactical heritage across generations when a club legend retires (`retirementAge 34..36`). |

### 3.3 Safety & Interpretability Invariants

1. **`Near-Zero Init` & 「待驯化」(Untrained) Node State**:
   - Any newly inserted hidden neuron (`扩容卡`) initializes its outgoing weights in `U[-0.05, +0.05]` and receives `status: 'untrained'` (**待驯化**).
   - Guarantee: Immediately after adding a neuron, the player's match output perturbation is bounded (`|Δy| < 0.05`), so surgery **never breaks a star player's existing competence** before they enter the training ground. Once the player completes 1 evolution drill in which that node's outgoing norm grows past `0.15`, its badge upgrades to **已驯化 (Active)**.
2. **Per-Node Causal Contribution Breakdown (`移动 / 射门 / 传球 / 防守`)**:
   - Clicking any hidden neuron `H_k` (or NCA wave channel) displays an automated 4-bar **Behavioral Impact Profile** (`移动 Move`, `射门 Shoot`, `传球 Pass`, `防守 Defend`).
   - Computed deterministically via **single-node ablation** on a 12-clip reference bank: measure L1 divergence in movement velocity, shot triggers, pass selections, and defensive pressing distance when `H_k` is clamped to `0`.
   - Allows managers to immediately see *"H2 drives 78% of this striker's shooting decisions, while H3 mostly causes defensive panic"* before deciding whether to Lock (`锁核卡`) or Prune (`精准剪枝卡`).
3. **1-Step Stable Snapshot Rollback (`lastStableSnapshot`)**:
   - Every committed Neuro-Card surgery snapshots the pre-surgery `PlayerBrainGenome` into `genome.lastStableSnapshot` (1 deep copy per player, ~1–2 KB JSON).
   - At any point before the next surgery on that player, the manager can click **「回滚至上次稳定脑」** to restore the exact pre-surgery genome (note: consumed card is not refunded after match deployment, preventing infinite free rerolls, while preview cancellations always refund 100%).

---

## 4. Deterministic CRN Twin-Pitch A/B Surgery Preview Sandbox

> **User Requirement #2 — Signature UX**: Never ask a manager to edit a neural network blind. Before committing ANY Neuro-Card (Add / Prune / Loop / Graft), the Neuro-Lab opens a **Deterministic Twin-Pitch A/B Comparison Sandbox**.

### 4.1 Exact CRN Side-by-Side Synchronization

Because `football_sim/engine/prng.ts` uses **stateless event-keyed SplitMix32 hashing (`RandomKey`)** keyed by `(matchSeed, tick, actorSlot, targetSlot, eventType, drawIndex)` rather than a mutable sequential PRNG stream, running two simulations from the same `Scenario` and `matchSeed` guarantees **Common Random Numbers (CRN)**:

- **Left Pitch — 基准脑 (Baseline)**: Runs the player's current intact genome `θ_base`.
- **Right Pitch — 改造预览 (Proposed)**: Runs the proposed candidate genome `θ_edit` (with the target Neuro-Card tentatively applied).
- **Strict Control Equivalence**:
  - Identical `matchSeed`, identical initial positions, identical opponent squad & genomes, identical 60 Hz physics (`engine/simulator.ts`), identical random scatter/tackle rolls at every matching event.
  - Until the edited neuron actually changes a decision, both pitches stay **pixel-for-pixel identical** — the exact tick where the two trajectories split (`firstDivergenceTick`) visually pinpoints the causal moment of the edit!

### 4.2 Dual-Persona Playback & Speed Controls

Managers inspect neural edits in two very different styles: **tactical film-room connoisseurs** who want to watch the exact split-second a neuron fires, and **spreadsheet strategists** who want rapid statistical verification. The Twin-Pitch Sandbox serves both seamlessly in one unified bar:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  [ ◀ 重播 ] [ ⏸ 暂停 ]  速度: [ 0.25× ] [ 0.5× ] [ 1× ] [ 4× ] [ 16× ]       │
│  [ ⏭ 跳至分歧点 t=3.42s ]   场景: [ 2v2 配合 ▾ ]   [ 📊 100局瞬间统计 ]       │
├──────────────────────────────────────┬───────────────────────────────────────┤
│  左场 · 基准脑 (完整 H0..H3)          │  右场 · 改造预览 (剪枝 H3)             │
│  [ 60Hz Canvas PitchRenderer ]       │  [ 60Hz Canvas PitchRenderer ]        │
│  同步时钟 t = 03.42s  |  比分 0 - 0   │  同步时钟 t = 03.42s  |  比分 1 - 0    │
├──────────────────────────────────────┴───────────────────────────────────────┤
│  🔬 实时神经激活探针 (慢放 0.25× / 0.5× 自动展开)                              │
│  H3 激活曲线: ▁▁▂▃▇█ (+0.94 过激)   │  H3: [已剪枝 0.00]                      │
│  ⚡ 分歧事件 t=3.42s: 左场 H3 过激激活 → 仓促解围丢球；右场剪枝后冷静送出直塞   │
├──────────────────────────────────────────────────────────────────────────────┤
│  📊 100局 CRN 配对统计 (同种子对偶评测)                                        │
│  进球率: 34% → 51% (+17% ▲) | 失误/90: 21.4 → 14.2 (-7.2 ▲) | 传球%: 61→72%  │
├──────────────────────────────────────────────────────────────────────────────┤
│                [ 取消并退回卡牌 (0消耗) ]     [ 确认应用改造 (消耗 精准剪枝卡×1) ] │
└──────────────────────────────────────────────────────────────────────────────┘
```

#### Mode A — Slow-Mo Causal Inspection (`0.25×` / `0.5×` + Scrubber)
- **Synchronized Neuron Activation Probe**: Captures a lightweight `NeuronProbeSample` at each decision cadence tick (`15 Hz` RNN / `10 Hz` NCA / `8 Hz` CMA) for the edited neuron(s) and their top-2 connected inputs/outputs.
- **Live Gauge & Sparkline**: Displays real-time activation values (`[-1, +1]` for RNN/CMA hidden units; center-cell wave amplitude `ch6/ch7` for NCA) synced directly to the playback scrubber.
- **Automated Causal Divergence Markers**: The sandbox scans the paired frame buffers for the earliest and highest-impact divergence points (`|pos_L - pos_R| > 0.6m` or divergent kick/action choice) and synthesizes plain-Chinese football captions linking the neuron's spike to the pitch event:
  - Example (Prune): *`t=3.42s: 左场 H3 过激激活 (+0.94) → 仓促解围；右场剪枝后保持控球并送出贴地直塞`*
  - Example (Add / Graft): *`t=5.18s: 右场嫁接节点 H4 激活 (+0.76) → 禁区弧顶果断兜射远角破门`*
  - Example (NCA `T=4 → T=5`): *`t=4.05s: 右场进攻波提前 1 格绕过中卫阻断 → 发现弱侧空当`*
- **One-Click Divergence Jump**: Button `跳至分歧点` seeks both canvases to `firstDivergenceTick - 45 ticks` (`0.75s` lead-in) and drops playback speed to `0.5×` automatically.

#### Mode B — High-Speed & 100-Rep Instant Statistical Verification (`4×` / `16×` / Batch Stats)
- **Fast Visual Skim (`4×` / `16×`)**: Lets managers scrub through 5–10 different seed scenarios in seconds to confirm visual eye-test consistency.
- **100-Rep Instant CRN Batch Summary**: Runs 100 mirrored micro-scenarios (`~200ms` total in Web Worker!) comparing `θ_base` vs `θ_edit` on identical seeds and reports:
  - **Goal Rate Delta** (`进球率 Δ`)
  - **Assist Rate Delta** (`助攻率 Δ`)
  - **Turnover Rate Delta** (`失误/90 Δ`)
  - **Pass Completion Delta** (`传球成功率 Δ`)
  - **Shot Conversion Delta** (`射正转化率 Δ`)
  - **Corner Dwell Guard** (`角旗停滞 %`, red warning if `> 2%`)
  - **Paired 95% Confidence Interval** (reuse v1's paired difference `meanDiffD ± 1.96 * seD` math from `training/benchmark.ts`!).
- **Note for `Near-Zero Init` Expansion Cards**: When previewing an `扩容卡` (newly added untrained neuron), the sandbox additionally offers an optional **「预览 3 轮快速驯化后效果」** button (~1.5s worker dry-run) so the manager can see the neuron's *potential* post-training impact before deciding whether to spend the card.

### 4.3 Zero-Risk Commit-or-Cancel Contract

1. Entering the Twin-Pitch Sandbox operates strictly on an **ephemeral cloned candidate genome** (`candidateGenome`) — `ClubSeasonState` is untouched.
2. Clicking **「取消并退回卡牌」** closes the modal immediately with **zero card consumption**, **zero weekly slot cost**, and **zero state mutation**.
3. Clicking **「确认应用改造」** atomically:
   - Saves current `genome` into `candidateGenome.lastStableSnapshot` (stripping nested snapshots to keep depth = 1).
   - Commits `candidateGenome` into `ClubSeasonState.brainGenomes[player.brainGenomeId]`.
   - Decrements the selected `NeuroCard` from `ClubSeasonState.neuroLab.cards`.
   - Appends an immutable `BrainHistoryEntry` (card type, timestamp/week, Twin-Pitch batch delta summary) and persists via `serializeSeasonState()`.

---

## 5. Data Schema Extensions & Web Worker Protocol

All v2.0 / v2.5 types extend v1.0 cleanly with **additive optional fields** so existing v1.0 `localStorage` saves migrate with zero data loss.

### 5.1 TypeScript Schema Extensions (`engine/types.ts` & `club/neuro_lab.ts`)

```ts
import type { BrainSpeciesId, LinearBrainWeights, MatchEvent, MatchFrame, PlayerId } from './engine/types';
import type { SparseRnnGenome } from './engine/brains/sparse_rnn';
import type { NcaRuleParams } from './engine/brains/nca_field';

/** v2.5 extension of LinearBrainWeights adding 0..6 nonlinear residual hidden neurons */
export interface CmaesHybridGenome {
  species: 'cmaes_linear' | 'cmaes_mlp';
  linear: LinearBrainWeights; // exact 67-float v1 skip backbone
  residualHidden: Array<{
    id: string;               // 'R0'..'R5'
    status: 'untrained' | 'active';
    bias: number;
    inWeights: Array<{ featureIndex: number; w: number; locked?: boolean }>;
    outWeights: Array<{ actionGroupIndex: number; w: number; locked?: boolean }>;
    recurrentW?: number;      // optional 1-tick hysteresis loop
    locked?: boolean;
  }>;
}

export interface SparseRnnNodeMeta {
  id: string;                 // 'H0'..'H7'
  status: 'untrained' | 'active';
  locked?: boolean;
  graftedFromPlayerName?: string;
}

export interface SparseRnnPlayerGenome {
  species: 'sparse_growth_rnn';
  rnn: SparseRnnGenome;
  nodes: SparseRnnNodeMeta[];
  lockedConnKeys: string[];   // `${src}->${dst}` protected by 锁核卡
}

export interface NcaPlayerGenome {
  species: 'nca_local_field';
  rule: NcaRuleParams;
  steps: 3 | 4 | 5 | 6;       // configurable diffusion depth T (default 4)
  extraSupportChannel?: {     // optional ch8 added via 扩容卡
    enabled: boolean;
    status: 'untrained' | 'active';
    w8_self: number;
    w8_cardMax: number;
    w8_mateSrc: number;
    w8_oppBlock: number;
    readoutGain: number;
  };
  lockedParams: Array<keyof NcaRuleParams>;
}

export type SpeciesGenomePayload =
  | SparseRnnPlayerGenome
  | NcaPlayerGenome
  | CmaesHybridGenome;

export interface BrainHistoryEntry {
  season: number;
  week: number;
  kind: 'drill_evolution' | 'card_surgery' | 'rollback' | 'species_convert';
  summaryZh: string;          // e.g. "单刀特训 Gen 3→4：破门率 38%→54%"
  cardKind?: NeuroCardKind;
  validationMetricBefore?: number;
  validationMetricAfter?: number;
}

export interface NodeContributionProfile {
  nodeId: string;             // 'H0'..'H7' | 'R0'..'R5' | 'ch6' | 'ch7' | 'ch8'
  moveImpact: number;         // normalized [0..1]
  shootImpact: number;        // normalized [0..1]
  passImpact: number;         // normalized [0..1]
  defendImpact: number;       // normalized [0..1]
  dominantLabelZh: string;    // e.g. "射门触发核" / "防守逼抢核"
}

export interface PlayerBrainGenome {
  genomeId: string;           // referenced by PlayerBase.brainGenomeId
  playerId: PlayerId;
  generation: number;         // starts at 0; increments on validated drill promotion
  payload: SpeciesGenomePayload;
  trainingHistory: BrainHistoryEntry[];
  cachedContributions?: NodeContributionProfile[];
  /** 1-step rollback snapshot (never nested) */
  lastStableSnapshot?: Omit<PlayerBrainGenome, 'lastStableSnapshot'>;
}

export type NeuroCardKind =
  | 'expand_neuron'           // 扩容卡
  | 'prune_neuron'            // 精准剪枝卡
  | 'recurrent_loop'          // 自循环卡
  | 'lock_synapse'            // 锁核卡
  | 'veteran_graft';          // 名宿嫁接卡

export interface NeuroCard {
  cardId: string;
  kind: NeuroCardKind;
  rarity: 'standard' | 'rare' | 'legendary';
  obtainedWeek: string;       // e.g. "S2W03"
  /** Optional donor metadata for 名宿嫁接卡 generated when a veteran retires */
  donorMeta?: {
    donorPlayerName: string;
    donorSpecies: BrainSpeciesId;
    donorNodeLabelZh: string;
    donorPayloadFragment: unknown;
  };
}

export interface NeuroLicenseState {
  unlocked: boolean;
  unlockedAtSeason: number | null;
  storySeen: boolean;
  sandboxEarlyUnlock: boolean; // Settings opt-in override for immediate Act II access
  requiredSeasonFinish: number; // default 1 (completing Season 1)
}

export interface NeuronProbeSample {
  tick: number;
  timeSec: number;
  nodeId: string;
  baselineActivation: number; // [-1..+1] (0 if node doesn't exist in baseline)
  proposedActivation: number; // [-1..+1] (0 if node pruned in proposed)
  baselineActionLabel?: string;
  proposedActionLabel?: string;
}

export interface CausalDivergenceEvent {
  tick: number;
  timeSec: number;
  severity: 'minor' | 'key_play' | 'goal_swing';
  nodeId: string;
  baselineActivation: number;
  proposedActivation: number;
  captionZh: string;          // plain-Chinese causal explanation
}

export interface BatchComparisonStats {
  replications: number;       // e.g. 100 CRN-mirrored scenarios
  baselineGoalRatePct: number;
  proposedGoalRatePct: number;
  baselineAssistRatePct: number;
  proposedAssistRatePct: number;
  baselinePassPct: number;
  proposedPassPct: number;
  baselineTurnoversPer90: number;
  proposedTurnoversPer90: number;
  baselineShotConvPct: number;
  proposedShotConvPct: number;
  proposedCornerDwellPct: number;
  pairedMeanDiffD: number;
  pairedCi95Low: number;
  pairedCi95High: number;
}

export interface TwinPitchPreviewSession {
  sessionId: string;
  playerId: PlayerId;
  card: NeuroCard;
  scenarioId: string;
  matchSeed: number;
  baselineGenome: PlayerBrainGenome;
  proposedGenome: PlayerBrainGenome;
  baselineFrames: MatchFrame[];
  proposedFrames: MatchFrame[];
  baselineEvents: MatchEvent[];
  proposedEvents: MatchEvent[];
  probeSamples: NeuronProbeSample[];
  firstDivergenceTick: number | null;
  divergenceEvents: CausalDivergenceEvent[];
  batchStats: BatchComparisonStats | null;
  playbackSpeed: 0.25 | 0.5 | 1 | 4 | 16;
}
```

### 5.2 Browser Web Worker Message Protocol (`worker/neuro_worker.ts`)

```ts
export type EvolutionWorkerRequest =
  | {
      type: 'EVOLVE_PLAYER_DRILL';
      jobId: string;
      playerId: PlayerId;
      genome: PlayerBrainGenome;
      drillVenue: 'solo_drill' | 'pair_chemistry' | 'team_scrimmage';
      scenarioSeeds: number[];      // training seeds
      validationSeeds: number[];    // disjoint CRN-mirrored held-out seeds
      budgetRollouts: number;       // default 800..1200 (~2-4s)
    }
  | {
      type: 'RUN_TWIN_PITCH_PREVIEW';
      jobId: string;
      playerId: PlayerId;
      baselineGenome: PlayerBrainGenome;
      proposedGenome: PlayerBrainGenome;
      targetNodeId: string;
      previewSeed: number;
      batchReps: number;            // e.g. 100 CRN mirrored reps
    }
  | {
      type: 'COMPUTE_NODE_CONTRIBUTION';
      jobId: string;
      playerId: PlayerId;
      genome: PlayerBrainGenome;
      referenceSeeds: number[];     // 12 deterministic reference clips
    }
  | {
      type: 'CANCEL_JOB';
      jobId: string;
    };

export type EvolutionWorkerResponse =
  | {
      type: 'PROGRESS';
      jobId: string;
      generation: number;
      totalGenerations: number;
      rolloutsDone: number;
      bestTrainMetric: number;
    }
  | {
      type: 'EVOLVE_RESULT';
      jobId: string;
      promoted: boolean;
      candidateGenome: PlayerBrainGenome;
      valMetricBefore: number;
      valMetricAfter: number;
      highlightFrames: MatchFrame[];
      highlightEvents: MatchEvent[];
    }
  | {
      type: 'TWIN_PITCH_RESULT';
      jobId: string;
      session: TwinPitchPreviewSession;
    }
  | {
      type: 'CONTRIBUTION_RESULT';
      jobId: string;
      profiles: NodeContributionProfile[];
    }
  | {
      type: 'ERROR';
      jobId: string;
      message: string;
    };
```

---

## 6. Phased Implementation Milestones (`v2.0` → `v2.5`)

Every milestone preserves v1.0 invariants: zero external runtime dependencies, 100% deterministic CRN physics, zero hexagon warriors (`canApplyGrowth()`), `file://` direct browser compatibility, and full `tsc --noEmit && bun test` coverage.

### Phase v2.0 — Per-Player Real Evolution Engine (Act I Invisible Upgrade)

| Milestone | Scope & Deliverables | Acceptance Gate |
|---|---|---|
| **v2.0-M1: Persistent Per-Player Genome Registry** | Extend `engine/brains/registry.ts` to instantiate brains from `PlayerBrainGenome` (`brainGenomes[player.brainGenomeId]`); add `cmaes_hybrid` residual hidden-unit evaluation path; add v1→v2 `localStorage` migration in `club/economy.ts`. | Existing 23 v1 tests pass unmodified; v1 JSON saves load cleanly and auto-hydrate per-player genomes; bit-for-bit determinism verified on identical seeds. |
| **v2.0-M2: Outcome-Only Micro-Evolution & Elitism Worker** | Implement `training/player_evolve.ts` (species-specific mutators for `sparse_growth_rnn`, `nca_local_field`, `cmaes_hybrid` + disjoint held-out CRN elitism gate) and inline-Blob Web Worker bridge with `file://` fallback. | 1,000-rollout drill completes in `<= 4.0s` in Chromium without dropping UI frames; zero regression across 50 seeded drill trials; `cornerDwell <= 2%` and `0` deadlocks/NaNs. |
| **v2.0-M3: Act I Football-Native Progress UX** | Wire v2.0 worker drills into existing Tab 1 (`训练场`) while keeping Act I free of graphs/loss numbers: live drill preview during evolution + football-native `Gen N` & conversion delta badges (`18% → 62%`). | Playwright E2E over `file://` confirms real genome promotion updates player behavior in subsequent league matches with 0 console errors. |

### Phase v2.5 — 「神经重构室」(Neuro-Lab) & Twin-Pitch A/B Surgery Sandbox

| Milestone | Scope & Deliverables | Acceptance Gate |
|---|---|---|
| **v2.5-M0: Mandatory UI SVG Design Review Gate** | Before writing any v2.5 UI code, author and visually inspect static SVG prototypes `football_sim/ui/neuro_lab_ui.svg` (3-Zone Graph + Card Dock + Node Contribution Panel) and `football_sim/ui/twin_pitch_ab_ui.svg` (Twin-Pitch A/B Sandbox + Slow-Mo Activation Probe + 100-Rep Stat Delta Strip) at both `1440×900` and `1280×800`. | User / Design sign-off on visual clarity, Chinese broadcast-sport typography, zero jargon clutter, and zero overflow at `1280×800`. |
| **v2.5-M1: Neuro-Card Surgery Core & Ablation Profiler** | Implement `club/neuro_lab.ts`: 5 card mutators (`扩容卡`, `精准剪枝卡`, `自循环卡`, `锁核卡`, `名宿嫁接卡`), `Near-Zero Init` (`待驯化` badge), 1-step `lastStableSnapshot` rollback, deterministic single-node ablation (`移动/射门/传球/防守`), and Season 1 end `NeuroLicenseState` unlock + card reward drops. | Unit tests cover all 5 cards × all 3 species, `|Δy| < 0.05` on `Near-Zero Init`, 100% lossless rollback, and idempotent Season 1 unlock. |
| **v2.5-M2: CRN Twin-Pitch A/B Engine & Causal Probe** | Extend `engine/simulator.ts` with optional lightweight `NeuronProbeHook` (zero overhead when disabled); implement paired CRN runner emitting synchronized `baselineFrames`/`proposedFrames`, `probeSamples`, `firstDivergenceTick`, plain-Chinese `CausalDivergenceEvent[]`, and 100-rep `BatchComparisonStats`. | Verify identical `baseline` vs `baseline` produces `firstDivergenceTick === null` and `0.000` divergence; pruning an active node produces exact causal divergence tick & valid paired 95% CI. |
| **v2.5-M3: Act II Unlock Sequence & Full Neuro-Lab Web UI** | Implement Season 1 end **「神经操作资格证」** story modal, Settings early sandbox unlock toggle, 6th tab **「神经重构室」**, interactive SVG/Canvas computation graph, and full **Twin-Pitch A/B Comparison Modal** (`0.25×/0.5×/1×/4×/16×`, Pause, Scrubber, Divergence Jump, 100-Rep Stats, Commit/Cancel). | Dual-viewport (`1440×900` & `1280×800`) Playwright visual + E2E QA directly over `file://`: zero console errors, card cancel refunds 100%, card commit persists across `page.reload()`. |

---

## 7. Non-Goals & Guardrails (What We Explicitly Will NOT Do)

1. **No Dense Reward Shaping in Player Drills**: Evolution never adds hand-crafted dense shaping bonuses (like "touch ball +0.01" or "dribble near corner +0.02") — all fitness remains strictly outcome-only (`goals`, `assisted goals`, `clean sheets`, `turnovers`) protected by held-out CRN elitism.
2. **No Erasing Asymmetric Player Flaws**: Neuro-evolution makes a low-control speedster *play smarter around* their flaw, never magically raises `control` past `canApplyGrowth()` limits. Hexagon warriors remain mathematically impossible.
3. **No Heavy ML Frameworks or External CDNs**: Zero TensorFlow.js, zero ONNX Runtime, zero CDN fonts/scripts. All evolution, ablation, and Twin-Pitch CRN simulation run in pure TypeScript compiled into the single offline-capable `web/bundle.js` IIFE.
4. **No Forced Complexity in Season 1**: Act I remains 100% approachable to pure football fans; neural topology editing unlocks strictly after Season 1 mastery (or explicit Settings opt-in).
