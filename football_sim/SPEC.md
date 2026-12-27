# 5v5 AI Football Manager — Engineering & Gameplay Specification (`SPEC.md`)

> **Status**: v2.1 — Converged with `gpt-6.3-astra` (resolved all 19 P0, 20 P1, 7 P2 findings) + Decoupled Optional Stamina & Pluggable Multi-Algorithm Player Brains  
> **Scope**: Authoritative architecture, physics, tactical/AI stack, pluggable multi-algorithm brains (`IPlayerBrain`), optional stamina module, 3 training venues, club economy, TypeScript schemas, cross-algorithm telemetry, and implementation milestones for `football_sim/`.  
> **Product Principle**: Pure, tactile Championship-Manager-lite **5v5 football game** with optional **AI Algorithm School badges** (`学院规则` / `演化 CMA` / `生长 RNN` / `元胞 NCA`) as a scoutable player trait so different algorithms can compete side-by-side on the same pitch — with zero raw hyperparameter/synapse clutter in gameplay.

---

## 0. Core Architectural Tenets

Four distinct responsibilities interact on every play and must never be collapsed into a single scalar reward or monolithic controller:

| Layer | Responsibility | Owner |
|---|---|---|
| **1. Tactical Discipline** | What the team is *allowed* to do (formation roles, hard feasible action set $\mathcal{A}(s, M)$, joint spatial press/cover constraints; passed as anchor hints to direct-control species) | **Manager + Team Tactical Layer** |
| **2. Decision Style** | What an individual outfield player *prefers* to do (4D continuous playstyle `z`, fixed semantic polarity) | **Player Personality (`z`)** |
| **3. Pluggable Brain (`IPlayerBrain`)** | How a player turns game state into decisions — supporting **both** `ACTION_SCORING` (`rule_utility`, `cmaes_linear`, `cmaes_mlp`) and `DIRECT_CONTROL` (`sparse_growth_rnn`, `nca_local_field`) on the same pitch | **Per-Player Algorithm Species** |
| **4. Physical Feasibility** | What a player can *physically execute* (6-axis asymmetric stats + optional toggleable stamina module) | **Deterministic 60 Hz Physics & Execution Engine** |

### Hard Engineering Invariants
1. **Single-Source Deterministic Simulator**: `football_sim/engine/` is pure, zero-DOM TypeScript/ES-module code shared by the browser app and headless Node training. Within a pinned runtime version, identical seeds produce exact tick-for-tick replay determinism; cross-runtime (Node vs. browser) event parity is verified via a fixed replay test corpus.
2. **Outcome-Only Match Fitness**: Zero positional, pass-count, possession, dribble-distance, formation-adherence, or stamina-remaining terms in offline match fitness. All such metrics are strictly diagnostics and release-gate tests.
3. **Career-Wide "No Hexagon Warrior" Invariant**: Asymmetric stat spread, mandatory flaw, and peak cap are enforced at generation AND on every positive stat change across a player's entire career.
4. **Optional Decoupled Stamina**: Stamina is a **toggleable module** (`MatchConfig.stamina.enabled`, `TrainingConfig.fitnessCostEnabled`), NOT an architectural pillar. When disabled, the core simulation, action generator, brains, and 6-axis stat budgets operate cleanly with zero dead weights or broken equations.
5. **Physics Fairness Across Algorithms**: Every `IPlayerBrain` — whether `ACTION_SCORING` or `DIRECT_CONTROL` — routes through the **exact same 60 Hz physics engine**, kinematic limits, kick scatter, first-touch model, tackle duels, and 4-second GK hold rule. No algorithm species can bypass physical constraints.

---

## 1. Pitch Geometry, Match Rules & Deterministic Physics (60 Hz)

### 1.1 Coordinate System & Pitch Dimensions
- **World frame**: Origin `(0, 0)` at center spot; Home attacks `+x`, Away attacks `-x`.
- **Team-local frame** (used by ALL tactical, anchor, feature, and style math to guarantee exact mirror symmetry):
  $$X = d_{\text{attack}} \cdot x, \quad Y = d_{\text{attack}} \cdot y, \quad d_{\text{attack}} = \begin{cases} +1 & \text{Home} \\ -1 & \text{Away} \end{cases}$$
  *(180° rotation preserves each team's own left/right orientation and attack direction `+X`.)*
- **Pitch size**: Length $L = 40.0\text{ m}$ ($x \in [-20.0, +20.0]$), Width $W = 24.0\text{ m}$ ($y \in [-12.0, +12.0]$).
- **Goals**: Goal lines at $x = \pm 20.0$, opening width $G_W = 4.4\text{ m}$ ($y \in [-2.2, +2.2]$), net depth $1.5\text{ m}$.
- **Penalty / GK Box**: Depth $5.5\text{ m}$ ($|x| \ge 14.5$), width $10.0\text{ m}$ ($|y| \le 5.0$). Hand-reach dive saves apply strictly inside own box; outside the box, GK uses foot capture only.
- **Entity radii**: Player $r_p = 0.45\text{ m}$, ball $r_b = 0.22\text{ m}$. Player centers are clamped to $|x| \le 20.0 - r_p$, $|y| \le 12.0 - r_p$.

### 1.2 Match Timing, Rules & Deterministic Restart State Machine
- **Format**: `5v5` (`1 GK + 4 Outfield`). **No offside** and **no cards/fouls** in Phase 1 (authentic fast-paced 5v5 rules; tackling is resolved via continuous physical risk-reward).
- **Match clock**: `7,200` active play ticks (`120.0 s` real time @ `60 Hz`, `3,600` ticks/half, mapped linearly to display `00'–45'` / `45'–90'`), with an interactive **Halftime** pause for formation and substitution changes. Playback supports `1x / 2x / 4x` and instant headless simulation.
  - **Clock rule**: Pause menus and `DEAD / PLACE` restart countdowns do **not** consume match clock ticks (prevents kick-out-of-bounds time-wasting exploits).
- **Boundary & Goal Rule (Continuous Earliest-TOI Resolution)**:
  - Boundary crossing uses **ball center**: goal occurs when ball center crosses $x = \pm 20.0$ with $|y| \le 2.2$. Ball radius $r_b$ applies to physical player/GK contacts only.
  - On every `60 Hz` tick, solve continuous time-of-impact (TOI) over the ball's displacement segment for: (1) earliest player/GK contact, (2) earliest touchline crossing ($|y| = 12.0$), (3) earliest goal-line crossing ($|x| = 20.0$). Resolve the strictly smallest TOI; on exact ties: `GK/player contact < goal < touchline`, and player ties break by canonical `slotIndex`.
- **Restart Ownership & State Machine (`LIVE → DEAD → PLACE → RESTART_KICK → LIVE`)**:
  - Touchline crossing → Kick-in to opponent of `lastTouchTeam`.
  - Goal-line crossing (`|y| > 2.2`) → Goal-kick to defending team if attacker touched last; Corner to attacking team if defender touched last.
  - Goal → Kick-off to conceded team (`60` ticks celebration, then `PLACE`).
  - During `PLACE` (`36` ticks = `0.6 s`, non-resettable countdown): ball snaps inside legal boundary margin (`0.25 m` inward), taker is placed behind ball, defenders are pushed `>= 3.0 m` away and projected inside pitch (max `3` separation passes; deterministic template fallback if crowded). `RESTART_KICK` enforces an inward-pointing legal pass/kick with taker self-recapture lock (`13` ticks) and immediately transitions to `LIVE`.

### 1.3 Fixed 60 Hz Tick Execution Order (Snapshot-Isolated)
Every simulation tick executes in strict sequence with **zero** mid-tick recursion or Home-before-Away bias:
1. Snapshot current match state (`stateSnap`).
2. Advance match phase / restart state machine (`LIVE / DEAD / PLACE / RESTART_KICK`).
3. Update Team Tactical Layer if `tick % 15 === 0` (`4 Hz`) or phase/possession changed materially.
4. Resolve joint team assignments (`Cover`, `Press`, `Mark`, `Receive`, `ChaseLooseBall`).
5. Schedule brain ticks per player's `IPlayerBrain.cadenceHz` via exact integer accumulator (`acc += cadenceHz; if (acc >= 60) { acc -= 60; decide(); }`, default `8 Hz` for `ACTION_SCORING`, `10–20 Hz` for `DIRECT_CONTROL`) plus one-shot material triggers (possession change, restart kick). Each player makes **at most 1 ordinary decision per tick**, reading exclusively from `stateSnap`.
6. Dispatch by brain mode: `ACTION_SCORING` players generate legal candidates $\mathcal{A}(s, M)$, score $Q(s, a, z)$, and resolve `ActionCommitment` hysteresis; `DIRECT_CONTROL` players evaluate their local observation/grid into raw `(moveVec, kickIntent, shield)` intents.
7. Execute movement & kick/pass-windup intents for all 10 players simultaneously through the unified 60 Hz physics constraints.
8. Integrate ball & player physics (`60 Hz`), resolve earliest TOI contacts & boundaries, resolve soft player-player separation (`2–3` passes, deterministic ID tie-break for zero distance).
9. Resolve possession, first-touch, GK state machine, and tackles (max 1 duel per carrier per tick).
10. Update stamina ODE & recoverable cap **only if `MatchConfig.stamina.enabled === true`**; record per-species compute & match telemetry events.

### 1.4 Unified Ball Kinematics & Closed-Form Trajectory Module
Every trajectory prediction (Action Generator, `PassLead` solver, GK reactive save) and the 60 Hz integrator share **one exact ball physics module** (`k = 0.85 s⁻¹`, stop threshold $v_{\min} = 0.08\text{ m/s}$):
- **Stop time & exact max reach**:
  $$t_{\text{stop}}(v_0) = \max\!\left(0, \frac{\ln(v_0 / v_{\min})}{k}\right), \quad d_{\text{stop}}(v_0) = \max\!\left(0, \frac{v_0 - v_{\min}}{k}\right)$$
- **Exact arrival time** (returns `{ reachable: false }` instead of `Infinity` when unreachable; never passes `Infinity`/`NaN` into features):
  $$t_{\text{ball}}(d, v_0) = \begin{cases} 0 & d = 0 \\ \text{unreachable} & v_0 \le v_{\min} \lor d > d_{\text{stop}}(v_0) \\ -\dfrac{1}{k}\ln\!\left(1 - \dfrac{k\,d}{v_0}\right) & \text{otherwise} \end{cases}$$
- **Exact per-tick displacement integration** (matches closed-form identically):
  $$h = \min(\Delta t,\, t_{\text{stop}}(\|v_b\|)), \quad \Delta p_b = v_b \cdot \frac{1 - e^{-k h}}{k}, \quad v_b' = \begin{cases} 0 & h = t_{\text{stop}} \\ v_b e^{-k h} & \text{otherwise} \end{cases}$$
- **Kick speed & accuracy scatter** (normalized stat $\hat{s} = (s - 20)/75 \in [0, 1]$):
  $$v_{\text{kick,max}}(P) = 11.0 + 13.0\,\hat{s}_{\text{pow}} \in [11.0, 24.0]\text{ m/s}$$
  $$\sigma_\theta = \left(0.025 + 0.145\,(1 - \hat{s}_{\text{acc}})\right)\,(1 + 0.55\,p_{\text{press}})\,(1 + 0.45\,(1 - E/E_{\max}))\text{ rad}$$
  Sampled via CRN Box-Muller clamped to $\pm 2.5\,\sigma_\theta$.

### 1.5 Loose-Ball & Possession State Machine
Actual physical control is cleanly separated from tactical possession so mid-flight passes do not trigger spurious tactical flips:
```ts
export type BallPhase = 'CONTROLLED' | 'IN_FLIGHT' | 'LOOSE' | 'RESTART' | 'DEAD';

export interface PossessionState {
  phase: BallPhase;
  ownerId: PlayerId | null;
  controllingTeam: TeamId | null;      // tactical possession (retained during own pass flight)
  lastTouchTeam: TeamId | null;
  intendedReceiverId: PlayerId | null; // set on PassFeet / PassLead, cleared on intercept/expiry
  flightId: number;                    // incremented on every kick/deflection/parry
  kickLockPlayerId: PlayerId | null;
  kickLockUntilTick: number;           // +13 ticks (0.217 s) after kick
}
```
- **In-flight pass**: Attacking team retains `controllingTeam`. `intendedReceiverId` executes deterministic `Receive` toward the intercept point; opponents may contest. Tactical possession flips ONLY when an opposing player gains control or the ball becomes `LOOSE` with no reachable friendly receiver.
- **Loose / stopped ball**: When `phase === 'LOOSE'`, each team's Layer 1 deterministically assigns its single lowest-ETA available outfield player to `ChaseLooseBall` (mandatory non-scored action, zero extra Brain parameters), guaranteeing no reachable stopped ball is ever ignored.

### 1.6 Outfield Kinematics, First-Touch & Physical Tackling
- **Speed, acceleration, heading**:
  - $v_{\text{base}} = 4.4 + 3.0\,\hat{s}_{\text{pace}} \in [4.4, 7.4]\text{ m/s}$; stamina-scaled $v_{\text{eff}} = v_{\text{base}}\,(0.65 + 0.35\sqrt{E/E_{\max}})$.
  - Dribble multiplier: $\mu_{\text{drib}} = 0.78 + 0.14\,\hat{s}_{\text{ctrl}} \in [0.78, 0.92]$.
  - Acceleration limit: $a_{\max} = 7.0 + 11.0\,\hat{s}_{\text{agil}} \in [7.0, 18.0]\text{ m/s}^2$. **True vector velocity clamping**: $\|\Delta v\| \le a_{\max}\Delta t$ (prevents physically impossible lateral whip acceleration).
  - Heading updates independently at $\omega_{\max} = 3.2 + 5.8\,\hat{s}_{\text{agil}} \in [3.2, 9.0]\text{ rad/s}$ (stationary players can pivot in place). Braking speed near target $d_{\text{rem}}$: $v_{\text{desired}} \le \sqrt{2 a_{\max} d_{\text{rem}}}$.
  - Controlled ball sits at fixed front carry offset `0.58 m` along carrier heading (clamped inside pitch).
- **2D First-Touch Reception (`Control`)**:
  - Capture radius $r_{\text{ctrl}} = 0.72 + 0.33\,\hat{s}_{\text{ctrl}} \in [0.72, 1.05]\text{ m}$.
  - On free-ball contact at incoming speed $v_{\text{in}}$, compute pressure & back-to-ball factor $f_{\text{diff}} = 1 + 0.40\,p_{\text{press}} + 0.35\,\mathbb{I}(\text{backToBall})$:
    $$\sigma_{\text{touch}} = \left(0.10 + 0.34\,(1 - \hat{s}_{\text{ctrl}})\right) \cdot \min\!\left(1.6, \frac{v_{\text{in}}}{11.0}\right) \cdot f_{\text{diff}}\text{ m}$$
  - Sample 2D Gaussian $(e_x, e_y) \sim \mathcal{N}(0, \sigma_{\text{touch}}^2)$, $r_{\text{err}} = \sqrt{e_x^2 + e_y^2}$. If $r_{\text{err}} \le r_{\text{ctrl}}$, clean trap (`CONTROLLED`); else **heavy touch**: ball deflects along incoming+facing blend with speed $\min(5.5, 0.45\,v_{\text{in}} + 1.5\,r_{\text{err}})$ and sets an `8`-tick re-capture lock on the trapper (never teleports the ball).
- **Physical Tackle Duel & Shield Caps**:
  - Trigger: defender within $d < 1.15\text{ m}$ of carrier, defender facing ball within $75^\circ$, defender off attempt cooldown (`27` ticks = `0.45 s`), carrier off new-owner protection (`8` ticks). **Max 1 duel per carrier per tick** (earliest contact / canonical slot tie-break).
  - Carrier front alignment: $\text{frontAlign} = \text{clamp}(\hat{f}_{\text{carrier}} \cdot \widehat{p_{\text{def}} - p_{\text{carrier}}}, 0, 1)$.
  - Shield validity: `shieldValid = isShielding && bodyBetween(carrier, defender, ball)` (directional only — cannot shield from in front!). `ShieldBall` caps speed to `0.35 * v_eff`, max continuous duration `48` ticks (`0.8 s`), cooldown `30` ticks (`0.5 s`).
  - Duel probability:
    $$\Delta = 0.45\,(\hat{s}_{\text{agil,def}} - \hat{s}_{\text{ctrl,att}}) + 0.35\,(\hat{s}_{\text{pow,def}} - \hat{s}_{\text{agil,att}}) + 0.20\,\text{frontAlign} - 0.35\,\mathbb{I}(\text{shieldValid}), \quad p_{\text{steal}} = \sigma(2.4\,\Delta)$$
  - **Success**: defender gains ball (`8`-tick new-owner protection), carrier stumbles `18` ticks (`0.30 s`, $v \leftarrow 0.4v$).
  - **Failure**: defender staggers `21` ticks (`0.35 s`, $v_{\max} \leftarrow 0.45 v_{\max}$), burns `4.0` stamina, enters `27`-tick attempt cooldown. **No global immunity granted to carrier.**

### 1.7 Unified GK Physical Mapping & Save State Machine
**Single-Point Physics Mapping** (maps `GkStats` to shared engine fields at match init — zero `undefined` reads):
- `baseSpeed = 4.6 + 2.8 * rushHat`, `aMax = 7.0 + 11.0 * reflexHat`, `omegaMax = 3.2 + 5.8 * reflexHat`, `footControl = distributionHat`, `tacklePower = physicalHat`, `kickMax = 12.0 + 12.0 * distributionHat`, `kickScatter = 0.03 + 0.13 * (1 - distributionHat)`, `staminaCap & ODE = identical to outfield`.

**Explicit GK State Machine**:
`GkMode = 'POSITION' | 'RUSH' | 'REACTING' | 'DIVING' | 'RECOVERING' | 'HOLDING'`
- **Reactive Save Trigger**: Fires ONLY when `ball.phase ∈ {'IN_FLIGHT','LOOSE'}`, ball is moving toward **own goal**, crossing own goal line within `(0, 1.2 s]` at $|Y_{\text{cross}}| \le 2.2 + r_b$, `gkMode ∈ {'POSITION','RUSH'}`, and `ball.flightId !== gk.lastReactedFlightId`.
- **Save Execution**: Records `lastReactedFlightId = ball.flightId`; enters `REACTING` for `ceil(60 * (0.24 - 0.16 * reflexHat))` ticks (`5–15` ticks), then `DIVING` (max `27` ticks = `0.45 s`, max dive speed `7.5 m/s`, integrated through standard physics). Inside own penalty box, effective hand reach is `0.95 + 0.45 * positioningHat` (`0.95–1.40 m`); outside box, feet capture only.
- **Save Resolution**: Evaluated by continuous TOI before goal-line crossing. Clean catch probability $p_{\text{catch}} = \sigma(2.0\,(\hat{s}_{\text{phys}} - v_{\text{shot}}/24.0))$ → `HOLDING`; otherwise **parry** outward away from goal at `0.35 * v_shot` + `10`-tick GK re-capture lock + new `flightId`. After any dive ends without catch, enters `RECOVERING` (`24` ticks = `0.40 s`).
- **4-Second Hold Limit**: `HOLDING` forces immediate distribution (`DistributeShort / Long / Clear`) after `240` ticks (`4.0 s`), preventing infinite GK time-wasting.

### 1.8 Shared Kinematic ETA & Event-Keyed CRN PRNG
- **Shared Kinematic ETA (`estimatePlayerETA`)**: For player $i$ reaching point $p_t$ with capture radius $r_i$:
  $$d = \max(0, \|p_t - p_i\| - r_i), \quad v_\parallel = \text{clamp}(v_i \cdot \hat{d}, 0, v_{\text{eff},i}), \quad d_a = \frac{v_{\text{eff},i}^2 - v_\parallel^2}{2 a_{\max,i}}$$
  $$t_{\text{move}} = \begin{cases} \dfrac{\sqrt{v_\parallel^2 + 2 a_{\max,i} d} - v_\parallel}{a_{\max,i}} & d \le d_a \\ \dfrac{v_{\text{eff},i} - v_\parallel}{a_{\max,i}} + \dfrac{d - d_a}{v_{\text{eff},i}} & d > d_a \end{cases}, \quad t_{\text{ETA}} = t_{\text{recovery}} + \max(t_{\text{turn}},\, t_{\text{move}})$$
- **CRN Stateless PRNG** (canonical `slotIndex ∈ [0..9]`, never string IDs or iteration order):
  ```ts
  interface RandomKey {
    matchSeed: number; tick: number; actorSlot: number; targetSlot: number; eventType: number; drawIndex: number;
  }
  // SplitMix32 -> uint32 h; unit uniform u = (h + 0.5) / 4294967296 (strictly in (0, 1), never log(0))
  // Box-Muller normal uses drawIndex = 0 and drawIndex = 1; mirrored scenarios flip lateral Gaussian signs.
  ```

---

## 2. Optional Physical Stamina Module (`MatchConfig.stamina.enabled`)

Stamina is a **decoupled, toggleable gameplay module**, not a hard dependency of the physics, action generator, or brain contract.

### 2.1 Behavior When `MatchConfig.stamina.enabled === false` (Stamina-Off Mode)
- `E = E_cap = E_max` constantly (`E / E_max = 1.0`), so `v_eff = v_base`, fatigue kick-scatter factor `(1 + 0.45 * (1 - E/E_max)) = 1.0`, and anti-zero-absorption recovery hysteresis is bypassed.
- **No dead 6th stat**: To preserve the 6-axis zero-sum budget invariant cleanly when stamina drain is OFF, the `stamina` stat axis (`体能 / 韧性`) gracefully maps to **Recovery Composure** — reducing tackle-stagger, stumble, and post-dive recovery cooldowns by up to `-35%` (`cooldown *= 1.0 - 0.35 * staminaHat`).
- All `IPlayerBrain` implementations, action features, and offline CMA-ES scripts run identically with zero schema changes or NaN guards needed.

### 2.2 Behavior When `MatchConfig.stamina.enabled === true` (Stamina-On Mode)
- **Capacity**: $E_{\max}(St) = 60.0 + 80.0\,\hat{s}_{\text{stam}} \in [60.0, 140.0]$. Starting match ceiling $E_{\text{cap}}(0) = (\text{TrainingConfig.fitnessCostEnabled} ? \text{preMatchFitness} : 1.0) \cdot E_{\max}$.
- **Instantaneous ODE** (uses **active achieved velocity** only; excludes collision pushback & restart snaps, so pushing a wall has $u = 0$):
  $$u = \min\!\left(1, \frac{\|v_{\text{active}}\|}{v_{\text{base}}}\right), \quad \frac{dE}{dt} = r(St)\,(1 - u)^2 - c_1 u^2 - c_2 u^4$$
  with $r(St) = 2.6 + 1.4\,\hat{s}_{\text{stam}}\text{ s}^{-1}$, $c_1 = 2.2\text{ s}^{-1}$, $c_2 = 8.5\text{ s}^{-1}$, clamped to $E \in [0, E_{\text{cap}}(t)]$.
  *(Exact coupled 60 Hz integration: full-effort sprint exhausts `St=30` in `~11.3 s` and `St=90` in `~21.7 s`; jog at $u=0.45$ yields `-0.01/s` at `St=20` up to `+0.42/s` at `St=95`.)*
- **Anti-Zero-Absorption Recovery Hysteresis (Execution Layer)**: When $E / E_{\max} < 0.15$, non-emergency movement commands are capped to $u_{\text{cmd}} \le 0.35$ (ensuring $\dot{E} > 0$) until $E / E_{\max} > 0.30$. Goal-line defense and 1v1 breakaway chasing may briefly override.
- **Match-Long Recoverable-Cap Erosion** (makes 2nd-half subs impactful when enabled):
  $$\frac{dE_{\text{cap}}}{dt} = -0.004\,E_{\max}\left[\text{clamp}\!\left(\frac{u - 0.35}{0.65}, 0, 1\right)\right]^2, \quad E_{\text{cap}} \ge 0.45\,E_{\max}$$
  *(Targets `8–15%` cap loss for typical starters and `15–25%` for heavy pressers over a full match; empirically calibrated in M1/M2.)*
  At Halftime, update $E_{\text{cap}} \leftarrow \min(E_{\max}, E_{\text{cap}} + 0.05\,E_{\max})$ **first**, then $E \leftarrow \min(E_{\text{cap}}, E + 0.18\,E_{\max})$.
- **Zero Fitness Shaping**: Whether enabled or disabled, stamina never enters offline match fitness.

---

## 3. Asymmetric Player Model & Career Invariants

### 3.1 Fixed Initial Tier Budgets + Bounded Career Growth (No Hexagon Warriors)
Per-stat bounds `[20, 95]`. Initial 6-stat sum budget by tier:

| Tier | Context | Initial Budget $B_{\text{tier}}$ | Flaw Ceiling | Fixed Contract Value Band |
|---|---|---:|---:|---:|
| **T1 (Bronze)** | Youth / Div 3 | `260` | `<= 42` | `¥300 – ¥650` |
| **T2 (Silver)** | Div 2 | `300` | `<= 42` | `¥700 – ¥1,350` |
| **T3 (Gold)** | Div 1 | `330` | `<= 42` | `¥1,400 – ¥2,400` |
| **T4 (Elite)** | Div 1 Stars | `360` | `<= 48` | `¥2,500 – ¥4,200` |

**Career-Wide Asymmetry Invariants** (checked by `canApplyGrowth(player, stat, delta)` on EVERY positive stat change, including Solo Drills and passive youth growth; if no stat has legal headroom, the drill is blocked before spending a training slot):
1. `20 <= stat <= min(95, potentialCap[stat])` (with `potentialCap[stat] >= initialStat`).
2. `careerGrowthUsed <= 18` (total lifetime positive stat points; aging decline `careerDecline` NEVER refunds growth quota; transfers NEVER reset it).
3. `max(stats) - min(stats) >= 35` (for ages `< 30`; veterans `30+` may naturally decline without violating aging).
4. `min(stats) <= tierFlawCeiling` and `count(stat >= 80) <= 2`.
5. Accounting identity: $\sum s_j = B_{\text{tier}} + \text{careerGrowthUsed} - \text{careerDecline}$.

**Canonical 6 Stat Axes**:
- Outfield: `pace (速度)`, `stamina (体能)`, `agility (敏捷)`, `control (控球)`, `power (力量)`, `accuracy (精度)`.
- GK: `reflex (反应)`, `positioning (站位)`, `rush (出击)`, `distribution (开球)`, `physical (对抗)`, `stamina (体能)`.

### 3.2 4D Outfield Playstyle (`z ∈ [-1, +1]^4`, Fixed Semantic Polarity)
Only Outfield players carry `z` (GK has no unused outfield `z`):
- `verticality` (`纵深传球`): `-1` safe recycle ↔ `+1` vertical through-ball
- `teamwork` (`独狼 ↔ 团队`): `-1` `独狼` (shoot/dribble first) ↔ `+1` `团队` (pass first)
- `aggression` (`逼抢侵略`): `-1` patient contain ↔ `+1` front-foot press/intercept
- `forwardRuns` (`前插意识`): `-1` drop-deep support ↔ `+1` forward channel runs

### 3.3 Pair Chemistry (`C_AB ∈ [0, 1]`)
Keyed canonically by `[idA, idB].sort().join('|')` (player IDs restricted to `[a-zA-Z0-9_-]+`). Display level `Math.min(4, Math.floor(C * 5))` (`Lv.0..Lv.4`, gap-free).
- **Pass-lead velocity estimate error** (in explicit `m/s`, sampled once per `PASS_INTENT_CREATED`):
  $$\hat{v}_B = v_B + \epsilon, \quad \epsilon_x, \epsilon_y \sim \mathcal{N}\!\left(0,\, [0.25\,(1 - 0.65\,C_{AB})]^2\right)\text{ m/s}$$
- **Off-ball trigger anticipation**: Every `PassLead` has an explicit `15`-tick (`0.25 s`) wind-up (`PASS_INTENT_CREATED → kick`). Receiver B starts reacting after `delayTicks = round(15 - 12 * C_AB)` ticks (`15 → 3` ticks).
- **Utility weight**: Chemistry contributes via `PassFeet` / `PassLead` / `SupportShort` features (kept small and ablated; NEVER overrides physical unreachability).
- **Organic match gain**: `+0.02` per completed match played together + `+0.03` per assisted goal between A and B (capped at `+0.08`/match).

---

## 4. 4-Layer Hybrid Runtime Stack

### 4.1 Layer 1 — Team Tactical Layer (4 Hz + Event Updates, Team-Local Coordinates)
**4 Canonical Outfield Formations** (base `(X, Y)` in team-local meters at ball `(0, 0)`; **GK is excluded** and always uses angle-bisecting goal depth):

| Formation | Outfield Roles | Base Anchors `(X, Y)` | `K_press` | `K_cover` | Shift `(kx, ky)` |
|---|---|---|---:|---:|---|
| `1-2-1` (`菱形`) | `CB, LW, RW, ST` | `(-10,0), (0,-7.5), (0,+7.5), (+9.5,0)` | `1` | `1` | `(0.42, 0.25)` |
| `2-2` (`双核平衡`) | `LD, RD, LF, RF` | `(-9.5,-5), (-9.5,+5), (+8,-5.5), (+8,+5.5)` | `1` | `2` | `(0.38, 0.22)` |
| `2-1-1` (`高位压迫`) | `LD, RD, CAM, ST` | `(-6.5,-5.5), (-6.5,+5.5), (+3.5,0), (+12,0)` | `2` | `1` | `(0.48, 0.25)` |
| `3-1` (`低位反击`) | `LCB, CB, RCB, ST` | `(-12.5,-7), (-13.5,0), (-12.5,+7), (+7.5,0)` | `1` | `2` | `(0.32, 0.20)` |

- **GK Base Position** (independent of outfield anchor shifts):
  $$p_{\text{GK}} = p_{\text{ownGoal}} + \hat{d}_{\text{bisect}} \cdot \text{clamp}(0.12\,\|p_{\text{ball}} - p_{\text{ownGoal}}\|,\, 0.8,\, 3.5)$$
- **Stateless Tactical Derivation**: Every tactical tick computes `effective = deriveTactics(baseFormation, phase, activeShout)` from scratch (zero cumulative drift!).
- **Formation Mastery (`M_form ∈ [0, 1]`)**: Controls `PendingPhase` transition timer `delayTicks = round(27 - 22 * M_form)` — timer is set **only** when `desiredPhase` actually changes (never reset by regular 4 Hz ticks; bypassed immediately on breakaway emergencies). Anchor offset noise (`1.2 * (1 - M_form)` m) is sampled once per possession/phase and smoothly interpolated (no 4 Hz jitter).
- **True Joint Spatial Press / Cover / Mark Assignment (Before Candidate Generation)**:
  1. **Select `K_cover` cover owners** (deepest defenders in team-local `X`). Exclude them from normal press pool.
  2. **Hard spatial cover leash**: Cover owners cannot select defensive or off-ball targets with $X > X_{\text{cover,max}} = \min(\text{anchor}_X + 3.0,\, X_{\text{ball}} - 1.0)$ (cannot bypass `Press` mask via `InterceptLane` or `Mark`!). Already-past cover owners may only move backward toward leash.
  3. **Select `K_press_eff = min(K_press, 4 - K_cover)` pressers** from remaining outfielders (assigning explicit `primaryPresserId` so pressing actually occurs). Breakaway exception releases ONLY the single lowest-ETA interceptor.
  4. **Team-level Mark & Run Conflict Resolution**: Assign unique opposing threats to unmarked defenders; resolve off-ball run target conflicts whenever `dist(targetA, targetB) < 2.0 m && |arrivalA - arrivalB| < 0.6 s` by priority (`intendedReceiver → activeCommittedRunner → roleSuitability → slotIndex`).
- **Touchline Shouts** (`3` charges/match, max `1` active at a time, duration `900` ticks = `15 s`, global cooldown `1,200` ticks = `20 s`):
  - `高位逼抢`: `K_press = min(3, K_press + 1)`, `shoutOffsetX = +3.5 m`.
  - `稳守反击`: `K_cover = min(3, K_cover + 1)`, `K_press = 1`, `shoutOffsetX = -3.5 m`.
  - `边中结合`: shifts anchors laterally by `+2.5 * sign(baseAnchorY)` (works cleanly across all 4 formations, not just LW/RW!).

### 4.2 Layer 2 — Action Generator & Action-Specific Objective Features
**13 Canonical Outfield Actions across 3 Mutually Exclusive Decision Phases**:
- **On-ball (5)**: `Shoot` (near/far post; legal ONLY if $d \le 22\text{ m}$ AND $v_{\text{kick,max}} - k\,d \ge 2.0\text{ m/s}$), `PassFeet(teammate)`, `PassLead(teammate)` (via 3-iter fixed-point solver below), `Dribble(left/fwd/right)`, `ShieldBall` *(reference bias = 0)*.
- **Off-ball Attack (3)**: `SupportShort`, `RunIntoSpace(left/center/right)` *(filtered by cover leash & target conflict)*, `HoldAnchor` *(reference bias = 0)*.
- **Defending (5)**: `Press` *(only for assigned pressers)*, `Mark(assignedOpp)`, `InterceptLane`, `CoverDepth`, `RecoverAnchor` *(reference bias = 0)*.

**3-Iteration `PassLead` Fixed-Point Solver** (shared by evaluation & execution; same solver used by GK Distribution):
```text
target = receiver.pos
repeat 3 times:
  d = dist(ball, target)
  v0 = min(vKickMax, 4.5 + k * d)
  if unreachable(d, v0) -> reject PassLead
  t = ballTravelTime(d, v0)
  if t > 2.0s -> reject PassLead
  target = receiver.pos + v_receiver_est * t
verify: residual <= 0.5m && arrivalSpeed >= 1.5m/s && inPitch(target) && receiverETA(target) <= t + 0.25s
```
All intercept margins sample the ball trajectory every `<= 0.5 m` (including near-field & endpoint) using `estimatePlayerETA`, with unified sign convention: **positive margin always favors the acting player**.

**Action-Specific Sparse Feature Map (44 Outfield + 9 GK weights — ZERO cross-action semantic collision, ZERO state-only cancellation)**:

| Outfield Action | Phase | Features Read (`x_j(s, a)`, all validated finite & bounded) | # Weights |
|---|---|---|---:|
| `Shoot` | On-ball | `shotAngleOpen [0,1]`, `shotDistNorm [0,1]`, `gkCoverage [0,1]`, `execFeasibility [0,1]`, `blockMargin [-1,1]` | 5 |
| `PassFeet` | On-ball | `ballProgress [-1,1]`, `passMargin [-1,1]`, `receiverSpace [0,1]`, `execFeasibility [0,1]`, `coverFraction [0,1]`, `pairChem [0,1]` | 6 |
| `PassLead` | On-ball | `ballProgress [-1,1]`, `passMargin [-1,1]`, `receiverSpace [0,1]`, `execFeasibility [0,1]`, `coverFraction [0,1]`, `pairChem [0,1]` | 6 |
| `Dribble` | On-ball | `actorProgress [-1,1]`, `destSpace [0,1]`, `closingMargin [-1,1]`, `actorAnchorDev [0,1]`, `pressureExposure [0,1]` | 5 |
| `ShieldBall` *(ref=0)* | On-ball | `pressureExposure [0,1]` | 1 |
| `SupportShort` | Off-ball | `destSpace [0,1]`, `supportDistNorm [0,1]`, `actorAnchorDev [0,1]`, `pairChem [0,1]` | 4 |
| `RunIntoSpace` | Off-ball | `actorProgress [-1,1]`, `destSpace [0,1]`, `arrivalMargin [-1,1]`, `actorAnchorDev [0,1]` | 4 |
| `HoldAnchor` *(ref=0)* | Off-ball | *(reference action)* | 0 |
| `Press` | Defend | `etaToCarrierNorm [0,1]`, `approachAlign [0,1]`, `actorAnchorDev [0,1]` | 3 |
| `Mark` | Defend | `oppThreat [0,1]`, `markDistNorm [0,1]`, `actorAnchorDev [0,1]` | 3 |
| `InterceptLane` | Defend | `defArrivalAdv [-1,1]`, `laneThreat [0,1]`, `etaNorm [0,1]`, `actorAnchorDev [0,1]` | 4 |
| `CoverDepth` | Defend | `goalSideCov [0,1]`, `threatDistNorm [0,1]`, `actorAnchorDev [0,1]` | 3 |
| `RecoverAnchor` *(ref=0)* | Defend | *(reference action)* | 0 |

*(Feature conventions: `progress = clamp((targetX - originX)/20, -1, 1)` where `origin = ball` for passes and `actor` for runs/dribbles; `actorAnchorDev = min(1, dist(actorDest, anchor)/15)`; `execFeasibility = clamp(1 - σ_θ/0.40, 0, 1)`; `coverFraction = ownOutfieldBehindTarget / 4`; `pressureExposure = p_press * t_exposed_norm`; empty opponent set returns safe default `1.0` space / `+1.0` margin.)*

**GK Decision Actions (5 actions across 2 phases, `3` trainable biases + `9` weights = `12` floats)**:
- Off-ball (2): `PositionBisect` *(ref: `0` bias, `0` weights)* vs. `RushOut1v1` (`1` bias + `3` weights: `rushMargin`, `attackerGoalDist`, `openAngleThreat`).
- On-ball (`HOLDING`, 3): `SweepClear` *(ref: `0` bias, `0` weights — safe baseline clear)*, `DistributeShort(teammate)` (`1` bias + `3` weights: `passMargin`, `receiverSpace`, `receiverProgress`), `DistributeLong(outlet)` (`1` bias + `3` weights: `passMargin`, `receiverSpace`, `receiverProgress`).

### 4.3 Layer 3 — Action-Grouped Utility Brain (67 Trainable Floats Total)
$$Q(s, a, z) = b_{t(a)} + \sum_{j \in J_{t(a)}} w_{t(a), j}\, x_j(s, a) + w_u\, u_{\text{game}} R(a) + 0.25 \sum_{k=1}^{4} z_k\, g_k(s, a)$$
- **Parameter count (exact, verified)**: Outfield `10` biases + `44` sparse weights + `1` urgency weight `w_u` = **`55` floats**; GK `3` biases + `9` weights = **`12` floats**; **Grand Total = `67` trainable floats** (no hidden layer in Phase 1; fixed polarity style terms are NOT inverted by CMA-ES).
- **Score/Time Urgency Interaction (eliminates linear state cancellation)**:
  $$\ell = 1 - \frac{t_{\text{remaining}}}{120}, \quad u_{\text{game}} = \tanh\!\left(\frac{G_{\text{opp}} - G_{\text{own}}}{1.5}\right)\ell^2$$
  Fixed action risk direction $R(a)$: `Shoot: +1.0`, `Press / RunIntoSpace: +0.7`, `PassLead: +0.6`, `Dribble: +0.4`, `PassFeet / SupportShort / Mark / InterceptLane: 0.0`, `HoldAnchor / RecoverAnchor: -0.3`, `CoverDepth: -0.5`, `ShieldBall: -0.6`.
- **Fixed Polarity Style Interaction Functions $g_k(s, a)$** (strictly aligned with UI labels):
  - $g_{\text{vert}}(s, a) = \mathbb{I}(\text{Pass}) \cdot \text{ballProgress}$
  - $g_{\text{team}}(s, a) = \mathbb{I}(\text{Pass}) - 0.5\,\mathbb{I}(\text{Shoot}) - 0.7\,\mathbb{I}(\text{Dribble})$
  - $g_{\text{aggr}}(s, a) = \mathbb{I}(\text{Press}) + 0.6\,\mathbb{I}(\text{InterceptLane}) - 0.7\,\mathbb{I}(\text{CoverDepth})$
  - $g_{\text{runs}}(s, a) = \mathbb{I}(\text{RunIntoSpace}) \cdot \max(0, \text{actorProgress}) - 0.7\,\mathbb{I}(\text{SupportShort})$
- **Action Commitment (Physical-Tick Hysteresis)**: Non-kick actions commit for `21` physics ticks (`0.35 s`) keyed by unique `actionKey` (e.g., `Dribble:left`, `PassLead:p3`). Hard aborts ONLY on: material possession change, action becomes illegal, ball becomes unreachable, GK emergency save, or tactical emergency reassignment. After commitment expires, switching requires $Q_{\text{new}} > Q_{\text{current}} + 0.10$ (no duplicate `is_current_action` feature).

### 4.4 Pluggable Multi-Algorithm Player Brains (`IPlayerBrain` — "Algorithm as a Player Trait")
Different players in the **same 5v5 match** (even on the same team!) can run different AI algorithm species apples-to-apples on the identical 60 Hz physics engine. Each player carries a `brainSpecies: BrainSpeciesId` (displayed subtly in UI as an **Algorithm School Badge**).

#### Dual Execution Contract
`IPlayerBrain` supports two cleanly separated execution modes without leaking physics rules:
1. **`ACTION_SCORING` Mode** (`cadenceHz = 8`): Receives `(stateSnap, tacticalContext, legalCandidates: CandidateAction[], style)` → returns `{ chosenActionKey }` executed by Layer 4 deterministic kinematics. Strictly obeys Layer 1 hard feasible set $\mathcal{A}(s, M)$.
2. **`DIRECT_CONTROL` Mode** (`cadenceHz = 10..20`): Receives `(stateSnap, tacticalContext, style)` → returns `{ moveVec: [dx, dy], kickIntent?: { dirX, dirY, powerRatio }, shield?: boolean }` routed directly into the **exact same 60 Hz physics engine** (`v_eff`, `a_max`, `omega_max`, `v_kick_max`, `σ_θ`, 2D first-touch, tackle duels, kick-lock, 4s GK hold). Tactical anchor `(anchorX, anchorY)` and role flags are passed as observation inputs rather than hard action masks, making tactical adherence an observable benchmark difference between schools.

#### Canonical Pluggable Species Registry (`BrainSpeciesId`)

| Species ID | UI School Badge | Mode | Core Mechanism & Repo Lineage | Param Scale & Runtime Budget |
|---|---|---|---|---|
| `rule_utility` | `学院规则` | `ACTION_SCORING` | Handcrafted 67-float Action-Grouped Linear Utility (`Exp A`) | `67` floats (`8 Hz`, baseline) |
| `cmaes_linear` | `演化 CMA` | `ACTION_SCORING` | Offline Full CMA-ES 67-float Action-Grouped Linear Utility (`Exp B`) | `67` floats (`8 Hz`, ~55 outfield + 12 GK) |
| `cmaes_mlp` | `深度演化` | `ACTION_SCORING` | *(Phase 2)* Offline CMA-ES compact nonlinear MLP (`H=6`) over action features | `~140` floats (`8 Hz`) |
| `sparse_growth_rnn` | `生长 RNN` | `DIRECT_CONTROL` *(or `ACTION_SCORING` adapter)* | Direct lineage of `evolve_jepa_v2.py` / `evolve_jepa_attn.py`: `0H/0C`-grown sparse `tanh` RNN (`Attn <=6H` + `Motor <=10H`) over egocentric entities (`ball, 2 nearest teammates, 2 nearest opps, goals, tactical anchor`) → `(moveX, moveY, kickTrigger, kickPower)` | `45–120` floats (`15 Hz`, `< 250` sparse MACs/step) |
| `nca_local_field` | `元胞 NCA` | `DIRECT_CONTROL` *or* `ACTION_SCORING` readout | Direct lineage of `evolve_arc_nca_v2.py` / `wolfram_conway_sandbox.html`: egocentric local-grid Neural Cellular Automaton computing diffusing tactical/threat chemical waves (spec below) | `16–64` floats (`10 Hz`, `~6.5k` sparse MACs/tick) |

#### Concrete Specification for `nca_local_field` (`元胞 NCA`)
- **Egocentric Team-Local Grid**: **`9 × 9` cells** centered on the acting player at `(4, 4)`, cell size `2.0 m × 2.0 m` (covers an `18 m × 18 m` tactical neighborhood rotated into team-local `(X, Y)` frame so `+col` always faces opponent goal).
- **8 Channels per Cell**:
  - Static/sensed inputs (`ch0..ch5`, stamped fresh each `10 Hz` tick): `ch0: ball_presence`, `ch1: teammate_presence`, `ch2: opponent_presence`, `ch3: opp_goal_gradient`, `ch4: tactical_anchor_pull`, `ch5: out_of_bounds_wall`.
  - Dynamic diffusing chemical waves (`ch6..ch7`, persistent or zero-init per tick, clamped `[-1, +1]`): `ch6: attack_pass_wave`, `ch7: threat_space_wave`.
- **Sparse Moore Update Rule**: At each cell `(r, c)`, gather `3×3` Moore neighborhood statistics (`self[0..7]`, cardinal max/mean of `ch6..7`, diagonal max/mean of `ch6..7` — matching `evolve_arc_nca_v2.py`) and apply a shared ultra-sparse evolved rule (`0–2` hidden nodes, `8–24` synapses) updating `Δch6, Δch7` for **`T = 4` micro-steps** per `10 Hz` tick.
- **Output Readout**:
  - In `DIRECT_CONTROL` mode: central finite-difference gradient `(∇ch6, ∇ch7)` at `(4, 4)` + 4D style modulation drives `moveVec`; center-cell kick logit (`> 0.35`) triggers `kickIntent` along local `∇ch6` toward goal/open teammate.
  - In `ACTION_SCORING` mode (optional hybrid readout): samples `(ch6, ch7)` at each candidate's destination cell `gridCell(dest)` to add an emergent CA spatial-potential score directly to `Q(s, a, z)`.
- **JS Compute Budget**: `81 cells × 4 steps × ~20 sparse MACs ≈ 6,480` MACs/tick @ `10 Hz` = `~65k` MACs/sec per NCA player (trivial in browser JS; profiled alongside `rule_utility` and `cmaes_linear` in M1).

---

## 5. Three Training Venues (Unified `Scenario` Engine)

All 3 training venues, scouting trials, offline micro-situations, and full matches execute on the **same `Scenario` simulator runner**.
- **Weekly Budget & Optional Fitness Settlement (`TrainingConfig.fitnessCostEnabled`)**:
  - Club receives `2` Training Slots per week (Cup weeks do NOT grant extra slots).
  - **Each player may attend at most `1` training drill per week.**
  - When `TrainingConfig.fitnessCostEnabled === true`: hard precondition `player.preMatchFitness - venueCost >= 0.60` (cannot clamp-farm at `0.60`); atomic weekly settlement deducts `venueCost` from participants and recovers `+0.12` once/week (capped at `1.00`) for non-participants. Match stamina (`E, E_cap`) does NOT carry across weeks.
  - When `TrainingConfig.fitnessCostEnabled === false`: drills consume weekly club slots and enforce `canApplyGrowth()` / max `1` drill per player per week without pre-match fitness deductions or `0.60` locks.

| Venue | Participants | Fitness Cost | Scenario & Settlement Contract |
|---|---|---|---|
| **1. `个人专项场` (Solo Drill)** | `1` player | `-10%` | 8s solo scenario (finishing / slalom / GK saves). **Stat mode**: `+2` guaranteed on legal completion, `+3` if drill objective achieved — gated by `canApplyGrowth()`. **Playstyle mode** *(Outfield only; GK disabled)*: nudges 1 chosen `z_k` axis by `±0.12` (clamped `[-1, +1]`). |
| **2. `双人配合场` (2v2 Pair Chemistry)** | `2` outfielders (`A + B`) | `-12%` each | 3× `8s` reps of **`2v2 + GK`** (`A + B` vs `2` defenders + GK), watchable at `2x`. **Pure outcome growth**: `ΔC_AB = 0.04 * N_assisted_goals` (max `+0.12`/session; valid only if A passes to B or B to A and scores within `3.0 s` with zero opposing control in between; replay grants zero extra gain). Optional manager toggle (`协同倾向微调`): if enabled & assisted goal occurs with `z_team < 0`, nudges `z_team` `+0.08` capped at `0.0` (never silently overwrites a deliberate `独狼` build without consent). |
| **3. `全队合练场` (5v5 Scrimmage)** | `5` players | `-8%` each | 15s 5v5 scrimmage in selected formation (pure observation + mastery). Diminishing growth: `ΔM_form = 0.18 * (1 - M_form)` (keeps long-term mastery meaningful across a 10-week season). |

---

## 6. Offline Training, CMA-ES & Verification Gates

### 6.1 Unified `Scenario` Interface & 2-Stage Curriculum
```ts
export interface Scenario {
  id: string;
  controlledSide: 'HOME' | 'AWAY';
  opponentPolicyId: string;
  initialState: MatchState;
  durationTicks: number;
  objective: 'GOAL_DIFF' | 'SAVE_RATE' | 'MATCH_RESULT';
}
```
Candidate parameters control ONLY `controlledSide`; opponent runs a frozen policy snapshot.
- **Stage 1 (`30` gens — Micro-Situations)**: `1v0` finish (fixed GK), `2v1` forced pass (fixed defender & GK), `2v2` transition, `3v2` counter, `GK 10-shot save suite` (fixed shooters; averaged to `[0, 1]`, never raw sum!), `trailing-by-1` (`20 s`). All micro-scenario objectives are normalized to `[-1, 1]` before equal-weight aggregation.
- **Stage 2 (`120` gens — Full 5v5 Zero-Sum)**: `72` gens with bounded tie-helper $U' = U + 0.1\tanh((G_A - G_B)/2)$, followed by `48` gens of pure zero-sum $U \in \{+1, 0, -1\}$.

### 6.2 Full CMA-ES & Variance-Controlled Evaluation
- **Optimizer**: Full CMA-ES over `d = 67` continuous weights, warm-started at handcrafted baseline $\theta_0$. *(Pragmatic Phase 1 choice; no unverified superiority claims over alternatives.)*
- **Per-Generation Evaluation**: `8` CRN scenarios × `2` mirrored sides (`Home/Away` + roster swap) = `16` matches/candidate (`pop = 20`). Opponent mix sampled across generations from: current population (`~30%`), Elo-ranked historical champions (`~30%`), 5 fixed tactical bots (`~25%`), and counter-archetype squads (`~15%`).
- **Disjoint Validation & Paired Statistical Sign-Off**:
  - Promotion checks (every `10` gens), challenger selection, and final blind sign-off MUST use **strictly disjoint** scenario sets.
  - Primary evaluation unit = scenario-level mirrored paired difference:
    $$D_i = \frac{U_{B,i,H} + U_{B,i,A}}{2} - \frac{U_{A,i,H} + U_{A,i,A}}{2}, \quad SE = \frac{s_D}{\sqrt{n}}$$
  - Run a `32–128` scenario pilot first to measure actual $s_D$, then size blind evaluation $n$ explicitly to report effect size + 95% confidence interval on `mean U`, `win-rate pp`, and `3/1/0 league points`.
- **Phase 1 Benchmark Scope**: **Exp A (Handcrafted 67-param linear)** vs. **Exp B (CMA-ES 67-param linear)**. *(Exp C nonlinear MLP is deferred to Phase 2 only if Exp B hits a measured expressiveness ceiling; Exp D `0H/0C` sparse topology growth is kept in a separate research track.)* Any shipped model — including fallback A — MUST pass all release gates below.

### 6.3 Mandatory Baseline Playability & Release Verification Gates
**Gate 0 — Engine Hard Invariants (M1)**: Zero `NaN`/`Infinity`, zero stopped-ball deadlocks across `1,000` matches, exact goal/restart conservation, exact same-runtime seed determinism, and unit test proving changing `(score, time)` alters relative action margins `Q(a) - Q(b)`.  
**Gate 1 — 1,000-Match Baseline Playability Calibration (M2, BEFORE any CMA-ES run)**: Target playable football calibration bands (`2–6` total goals/match, `< 15%` `0–0` draws, `8–24` total shots/match, `15–45%` on-target conversion, `0` unchased loose balls). If outside band, fix physics/GK/candidates — NEVER add proxy fitness rewards.  
**Gate 2 — Executable Anti-Degeneration & Manager-Control Suite (Release Gate)**:
1. **No Corner-Camping (`200` trailing-by-1 late scenarios)**: Active on-ball corner dwell (`<= 2.0 m` from corner, excluding restarts) `< 2.0%`; zero `>= 2.0 s` uncontested corner loops.
2. **Lead Protection (`200` leading-by-1 late scenarios)**: Lead hold rate `>= Exp A` with zero GK `> 4 s` holds and zero continuous `Shield` corner locks.
3. **Open-Goal Conversion (`200` physically reachable, GK-out-of-position scenarios)**: First legal decision chooses `Shoot` `>= 95%`.
4. **Forced-Pass (`200` `2v1` scenarios with positive pass margin & blocked dribble)**: First legal decision chooses `Pass` `>= 75%`.
5. **Stamina Pacing** *(executed when `MatchConfig.stamina.enabled === true`)*: `Pace=92, Stamina=32` winger has zero `> 5.0 s` continuous non-emergency `E = 0` chases and participates in reachable counters.
6. **Mirror Symmetry**: Deterministic mirrored scenarios produce identical mirrored events; statistical suite reports paired outcome delta and heatmap TV distance (`< 2.0%`).
7. **Formation & Shout Effectiveness**: Identical 5 players in `2-1-1` vs `3-1` (controlled for ball zone & phase) achieve `>= 3.0 m` defensive-line separation; each of the 3 Touchline Shouts shifts its target metric (`press distance`, `defensive line`, `effective width`) in the expected direction; flipping each `z_k` from `-1` to `+1` shifts its corresponding behavior directionally.

### 6.4 Cross-Algorithm Arena & League Comparison Telemetry
Because every `IPlayerBrain` species runs on the identical 60 Hz pitch, every match (mixed-species squads OR pure species-vs-species exhibition/league tournaments) emits standardized per-species telemetry:
- **Match & Competitive Impact**: `matchesPlayed`, `winRate`, `drawRate`, `eloRating`, `goalsPer90`, `assistsPer90`, `shotsPer90`, `shotConversionPct`.
- **Football Quality & Anti-Degeneration**: `passCompletionPct`, `keyPassesPer90`, `interceptionsPer90`, `turnoversPer90`, `cornerDwellPct`, `meanAnchorDevMeters`.
- **Runtime Cost**: `avgComputeMsPerTick`, `p95ComputeMsPerTick`, `paramCount`.
- **Fair Benchmarking Rule**: Mixed-algorithm teams and head-to-head species leagues swap identical rosters & mirrored sides so stat variance never confounds algorithm skill comparisons.

---

## 7. Club Management, Economy & Solvency Rules

### 7.1 League Structure (Phase 1 Core; Cup Deferred to Phase 2)
- **3 Divisions**: `业余乙级 (Div 3)` → `甲级联赛 (Div 2)` → `超级联赛 (Div 1)`, `6` teams/division, double round-robin = `10` league weeks/season.
- **Promotion / Relegation**: Top `2` promoted (`Div 2/3` only); bottom `2` relegated (`Div 1/2` only). Tie-breakers: `points (3/1/0) → goal difference → goals scored → deterministic draw`.

### 7.2 Economy, Fixed-Season Contracts & Solvency Guarantees
- **Starting State**: `¥2,000` (Div 3), `8`-player T1 roster (`1 GK + 4 starters + 3 bench`).
- **Weekly Income**:
  - Base sponsor income (prevents death-spiral): `Div 3: ¥100`, `Div 2: ¥150`, `Div 1: ¥220`.
  - Match prizes (Div 3 / Div 2 / Div 1): Win `¥500 / ¥750 / ¥1,100`, Draw `¥250 / ¥375 / ¥550`, Loss `¥120 / ¥180 / ¥260`.
  - Goal bonus: `+¥30/goal` (max `4` goals/match). Season rank bonus: 1st `¥1,200`, 2nd `¥700`.
- **Fixed-Season Pricing & Sinks (Zero Mid-Season Flip Arbitrage)**:
  - Each player's `contractValue` is fixed for the entire season (revalued only in offseason).
  - `weeklyWage = Math.round(contractValue * 0.06)` — charged on **weekly wage liability** (signing mid-week incurs that week's wage; selling before settlement does NOT dodge owed wages).
  - `saleValue = Math.floor(contractValue * 0.65)`.
  - Transfer market: `4` listings/week; Reroll costs `100 + 50 * rerollsUsed` (frozen player preserved); Freeze max `1` listing (`¥50`, occupies 1 of next week's 4 slots); Trial Scouting (`¥80`, runs isolated `15 s` `2x` scrimmage snapshot revealing exact `z` & `potentialCap` without mutating real stamina/chemistry).
- **Hard Solvency & Minimum-Roster Invariants**:
  - After every transaction: `roster.length >= 6`, `gkCount >= 1`, `outfieldCount >= 4` (cannot sell below minimum).
  - If off-season retirement drops below minimum, automatically issue **Academy Rescue Call-up(s)** (T1, low wage `¥15/wk`, `saleValue = ¥0`, non-sellable — zero infinite-money exploit!).
  - If `coins < 0` after weekly wages: block buying, rerolls, and paid trials until solvent; allow selling surplus players; if still insolvent with minimum squad, trigger one-time season **Emergency Bailout** (resets `coins = ¥0` + `-1` league point deduction, never soft-locks the season).

### 7.3 Substitutions & Aging
- **Substitutions**: Max `3`/match; substituted-out players cannot re-enter; GK must be replaced by GK; formation swaps do NOT consume a substitution; queued subs revalidate at next stoppage.
- **Off-Season Aging (Single Atomic Transaction)**: `age += 1`. Ages `18–23`: `+1` passive growth to 1 legal stat via `canApplyGrowth()` (counts toward `careerGrowthUsed`). Ages `30+`: Outfield loses `-2..-3` on `pace` & `stamina`; GK loses `-2..-3` on `rush` & `stamina` (clamped `>= 20`, logged to `careerDecline`). Players reaching pre-sampled `retirementAge` (`34–36`) retire cleanly with Academy Rescue if needed.

---

## 8. Canonical TypeScript Data Schemas (Strict Discriminated Unions)

```ts
export type PlayerId = string; // /^[a-zA-Z0-9_-]+$/
export type TeamId = 'HOME' | 'AWAY';
export type BrainSpeciesId =
  | 'rule_utility'       // 学院规则
  | 'cmaes_linear'       // 演化 CMA
  | 'cmaes_mlp'          // 深度演化 (Phase 2)
  | 'sparse_growth_rnn'  // 生长 RNN
  | 'nca_local_field';   // 元胞 NCA

export interface MatchConfig {
  durationTicks: number;          // default 7200 (120s @ 60Hz)
  stamina: {
    enabled: boolean;             // toggleable module; false => recovery composure fallback
    capErosionEnabled: boolean;
  };
}

export interface TrainingConfig {
  weeklySlots: number;            // default 2
  fitnessCostEnabled: boolean;    // toggleable pre-match fitness cost
}

export interface DirectControlOutput {
  moveVec: readonly [number, number]; // desired velocity vector in team-local frame (clamped by 60Hz physics)
  kickIntent?: { dirX: number; dirY: number; powerRatio: number }; // powerRatio in [0.2, 1.0]
  shield?: boolean;
}

export interface IPlayerBrain {
  readonly species: BrainSpeciesId;
  readonly mode: 'ACTION_SCORING' | 'DIRECT_CONTROL';
  readonly cadenceHz: number; // e.g. 8 for ActionScoring, 10 for NCA, 15 for Sparse RNN
  reset?(matchSeed: number, slotIndex: number): void;
  scoreCandidates?(
    ctx: DecisionContext,
    candidates: readonly CandidateAction[],
    style?: PlaystyleZ
  ): { chosenActionKey: string; scores: readonly number[] };
  computeDirectControl?(
    ctx: DecisionContext,
    style?: PlaystyleZ
  ): DirectControlOutput;
}

export interface SpeciesTelemetry {
  species: BrainSpeciesId;
  matchesPlayed: number;
  wins: number; draws: number; losses: number;
  elo: number;
  goals: number; assists: number; shots: number; shotsOnTarget: number;
  passesAttempted: number; passesCompleted: number; keyPasses: number;
  interceptions: number; turnovers: number;
  cornerDwellTicks: number; totalActiveTicks: number;
  sumAnchorDevMeters: number;
  avgComputeMsPerTick: number;
  p95ComputeMsPerTick: number;
}

export type FormationRoles = {
  '1-2-1': 'GK' | 'CB' | 'LW' | 'RW' | 'ST';
  '2-2': 'GK' | 'LD' | 'RD' | 'LF' | 'RF';
  '2-1-1': 'GK' | 'LD' | 'RD' | 'CAM' | 'ST';
  '3-1': 'GK' | 'LCB' | 'CB' | 'RCB' | 'ST';
};
export type FormationId = keyof FormationRoles;

export type FormationSelection = {
  [F in FormationId]: {
    formation: F;
    lineup: Record<FormationRoles[F], PlayerId>;
  };
}[FormationId];

export interface OutfieldStats {
  pace: number; stamina: number; agility: number; control: number; power: number; accuracy: number;
}
export interface GkStats {
  reflex: number; positioning: number; rush: number; distribution: number; physical: number; stamina: number;
}
export interface PlaystyleZ {
  verticality: number; teamwork: number; aggression: number; forwardRuns: number; // each [-1, +1]
}

interface PlayerBase {
  id: PlayerId;
  name: string;
  age: number;
  retirementAge: number;       // sampled once at generation: 34..36
  tier: 1 | 2 | 3 | 4;
  initialBudget: number;
  archetypeTag: string;
  brainSpecies: BrainSpeciesId;  // algorithm school trait ('rule_utility' | 'cmaes_linear' | 'sparse_growth_rnn' | 'nca_local_field' ...)
  brainGenomeId?: string;        // optional genome/checkpoint ID within species
  careerGrowthUsed: number;    // 0..18
  careerDecline: number;       // >= 0
  preMatchFitness: number;     // 0.60..1.00
  contractValue: number;       // fixed within season
  weeklyWage: number;
  academyRescue: boolean;      // if true, saleValue = 0
  scouted: boolean;
}

export type Player = PlayerBase & (
  | { position: 'OUTFIELD'; stats: OutfieldStats; potentialCap: OutfieldStats; style: PlaystyleZ }
  | { position: 'GK'; stats: GkStats; potentialCap: GkStats }
);

export interface LinearBrainWeights {
  version: 'v2_sparse_linear';
  featureSchemaVersion: 1;
  outfield: {
    biases: readonly number[];  // exact length 10 (validated finite on load)
    weights: readonly number[]; // exact length 44 (validated finite on load)
    urgency: number;            // 1 float
  };
  gk: {
    biases: readonly number[];  // exact length 3
    weights: readonly number[]; // exact length 9
  };
} // Total: 67 trainable floats

export interface SeasonState {
  schemaVersion: 1;
  seed: number;
  clubName: string;
  division: 1 | 2 | 3;
  season: number;
  week: number; // 1..10
  phase: 'PREPARATION' | 'LEAGUE_MATCH' | 'SETTLEMENT' | 'OFFSEASON';
  coins: number;
  weeklyWageLiability: number;
  lastSettledWeekId: string | null;
  roster: Player[];
  activeTactics: FormationSelection;
  bench: PlayerId[];
  pairChemistry: Record<string, number>;        // key: `${minId}|${maxId}` -> [0..1]
  formationMastery: Record<FormationId, number>; // [0..1]
  market: {
    listings: Player[];
    frozenPlayerId: PlayerId | null;
    rerollsUsed: number;
    scoutedPlayerIds: PlayerId[];
  };
  training: {
    slotsLeft: number;          // resets to 2 weekly
    participantsThisWeek: PlayerId[];
    settledDrillIds: string[];
  };
  fixtures: Array<{ week: number; homeTeamId: string; awayTeamId: string; played: boolean; score?: [number, number] }>;
  standings: Array<{ teamId: string; name: string; pts: number; gf: number; ga: number; played: number }>;
  aiClubs: Array<{ teamId: string; name: string; seed: number; formation: FormationId; roster: Player[] }>;
}
```

---

## 9. Phase 1 File Layout, Profiling & Staged Milestones

*(Directory `football_sim/ui/` is owned separately by `ui-designer` and must NOT be modified by engine work.)*

```text
football_sim/
├── SPEC.md                    # This authoritative specification (v2.1)
├── ui/                        # Design mockups (owned by ui-designer)
├── engine/
│   ├── prng.ts                # Stateless SplitMix32 CRN RandomKey + Box-Muller
│   ├── types.ts               # Section 8 strict discriminated unions + MatchConfig/TrainingConfig/IPlayerBrain
│   ├── ball.ts                # Unified exact ball trajectory, stop distance & 3-iter PassLead solver
│   ├── physics.ts             # 60Hz kinematics, vector accel, 2D first-touch, tackles, GK state machine, optional stamina ODE
│   ├── tactics.ts             # Layer 1: team-local coords, formations, joint Cover/Press/Mark, shouts
│   ├── actions.ts             # Layer 2: 13 outfield + 5 GK candidates & action-specific objective facts
│   ├── brains/
│   │   ├── interface.ts       # IPlayerBrain contract (ACTION_SCORING & DIRECT_CONTROL modes)
│   │   ├── utility.ts         # rule_utility (Exp A) + cmaes_linear (Exp B) 67-float Action-Grouped Brain
│   │   ├── sparse_rnn.ts      # sparse_growth_rnn (0H/0C repo genome runner)
│   │   ├── nca_field.ts       # nca_local_field (9x9 egocentric 8-channel Moore CA)
│   │   └── registry.ts        # Pluggable species registry & per-player brain instantiation
│   └── simulator.ts           # Unified 60Hz Scenario runner (mixed-algorithm matches, drills, trials, telemetry)
├── club/
│   ├── generator.ts           # Asymmetric player generator + career invariant guard canApplyGrowth()
│   ├── training.ts            # 3 training venues on unified Scenario runner + optional fitness settlement
│   └── economy.ts             # Fixed-season contracts, wages, solvency/rescue, league schedule, aging
├── training/
│   ├── cmaes.ts               # Offline Full CMA-ES (d=67) + CRN mirrored eval + 4-bucket opponent pool
│   ├── benchmark.ts           # Controlled A vs B paired evaluation + Gate 0/1/2 test suite
│   ├── arena_telemetry.ts     # Cross-Algorithm Arena / Species League runner & Elo/telemetry aggregator
│   └── weights_default.json   # Validated LinearBrainWeights (67 floats)
└── web/
    └── index.html             # Playable browser app consuming engine/ + club/
```

### Concrete Implementation Milestones (Gated Order)
- **M0 (Spec & Schema Lock)**: `SPEC.md` v2.1 converged (complete).
- **M1 (Headless Deterministic Physics & Hard Gates)**: Implement `engine/{prng,types,ball,physics}.ts` (tested with BOTH `stamina.enabled = false` and `true`); pass Gate 0 (reachability, collisions, tackles, GK state machine, restarts, stamina non-absorption, exact seed replay). Profile `p50/p95` match time, `matches/s/core`, and breakdown (`physics` vs `candidate-gen` vs `brain`).
- **M2 (Pluggable `IPlayerBrain` + Handcrafted Exp A + Playability Calibration)**: Implement `engine/{tactics,actions,brains/*,simulator}.ts` + `club/generator.ts`; run `1,000` full matches to verify zero deadlocks and tune to Gate 1 playability bands (`2–6` goals/match, `<15%` `0–0` draws), plus verify mixed-species matches (`rule_utility` vs `sparse_growth_rnn` vs `nca_local_field`) obey identical 60 Hz physics.
- **M3 (Formations, Shouts & 3 Training Venues)**: Implement `club/training.ts` (both `fitnessCostEnabled = false/true`); verify measurable formation differentiation, shout directional response, and all 3 venue contracts.
- **M4 (Market, Wages & Multi-Season Solvency)**: Implement `club/economy.ts`; run deterministic multi-season stress tests (worst-case losing streak, relegation, mass retirement, zero duplicate weekly settlements).
- **M5 (Offline Full CMA-ES Exp B & Cross-Algorithm Arena Benchmark)**: Run `training/{cmaes,benchmark,arena_telemetry}.ts`; promote Exp B into `weights_default.json` ONLY if it beats Exp A on disjoint paired blind evaluation AND passes Gate 2 release tests; publish Cross-Algorithm Arena telemetry comparing all registered species. *(If Exp A is already fun and competitive, M5 can proceed asynchronously without blocking M6.)*
- **M6 (Playable Browser App)**: Wire `web/index.html` matching `football_sim/ui/` mockups with live match playback (`1x/2x/4x`), Algorithm School badges, touchline shouts, subs, 3 training venues, Cross-Algorithm stats tab, and idempotent local save/load.
