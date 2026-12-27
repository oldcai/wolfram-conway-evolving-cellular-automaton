# Wolfram-Conway Evolving Cellular Automaton（康威-沃尔夫勒姆元胞自动进化机）

> **Zero backpropagation. Zero gradient descent. Zero initial weights.**  
> Rooted in **John Conway's** emergent life rules, **Stephen Wolfram's** cellular automata universe, and Darwinian **Death-Drive** entropy dissipation — *NOT* Yann LeCun's gradient-trained JEPA architecture. *(Note: the legacy repository slug and early toy-task filenames retain `jepa` solely because the very first 4-block sorting benchmark arranged the letters `J-E-P-A`.)*

**中文全称**：**康威-沃尔夫勒姆元胞自动进化机**（`Wolfram-Conway Evolving Cellular Automaton`，不使用简写）  
> 📐 **完整权重 · 训练步骤 · 复现手册**：[`TRAINING_AND_WEIGHTS.md`](TRAINING_AND_WEIGHTS.md)（包含全部冠军网络的**逐条原始权重表、精确前向方程、死亡驱力适应度、变异/生长概率、课程阶段、复现命令与零依赖纯 Python 推理核验代码**）  
**中文简介**：本项目与 LeCun 的梯度训练预测编码架构（JEPA）无关，思想脉络源于**约翰·康威（生命游戏）× 斯蒂芬·沃尔夫勒姆（元胞自动机）× 死亡驱力自然选择**。不走反向传播/梯度下降，也不走“先建过饱和大模型再剪枝压缩”的老路。早期的桌面 4 积木整理与 ARC-AGI-1 实验从 **`0` 隐藏神经元、`0` 条突触、`0` 权重** 的空白胚芽起步，在**热力学熵增掉血（死亡驱力）+ 脑代谢税**的压力下按需生长出极简稀疏网络；最新的 **ARC-AGI-3 `ls20-9607627b`** 实战则在**零源码读取（100% 黑盒）、零 DeepSeek API 花费（`¥0.00`）**条件下，三种官方协议（纯 `0` 先验现场学 / 严格 `Train→Test` / 骨刻冗余本能重训）全部达成 **`7 / 7 WIN`** 并超越人类基准 **`776` 步**（最快 **`580` 步，`1.34×` 人类效率**）。

---

## Highlights & Verified Results

| Experiment | Hardware & Scale | Evolved Brain / Memory Size | Verified Result |
|-----------|------------------|-----------------------------|-----------------|
| **4-Block Sorting v2.1** (focus-guided, legacy `evolve_jepa_v2.py`) | Colab Tesla T4 · `2048×260×3` (377s) | **`9H / 33C`** (`45` floats) | 100 eps: **`100.0%`** clean / **`100.0%`** kick-1 / **`100.0%`** kick-2 (`98.03%` order) |
| **3D 4-DOF Robotic Arm** (zero-shot) | Unmodified `45`-float v2.1 genome + IK/PD/gravity | **`9H / 33C`** (`45` floats) | 50 eps: **`100.0%`** clean / **`94.0%`** kick+noise / **`88.0%`** double-kick+slip+noise |
| **4-Block Sorting v4.1** (no `argmax`, emergent attention) | Colab Tesla T4 · `2048×680` | `Attn 6H/22C + Motor 10H/37C` (`79` floats) | **`100.0%` grasp selectivity** / `66.0%` clean / **`82.0%`** kick-1 / **`84.0%`** kick-2 / **zero-shot `6L=46%`, `8L=41%`** |
| **ARC-AGI-1 Growing NCA** (official `fchollet/ARC-AGI`) | Colab Tesla T4 (`41s` batch) + local CPU | **`0H/1C ~ 2H/8C`** | **`11 / 13` TRUE PASS** (`pred == target` exact match; initial `7/8` + NCA v2 `+4`) |
| **ARC-AGI-3 `ls20-9607627b`** (interactive, 7 levels) | Local CPU (`~12–15s`/run), **`¥0.00` API** | `InstinctMemoryBank` + `EpisodicDeathBuffer` | **ALL 3 protocols `7 / 7 WIN` & beat human `776`!** Pure `0`-prior: **`685` (`1.13×`)** · `0`-prior `Train(1-4)→Test(5-7)`: **`608` (`1.28×`)** · Bone-etched retrain: **`580` (`1.34×`, `0` resets)** |

*(Full honest audit including failed cases, evaluation bug postmortems, and exact prior boundaries is documented in [`CASEBOOK.md`](CASEBOOK.md) and [`arc3_arena/LS20_FULL_CASEBOOK.md`](arc3_arena/LS20_FULL_CASEBOOK.md).)*

---

## NEW: Official ARC-AGI-3 `ls20-9607627b` Open-Source Report

Interactive `ls20` (`64×64` pixels, 16 colors, pure keyboard `ACTION1..4`, **7 levels**, official human baseline `[22, 123, 73, 84, 96, 192, 186]` = **`776` steps**) was evaluated strictly **black-box** through official `arc_agi.Arcade().make("ls20")` scorecards — **never reading `ls20.py`**, **`¥0.00` API cost**, **local CPU only**.

![ARC-AGI-3 ls20 Pure 0-Prior Death-Learning 7/7 WIN](arc3_arena/ls20_cold_deathlearn_7of7.gif)

### 1. Triple `7 / 7 WIN` Grand Slam (All Official Scorecards Closed, All Beat Human `776`!)

| Protocol | Prior Rules Loaded | Official Scorecard ID | Cleared | Level Splits (`Lv1..Lv7` winning lives) | Total Steps | vs Human `776` |
|----------|--------------------|----------------------|---------|----------------------------------------|-------------|----------------|
| **Human Baseline** | Zero prior | Official median | `7 / 7` | `[22, 123, 73, 84, 96, 192, 186]` | **`776`** | `1.00×` |
| **① Pure `0`-Prior Single-Run (`EpisodicDeathBuffer`)** | **None** (`0` rules, `0` pre-training) | `a4faed8a-43d1-43ea-9fe2-f935cc129a2d` *(GIF run: `96a56099-...`, `704` steps)* | **`7 / 7 WIN`** | `[13, 97, 49, 89, 106, 114, 69]` | **`685`** (`1` reset) | **`11.7%` faster (`1.13×`)** |
| **② Strict `0`-Prior `Train(Lv1–4) → Unseen Test(Lv5–7)`** | Only self-discovered rules from `Lv1–4` (`0` manual edits) | `f3eedd94-5321-42f9-b737-86c110058977` | **`7 / 7 WIN`** | `[13, 45, 49, 64, 106*, 114*, 69*]` | **`608`** (`1` reset) | **`21.6%` faster (`1.28×`)** |
| **③ Bone-Etched Retrain (`pop=5, gens=3`, 15 runs)** | Self-discovered `ls20_physics_priors.json` + `ls20_instinct_memory.json` | `5de0d50a-e32c-467a-8d0e-38a496613f9a` | **`7 / 7 WIN`** (`14/15` runs!) | **`[13, 45, 49, 64, 172, 114, 119]`** | **`580`** (`0` resets) | **`25.3%` faster (`1.34×`)** |

*(Note: `*` = unseen test levels `Lv5–7` in protocol ②; `Lv7` winning life took just **`69` steps** vs human `186` (**`62.9%` faster**, finishing with **all 3 lives left!**). Full logs in [`arc3_arena/ls20_cold_deathlearn_report.json`](arc3_arena/ls20_cold_deathlearn_report.json), [`arc3_arena/ls20_traintest_summary.json`](arc3_arena/ls20_traintest_summary.json), [`arc3_arena/ls20_pinca_7of7_evo_report.json`](arc3_arena/ls20_pinca_7of7_evo_report.json), and [`arc3_arena/ls20_nca_report.json`](arc3_arena/ls20_nca_report.json).)*

### 2. Per-Level Breakdown (Retrained Champion `580` Steps vs Human `776`)

| Level | Human | Retrained Champion | Efficiency | Key Black-Box Mechanic Solved |
|-------|-------|-------------------|------------|-------------------------------|
| Lv1 | 22 | **13** | **-40.9%** | `rot90_cw` white cross rotation |
| Lv2 | 123 | **45** | **-63.4%** | `4 px/step` drain + Pareto `(steps, energy)` refill routing |
| Lv3 | 73 | **49** | **-32.9%** | Color cycle (`12→9→14→8→12`) + `color 1` portal discovery |
| Lv4 | 84 | **64** | **-23.8%** | Shape transform + `C4` rotational equivariance (`24/24` states) |
| Lv5 | 96 | 172 *(106 in cold-start!)* | Incl. live slingshot probe | `color 1` 2-hop slingshot `(27,46)+L → (7,41)+L → (27,36)` + period `P=4` moving cross |
| Lv6 | 192 | **114** | **-40.6%** | **Dual-lock goals** + **3 independent `P=8` moving orbits** (4-step "gadget surfing"!) |
| Lv7 | 186 | **119** | **-36.0%** | **69% Fog-of-War flashlight darkness** (`CognitiveMap` lit **`95%`** = `3686/3840 px`) |
| **Total** | **776** | **`580` (`0` resets)** | **-25.3% (`1.34×`)** | Incl. 4 initial calibration steps + 576 play steps |

### 3. Bone-Etched Redundant Instinct Memory (`InstinctMemoryBank`)
Inspired by biological **Baldwin Effect / epigenetic consolidation** (*"like a goldfish never swimming onto dry land to die"*):
- **`BONE_INSTINCT`** (`weight=10.0` × **5 redundant slots**, permanently frozen): 6 survival reflexes (starvation detour, wall-bump prohibition, matching-key protection, 1-step goal-door reflex, dynamic energy conservation, persistent fog spatial memory).
- **`CONSOLIDATED_LAW`** (`weight=6.0` × **3 redundant slots**, auto-frozen on level clear): 39 verified causal/orbit/refill laws.
- **`PLASTIC_SYNAPSE`** (`weight=0.5~2.5`, 1 slot, evolvable): 8 exploration & timing parameters (`w_unknown_gadget`, `w_energy_urgency`, `w_step_cost`, `w_key_sim`, `energy_panic_ratio`, `orbit_obs_steps`, `portal_probe_bias`, `revisit_decay`).
- **Final capacity**: **`53` laws / `155` redundant slots / `45` frozen locks / `2,480` effective parameter dimensions**.
- **Fault-tolerance test**: After injecting random single-slot corruption into every frozen redundant law, majority-vote readout achieved **`37 / 37` (`100.0%`) exact recovery**.

### 4. Where We Honestly Stand vs Frontier Models (Public `arcprize.org` Leaderboard)
- On the **single game `ls20`**, our engine exceeds median human action efficiency (**`580` vs `776`**, capped at `100%` under official efficiency scoring) at **`¥0.00`** API cost in **~12–15s on local CPU**, vastly outperforming early-2026 raw LLMs without agentic harnesses (Gemini 3.1 Pro `~0.37%`, GPT-5.4 `~0.26%`, Claude Opus 4.6 `~0.25%`).
- **Critical caveat**: Late-2026 frontier systems on the official leaderboard (`Claude Sonnet 5.5: 72.44%`, `Claude Fable 5.2: 97.72%`, `Gemini 4 Carbon: 99.09%`, `GPT-6.3 Astra: 100.00%`) are evaluated across **dozens of completely unseen games**. We have **only solved `ls20`** so far — we make **no** claim to match or beat them overall until this approach generalizes zero-shot across many unseen ARC-AGI-3 games.

### 5. Brutally Honest Accounting: What Was Learned vs Hand-Built
To avoid any overclaiming, our `ls20` architecture separates three distinct layers:
1. **Self-discovered from black-box pixel diffs** (never reading `ls20.py`): `rot90_cw`, `+84px` refill, 4-color cycle, `13` shape transitions, per-level drain rates (`2/4 px`), `color 1` slingshot/portal edges, moving orbit periods (`P=4/8`), and Lv7 fog maps.
2. **Engineered general Python cognition modules** (no game-specific coordinates or rules hardcoded, but written by us after black-box debugging): chemical-wave BFS, Pareto Dijkstra, `C4` equivariance matcher, `MovingGadgetTracker` + `spacetime_wave_bfs`, `detect_portal_entries`, multi-lock goal pruning, `FogOfWarCognitiveMap`, and `InstinctMemoryBank`.
3. **Evolved by Death-Drive selection**: the **8 plastic scalar policy synapses** (e.g., evolving `energy_panic_ratio: 0.33 → 0.15` and `orbit_obs_steps: 16 → 19` cut Lv7 from `171` to `119` steps!).
- **What cracked `Lv7` under pure `0`-prior**: **`EpisodicDeathBuffer`** (learning from every death/reset — purging falsely `INERT`-labeled yellow batteries, promoting fatal trap portals to `BONE_INSTINCT`), **progressive fog frontier lighting** (`160→80→25 px`), **`remembered_refills` across respawns**, **fog moving-sprite dedup**, and **Law #14 (`Locked-Door ≠ Wall`)** (preventing a locked goal door bumped with the wrong key from being blacklisted in `blocked_edges`!).
- **Open gap**: Our general Python cognition framework (`CausalRuleCA`, chemical/spacetime BFS, `FogOfWarCognitiveMap`, `EpisodicDeathBuffer`) is still engineered code rather than randomly initialized end-to-end neurons; next up is testing this exact same black-box agent **zero-shot on unseen ARC-AGI-3 games** beyond `ls20`.

---

## Earlier Visual Demos

### 1. Emergent Self-Organized Attention & Patrol Radar (Zero `argmax`, Zero-Shot 6-Block Transfer)
A `79`-float dual-brain (`Attn 6H/22C + Motor 10H/37C`) learns to lock onto unaligned blocks, achieve **`100.0%` grasp selectivity**, patrol all aligned blocks in a loop to detect disturbances, recover from double kicks, and generalize **zero-shot to 6 blocks (`98.6%` order)**.

![Attention Radar Demo](attn_radar_demo.gif)

### 2. Official ARC-AGI-1 Blind Test (`00d62c1b` `4`-Synapse BFS Flood-Fill & `0ca9ddb6` Growth)
![ARC-AGI Showcase](arc_agi_showcase.png)

| `00d62c1b` — `20×20` Closed-Hole Topology (**`0H / 4C`**, `400/400`) | `0ca9ddb6` — Diagonal/Cross Growth (**`2H / 8C`**, `81/81`) |
|:---:|:---:|
| ![00d62c1b BFS wave](arc_gif_00d62c1b.gif) | ![0ca9ddb6 growth](arc_gif_0ca9ddb6.gif) |

### 3. Zero-Shot Deployment into a 3D 4-DOF Robotic Arm (`45` Floats, Unmodified)
![3D Arm Demo](arm_sim_demo.gif)

### 4. Brain Anatomy — True Sparse Grown Topologies
| v2.1 Champion (`9H / 33C`, `45` floats) | v4.1 Dual Attention Brain (`Attn + Motor`, `79` floats) |
|:---:|:---:|
| ![Brain Anatomy](jepa_brain_anatomy.png) | ![Attention Brain Anatomy](jepa_attn_anatomy.png) |

---

## Quick Start

```bash
git clone https://github.com/james130012/wolfram-conway-evolving-cellular-automaton.git
cd wolfram-conway-evolving-cellular-automaton
pip install -r requirements.txt

# 1. Evolve the focus-guided JEPA controller from 0H/0C (GPU recommended)
python3 evolve_jepa_v2.py --device auto --pop 2048 --gens 260 --seeds 42,137,2026 --out champion_t4.json

# 2. Evolve the scaffold-free self-organized attention dual brain (Attn + Motor)
python3 evolve_jepa_attn.py --device auto --pop 2048 --gens 320 --seeds 42,137,2026 --out champion_attn_t4.json

# 3. Zero-shot 3D 4-DOF robotic arm physics simulation & GIF
python3 sim_arm_3d.py

# 4. Evolve Growing Neural Cellular Automata on official ARC-AGI-1 tasks
python3 evolve_arc_nca.py --device auto --tasks "25ff71a9:1,a79310a0:1,0ca9ddb6:1,00d62c1b:22,b1948b0a:1,d511f180:1,0d3d703e:1" --pop 2048 --gens 550

# 5. ARC-AGI-3 ls20 (requires `arc-agi` & `arcengine` installed in your env; never reads game source!)
cd arc3_arena
python3 -u arc3_nca_brain.py           # Run bone-etched 7/7 agent & export GIF
python3 -u evolve_arc3_ls20.py         # Fault-tolerance test + 3x5 bone-etched evolution
python3 -u train_test_ls20_cold.py     # Strict 0-prior Train(Lv1-4) -> Unseen Test(Lv5-7) benchmark
```

### Interactive Web Visualizer (Zero Backend Required)
- **NEW — Interactive Neural Network & Attention Explorer**: Open [**`network_explorer.html`**](https://james130012.github.io/wolfram-conway-evolving-cellular-automaton/network_explorer.html) to scrub the real `Gen 0 (0H/0C) → Gen 259 (9H/33C)` growth timeline, run the **verbatim `45`-float `v2.1` controller live** in your browser, watch the **real-time `v4.1` emergent attention beams (`α_k`)** lock onto blocks with zero `argmax`, click to edit green walls and test the **`4`-synapse `00d62c1b` chemical-wave flood-fill**, and inspect all **verbatim weights & `ls20` 3-tier bone-etched memory**!
- **NEW — Battle-City-Style Random World Sandbox**: Open [**`wolfram_conway_sandbox.html`**](https://james130012.github.io/wolfram-conway-evolving-cellular-automaton/wolfram_conway_sandbox.html) directly in any browser (desktop or mobile) to randomly generate **infinite solvable `ls20`-physics worlds** (rotator, 4-color wheel, authentic 6-shape cycle, batteries, directional slingshot bars, dual-lock doors, moving tracks, and Flashlight Fog-of-War!), **sabotage tiles yourself**, play manually with Arrow/WASD keys, or hit **"让元胞机接管通关"** to watch the live Pareto Dijkstra solver clear the maze in real time!
- Open [`index.html`](index.html) directly in any browser to drag `J`, `E`, `P`, `A` blocks, lesion synapses, scrub the growth timeline from Generation `0` (`0H / 0C`) to Generation `259` (`9H / 33C`), and run live evolution. Open [`arc_gallery.html`](arc_gallery.html) for the ARC-AGI-1 animated gallery.

---

## Repository Map

| Path | Description |
|------|-------------|
| [`TRAINING_AND_WEIGHTS.md`](TRAINING_AND_WEIGHTS.md) | **Complete verbatim weights, exact forward equations, training steps, mutation/growth rates, curriculum & copy-pasteable reproduction guide** |
| `evolve_jepa.py` / `evolve_jepa_v2.py` | Tensor-masked parallel neuroevolution engines (v2.1 runs `8,192` worlds/gen at `~400ms` on T4) |
| `evolve_jepa_raw.py` / `evolve_jepa_attn.py` | v3 flat baseline (`CASE-06`) & v4 scaffold-free attention dual brain |
| `evolve_arc_nca.py` | Growing Neural Cellular Automata solver for ARC-AGI-1 JSON tasks |
| `arc3_arena/arc3_nca_brain.py` | Black-box ARC-AGI-3 engine (`CausalRuleCA`, `MovingGadgetTracker`, `spacetime_wave_bfs`, `FogOfWarCognitiveMap`, `InstinctMemoryBank`) |
| `arc3_arena/evolve_arc3_ls20.py` | Bone-etched physics-informed evolution + single-slot corruption test |
| `arc3_arena/train_test_ls20_cold.py` | Strict `0`-prior `Train(Lv1–4) → Unseen Test(Lv5–7)` benchmark |
| `arc3_arena/LS20_FULL_CASEBOOK.md` | Full honest postmortem, laws #1–#13, and `EpisodicDeathBuffer` roadmap |
| `arc3_arena/ls20_physics_priors.json` / `ls20_instinct_memory.json` | Exported black-box laws & 155-slot redundant bone-etched memory bank |
| `sim_arm_3d.py` | 3D 4-DOF robotic arm zero-shot transfer benchmark |
| `CASEBOOK.md` | Full experiment log, verified metrics, failures & postmortems (`CASE-01` – `CASE-13`) |

---

## Honest Scope & Limitations

- The JEPA/arm/ARC-AGI-1 controllers are **minimalist sparse grown brains** (`4–79` floats), **not** large language models or general-purpose vision encoders.
- On ARC-AGI-3, **all three `ls20-9607627b` protocols now clear `7/7 WIN` faster than human baseline (`776` steps): `685` pure `0`-prior / `608` strict `Train(1-4)→Test(5-7)` / `580` bone-etched retrain**; broader generalization across **other unseen ARC-AGI-3 games** remains the next milestone.
- All game files (`environment_files/`) are strictly excluded via `.gitignore` and never read by the agent.

## Naming & Lineage

- **Official Full Name**: **Wolfram-Conway Evolving Cellular Automaton**（**康威-沃尔夫勒姆元胞自动进化机**，全称不使用简称）
- **Why this name**: This project has **zero connection** to Yann LeCun's JEPA (Joint Embedding Predictive Architecture). Its lineage is **John Conway** (emergent local rules & life/death dynamics) + **Stephen Wolfram** (cellular automata & computational exploration) + **Thermodynamic Death-Drive Evolution**. Legacy filenames containing `jepa` come solely from the earliest toy task arranging four blocks labeled `J`, `E`, `P`, `A`.

## Citation & License

Released under the [MIT License](LICENSE). Official ARC-AGI task JSON files in `arc_tasks/` originate from [`fchollet/ARC-AGI`](https://github.com/fchollet/ARC-AGI).
