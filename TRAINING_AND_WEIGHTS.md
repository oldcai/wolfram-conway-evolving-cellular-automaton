# Complete Weights, Training Procedure & Reproduction Guide

**Official Full Name**: **Wolfram-Conway Evolving Cellular Automaton**（**康威-沃尔夫勒姆元胞自动进化机**，全称不使用简写）

> Every single weight, bias, sparse synapse, hyperparameter, and fitness equation in this document is extracted **verbatim** from the checked-in JSON champions and training scripts in this repository — zero approximations, zero hand-edited values, zero backpropagation.
>
> *(Naming note: This project is unrelated to Yann LeCun's gradient-trained JEPA architecture. Legacy filenames containing `jepa` exist solely because the earliest 4-block sorting benchmark used letters `J-E-P-A`.)*

---

## Table of Contents
1. [Honest Scientific Boundary (What Is Evolved vs Engineered)](#1-honest-scientific-boundary)
2. [Core Training Strategy: Thermodynamic Death-Drive Evolution](#2-core-training-strategy-thermodynamic-death-drive-evolution)
3. [Experiment 1 — 4-Block Sorting & Zero-Shot 3D Robotic Arm (`v2.1`, `9H / 33C`, `45` Floats)](#3-experiment-1--4-block-sorting--zero-shot-3d-robotic-arm-v21)
4. [Experiment 2 — Scaffold-Free Dual Attention Brain (`v4.1`, `Attn 6H/22C + Motor 10H/37C`, `79` Floats)](#4-experiment-2--scaffold-free-dual-attention-brain-v41)
5. [Experiment 3 — Official ARC-AGI-1 Growing Neural Cellular Automata (`arc_nca_t4.json` & `arc_hard_t4.json`)](#5-experiment-3--official-arc-agi-1-growing-neural-cellular-automata)
6. [Experiment 4 — Official ARC-AGI-3 `ls20-9607627b` (`7 / 7 WIN` Triple Protocols & Bone-Etched Memory)](#6-experiment-4--official-arc-agi-3-ls20-9607627b)
7. [End-to-End Reproduction Commands](#7-end-to-end-reproduction-commands)
8. [Zero-Dependency Minimal Inference Verification (Python)](#8-zero-dependency-minimal-inference-verification-python)

---

## 1. Honest Scientific Boundary

To make this repository fully auditable and reproducible, every experiment clearly separates **what grew from `0` weights** versus **what was engineered**:

| Experiment | Evolved from `0` Weights (`0` Hidden / `0` Synapses) | Engineered Scaffolding / Runtime Modules |
|---|---|---|
| **4-Block Sorting `v2.1` & 3D Arm** | **100% of controller weights (`9H / 33C`, `45` floats)** | Focus selector picks held block or `argmax(slot_err)` (`evolve_jepa_v2.py`); 3D arm wraps IK/PD/gravity (`sim_arm_3d.py`) |
| **4-Block Sorting `v4.1` Dual Brain** | **100% of `Attn` (`6H / 22C`) & `Motor` (`10H / 37C`) weights (`79` floats)** | Zero `argmax`! Only biological lateral inhibition `softmax(score)` with fixed temperature `T=1` |
| **ARC-AGI-1 Growing NCA (`11/13` TRUE PASS)** | **100% of cell update rule weights (`0H/1C` ~ `1H/12C`)** | `3×3` Moore neighborhood one-hot + continuous diffusing chemical messenger `sig` (`evolve_arc_nca.py`, `evolve_arc_nca_v2.py`) |
| **ARC-AGI-3 `ls20-9607627b` (`7/7 WIN` ×3)** | **8 scalar plastic policy synapses (`DeathDrivePolicyGenome`)** + live **black-box self-discovered physics laws** (zero reading of game source!) | General Python cognition framework (`CausalRuleCA`, chemical/spacetime BFS, Pareto Dijkstra, `C4` equivariance, `MovingGadgetTracker`, `FogOfWarCognitiveMap`, `InstinctMemoryBank`, `EpisodicDeathBuffer`) |

---

## 2. Core Training Strategy: Thermodynamic Death-Drive Evolution

Instead of initializing an over-parameterized dense network and running gradient descent / backpropagation, all experiments follow the same **Darwinian Death-Drive loop**:

1. **Empty Embryo Initialization**: Every individual starts with **`0` hidden neurons, `0` synapses, and `0.0` weights** (pure blank graph).
2. **Parallel Rollout Under Entropy Pressure**: Each generation evaluates `P` individuals × `E` randomized episodes in parallel on GPU via batched `torch.bmm` (or `N` cells per grid for ARC-AGI-1).
3. **Thermodynamic Energy Drain (Death-Drive)**: Every alive step subtracts:
   - Basal entropy drain `-c_base` (forces action instead of idling)
   - **Brain metabolic tax** `-(c_conn * n_conns + c_node * n_nodes)` (forces extreme sparsity & minimum general rules — never bloat!)
   - Motion energy cost `-move_cost`
   - Only genuine **order increase (`Δorder`)**, **snapping blocks into alignment**, or **solving the task** replenishes energy.
   - If `energy <= 0.0`, the agent **dies immediately** (`alive = False`).
4. **Elitism + Truncation Selection**: Keep the top `elite_k` unchanged; refill the remaining `pop - elite_k` by randomly cloning from the top `parent_pool_k` parents.
5. **Structural Growth & Mutation** (only on non-elites):
   - **Weight drift** (`p_mut_w`): Gaussian noise on a sparse subset of existing synapses, plus rare random reset.
   - **Bias drift** (`p_mut_b`): Gaussian noise on existing hidden & output biases.
   - **Grow synapse** (`p_add_conn`): Add a new random edge (`in→out`, `in→h`, `h→h` recurrent, or `h→out`).
   - **Grow neuron** (`p_add_node`): Activate an unused hidden slot (NEAT-style edge split if `in→out` already exists, preserving behavior!).
   - **Prune synapse** (`p_prune`): Randomly delete existing synapses to fight bloat.
6. **Progressive Environmental Curriculum**: When the population masters a stage for `3–4` consecutive generations (`stage_streak`), entropy drain rises, more letters spawn, mid-episode **kicks/perturbations** hit, and (in `v2.1` Stage 4) random **synapse lesions** force fault-tolerant redundancy.

---

## 3. Experiment 1 — 4-Block Sorting & Zero-Shot 3D Robotic Arm (`v2.1`)

- **Script**: [`evolve_jepa_v2.py`](evolve_jepa_v2.py) | **Champion File**: [`champion_t4.json`](champion_t4.json)
- **Hardware & Cost**: Google Colab `Tesla T4`, `pop=2048 × gens=260 × eps=4` (`8,192` parallel worlds/gen, `~440 ms/gen`, `114.45 s` for champion seed `2026`, `377.16 s` for 3-seed tournament `[42, 137, 2026]`)
- **Verified Results** (`champion_t4.json`):
  - Clean 4-letter (`J, E, P, A`): `solved_rate=100.0%`, `order=0.9803`, `survival=100.0%`, `hold_ratio=0.6284`
  - Single kick perturbation: `solved_rate=100.0%`, `order=0.9783`
  - Double kick perturbation: `solved_rate=100.0%`, `order=0.9760`
  - Random 20% synapse lesion: `solved_rate=18.67%`, `order=0.4272`
  - Tournament comparison: seed `42` (`12H/47C`, composite `0.8287`), seed `137` (`5H/35C`, composite `0.8172`), **seed `2026` (`9H/33C`, composite `0.8432`, selected)**

### 3.1 Exact Forward Pass Equations (`t = 0 .. 179`)
```text
h[t] = tanh( W_ih @ x[t] + W_hh @ h[t-1] + b_h ) * node_mask
y[t] = tanh( W_io @ x[t] + W_ho @ h[t]   + b_o )
agent_pos += clip_world( y[0:2] * 0.095 ),  WORLD_BOUND = 0.88
release block if grip (y[2]) < -0.15
grab nearest unaligned block if grip (y[2]) > 0.15 and dist < 0.19 (GRAB_RADIUS)
aligned if ||block - target_slot|| < 0.09 (ALIGN_RADIUS)
```
Target slots: `J: [-0.48, 0.0]`, `E: [-0.16, 0.0]`, `P: [0.16, 0.0]`, `A: [0.48, 0.0]`.

### 3.2 Exact Energy, Fitness, Mutation & Curriculum Parameters
- **Energy update per step** (`energy ∈ [0.0, 1.6]`, init `1.0`, dead if `<= 0.0`):
  ```python
  brain_tax = c_conn * n_conns + c_node * n_nodes    # c_conn=0.000040, c_node=0.00016
  move_cost = 0.0025 * (vx**2 + vy**2)
  approach_bonus = 0.003 * (dist_letter < 0.19) * (held < 0)
  dE = -c_base - brain_tax - move_cost + 1.65 * delta_order + 0.28 * snap_count + approach_bonus + 0.012 * all_aligned
  ```
- **Fitness**:
  ```python
  fitness = 0.90*avg_surv + 2.30*avg_order + 1.35*avg_solved + 0.65*avg_hold + 0.20*clamp(avg_snaps/4.0,0,1) - 0.0018*n_conns - 0.006*n_nodes
  ```
- **Selection**: `elite_k = max(4, int(pop * 0.05))` (`102`), `parent_pool_k = max(12, int(pop * 0.25))` (`512`).
- **Mutation rates** (`early_boost = 1.6 if gen < 28 else 1.0`, `MAX_H = 12`):
  - `p_mut_w = 0.88` (per-synapse prob `0.30`, noise `σ = 0.36` if `gen < 140` else `0.22`, clip `[-5.5, 5.5]`, `2%` hard reset `U(-2, 2)`)
  - `p_mut_b = 0.45` (`b_h` prob `0.35`, `σ = 0.22`; `b_o` prob `0.45`, `σ = 0.20`; clip `[-3.5, 3.5]`)
  - `p_add_conn = min(0.88, 0.52 * early_boost)` (`w ~ clamp(N(0, 1.1), -3, 3)`, `h→h` scaled by `0.6`)
  - `p_add_node = min(0.36, 0.16 * early_boost)` (NEAT split if `in→out` already exists, `b_h ~ N(0, 0.25)`)
  - `p_prune = 0.24` (per-synapse drop prob `0.035`)
- **Curriculum stages**:
  - `S0`: `2` letters, `c_base = 0.0065` → advance when `best_sol>=0.70 & mean_ord>=0.62` for 3 gens
  - `S1`: `3` letters, `c_base = 0.0075` → advance when `best_sol>=0.68 & mean_ord>=0.58` for 3 gens
  - `S2`: `4` letters, `c_base = 0.0084` → advance when `best_sol>=0.78 & best_ord>=0.86` for 4 gens
  - `S3` (*Winter*): `4` letters + 1 mid-episode kick (`t=0.45*steps`), `c_base = 0.0094` → advance when `best_sol>=0.80 & best_ord>=0.87` for 4 gens
  - `S4` (*Hell*): `4` letters + 2 kicks (`t=0.35, 0.68*steps`) + `35%` individuals face `16%` random synapse lesion, `c_base = 0.0100`

### 3.3 Exact Verbatim Weights (`champion_t4.json`, `seed=2026`, `9H / 33C`, `45` Floats)

- **拓扑规模**：`in_dim=11`, `out_dim=3`, `num_hidden=9`, `num_conns=33`（精确浮点参数总数：**`45`** = `9 b_h + 3 b_o + 33 w`）
- **输入向量 (`in_names`)**：`['lx', 'ly', 'sx', 'sy', 'hold', 'near', 'aligned', 'chaos', 'energy', 'wall', 'bias']`
- **输出向量 (`out_names`)**：`['vx', 'vy', 'grip']`
- **隐藏层偏置 (`b_h`)**：`[0.07051, -0.89983, 2.41732, 0.32987, -0.86141, -0.04564, -0.49604, 0.3823, 0.58512]`
- **输出层偏置 (`b_o`)**：`[-0.16745, 0.33182, 0.64455]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:0` (`lx`) | `out:0` (`vx`) | `5.5` |
| 2 | `in:8` (`energy`) | `out:0` (`vx`) | `0.16015` |
| 3 | `in:1` (`ly`) | `out:1` (`vy`) | `5.5` |
| 4 | `in:3` (`sy`) | `out:2` (`grip`) | `1.43499` |
| 5 | `in:5` (`near`) | `out:2` (`grip`) | `5.0657` |
| 6 | `in:6` (`aligned`) | `out:2` (`grip`) | `-3.27024` |
| 7 | `in:8` (`energy`) | `out:2` (`grip`) | `1.89538` |
| 8 | `in:1` (`ly`) | `h:0` | `1.37856` |
| 9 | `in:3` (`sy`) | `h:0` | `5.5` |
| 10 | `in:5` (`near`) | `h:1` | `0.65233` |
| 11 | `in:8` (`energy`) | `h:1` | `0.27611` |
| 12 | `in:2` (`sx`) | `h:3` | `0.62527` |
| 13 | `in:9` (`wall`) | `h:3` | `-0.57989` |
| 14 | `in:10` (`bias`) | `h:3` | `-4.41786` |
| 15 | `in:0` (`lx`) | `h:5` | `1.86254` |
| 16 | `in:2` (`sx`) | `h:5` | `4.98595` |
| 17 | `in:1` (`ly`) | `h:6` | `3.33897` |
| 18 | `in:7` (`chaos`) | `h:7` | `-0.03585` |
| 19 | `h:0` | `h:0` | `0.46265` |
| 20 | `h:2` | `h:0` | `0.69174` |
| 21 | `h:0` | `h:1` | `-0.11477` |
| 22 | `h:2` | `h:2` | `-2.5968` |
| 23 | `h:4` | `h:2` | `0.88179` |
| 24 | `h:2` | `h:3` | `-0.3548` |
| 25 | `h:2` | `h:4` | `-2.91073` |
| 26 | `h:5` | `h:5` | `0.2529` |
| 27 | `h:5` | `out:0` (`vx`) | `0.62004` |
| 28 | `h:0` | `out:1` (`vy`) | `0.8991` |
| 29 | `h:6` | `out:1` (`vy`) | `1.33739` |
| 30 | `h:1` | `out:2` (`grip`) | `-0.13198` |
| 31 | `h:2` | `out:2` (`grip`) | `1.37184` |
| 32 | `h:3` | `out:2` (`grip`) | `4.63456` |
| 33 | `h:4` | `out:2` (`grip`) | `0.37709` |

<details><summary>Copy-pasteable raw JSON (<code>champion_t4.json</code>)</summary>

```json
{
  "in_dim": 11,
  "out_dim": 3,
  "in_names": [
    "lx",
    "ly",
    "sx",
    "sy",
    "hold",
    "near",
    "aligned",
    "chaos",
    "energy",
    "wall",
    "bias"
  ],
  "out_names": [
    "vx",
    "vy",
    "grip"
  ],
  "num_hidden": 9,
  "num_conns": 33,
  "b_h": [
    0.07051,
    -0.89983,
    2.41732,
    0.32987,
    -0.86141,
    -0.04564,
    -0.49604,
    0.3823,
    0.58512
  ],
  "b_o": [
    -0.16745,
    0.33182,
    0.64455
  ],
  "conns": [
    {
      "src": "in:0",
      "dst": "out:0",
      "w": 5.5
    },
    {
      "src": "in:8",
      "dst": "out:0",
      "w": 0.16015
    },
    {
      "src": "in:1",
      "dst": "out:1",
      "w": 5.5
    },
    {
      "src": "in:3",
      "dst": "out:2",
      "w": 1.43499
    },
    {
      "src": "in:5",
      "dst": "out:2",
      "w": 5.0657
    },
    {
      "src": "in:6",
      "dst": "out:2",
      "w": -3.27024
    },
    {
      "src": "in:8",
      "dst": "out:2",
      "w": 1.89538
    },
    {
      "src": "in:1",
      "dst": "h:0",
      "w": 1.37856
    },
    {
      "src": "in:3",
      "dst": "h:0",
      "w": 5.5
    },
    {
      "src": "in:5",
      "dst": "h:1",
      "w": 0.65233
    },
    {
      "src": "in:8",
      "dst": "h:1",
      "w": 0.27611
    },
    {
      "src": "in:2",
      "dst": "h:3",
      "w": 0.62527
    },
    {
      "src": "in:9",
      "dst": "h:3",
      "w": -0.57989
    },
    {
      "src": "in:10",
      "dst": "h:3",
      "w": -4.41786
    },
    {
      "src": "in:0",
      "dst": "h:5",
      "w": 1.86254
    },
    {
      "src": "in:2",
      "dst": "h:5",
      "w": 4.98595
    },
    {
      "src": "in:1",
      "dst": "h:6",
      "w": 3.33897
    },
    {
      "src": "in:7",
      "dst": "h:7",
      "w": -0.03585
    },
    {
      "src": "h:0",
      "dst": "h:0",
      "w": 0.46265
    },
    {
      "src": "h:2",
      "dst": "h:0",
      "w": 0.69174
    },
    {
      "src": "h:0",
      "dst": "h:1",
      "w": -0.11477
    },
    {
      "src": "h:2",
      "dst": "h:2",
      "w": -2.5968
    },
    {
      "src": "h:4",
      "dst": "h:2",
      "w": 0.88179
    },
    {
      "src": "h:2",
      "dst": "h:3",
      "w": -0.3548
    },
    {
      "src": "h:2",
      "dst": "h:4",
      "w": -2.91073
    },
    {
      "src": "h:5",
      "dst": "h:5",
      "w": 0.2529
    },
    {
      "src": "h:5",
      "dst": "out:0",
      "w": 0.62004
    },
    {
      "src": "h:0",
      "dst": "out:1",
      "w": 0.8991
    },
    {
      "src": "h:6",
      "dst": "out:1",
      "w": 1.33739
    },
    {
      "src": "h:1",
      "dst": "out:2",
      "w": -0.13198
    },
    {
      "src": "h:2",
      "dst": "out:2",
      "w": 1.37184
    },
    {
      "src": "h:3",
      "dst": "out:2",
      "w": 4.63456
    },
    {
      "src": "h:4",
      "dst": "out:2",
      "w": 0.37709
    }
  ]
}
```
</details>

---

## 4. Experiment 2 — Scaffold-Free Dual Attention Brain (`v4.1`)

- **Script**: [`evolve_jepa_attn.py`](evolve_jepa_attn.py) | **Champion File**: [`champion_attn_t4.json`](champion_attn_t4.json)
- **Hardware & Scale**: Colab `Tesla T4`, `pop=2048 × gens=680 × eps=4`, `steps_per_ep=200`, `total_seconds=369.76`, `seed="2026->2027"`, `final_stage=5`, `composite_score=0.701`
- **Verified Results** (`champion_attn_t4.json`):
  - Clean 4-letter: `solved_rate=66.0%`, `order=0.873`, **`selectivity=100.0%` (`good_grab=3.47`, `bad_grab=0.0`)**
  - Single kick: `solved_rate=82.0%`, `order=0.9128`
  - Double kick: `solved_rate=84.0%`, `order=0.8796`
  - **Zero-shot `6`-letter**: `solved_rate=46.0%`, `order=0.8545`
  - **Zero-shot `8`-letter**: `solved_rate=41.0%`, `order=0.8605`

### 4.1 Exact Forward Pass & Dual-Brain Equations
```text
# 1. Attention network (feedforward, applied identically to every block k):
h_attn[k] = tanh( W_a_ih @ f[k] + b_a_h ) * a_node_mask
score[k]  = W_a_io @ f[k] + W_a_ho @ h_attn[k] + b_a_o
alpha     = softmax( clamp(score, -15.0, 15.0), dim=-1 )   # biological lateral inhibition, fixed T=1

# 2. Aggregate visual context (first 7 dims of f[k]) + proprioception:
ctx = sum_k( alpha[k] * f[k, 0:7] )
x_m = concat([ ctx, energy_norm, wall_norm, 1.0 ])         # 10 dims

# 3. Recurrent Motor network:
h_m[t] = tanh( W_m_ih @ x_m + W_m_hh @ h_m[t-1] + b_m_h ) * m_node_mask
y_m[t] = tanh( W_m_io @ x_m + W_m_ho @ h_m[t]   + b_m_o )  # [vx, vy, grip]
```

### 4.2 Exact Energy, Fitness, Mutation & Curriculum Parameters
- **Energy update**: `dE = -c_base - brain_tax - 0.0022*(vx^2+vy^2) + 2.0*delta_order + 0.30*snap_count + 0.015*all_aligned`
- **Fitness** (anti-zombie `net_gain` + bad-grab penalty):
  ```python
  fitness = 0.55*avg_surv + 3.20*net_gain + 1.65*avg_solved + 0.75*avg_hold + 0.30*clamp(avg_snaps/active_letters,0,1) - 0.06*clamp(avg_bad,0,5) - 0.0018*tot_c - 0.006*tot_h
  ```
- **Mutation** (`boost = 1.65 if gen < 35 else 1.0`, `ATTN_MAX_H=6`, `MOTOR_MAX_H=10`):
  - Weight drift `p=0.88`, per-synapse `0.35`, `σ=0.45` (`gen<140`) else `0.25`, clip `[-8.0, 8.0]`, `2.5%` reset `U(-3, 3)`
  - Bias drift `p=0.45`, `σ=0.25`, clip `[-4.0, 4.0]`
  - Add connection `p=min(0.85, 0.48*boost)` (`w ~ clamp(N(0, 1.4), -4.5, 4.5)`)
- **Curriculum (`S0`→`S5`)**:
  - `S0`: `1` letter → `S1`: `2` letters (`c_base=0.0070`) → `S2`: `3` letters (`c_base=0.0078`) → `S3`: `4` letters (`c_base=0.0085`) → `S4` (`c_base=0.0092`, 1 kick at `0.45*steps`) → `S5` (`c_base=0.0098`, 2 kicks at `0.35, 0.68*steps`)

### 4.3 Exact Verbatim Weights — `attn_net` (`6H / 22C`, `29` Floats)

- **拓扑规模**：`in_dim=8`, `out_dim=1`, `num_hidden=6`, `num_conns=22`（精确浮点参数总数：**`29`** = `6 b_h + 1 b_o + 22 w`）
- **输入向量 (`in_names`)**：`['dx', 'dy', 'ex', 'ey', 'held', 'dist', 'err', 'bias']`
- **输出向量 (`out_names`)**：`['attn_score']`
- **隐藏层偏置 (`b_h`)**：`[1.33968, 2.49076, 3.19083, 1.92306, -3.56721, -0.90397]`
- **输出层偏置 (`b_o`)**：`[2.04579]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:0` (`dx`) | `out:0` (`attn_score`) | `2.94166` |
| 2 | `in:3` (`ey`) | `out:0` (`attn_score`) | `-2.40819` |
| 3 | `in:4` (`held`) | `out:0` (`attn_score`) | `7.57492` |
| 4 | `in:5` (`dist`) | `out:0` (`attn_score`) | `-1.41091` |
| 5 | `in:6` (`err`) | `out:0` (`attn_score`) | `-3.71904` |
| 6 | `in:5` (`dist`) | `h:0` | `-6.98331` |
| 7 | `in:1` (`dy`) | `h:1` | `0.33843` |
| 8 | `in:5` (`dist`) | `h:1` | `2.01113` |
| 9 | `in:4` (`held`) | `h:2` | `1.32447` |
| 10 | `in:5` (`dist`) | `h:2` | `0.63206` |
| 11 | `in:3` (`ey`) | `h:3` | `-0.18975` |
| 12 | `in:2` (`ex`) | `h:4` | `1.80321` |
| 13 | `in:4` (`held`) | `h:4` | `-1.63683` |
| 14 | `in:7` (`bias`) | `h:4` | `-2.98817` |
| 15 | `in:1` (`dy`) | `h:5` | `1.94963` |
| 16 | `in:4` (`held`) | `h:5` | `-0.30362` |
| 17 | `h:0` | `out:0` (`attn_score`) | `8.0` |
| 18 | `h:1` | `out:0` (`attn_score`) | `-3.18555` |
| 19 | `h:2` | `out:0` (`attn_score`) | `-1.55476` |
| 20 | `h:3` | `out:0` (`attn_score`) | `-0.65039` |
| 21 | `h:4` | `out:0` (`attn_score`) | `0.90229` |
| 22 | `h:5` | `out:0` (`attn_score`) | `-1.4568` |

### 4.4 Exact Verbatim Weights — `motor_net` (`10H / 37C`, `50` Floats)

- **拓扑规模**：`in_dim=10`, `out_dim=3`, `num_hidden=10`, `num_conns=37`（精确浮点参数总数：**`50`** = `10 b_h + 3 b_o + 37 w`）
- **输入向量 (`in_names`)**：`['ctx_dx', 'ctx_dy', 'ctx_ex', 'ctx_ey', 'ctx_held', 'ctx_dist', 'ctx_err', 'energy', 'wall', 'bias']`
- **输出向量 (`out_names`)**：`['vx', 'vy', 'grip']`
- **隐藏层偏置 (`b_h`)**：`[1.00277, -0.02949, -1.43294, 0.8999, -1.36573, 3.79223, 0.2014, -0.68901, 0.46064, -0.35987]`
- **输出层偏置 (`b_o`)**：`[0.02756, -0.59593, -0.42309]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:1` (`ctx_dy`) | `out:0` (`vx`) | `7.66471` |
| 2 | `in:2` (`ctx_ex`) | `out:0` (`vx`) | `4.68808` |
| 3 | `in:3` (`ctx_ey`) | `out:1` (`vy`) | `-0.49799` |
| 4 | `in:4` (`ctx_held`) | `out:1` (`vy`) | `0.59308` |
| 5 | `in:9` (`bias`) | `out:1` (`vy`) | `-1.04041` |
| 6 | `in:1` (`ctx_dy`) | `out:2` (`grip`) | `0.10357` |
| 7 | `in:2` (`ctx_ex`) | `out:2` (`grip`) | `0.58873` |
| 8 | `in:6` (`ctx_err`) | `out:2` (`grip`) | `4.12699` |
| 9 | `in:7` (`energy`) | `h:0` | `-2.75916` |
| 10 | `in:0` (`ctx_dx`) | `h:1` | `7.06417` |
| 11 | `in:1` (`ctx_dy`) | `h:1` | `-2.3239` |
| 12 | `in:2` (`ctx_ex`) | `h:1` | `-4.40241` |
| 13 | `in:3` (`ctx_ey`) | `h:1` | `-3.32786` |
| 14 | `in:0` (`ctx_dx`) | `h:2` | `-1.32773` |
| 15 | `in:3` (`ctx_ey`) | `h:2` | `0.69052` |
| 16 | `in:4` (`ctx_held`) | `h:2` | `-1.73869` |
| 17 | `in:4` (`ctx_held`) | `h:3` | `0.42471` |
| 18 | `in:8` (`wall`) | `h:3` | `-2.75321` |
| 19 | `in:6` (`ctx_err`) | `h:4` | `2.09132` |
| 20 | `in:6` (`ctx_err`) | `h:7` | `-2.28981` |
| 21 | `in:6` (`ctx_err`) | `h:8` | `0.28634` |
| 22 | `in:2` (`ctx_ex`) | `h:9` | `1.52035` |
| 23 | `h:6` | `h:0` | `1.48769` |
| 24 | `h:1` | `h:1` | `1.11547` |
| 25 | `h:0` | `h:3` | `-2.32637` |
| 26 | `h:0` | `h:4` | `1.11085` |
| 27 | `h:6` | `h:4` | `-1.08772` |
| 28 | `h:9` | `h:5` | `-0.80062` |
| 29 | `h:2` | `h:6` | `1.67236` |
| 30 | `h:2` | `h:7` | `0.6803` |
| 31 | `h:2` | `h:8` | `0.8197` |
| 32 | `h:6` | `h:8` | `-2.37086` |
| 33 | `h:9` | `h:8` | `-0.93745` |
| 34 | `h:7` | `h:9` | `-1.80727` |
| 35 | `h:1` | `out:1` (`vy`) | `-8.0` |
| 36 | `h:4` | `out:1` (`vy`) | `1.18182` |
| 37 | `h:5` | `out:1` (`vy`) | `-0.67569` |

<details><summary>Copy-pasteable raw JSON (<code>champion_attn_t4.json</code>)</summary>

```json
{
  "attn_net": {
    "in_dim": 8,
    "out_dim": 1,
    "in_names": [
      "dx",
      "dy",
      "ex",
      "ey",
      "held",
      "dist",
      "err",
      "bias"
    ],
    "out_names": [
      "attn_score"
    ],
    "num_hidden": 6,
    "num_conns": 22,
    "b_h": [
      1.33968,
      2.49076,
      3.19083,
      1.92306,
      -3.56721,
      -0.90397
    ],
    "b_o": [
      2.04579
    ],
    "conns": [
      {
        "src": "in:0",
        "dst": "out:0",
        "w": 2.94166
      },
      {
        "src": "in:3",
        "dst": "out:0",
        "w": -2.40819
      },
      {
        "src": "in:4",
        "dst": "out:0",
        "w": 7.57492
      },
      {
        "src": "in:5",
        "dst": "out:0",
        "w": -1.41091
      },
      {
        "src": "in:6",
        "dst": "out:0",
        "w": -3.71904
      },
      {
        "src": "in:5",
        "dst": "h:0",
        "w": -6.98331
      },
      {
        "src": "in:1",
        "dst": "h:1",
        "w": 0.33843
      },
      {
        "src": "in:5",
        "dst": "h:1",
        "w": 2.01113
      },
      {
        "src": "in:4",
        "dst": "h:2",
        "w": 1.32447
      },
      {
        "src": "in:5",
        "dst": "h:2",
        "w": 0.63206
      },
      {
        "src": "in:3",
        "dst": "h:3",
        "w": -0.18975
      },
      {
        "src": "in:2",
        "dst": "h:4",
        "w": 1.80321
      },
      {
        "src": "in:4",
        "dst": "h:4",
        "w": -1.63683
      },
      {
        "src": "in:7",
        "dst": "h:4",
        "w": -2.98817
      },
      {
        "src": "in:1",
        "dst": "h:5",
        "w": 1.94963
      },
      {
        "src": "in:4",
        "dst": "h:5",
        "w": -0.30362
      },
      {
        "src": "h:0",
        "dst": "out:0",
        "w": 8.0
      },
      {
        "src": "h:1",
        "dst": "out:0",
        "w": -3.18555
      },
      {
        "src": "h:2",
        "dst": "out:0",
        "w": -1.55476
      },
      {
        "src": "h:3",
        "dst": "out:0",
        "w": -0.65039
      },
      {
        "src": "h:4",
        "dst": "out:0",
        "w": 0.90229
      },
      {
        "src": "h:5",
        "dst": "out:0",
        "w": -1.4568
      }
    ]
  },
  "motor_net": {
    "in_dim": 10,
    "out_dim": 3,
    "in_names": [
      "ctx_dx",
      "ctx_dy",
      "ctx_ex",
      "ctx_ey",
      "ctx_held",
      "ctx_dist",
      "ctx_err",
      "energy",
      "wall",
      "bias"
    ],
    "out_names": [
      "vx",
      "vy",
      "grip"
    ],
    "num_hidden": 10,
    "num_conns": 37,
    "b_h": [
      1.00277,
      -0.02949,
      -1.43294,
      0.8999,
      -1.36573,
      3.79223,
      0.2014,
      -0.68901,
      0.46064,
      -0.35987
    ],
    "b_o": [
      0.02756,
      -0.59593,
      -0.42309
    ],
    "conns": [
      {
        "src": "in:1",
        "dst": "out:0",
        "w": 7.66471
      },
      {
        "src": "in:2",
        "dst": "out:0",
        "w": 4.68808
      },
      {
        "src": "in:3",
        "dst": "out:1",
        "w": -0.49799
      },
      {
        "src": "in:4",
        "dst": "out:1",
        "w": 0.59308
      },
      {
        "src": "in:9",
        "dst": "out:1",
        "w": -1.04041
      },
      {
        "src": "in:1",
        "dst": "out:2",
        "w": 0.10357
      },
      {
        "src": "in:2",
        "dst": "out:2",
        "w": 0.58873
      },
      {
        "src": "in:6",
        "dst": "out:2",
        "w": 4.12699
      },
      {
        "src": "in:7",
        "dst": "h:0",
        "w": -2.75916
      },
      {
        "src": "in:0",
        "dst": "h:1",
        "w": 7.06417
      },
      {
        "src": "in:1",
        "dst": "h:1",
        "w": -2.3239
      },
      {
        "src": "in:2",
        "dst": "h:1",
        "w": -4.40241
      },
      {
        "src": "in:3",
        "dst": "h:1",
        "w": -3.32786
      },
      {
        "src": "in:0",
        "dst": "h:2",
        "w": -1.32773
      },
      {
        "src": "in:3",
        "dst": "h:2",
        "w": 0.69052
      },
      {
        "src": "in:4",
        "dst": "h:2",
        "w": -1.73869
      },
      {
        "src": "in:4",
        "dst": "h:3",
        "w": 0.42471
      },
      {
        "src": "in:8",
        "dst": "h:3",
        "w": -2.75321
      },
      {
        "src": "in:6",
        "dst": "h:4",
        "w": 2.09132
      },
      {
        "src": "in:6",
        "dst": "h:7",
        "w": -2.28981
      },
      {
        "src": "in:6",
        "dst": "h:8",
        "w": 0.28634
      },
      {
        "src": "in:2",
        "dst": "h:9",
        "w": 1.52035
      },
      {
        "src": "h:6",
        "dst": "h:0",
        "w": 1.48769
      },
      {
        "src": "h:1",
        "dst": "h:1",
        "w": 1.11547
      },
      {
        "src": "h:0",
        "dst": "h:3",
        "w": -2.32637
      },
      {
        "src": "h:0",
        "dst": "h:4",
        "w": 1.11085
      },
      {
        "src": "h:6",
        "dst": "h:4",
        "w": -1.08772
      },
      {
        "src": "h:9",
        "dst": "h:5",
        "w": -0.80062
      },
      {
        "src": "h:2",
        "dst": "h:6",
        "w": 1.67236
      },
      {
        "src": "h:2",
        "dst": "h:7",
        "w": 0.6803
      },
      {
        "src": "h:2",
        "dst": "h:8",
        "w": 0.8197
      },
      {
        "src": "h:6",
        "dst": "h:8",
        "w": -2.37086
      },
      {
        "src": "h:9",
        "dst": "h:8",
        "w": -0.93745
      },
      {
        "src": "h:7",
        "dst": "h:9",
        "w": -1.80727
      },
      {
        "src": "h:1",
        "dst": "out:1",
        "w": -8.0
      },
      {
        "src": "h:4",
        "dst": "out:1",
        "w": 1.18182
      },
      {
        "src": "h:5",
        "dst": "out:1",
        "w": -0.67569
      }
    ]
  }
}
```
</details>

---

## 5. Experiment 3 — Official ARC-AGI-1 Growing Neural Cellular Automata

- **Scripts**: [`evolve_arc_nca.py`](evolve_arc_nca.py) (`v1`, 1 chemical wave `sig`) & [`evolve_arc_nca_v2.py`](evolve_arc_nca_v2.py) (`v2`, 2 chemical waves `sig0, sig1`)
- **Official Dataset**: `fchollet/ARC-AGI` tasks bundled in `arc_tasks/` (blind-tested on official `test` grids never seen during evolution!)
- **Champion Files**: [`arc_nca_t4.json`](arc_nca_t4.json) (`7/8 PASS` incl. `0ca9ddb6` `TRAIN_ONLY` -> note exact status per task below!) & [`arc_hard_t4.json`](arc_hard_t4.json) (`4/5 PASS` — combined **`11/13` TRUE PASS**)

### 5.1 Exact Local Cellular Update & Fitness Equations (`evolve_arc_nca.py`)
Every cell `(r, c)` on the grid runs the **exact same tiny neural network** in parallel for `T = nca_steps`:
- **Static features** (`7 * |colors| + 2`): `self` one-hot, 4 orthogonal neighbors (`up`, `dn`, `lt`, `rt`), `diag` (4 diagonal presence OR-clamped to `[0,1]`), `orth` (4 orthogonal presence OR-clamped), `border` (`1.0` on outer grid rim), `bias` (`1.0`).
- **Dynamic chemical-wave features** (`3` in v1): `sig` (init `0.0` everywhere, padded outside grid with **`1.0`** natural external space!), `s_max` (max of 4 orthogonal neighbors), `s_mean` (mean of 4 orthogonal neighbors).
- **Chemical wave update** (when `nca_steps > 1`):
  ```python
  sig = clamp(sig + tanh(out_y[:, :, C]) * 0.5, 0.0, 1.0)
  ```
- **Color prediction**: `pred_color = colors[ argmax(out_y[:, :, :C]) ]`.
- **Death-Drive Fitness** (strong metabolic tax forces minimal general rules instead of memorizing training grids!):
  ```python
  c_conn, c_node = 0.025, 0.06
  fitness = 1.5*px_acc + 2.8*chg_acc + 1.0*fg_acc + 2.0*ex_rate - c_conn*n_conns - c_node*n_nodes
  ```
- **Minimum-Description Compression**: After achieving `train_exact = 100%`, evolution keeps running **`60` extra generations** solely to prune every unnecessary neuron and synapse!

### 5.2 Spotlight Decode: `00d62c1b` (`20×20` Enclosed-Hole Flood-Fill, **`0H / 4C`**, `400/400` Exact Blind Test!)
Look at the **4 exact synapses** evolved from blank `0H/0C` in `19` generations (`b_o = [-0.9922, -0.0176, 0.3977, -0.3677]`):
1. `in:23 (sig) -> out:0 (c:0) : +3.0333` — If chemical wave `sig` reaches a cell, paint it background black (`0`).
2. `in:1 (self:3) -> out:1 (c:3) : +1.1462` — If the cell is a green wall (`3`), keep it green (`3`).
3. `in:1 (self:3) -> out:3 (d_sig) : -2.2666` — Green walls (`3`) **block** chemical wave propagation.
4. `in:24 (s_max) -> out:3 (d_sig) : +2.1133` — Otherwise diffuse wave `sig` from the highest orthogonal neighbor.
5. Wherever the wave *never* penetrates (inside an enclosed loop!), default bias `out:2 (c:4) = +0.3977` wins and paints the interior yellow (`4`). **Zero graph search code. Pure 4-synapse emergent topology!**

### 5.3 All Exact Verbatim Weights — `arc_nca_t4.json` (`v1`)


#### Task `25ff71a9` — `PASS` (`colors=[0, 1, 2]`, `nca_steps=1`, `solved_gen=3`, `seconds=1.51`)

- **拓扑规模**：`in_dim=26`, `out_dim=4`, `num_hidden=0`, `num_conns=2`（精确浮点参数总数：**`6`** = `0 b_h + 4 b_o + 2 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:2', 'up:0', 'up:1', 'up:2', 'dn:0', 'dn:1', 'dn:2', 'lt:0', 'lt:1', 'lt:2', 'rt:0', 'rt:1', 'rt:2', 'diag:0', 'diag:1', 'diag:2', 'orth:0', 'orth:1', 'orth:2', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:2', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[0.8968, 0.2252, -0.0593, 0.0]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:4` (`up:1`) | `out:0` (`c:0`) | `-2.7521` |
| 2 | `in:5` (`up:2`) | `out:2` (`c:2`) | `3.1949` |

#### Task `a79310a0` — `PASS` (`colors=[0, 2, 8]`, `nca_steps=1`, `solved_gen=1`, `seconds=0.83`)

- **拓扑规模**：`in_dim=26`, `out_dim=4`, `num_hidden=0`, `num_conns=1`（精确浮点参数总数：**`5`** = `0 b_h + 4 b_o + 1 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:2', 'self:8', 'up:0', 'up:2', 'up:8', 'dn:0', 'dn:2', 'dn:8', 'lt:0', 'lt:2', 'lt:8', 'rt:0', 'rt:2', 'rt:8', 'diag:0', 'diag:2', 'diag:8', 'orth:0', 'orth:2', 'orth:8', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:0', 'c:2', 'c:8', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[0.0, 0.0, 0.0, 0.0]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:5` (`up:8`) | `out:0` (`c:0`) | `-1.7468` |

#### Task `0ca9ddb6` — `TRAIN_ONLY` (`colors=[0, 1, 2, 4, 6, 7, 8]`, `nca_steps=1`, `solved_gen=35`, `seconds=2.01`)

- **拓扑规模**：`in_dim=54`, `out_dim=8`, `num_hidden=1`, `num_conns=9`（精确浮点参数总数：**`18`** = `1 b_h + 8 b_o + 9 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:2', 'self:4', 'self:6', 'self:7', 'self:8', 'up:0', 'up:1', 'up:2', 'up:4', 'up:6', 'up:7', 'up:8', 'dn:0', 'dn:1', 'dn:2', 'dn:4', 'dn:6', 'dn:7', 'dn:8', 'lt:0', 'lt:1', 'lt:2', 'lt:4', 'lt:6', 'lt:7', 'lt:8', 'rt:0', 'rt:1', 'rt:2', 'rt:4', 'rt:6', 'rt:7', 'rt:8', 'diag:0', 'diag:1', 'diag:2', 'diag:4', 'diag:6', 'diag:7', 'diag:8', 'orth:0', 'orth:1', 'orth:2', 'orth:4', 'orth:6', 'orth:7', 'orth:8', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:2', 'c:4', 'c:6', 'c:7', 'c:8', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[1.758]`
- **输出层偏置 (`b_o`)**：`[0.6548, 0.8101, -1.1638, -0.4831, 0.599, 0.2745, -0.392, -1.253]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:2` (`self:2`) | `out:2` (`c:2`) | `5.9578` |
| 2 | `in:37` (`diag:2`) | `out:3` (`c:4`) | `9.2729` |
| 3 | `in:4` (`self:6`) | `out:4` (`c:6`) | `2.7462` |
| 4 | `in:43` (`orth:1`) | `out:5` (`c:7`) | `8.7018` |
| 5 | `in:0` (`self:0`) | `h:0` | `3.376` |
| 6 | `in:28` (`rt:0`) | `h:0` | `-1.7437` |
| 7 | `in:52` (`s_max`) | `h:0` | `-1.9803` |
| 8 | `h:0` | `out:0` (`c:0`) | `4.6194` |
| 9 | `h:0` | `out:6` (`c:8`) | `-3.9078` |

#### Task `00d62c1b` — `PASS` (`colors=[0, 3, 4]`, `nca_steps=22`, `solved_gen=19`, `seconds=21.96`)

- **拓扑规模**：`in_dim=26`, `out_dim=4`, `num_hidden=0`, `num_conns=4`（精确浮点参数总数：**`8`** = `0 b_h + 4 b_o + 4 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:3', 'self:4', 'up:0', 'up:3', 'up:4', 'dn:0', 'dn:3', 'dn:4', 'lt:0', 'lt:3', 'lt:4', 'rt:0', 'rt:3', 'rt:4', 'diag:0', 'diag:3', 'diag:4', 'orth:0', 'orth:3', 'orth:4', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:0', 'c:3', 'c:4', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[-0.9922, -0.0176, 0.3977, -0.3677]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:23` (`sig`) | `out:0` (`c:0`) | `3.0333` |
| 2 | `in:1` (`self:3`) | `out:1` (`c:3`) | `1.1462` |
| 3 | `in:1` (`self:3`) | `out:3` (`d_sig`) | `-2.2666` |
| 4 | `in:24` (`s_max`) | `out:3` (`d_sig`) | `2.1133` |

#### Task `42a50994` — `PASS` (`colors=[0, 4, 5, 6, 8]`, `nca_steps=1`, `solved_gen=55`, `seconds=3.38`)

- **拓扑规模**：`in_dim=40`, `out_dim=6`, `num_hidden=1`, `num_conns=10`（精确浮点参数总数：**`17`** = `1 b_h + 6 b_o + 10 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:4', 'self:5', 'self:6', 'self:8', 'up:0', 'up:4', 'up:5', 'up:6', 'up:8', 'dn:0', 'dn:4', 'dn:5', 'dn:6', 'dn:8', 'lt:0', 'lt:4', 'lt:5', 'lt:6', 'lt:8', 'rt:0', 'rt:4', 'rt:5', 'rt:6', 'rt:8', 'diag:0', 'diag:4', 'diag:5', 'diag:6', 'diag:8', 'orth:0', 'orth:4', 'orth:5', 'orth:6', 'orth:8', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:0', 'c:4', 'c:5', 'c:6', 'c:8', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[-0.1373]`
- **输出层偏置 (`b_o`)**：`[0.7087, -0.1646, -0.5895, 0.6662, -1.5373, 0.8155]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:0` (`self:0`) | `out:0` (`c:0`) | `7.1031` |
| 2 | `in:26` (`diag:4`) | `out:1` (`c:4`) | `2.5662` |
| 3 | `in:31` (`orth:4`) | `out:1` (`c:4`) | `3.0163` |
| 4 | `in:27` (`diag:5`) | `out:2` (`c:5`) | `2.0456` |
| 5 | `in:32` (`orth:5`) | `out:2` (`c:5`) | `2.4603` |
| 6 | `in:29` (`diag:8`) | `out:4` (`c:8`) | `4.507` |
| 7 | `in:34` (`orth:8`) | `out:4` (`c:8`) | `4.6277` |
| 8 | `in:28` (`diag:6`) | `h:0` | `0.4172` |
| 9 | `in:33` (`orth:6`) | `h:0` | `2.476` |
| 10 | `h:0` | `out:3` (`c:6`) | `2.739` |

#### Task `b1948b0a` — `PASS` (`colors=[2, 6, 7]`, `nca_steps=1`, `solved_gen=1`, `seconds=0.75`)

- **拓扑规模**：`in_dim=26`, `out_dim=4`, `num_hidden=0`, `num_conns=1`（精确浮点参数总数：**`5`** = `0 b_h + 4 b_o + 1 w`）
- **输入向量 (`in_names`)**：`['self:2', 'self:6', 'self:7', 'up:2', 'up:6', 'up:7', 'dn:2', 'dn:6', 'dn:7', 'lt:2', 'lt:6', 'lt:7', 'rt:2', 'rt:6', 'rt:7', 'diag:2', 'diag:6', 'diag:7', 'orth:2', 'orth:6', 'orth:7', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:2', 'c:6', 'c:7', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[0.0, 0.0, 0.0, 0.0]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:2` (`self:7`) | `out:2` (`c:7`) | `1.2831` |

#### Task `d511f180` — `PASS` (`colors=[1, 2, 3, 4, 5, 6, 7, 8, 9]`, `nca_steps=1`, `solved_gen=45`, `seconds=2.12`)

- **拓扑规模**：`in_dim=68`, `out_dim=10`, `num_hidden=0`, `num_conns=8`（精确浮点参数总数：**`18`** = `0 b_h + 10 b_o + 8 w`）
- **输入向量 (`in_names`)**：`['self:1', 'self:2', 'self:3', 'self:4', 'self:5', 'self:6', 'self:7', 'self:8', 'self:9', 'up:1', 'up:2', 'up:3', 'up:4', 'up:5', 'up:6', 'up:7', 'up:8', 'up:9', 'dn:1', 'dn:2', 'dn:3', 'dn:4', 'dn:5', 'dn:6', 'dn:7', 'dn:8', 'dn:9', 'lt:1', 'lt:2', 'lt:3', 'lt:4', 'lt:5', 'lt:6', 'lt:7', 'lt:8', 'lt:9', 'rt:1', 'rt:2', 'rt:3', 'rt:4', 'rt:5', 'rt:6', 'rt:7', 'rt:8', 'rt:9', 'diag:1', 'diag:2', 'diag:3', 'diag:4', 'diag:5', 'diag:6', 'diag:7', 'diag:8', 'diag:9', 'orth:1', 'orth:2', 'orth:3', 'orth:4', 'orth:5', 'orth:6', 'orth:7', 'orth:8', 'orth:9', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:1', 'c:2', 'c:3', 'c:4', 'c:5', 'c:6', 'c:7', 'c:8', 'c:9', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[0.9408, 1.4866, 1.0022, 1.8558, 0.1989, 1.0065, -1.17, -0.5211, -0.3434, 0.5663]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:0` (`self:1`) | `out:0` (`c:1`) | `2.9974` |
| 2 | `in:1` (`self:2`) | `out:1` (`c:2`) | `4.064` |
| 3 | `in:2` (`self:3`) | `out:2` (`c:3`) | `5.1543` |
| 4 | `in:7` (`self:8`) | `out:4` (`c:5`) | `2.2625` |
| 5 | `in:5` (`self:6`) | `out:5` (`c:6`) | `2.8311` |
| 6 | `in:6` (`self:7`) | `out:6` (`c:7`) | `3.8151` |
| 7 | `in:4` (`self:5`) | `out:7` (`c:8`) | `5.4055` |
| 8 | `in:8` (`self:9`) | `out:8` (`c:9`) | `3.1198` |

#### Task `0d3d703e` — `PASS` (`colors=[1, 2, 3, 4, 5, 6, 8, 9]`, `nca_steps=1`, `solved_gen=32`, `seconds=2.09`)

- **拓扑规模**：`in_dim=61`, `out_dim=9`, `num_hidden=1`, `num_conns=8`（精确浮点参数总数：**`18`** = `1 b_h + 9 b_o + 8 w`）
- **输入向量 (`in_names`)**：`['self:1', 'self:2', 'self:3', 'self:4', 'self:5', 'self:6', 'self:8', 'self:9', 'up:1', 'up:2', 'up:3', 'up:4', 'up:5', 'up:6', 'up:8', 'up:9', 'dn:1', 'dn:2', 'dn:3', 'dn:4', 'dn:5', 'dn:6', 'dn:8', 'dn:9', 'lt:1', 'lt:2', 'lt:3', 'lt:4', 'lt:5', 'lt:6', 'lt:8', 'lt:9', 'rt:1', 'rt:2', 'rt:3', 'rt:4', 'rt:5', 'rt:6', 'rt:8', 'rt:9', 'diag:1', 'diag:2', 'diag:3', 'diag:4', 'diag:5', 'diag:6', 'diag:8', 'diag:9', 'orth:1', 'orth:2', 'orth:3', 'orth:4', 'orth:5', 'orth:6', 'orth:8', 'orth:9', 'border', 'bias', 'sig', 's_max', 's_mean']`
- **输出向量 (`out_names`)**：`['c:1', 'c:2', 'c:3', 'c:4', 'c:5', 'c:6', 'c:8', 'c:9', 'd_sig']`
- **隐藏层偏置 (`b_h`)**：`[0.5285]`
- **输出层偏置 (`b_o`)**：`[-0.6008, -0.768, -0.0956, -0.1215, -0.0848, -0.0291, 0.3193, -0.0327, -1.054]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:4` (`self:5`) | `out:0` (`c:1`) | `2.9272` |
| 2 | `in:54` (`orth:8`) | `out:1` (`c:2`) | `1.6736` |
| 3 | `in:41` (`diag:2`) | `out:2` (`c:3`) | `0.2379` |
| 4 | `in:2` (`self:3`) | `out:3` (`c:4`) | `1.7401` |
| 5 | `in:4` (`self:5`) | `out:3` (`c:4`) | `-5.0437` |
| 6 | `in:0` (`self:1`) | `out:4` (`c:5`) | `4.7208` |
| 7 | `in:49` (`orth:2`) | `out:6` (`c:8`) | `-1.2342` |
| 8 | `in:6` (`self:8`) | `out:7` (`c:9`) | `4.0634` |

### 5.4 All Exact Verbatim Weights — `arc_hard_t4.json` (`v2`, Dual Chemical Wave `sig0, sig1`)


#### Task `95990924` — `PASS` (`colors=[0, 1, 2, 3, 4, 5]`, `nca_steps=1`, `solved_gen=78`, `seconds=4.58`, `seed=42`)

- **拓扑规模**：`in_dim=62`, `out_dim=8`, `num_hidden=1`, `num_conns=12`（精确浮点参数总数：**`21`** = `1 b_h + 8 b_o + 12 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:2', 'self:3', 'self:4', 'self:5', 'up:0', 'up:1', 'up:2', 'up:3', 'up:4', 'up:5', 'dn:0', 'dn:1', 'dn:2', 'dn:3', 'dn:4', 'dn:5', 'lt:0', 'lt:1', 'lt:2', 'lt:3', 'lt:4', 'lt:5', 'rt:0', 'rt:1', 'rt:2', 'rt:3', 'rt:4', 'rt:5', 'ul:0', 'ul:1', 'ul:2', 'ul:3', 'ul:4', 'ul:5', 'ur:0', 'ur:1', 'ur:2', 'ur:3', 'ur:4', 'ur:5', 'dl:0', 'dl:1', 'dl:2', 'dl:3', 'dl:4', 'dl:5', 'dr:0', 'dr:1', 'dr:2', 'dr:3', 'dr:4', 'dr:5', 'border', 'bias', 's0', 's0_o', 's0_d', 's1', 's1_o', 's1_d']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:2', 'c:3', 'c:4', 'c:5', 'ds0', 'ds1']`
- **隐藏层偏置 (`b_h`)**：`[0.1174]`
- **输出层偏置 (`b_o`)**：`[3.2439, 0.6579, 1.0121, 1.6549, 0.4212, -0.2473, 1.0699, -0.461]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:11` (`up:5`) | `out:0` (`c:0`) | `2.6428` |
| 2 | `in:23` (`lt:5`) | `out:0` (`c:0`) | `4.4236` |
| 3 | `in:29` (`rt:5`) | `out:0` (`c:0`) | `3.4457` |
| 4 | `in:17` (`dn:5`) | `out:1` (`c:1`) | `-2.8706` |
| 5 | `in:53` (`dr:5`) | `out:1` (`c:1`) | `4.6515` |
| 6 | `in:11` (`up:5`) | `out:2` (`c:2`) | `0.0728` |
| 7 | `in:17` (`dn:5`) | `out:2` (`c:2`) | `-1.975` |
| 8 | `in:47` (`dl:5`) | `out:2` (`c:2`) | `2.6666` |
| 9 | `in:41` (`ur:5`) | `out:3` (`c:3`) | `2.1247` |
| 10 | `in:35` (`ul:5`) | `out:4` (`c:4`) | `4.9142` |
| 11 | `in:5` (`self:5`) | `h:0` | `9.0768` |
| 12 | `h:0` | `out:5` (`c:5`) | `11.15` |

#### Task `a699fb00` — `PASS` (`colors=[0, 1, 2]`, `nca_steps=1`, `solved_gen=9`, `seconds=1.65`, `seed=42`)

- **拓扑规模**：`in_dim=35`, `out_dim=5`, `num_hidden=1`, `num_conns=5`（精确浮点参数总数：**`11`** = `1 b_h + 5 b_o + 5 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:2', 'up:0', 'up:1', 'up:2', 'dn:0', 'dn:1', 'dn:2', 'lt:0', 'lt:1', 'lt:2', 'rt:0', 'rt:1', 'rt:2', 'ul:0', 'ul:1', 'ul:2', 'ur:0', 'ur:1', 'ur:2', 'dl:0', 'dl:1', 'dl:2', 'dr:0', 'dr:1', 'dr:2', 'border', 'bias', 's0', 's0_o', 's0_d', 's1', 's1_o', 's1_d']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:2', 'ds0', 'ds1']`
- **隐藏层偏置 (`b_h`)**：`[-1.1286]`
- **输出层偏置 (`b_o`)**：`[-0.7639, -0.1688, -0.3742, 0.2252, -1.4659]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:0` (`self:0`) | `out:0` (`c:0`) | `5.348` |
| 2 | `in:10` (`lt:1`) | `out:2` (`c:2`) | `3.239` |
| 3 | `in:13` (`rt:1`) | `out:3` (`ds0`) | `-3.5434` |
| 4 | `in:13` (`rt:1`) | `h:0` | `5.2292` |
| 5 | `h:0` | `out:2` (`c:2`) | `3.8313` |

#### Task `4258a5f9` — `PASS` (`colors=[0, 1, 5]`, `nca_steps=1`, `solved_gen=24`, `seconds=1.49`, `seed=42`)

- **拓扑规模**：`in_dim=35`, `out_dim=5`, `num_hidden=0`, `num_conns=10`（精确浮点参数总数：**`15`** = `0 b_h + 5 b_o + 10 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:5', 'up:0', 'up:1', 'up:5', 'dn:0', 'dn:1', 'dn:5', 'lt:0', 'lt:1', 'lt:5', 'rt:0', 'rt:1', 'rt:5', 'ul:0', 'ul:1', 'ul:5', 'ur:0', 'ur:1', 'ur:5', 'dl:0', 'dl:1', 'dl:5', 'dr:0', 'dr:1', 'dr:5', 'border', 'bias', 's0', 's0_o', 's0_d', 's1', 's1_o', 's1_d']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:5', 'ds0', 'ds1']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[1.6859, 1.4997, -0.8174, 1.7611, 0.5947]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:20` (`ur:5`) | `out:0` (`c:0`) | `-2.1994` |
| 2 | `in:25` (`dr:1`) | `out:0` (`c:0`) | `-2.6661` |
| 3 | `in:26` (`dr:5`) | `out:0` (`c:0`) | `-4.6557` |
| 4 | `in:5` (`up:5`) | `out:1` (`c:1`) | `1.5924` |
| 5 | `in:8` (`dn:5`) | `out:1` (`c:1`) | `3.6379` |
| 6 | `in:11` (`lt:5`) | `out:1` (`c:1`) | `3.4782` |
| 7 | `in:14` (`rt:5`) | `out:1` (`c:1`) | `3.0801` |
| 8 | `in:17` (`ul:5`) | `out:1` (`c:1`) | `2.1322` |
| 9 | `in:23` (`dl:5`) | `out:1` (`c:1`) | `3.7526` |
| 10 | `in:2` (`self:5`) | `out:2` (`c:5`) | `4.177` |

#### Task `3618c87e` — `PASS` (`colors=[0, 1, 5]`, `nca_steps=3`, `solved_gen=3`, `seconds=1.27`, `seed=42`)

- **拓扑规模**：`in_dim=35`, `out_dim=5`, `num_hidden=0`, `num_conns=2`（精确浮点参数总数：**`7`** = `0 b_h + 5 b_o + 2 w`）
- **输入向量 (`in_names`)**：`['self:0', 'self:1', 'self:5', 'up:0', 'up:1', 'up:5', 'dn:0', 'dn:1', 'dn:5', 'lt:0', 'lt:1', 'lt:5', 'rt:0', 'rt:1', 'rt:5', 'ul:0', 'ul:1', 'ul:5', 'ur:0', 'ur:1', 'ur:5', 'dl:0', 'dl:1', 'dl:5', 'dr:0', 'dr:1', 'dr:5', 'border', 'bias', 's0', 's0_o', 's0_d', 's1', 's1_o', 's1_d']`
- **输出向量 (`out_names`)**：`['c:0', 'c:1', 'c:5', 'ds0', 'ds1']`
- **隐藏层偏置 (`b_h`)**：`[]`（无隐藏神经元）
- **输出层偏置 (`b_o`)**：`[-0.1954, -0.287, -0.2635, 0.4528, 0.4403]`

| # | 源节点 (`src`) | 目标节点 (`dst`) | 精确权重 (`w`) |
|---:|---|---|---:|
| 1 | `in:2` (`self:5`) | `out:0` (`c:0`) | `-2.6038` |
| 2 | `in:5` (`up:5`) | `out:1` (`c:1`) | `4.4865` |

#### Task `b2862040` — `FAIL` (`colors=[1, 8, 9]`, `nca_steps=28`, `solved_gen=-1`, `seconds=255.08`, `seed=42`)

- **Honest failure recorded** (`0H / 9C`, did not generalize). Raw genome retained in [`arc_hard_t4.json`](arc_hard_t4.json).

---

## 6. Experiment 4 — Official ARC-AGI-3 `ls20-9607627b`

- **Scripts**: [`arc3_arena/arc3_nca_brain.py`](arc3_arena/arc3_nca_brain.py), [`arc3_arena/evolve_arc3_ls20.py`](arc3_arena/evolve_arc3_ls20.py), [`arc3_arena/train_test_ls20_cold.py`](arc3_arena/train_test_ls20_cold.py)
- **Rules & Constraints**: 100% black-box (`arc_agi.Arcade().make("ls20")`), zero reading of `environment_files/*/*.py`, **`¥0.00` DeepSeek API cost**, local CPU (`~12–15 s` per 7-level run).
- **Official Human Baseline**: `[22, 123, 73, 84, 96, 192, 186]` = **`776` steps**

### 6.1 Exact Evolved 8-Synapse Plastic Policy Genomes (`DeathDrivePolicyGenome`)
Every champion genome controls the 8 continuous plastic exploration/timing synapses layered on top of `InstinctMemoryBank`.

| Champion Run | Steps | Resets | Level Splits (`Lv1..Lv7`) | Official Scorecard ID | `w_unknown_gadget` | `w_energy_urgency` | `w_step_cost` | `w_key_sim` | `energy_panic_ratio` | `orbit_obs_steps` | `portal_probe_bias` | `revisit_decay` |
|---|---:|---:|---|---|---|---|---|---|---|---|---|---|

| **③ Bone-Etched Retrain Champion** ([`ls20_nca_report.json`](arc3_arena/ls20_nca_report.json)) | `580` | `0` | `[13, 45, 49, 64, 172, 114, 119]` | `5de0d50a-e32c-467a-8d0e-38a496613f9a` | `2.0000` | `2.0000` | `0.0800` | `1.2000` | `0.1500` | `19.0` | `1.0000` | `0.9000` |
| ③ Retrain Baseline (`pop=5,gens=3`, [`ls20_pinca_7of7_evo_report.json`](arc3_arena/ls20_pinca_7of7_evo_report.json)) | `632` | `0` | `[13, 45, 49, 64, 172, 114, 171]` | `5de0d50a-e32c-467a-8d0e-38a496613f9a` | `2.0000` | `2.0000` | `0.0800` | `1.2000` | `0.3300` | `16.0` | `1.0000` | `0.9000` |
| **② Strict `0`-Prior `Train(1-4)→Test(5-7)`** ([`ls20_traintest_summary.json`](arc3_arena/ls20_traintest_summary.json)) | `608` | `1` | `[13, 45, 49, 64, 106, 114, 69]` | `f3eedd94-5321-42f9-b737-86c110058977` | `3.1409` | `3.3642` | `0.1849` | `1.9810` | `0.2173` | `20.0` | `1.0410` | `1.4296` |
| **① Pure `0`-Prior Single-Run GIF** ([`ls20_cold_deathlearn_report.json`](arc3_arena/ls20_cold_deathlearn_report.json)) | `704` | `1` | `[13, 97, 49, 89, 106, 133, 69]` | `96a56099-25c1-4d8e-bdb7-cd1f9c517f1c` | `2.0000` | `2.0000` | `0.0800` | `1.2000` | `0.2200` | `18.0` | `1.0000` | `0.9000` |

*(Note: The pure `0`-prior single-run benchmark scored **`685` steps** on official scorecard `a4faed8a-43d1-43ea-9fe2-f935cc129a2d` with splits `[13, 97, 49, 89, 106, 114, 69]`; the recorded GIF run `96a56099-25c1-4d8e-bdb7-cd1f9c517f1c` took `704` steps.)*

### 6.2 `DeathDrivePolicyGenome` Exact Mutation Operator & Fitness
- **Mutation (`arc3_arena/arc3_nca_brain.py`)**:
  - `energy_panic_ratio`: `clip(v + N(0, scale * 0.4), 0.15, 0.75)`
  - `orbit_obs_steps`: `clip(round(v + N(0, scale * 8.0)), 6.0, 20.0)`
  - `revisit_decay`: `clip(v + N(0, scale * 0.5), 0.2, 2.5)`
  - All other 5 synapses: `clip(v + N(0, scale), 0.01, 5.0)`
- **Bone-Etched Retrain Evolution (`evolve_arc3_ls20.py`, `pop=5, gens=3, seed=20261227, budget=820`)**:
  - Fitness: `levels_completed * 10000 - total_steps - resets * 300 + len(useful_rules) * 300 + frozen_locked * 10`
  - Elitism: top `2` kept unchanged; remaining `3` mutated from elites.
  - Slot-corruption fault-tolerance test: **`37 / 37` (`100.0%`)** frozen redundant laws recovered identically via majority-vote readout after corrupting slot `0`.
- **Strict `Train(Lv1–4) → Unseen Test(Lv5–7)` (`train_test_ls20_cold.py`, `pop=4, gens=2, seed=20261227`)**:
  - Train split uses `stop_after_level=4` with **completely empty** priors & memory bank; fitness `levels*10000 - steps - resets*300 + len(useful)*400`; `scale=0.22`.
  - Champion's own self-discovered rules from `Lv1–4` (`ls20_train_self_priors.json`, `ls20_train_self_memory.json`) are frozen and tested zero-shot on unseen `Lv5–7` (**`289` steps** vs human **`474`**!).

### 6.3 `InstinctMemoryBank` 3-Tier Weighting & Redundancy
| Tier | Weight | Redundant Slots | Frozen? | Final Retrained Count (`ls20_instinct_memory.json`) |
|---|---:|---:|---|---|
| `BONE_INSTINCT` | **`10.0`** | **`5`** | Permanently `True` | `6` *(grows to `8` on pure `0`-prior death-learning!)* |
| `CONSOLIDATED_LAW` | **`6.0`** | **`3`** | Auto-frozen on confirm ≥ 2 / level clear | `39` |
| `PLASTIC_SYNAPSE` | **`1.0`** (`0.5~2.5`) | `1` | `False` (evolvable) | `8` |
| **Total Capacity** | — | **`155` slots** | **`45` frozen locks** | **`53` laws (`2,480` effective parameter dims)** |

Complete serialized artifacts in the repo:
- Self-discovered causal physics rules: [`arc3_arena/ls20_physics_priors.json`](arc3_arena/ls20_physics_priors.json) (`rot90_cw`, `+84px` refill, 4-color cycle `{12→9→14→8→12}`, `13` shape edges)
- Complete 155-slot bone-etched memory bank: [`arc3_arena/ls20_instinct_memory.json`](arc3_arena/ls20_instinct_memory.json)
- Pure `0`-prior death-learning snapshot: [`arc3_arena/ls20_cold_deathlearn_priors.json`](arc3_arena/ls20_cold_deathlearn_priors.json) & [`arc3_arena/ls20_cold_deathlearn_instinct.json`](arc3_arena/ls20_cold_deathlearn_instinct.json)

### 6.4 `EpisodicDeathBuffer` ("Learn From Death")
Stores the last **`16` steps** before every life loss or reset, diagnoses the root cause (`LIFE_LOST_ENERGY`, wall/portal trap loop), **heals falsely `INERT`-labeled `color 11` refill batteries**, and promotes repeated lethal trap portals directly into frozen `BONE_INSTINCT` memory. Together with **Law #14 (`Locked-Door ≠ Wall`)** (preventing a locked goal box bumped with the wrong key from being blacklisted in `blocked_edges`), this flipped pure `0`-prior from stuck `6/7` into **`7/7 WIN` (`685` steps)**.

---

## 7. End-to-End Reproduction Commands

```bash
git clone https://github.com/james130012/wolfram-conway-evolving-cellular-automaton.git
cd wolfram-conway-evolving-cellular-automaton
python3 -m pip install -r requirements.txt

# 1. Reproduce v2.1 4-block sorting champion (Tesla T4 ~6 min for 3-seed tournament)
python3 evolve_jepa_v2.py --device auto --pop 2048 --gens 260 --seeds 42,137,2026 --out champion_t4.json

# 2. Reproduce v4.1 scaffold-free dual attention brain (Tesla T4 ~6 min)
python3 evolve_jepa_attn.py --device auto --pop 2048 --gens 680 --out champion_attn_t4.json

# 3. Reproduce zero-shot 3D 4-DOF robotic arm benchmark using the 45-float v2.1 genome
python3 sim_arm_3d.py

# 4. Reproduce ARC-AGI-1 Growing NCA v1 (Tesla T4 ~41s batch) & v2
python3 evolve_arc_nca.py --device auto   --tasks "25ff71a9:1,a79310a0:1,0ca9ddb6:1,00d62c1b:22,42a50994:1,b1948b0a:1,d511f180:1,0d3d703e:1"   --pop 2048 --gens 550 --out arc_nca_t4.json
python3 evolve_arc_nca_v2.py --device auto --out arc_hard_t4.json

# 5. Reproduce ARC-AGI-3 ls20 (requires `arc-agi` & `arcengine` installed; black-box only!)
cd arc3_arena
python3 -u evolve_arc3_ls20.py        # Fault-tolerance check (37/37) + 3x5 bone-etched retrain (580 steps)
python3 -u train_test_ls20_cold.py    # Strict 0-prior Train(Lv1-4) -> Unseen Test(Lv5-7) (608 / 685 steps)
```

---

## 8. Zero-Dependency Minimal Inference Verification (Python)

Paste this snippet anywhere inside the repo to execute the **exact `4`-synapse `00d62c1b` Growing NCA** or the **`45`-float `v2.1` controller** using **pure Python standard library** (zero PyTorch required!):

```python
import json, math

# --- A) Verify the 4-synapse ARC-AGI-1 `00d62c1b` enclosed-hole flood-fill ---
def run_00d62c1b(grid, steps=22):
    H, W = len(grid), len(grid[0])
    sig = [[0.0] * W for _ in range(H)]
    for _ in range(steps):
        nsig = [[0.0] * W for _ in range(H)]
        for r in range(H):
            for c in range(W):
                is_wall = 1.0 if grid[r][c] == 3 else 0.0
                nbrs = [sig[r+dr][c+dc] if (0 <= r+dr < H and 0 <= c+dc < W) else 1.0
                        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1))]
                s_max = max(nbrs)
                d_sig = math.tanh(-0.3677 + (-2.2666) * is_wall + 2.1133 * s_max)
                nsig[r][c] = max(0.0, min(1.0, sig[r][c] + 0.5 * d_sig))
        sig = nsig
    out = []
    for r in range(H):
        row = []
        for c in range(W):
            is_wall = 1.0 if grid[r][c] == 3 else 0.0
            l0 = -0.9922 + 3.0333 * sig[r][c]     # color 0 (black background)
            l3 = -0.0176 + 1.1462 * is_wall       # color 3 (green wall)
            l4 =  0.3977                          # color 4 (yellow enclosed interior!)
            row.append([0, 3, 4][max(range(3), key=lambda i: (l0, l3, l4)[i])])
        out.append(row)
    return out

# Run directly on official blind test grid:
task = json.loads(open("arc_tasks/00d62c1b.json").read())
for i, pair in enumerate(task["test"]):
    assert run_00d62c1b(pair["input"]) == pair["output"], f"Mismatch on test {i}"
print("PASS: 4-synapse pure-Python NCA matched official ARC-AGI-1 00d62c1b blind test 100.0%!")

# --- B) Pure-Python forward step for the 45-float v2.1 champion (`champion_t4.json`) ---
g = json.loads(open("champion_t4.json").read())["champion"]
def step_v2(x, h_prev):
    H, O = g["num_hidden"], g["out_dim"]
    h_acc, o_acc = list(g["b_h"]), list(g["b_o"])
    def val(tok):
        k, i = tok.split(":"); i = int(i)
        return x[i] if k == "in" else h_prev[i]
    for c in g["conns"]:
        if c["dst"].startswith("h:"):
            h_acc[int(c["dst"].split(":")[1])] += c["w"] * val(c["src"])
    h_new = [math.tanh(v) for v in h_acc]
    for c in g["conns"]:
        if c["dst"].startswith("out:"):
            sk, si = c["src"].split(":"); si = int(si)
            sv = x[si] if sk == "in" else h_new[si]
            o_acc[int(c["dst"].split(":")[1])] += c["w"] * sv
    return [math.tanh(v) for v in o_acc], h_new

y, h = step_v2([0.3, -0.1, 0.0, 0.0, -1.0, -1.0, -1.0, 0.5, 1.0, 0.2, 1.0], [0.0] * g["num_hidden"])
print("v2.1 sample action [vx, vy, grip]:", [round(v, 4) for v in y])
```
