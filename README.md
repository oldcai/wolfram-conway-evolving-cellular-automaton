# Death-Drive JEPA: Self-Organizing Growing Neural Networks from Zero

> **Zero backpropagation. Zero gradient descent. Zero initial weights.**  
> Every neural network in this repository starts at **Generation 0 with `0` hidden neurons, `0` synapses, and `0` weights** — and grows only what it needs to survive under thermodynamic entropy dissipation (**the Death Drive**) and metabolic brain tax.

**中文简介**：不走反向传播/梯度下降，也不走“先建过饱和大模型再剪枝压缩”的老路。第 0 代严格从 **`0` 隐藏神经元、`0` 条突触、`0` 权重** 的空白胚芽起步，在**热力学熵增掉血（死亡驱力）+ 脑代谢税**的自然选择压力下，按需生长出极简、透明、可解剖、能泛化的稀疏循环神经网络（Sparse RNN）与神经细胞自动机（Growing NCA）。

---

## Highlights & Verified Results

| Experiment | Hardware & Scale | Evolved Brain Size | Verified Blind-Test Result |
|-----------|------------------|--------------------|----------------------------|
| **JEPA v2.1** (focus-guided) | Colab Tesla T4 · `2048×260×3` (377s) | **`9H / 33C`** (`45` floats!) | 100 eps: **`100.0%`** clean / **`100.0%`** single-kick / **`100.0%`** double-kick (`98.03%` order) |
| **3D 4-DOF Robotic Arm** (zero-shot) | Unmodified `45`-float v2.1 genome + IK/PD/gravity/collision | **`9H / 33C`** (`45` floats!) | 50 eps: **`100.0%`** clean / **`94.0%`** kick+noise / **`88.0%`** double-kick+1% slip+noise |
| **JEPA v4.1** (no `argmax`, emergent attention) | Colab Tesla T4 · `2048×680` | `Attn 6H/22C + Motor 10H/37C` (`79` floats) | **`100.0%` grasp selectivity** / `66.0%` clean / **`82.0%`** kick-1 / **`84.0%`** kick-2 / **zero-shot `6L=46%`, `8L=41%`** |
| **ARC-AGI Growing NCA** (official `fchollet/ARC-AGI`) | Colab Tesla T4 (`41s` batch) + local CPU | **`0H/1C ~ 2H/8C`** | **`7 / 8` TRUE PASS (`100.0%` exact pixel match)** — `00d62c1b` `20×20` closed-hole flood-fill solved with just **`4` synapses (`400/400`)**! |

*(Full honest audit including failed task `42a50994` with unseen test color `3` (`194/238 = 81.5%`) and evaluation bug postmortem is documented in [`CASEBOOK.md`](CASEBOOK.md).)*

---

## Visual Demos

### 1. Emergent Self-Organized Attention & Patrol Radar (Zero `argmax`, Zero-Shot 6-Block Transfer)
A `79`-float dual-brain (`Attn 6H/22C + Motor 10H/37C`) learns to lock onto unaligned blocks, achieve **`100.0%` grasp selectivity**, patrol all aligned blocks in a loop to detect disturbances, recover from double kicks, and generalize **zero-shot to 6 blocks (`98.6%` order)**.

![Attention Radar Demo](attn_radar_demo.gif)

### 2. Official ARC-AGI Blind Test: `7 / 8` Exact Pixel Match (Featuring `4`-Synapse BFS Flood-Fill!)
![ARC-AGI Showcase](arc_agi_showcase.png)

| `00d62c1b` — `20×20` Closed-Hole Topology (**`0H / 4C`**, `400/400`) | `0ca9ddb6` — Diagonal/Cross Growth (**`2H / 8C`**, `81/81`) |
|:---:|:---:|
| ![00d62c1b BFS wave](arc_gif_00d62c1b.gif) | ![0ca9ddb6 growth](arc_gif_0ca9ddb6.gif) |

**What `00d62c1b` discovered on its own (zero BFS code, zero gradients):**
- `s_max -> d_sig (+2.113)` — propagate chemical wave from neighbors
- `self:3 -> d_sig (-2.267)` — green wall `3` blocks wave propagation
- `self:3 -> c:3 (+1.146)` — keep green walls green
- `sig -> c:0 (+3.033)` — flooded exterior stays black `0`; unreachable enclosed holes (`sig = 0`) default to yellow `4` via bias `b_o(4) = +0.40`

### 3. Zero-Shot Deployment into a 3D 4-DOF Robotic Arm (`45` Floats, Unmodified)
![3D Arm Demo](arm_sim_demo.gif)

### 4. Brain Anatomy — True Sparse Grown Topologies
| v2.1 Champion (`9H / 33C`, `45` floats) | v4.1 Dual Attention Brain (`Attn + Motor`, `79` floats) |
|:---:|:---:|
| ![Brain Anatomy](jepa_brain_anatomy.png) | ![Attention Brain Anatomy](jepa_attn_anatomy.png) |

---

## Quick Start

```bash
git clone https://github.com/james130012/death-drive-jepa.git
cd death-drive-jepa
pip install -r requirements.txt

# 1. Evolve the focus-guided JEPA controller from 0H/0C
python3 evolve_jepa_v2.py --device auto --pop 2048 --gens 260 --seeds 42,137,2026 --out champion_t4.json

# 2. Evolve the scaffold-free self-organized attention dual brain (Attn + Motor)
python3 evolve_jepa_attn.py --device auto --pop 2048 --gens 320 --seeds 42,137,2026 --out champion_attn_t4.json

# 3. Zero-shot 3D 4-DOF robotic arm physics simulation & GIF
python3 sim_arm_3d.py

# 4. Evolve Growing Neural Cellular Automata on official ARC-AGI training tasks
python3 evolve_arc_nca.py --device auto --tasks "25ff71a9:1,a79310a0:1,0ca9ddb6:1,00d62c1b:22,b1948b0a:1,d511f180:1,0d3d703e:1" --pop 2048 --gens 550
```

### Interactive Web Visualizer (Zero Backend Required)
Open [`index.html`](index.html) directly in any browser (desktop or mobile) to:
- Drag `J`, `E`, `P`, `A` blocks yourself and watch the evolved brain recover in real time
- Lesion `25%` of synapses randomly and observe robustness
- Scrub the growth timeline from Generation `0` (`0H / 0C`) to Generation `259` (`9H / 33C`)
- Run live evolution from scratch right inside your browser

Open [`arc_gallery.html`](arc_gallery.html) to view the animated ARC-AGI NCA gallery.

You can also run the GPU experiments on Google Colab free T4 using [`Death_Drive_JEPA_Colab.ipynb`](Death_Drive_JEPA_Colab.ipynb).

---

## Repository Map

| File | Description |
|------|-------------|
| `evolve_jepa.py` / `evolve_jepa_v2.py` | Tensor-masked parallel neuroevolution engines (v2.1 runs `8,192` worlds/gen at `~400ms` on T4) |
| `evolve_jepa_raw.py` | v3 flat 24D baseline experiment (documents the "lazy zombie" trap in `CASE-06`) |
| `evolve_jepa_attn.py` | v4 scaffold-free self-organized entity attention + recurrent motor brain |
| `evolve_arc_nca.py` | Growing Neural Cellular Automata solver for ARC-AGI JSON tasks |
| `sim_arm_3d.py` | 3D 4-DOF robotic arm zero-shot transfer benchmark (IK, PD inertia, gravity, collisions, noise) |
| `visualize_brain.py` / `visualize_attn.py` | High-resolution topology, weight matrix, and attention-switch visualizers |
| `render_attn_gif.py` / `render_arc_gifs.py` / `render_arc_showcase.py` | Reproducible GIF & poster renderers |
| `index.html` / `arc_gallery.html` | Self-contained interactive demo & ARC-AGI animated gallery |
| `CASEBOOK.md` | Full experiment log, verified metrics, failures & postmortems (`CASE-01` – `CASE-10`) |
| `arc_tasks/` | Curated official `fchollet/ARC-AGI` JSON tasks used for testing |

---

## Honest Scope & Limitations

- These evolved controllers are **minimalist motor/local-rule brains** (`41–79` floats), **not** large language models or general-purpose vision encoders.
- The `7 / 8` ARC-AGI tasks solved here are **local / wave-propagation / color-mapping / single-step gravity** core-prior puzzles where Growing NCAs excel. Harder abstract ARC tasks (multi-object counting, compositional program synthesis, unseen-color generalization like `42a50994`) require additional mechanisms (e.g., color-equivariant features, richer chemical memory, or hybrid search).
- All evaluations strictly use Python native `pred == target` exact grid matching, with `test` grids completely hidden during evolution.

## Citation & License

Released under the [MIT License](LICENSE). Official ARC-AGI task JSON files in `arc_tasks/` originate from [`fchollet/ARC-AGI`](https://github.com/fchollet/ARC-AGI).
