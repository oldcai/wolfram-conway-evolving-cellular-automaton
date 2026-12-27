#!/usr/bin/env python3
"""
Death-Drive Growing Neural Cellular Automata (ARC-AGI 官方真题求解器)

严格遵守通用与诚实原则:
1. 从零生长: 每个细胞共享一颗第 0 代 0H / 0C / 0权重 的稀疏神经细胞核 (CellBrain)。
2. 零梯度下降: 无反向传播、无 loss 求导，纯靠 "答错像素 = 死亡压力 + 脑代谢税" 淘汰。
3. 零偷看测试集: 进化筛选只看官方 JSON 里的 train 示范对；达标后再盲考 test 网格，
   要求 **逐像素 100.0% 完全一致 (Exact Match)** 才算 PASS!
4. 通用局域神经细胞核 (同一套算法通解多类 ARC 核心先验):
   - 空间邻域: 每个细胞感知自身 + 4正交邻居 + 4斜对角邻居 (含边界外标记 + 可生长多步化学波信使 s)。
   - 支持几何平移/重力 (25ff71a9)、局部十字/对角扩散生长 (0ca9ddb6)、
     20x20 封闭洞拓扑波传播 (00d62c1b)、颜色映射 (0d3d703e)、逻辑叠加 (0520fde7)、去噪 (42a50994) 等。
5. 产出:
   - 每道题的进化日志、真实最小突触数、train/test 逐像素准确率与 Exact Match 判定
   - 供渲染对比图/动画 GIF 的 JSON 存档
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

MAX_H = 12


def build_task_features(
    inp: torch.Tensor,
    colors: List[int],
    sig: torch.Tensor,
    cell_state: torch.Tensor,
) -> torch.Tensor:
    """
    为单个网格的所有像素构建纯局域感知张量 [H, W, F]。
    注意: 当多步演化时，sig [H, W] 是细胞释放并扩散的连续化学信使 (0=边界外部, 自己进化传播规律!)。
    为保证通用且稀疏易长，特征全部来自 3x3 摩尔邻域:
      - 自身各颜色 one-hot (C)
      - 4 正交邻居各颜色存在性 (up/down/left/right, 每个 C 维)
      - 4 斜对角邻居各颜色存在性汇总 (C)
      - 边界外标记 (4 邻域是否越界, 1)
      - 自身化学信号 sig (1) + 4 邻域 max(sig) (1) + 4 邻域 mean(sig) (1)
      - 常量 bias (1)
    当网格尺寸或任务很简单时，自动用极小脑生长出所需的极少量突触!
    """
    H, W = inp.shape
    dev = inp.device
    C = len(colors)

    # [C, H, W]
    oh = torch.stack([(inp == c).float() for c in colors], dim=0)
    # padding: 用 -1 表示网格外，one-hot 全 0
    oh_pad = F.pad(oh, (1, 1, 1, 1), mode="constant", value=0.0)
    up = oh_pad[:, 0:H, 1:W+1]
    down = oh_pad[:, 2:H+2, 1:W+1]
    left = oh_pad[:, 1:H+1, 0:W]
    right = oh_pad[:, 1:H+1, 2:W+2]
    ul = oh_pad[:, 0:H, 0:W]
    ur = oh_pad[:, 0:H, 2:W+2]
    dl = oh_pad[:, 2:H+2, 0:W]
    dr = oh_pad[:, 2:H+2, 2:W+2]
    diag = torch.clamp(ul + ur + dl + dr, 0.0, 1.0)
    orth_sum = torch.clamp(up + down + left + right, 0.0, 1.0)

    # 边界外指示
    border_mask = torch.zeros(1, H, W, device=dev)
    border_mask[:, 0, :] = 1.0
    border_mask[:, -1, :] = 1.0
    border_mask[:, :, 0] = 1.0
    border_mask[:, :, -1] = 1.0

    # 化学波信使 sig: 网格外恒为 1.0 (作为“外部空间”的自然物理源，不告诉细胞哪个是洞!)
    sig_pad = F.pad(sig.unsqueeze(0), (1, 1, 1, 1), mode="constant", value=1.0)
    s_u = sig_pad[:, 0:H, 1:W+1]
    s_d = sig_pad[:, 2:H+2, 1:W+1]
    s_l = sig_pad[:, 1:H+1, 0:W]
    s_r = sig_pad[:, 1:H+1, 2:W+2]
    s_max = torch.maximum(torch.maximum(s_u, s_d), torch.maximum(s_l, s_r))
    s_mean = (s_u + s_d + s_l + s_r) * 0.25

    ones = torch.ones(1, H, W, device=dev)
    feats = torch.cat(
        [
            oh, up, down, left, right, diag, orth_sum,
            border_mask, sig.unsqueeze(0), s_max, s_mean, ones,
        ],
        dim=0,
    )  # [7*C + 5, H, W]
    return feats.permute(1, 2, 0)  # [H, W, F]


def feature_names(colors: List[int]) -> List[str]:
    names = []
    for tag in ("self", "up", "dn", "lt", "rt", "diag", "orth"):
        for c in colors:
            names.append(f"{tag}:{c}")
    names.extend(["border", "sig", "s_max", "s_mean", "bias"])
    return names


class CellBrainPop:
    """稀疏自生长神经细胞核种群 (所有像素共享同一颗脑，严格从 0H / 0C / 0权重起步)。"""

    def __init__(self, pop: int, in_dim: int, out_dim: int, max_h: int, device: torch.device):
        self.P = pop
        self.in_dim = in_dim
        self.out_dim = out_dim  # C (输出颜色 logits) + 1 (化学信号 Δsig)
        self.max_h = max_h
        self.device = device

        self.node_mask = torch.zeros(pop, max_h, dtype=torch.bool, device=device)
        self.m_io = torch.zeros(pop, out_dim, in_dim, dtype=torch.bool, device=device)
        self.w_io = torch.zeros(pop, out_dim, in_dim, dtype=torch.float32, device=device)
        self.m_ih = torch.zeros(pop, max_h, in_dim, dtype=torch.bool, device=device)
        self.w_ih = torch.zeros(pop, max_h, in_dim, dtype=torch.float32, device=device)
        self.m_ho = torch.zeros(pop, out_dim, max_h, dtype=torch.bool, device=device)
        self.w_ho = torch.zeros(pop, out_dim, max_h, dtype=torch.float32, device=device)
        self.b_h = torch.zeros(pop, max_h, dtype=torch.float32, device=device)
        self.b_o = torch.zeros(pop, out_dim, dtype=torch.float32, device=device)

    def copy_from(self, idx: torch.Tensor) -> None:
        self.node_mask = self.node_mask[idx].clone()
        self.m_io = self.m_io[idx].clone(); self.w_io = self.w_io[idx].clone()
        self.m_ih = self.m_ih[idx].clone(); self.w_ih = self.w_ih[idx].clone()
        self.m_ho = self.m_ho[idx].clone(); self.w_ho = self.w_ho[idx].clone()
        self.b_h = self.b_h[idx].clone(); self.b_o = self.b_o[idx].clone()

    def counts(self) -> Tuple[torch.Tensor, torch.Tensor]:
        nh = self.node_mask.sum(dim=1)
        nc = self.m_io.sum(dim=(1, 2)) + self.m_ih.sum(dim=(1, 2)) + self.m_ho.sum(dim=(1, 2))
        return nh, nc

    def forward_cells(self, x: torch.Tensor) -> torch.Tensor:
        """x: [P, N_cells, in_dim] -> [P, N_cells, out_dim]"""
        nm = self.node_mask.float().unsqueeze(1)
        w_io = (self.w_io * self.m_io).transpose(1, 2)
        w_ih = (self.w_ih * self.m_ih).transpose(1, 2)
        w_ho = (self.w_ho * self.m_ho).transpose(1, 2)
        h = torch.tanh(torch.bmm(x, w_ih) + self.b_h.unsqueeze(1) * nm) * nm
        y = torch.bmm(x, w_io) + torch.bmm(h, w_ho) + self.b_o.unsqueeze(1)
        return y

    def mutate(self, elite_mask: torch.Tensor, gen: int) -> None:
        dev = self.device
        idx_pool = torch.nonzero(~elite_mask, as_tuple=False).squeeze(-1)
        if idx_pool.numel() == 0:
            return
        M = idx_pool.numel()
        boost = 1.6 if gen < 30 else 1.0

        # 权重漂移 (带微弱退火 + 符号重置)
        do_w = torch.rand(M, device=dev) < 0.85
        if do_w.any():
            wi = idx_pool[do_w]
            scale = 0.75 if gen < 80 else 0.40
            for w, m in ((self.w_io, self.m_io), (self.w_ih, self.m_ih), (self.w_ho, self.m_ho)):
                upd = (torch.rand_like(w[wi]) < 0.35) & m[wi]
                w[wi] = torch.clamp(w[wi] + torch.randn_like(w[wi]) * scale * upd.float(), -12.0, 12.0)
                reset = (torch.rand_like(w[wi]) < 0.04) & m[wi]
                if reset.any():
                    w[wi] = torch.where(reset, torch.rand_like(w[wi]) * 10.0 - 5.0, w[wi])

        do_b = torch.rand(M, device=dev) < 0.50
        if do_b.any():
            bi = idx_pool[do_b]
            bh_u = (torch.rand_like(self.b_h[bi]) < 0.35) & self.node_mask[bi]
            self.b_h[bi] = torch.clamp(self.b_h[bi] + torch.randn_like(self.b_h[bi]) * 0.45 * bh_u.float(), -8.0, 8.0)
            bo_u = torch.rand_like(self.b_o[bi]) < 0.45
            self.b_o[bi] = torch.clamp(self.b_o[bi] + torch.randn_like(self.b_o[bi]) * 0.45 * bo_u.float(), -8.0, 8.0)

        # 新增 1~2 条突触
        for p_c in (min(0.92, 0.58 * boost), 0.32):
            do_c = torch.rand(M, device=dev) < p_c
            if not do_c.any():
                continue
            ci = idx_pool[do_c]
            k = ci.numel()
            has_h = self.node_mask[ci].any(dim=1)
            ct = torch.where(has_h, torch.randint(0, 3, (k,), device=dev), torch.zeros(k, dtype=torch.long, device=dev))
            nw = torch.clamp(torch.randn(k, device=dev) * 2.5, -8.0, 8.0)
            s = ct == 0
            if s.any():
                ii = ci[s]; o = torch.randint(0, self.out_dim, (ii.numel(),), device=dev); inp = torch.randint(0, self.in_dim, (ii.numel(),), device=dev)
                can = ~self.m_io[ii, o, inp]
                if can.any(): self.m_io[ii[can], o[can], inp[can]] = True; self.w_io[ii[can], o[can], inp[can]] = nw[s][can]
            s = ct == 1
            if s.any():
                ii = ci[s]; hp = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1); inp = torch.randint(0, self.in_dim, (ii.numel(),), device=dev)
                can = ~self.m_ih[ii, hp, inp]
                if can.any(): self.m_ih[ii[can], hp[can], inp[can]] = True; self.w_ih[ii[can], hp[can], inp[can]] = nw[s][can]
            s = ct == 2
            if s.any():
                ii = ci[s]; hs = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1); o = torch.randint(0, self.out_dim, (ii.numel(),), device=dev)
                can = ~self.m_ho[ii, o, hs]
                if can.any(): self.m_ho[ii[can], o[can], hs[can]] = True; self.w_ho[ii[can], o[can], hs[can]] = nw[s][can]

        # 裂变生长新隐藏神经元
        do_n = torch.rand(M, device=dev) < min(0.35, 0.16 * boost)
        if do_n.any():
            ni = idx_pool[do_n]
            free = ~self.node_mask[ni]
            ni = ni[free.any(dim=1)]
            if ni.numel() > 0:
                hn = torch.argmax((~self.node_mask[ni]).int(), dim=1)
                k = ni.numel()
                i1 = torch.randint(0, self.in_dim, (k,), device=dev)
                i2 = torch.randint(0, self.in_dim, (k,), device=dev)
                o = torch.randint(0, self.out_dim, (k,), device=dev)
                self.node_mask[ni, hn] = True
                self.b_h[ni, hn] = torch.randn(k, device=dev) * 0.5
                self.m_ih[ni, hn, i1] = True; self.w_ih[ni, hn, i1] = torch.clamp(torch.randn(k, device=dev) * 2.2, -7.0, 7.0)
                self.m_ih[ni, hn, i2] = True; self.w_ih[ni, hn, i2] = torch.clamp(torch.randn(k, device=dev) * 2.2, -7.0, 7.0)
                self.m_ho[ni, o, hn] = True; self.w_ho[ni, o, hn] = torch.clamp(torch.randn(k, device=dev) * 2.2, -7.0, 7.0)

        # 凋亡剪枝
        do_p = torch.rand(M, device=dev) < 0.30
        if do_p.any():
            pi = idx_pool[do_p]
            for w, m in ((self.w_io, self.m_io), (self.w_ih, self.m_ih), (self.w_ho, self.m_ho)):
                drop = m[pi] & (torch.rand_like(w[pi]) < 0.05)
                if drop.any():
                    ms = m[pi]; ws = w[pi]
                    ms[drop] = False; ws[drop] = 0.0
                    m[pi] = ms; w[pi] = ws

    def export_one(self, idx: int, in_names: List[str], out_names: List[str]) -> Dict:
        i = int(idx)
        active_h = torch.nonzero(self.node_mask[i], as_tuple=False).squeeze(-1).cpu().tolist()
        hmap = {old: new for new, old in enumerate(active_h)}
        conns = []
        for o, inp in torch.nonzero(self.m_io[i], as_tuple=False).cpu().tolist():
            conns.append({"src": f"in:{inp}", "dst": f"out:{o}", "w": round(float(self.w_io[i, o, inp]), 4)})
        for h, inp in torch.nonzero(self.m_ih[i], as_tuple=False).cpu().tolist():
            if h in hmap: conns.append({"src": f"in:{inp}", "dst": f"h:{hmap[h]}", "w": round(float(self.w_ih[i, h, inp]), 4)})
        for o, hs in torch.nonzero(self.m_ho[i], as_tuple=False).cpu().tolist():
            if hs in hmap: conns.append({"src": f"h:{hmap[hs]}", "dst": f"out:{o}", "w": round(float(self.w_ho[i, o, hs]), 4)})
        return {
            "in_dim": self.in_dim, "out_dim": self.out_dim,
            "in_names": in_names, "out_names": out_names,
            "num_hidden": len(active_h), "num_conns": len(conns),
            "b_h": [round(float(self.b_h[i, h]), 4) for h in active_h],
            "b_o": [round(float(self.b_o[i, o]), 4) for o in range(self.out_dim)],
            "conns": conns,
        }


def eval_pop_on_pairs(
    pop: CellBrainPop,
    pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    colors: List[int],
    nca_steps: int,
    c_conn: float,
    c_node: float,
    only_idx: int | None = None,
) -> Dict:
    """并行在全部网格示范对上运行 T 步神经细胞自动机演化。"""
    dev = pop.device
    P = pop.P
    C = len(colors)
    c2i = {c: i for i, c in enumerate(colors)}
    nh, nc = pop.counts()

    total_correct = torch.zeros(P, device=dev)
    total_pixels = 0
    total_fg_correct = torch.zeros(P, device=dev)
    total_fg_pixels = 0
    total_changed_correct = torch.zeros(P, device=dev)
    total_changed_pixels = 0
    exact_solved = torch.zeros(P, device=dev)
    preds_out = []

    for inp, tgt in pairs:
        H, W = inp.shape
        N = H * W
        total_pixels += N
        tgt_idx = torch.full_like(tgt, -1)
        for c, ci in c2i.items():
            tgt_idx = torch.where(tgt == c, ci, tgt_idx)
        tgt_flat = tgt_idx.reshape(1, N)

        # 化学波信使 sig: 全部从 0 初始化! 网格外边界恒为 1.0 (纯自然物理边界，不标洞!)
        sig = torch.zeros(P, H, W, device=dev)
        # 静态输入特征只需计算一次: [1, N, 7*C + 2]
        oh = torch.stack([(inp == c).float() for c in colors], dim=0)
        oh_pad = F.pad(oh, (1, 1, 1, 1), mode="constant", value=0.0)
        up = oh_pad[:, 0:H, 1:W+1]; down = oh_pad[:, 2:H+2, 1:W+1]
        left = oh_pad[:, 1:H+1, 0:W]; right = oh_pad[:, 1:H+1, 2:W+2]
        diag = torch.clamp(oh_pad[:, 0:H, 0:W] + oh_pad[:, 0:H, 2:W+2] + oh_pad[:, 2:H+2, 0:W] + oh_pad[:, 2:H+2, 2:W+2], 0.0, 1.0)
        orth = torch.clamp(up + down + left + right, 0.0, 1.0)
        border = torch.zeros(1, H, W, device=dev)
        border[:, 0, :] = 1.0; border[:, -1, :] = 1.0; border[:, :, 0] = 1.0; border[:, :, -1] = 1.0
        ones = torch.ones(1, H, W, device=dev)
        static_f = torch.cat([oh, up, down, left, right, diag, orth, border, ones], dim=0).permute(1, 2, 0).reshape(1, N, -1)
        static_f_p = static_f.expand(P, N, -1)

        out_y = None
        for step_i in range(nca_steps):
            sp = F.pad(sig, (1, 1, 1, 1), mode="constant", value=1.0)
            s_u = sp[:, 0:H, 1:W+1]; s_d = sp[:, 2:H+2, 1:W+1]
            s_l = sp[:, 1:H+1, 0:W]; s_r = sp[:, 1:H+1, 2:W+2]
            s_max = torch.maximum(torch.maximum(s_u, s_d), torch.maximum(s_l, s_r))
            s_mean = (s_u + s_d + s_l + s_r) * 0.25
            dyn_f = torch.stack([sig, s_max, s_mean], dim=-1).reshape(P, N, 3)
            x = torch.cat([static_f_p, dyn_f], dim=-1)
            out_y = pop.forward_cells(x)
            # 更新连续化学波信使 sig ∈ [0, 1]
            if nca_steps > 1:
                delta_s = torch.tanh(out_y[:, :, C])
                sig = torch.clamp(sig + delta_s.reshape(P, H, W) * 0.5, 0.0, 1.0)

        logits = out_y[:, :, :C]
        pred_idx = torch.argmax(logits, dim=-1)  # [P, N]
        correct = (pred_idx == tgt_flat)
        total_correct += correct.float().sum(dim=1)
        exact_solved += correct.all(dim=1).float()

        # 重点加权 "必须改变的像素" 与 "非背景像素"，防止全填背景 0 躺平作弊!
        changed_mask = (tgt != inp).reshape(1, N)
        n_chg = int(changed_mask.sum().item())
        if n_chg > 0:
            total_changed_pixels += n_chg
            total_changed_correct += (correct & changed_mask).float().sum(dim=1)

        fg_mask = (tgt != 0).reshape(1, N)
        n_fg = int(fg_mask.sum().item())
        if n_fg > 0:
            total_fg_pixels += n_fg
            total_fg_correct += (correct & fg_mask).float().sum(dim=1)

        if only_idx is not None:
            pi = pred_idx[only_idx].reshape(H, W).cpu().tolist()
            pred_colors = [[colors[v] for v in row] for row in pi]
            preds_out.append({
                "input": inp.cpu().tolist(),
                "target": tgt.cpu().tolist(),
                "pred": pred_colors,
                "exact_match": bool(correct[only_idx].all().item()),
                "pixel_acc": round(float(correct[only_idx].float().mean().item()), 4),
            })

    px_acc = total_correct / max(1, total_pixels)
    chg_acc = total_changed_correct / max(1, total_changed_pixels) if total_changed_pixels > 0 else px_acc
    fg_acc = total_fg_correct / max(1, total_fg_pixels) if total_fg_pixels > 0 else px_acc
    ex_rate = exact_solved / len(pairs)

    # 死亡驱力适应度: 重罚答错像素 + 重罚改错变化位 (防全涂背景0躺平!) + 脑代谢税 (长越精炼越省电!)
    fitness = (
        1.5 * px_acc
        + 2.8 * chg_acc
        + 1.0 * fg_acc
        + 2.0 * ex_rate
        - c_conn * nc.float()
        - c_node * nh.float()
    )
    return {
        "fitness": fitness,
        "pixel_acc": px_acc,
        "changed_acc": chg_acc,
        "exact_rate": ex_rate,
        "nh": nh, "nc": nc,
        "preds": preds_out,
    }


def solve_task(task_path: Path, pop_size: int, max_gens: int, nca_steps: int, seed: int, device: torch.device) -> Dict:
    data = json.loads(task_path.read_text(encoding="utf-8"))
    tid = task_path.stem
    # 颜色集合仅从 train 示范对提取 (绝不偷看 test!)
    colors = sorted({v for p in data["train"] for row in (p["input"] + p["output"]) for v in row})
    # 确保 test 若含新颜色也不崩溃
    all_colors = sorted({v for p in (data["train"] + data["test"]) for row in (p["input"] + p["output"]) for v in row})
    if all_colors != colors:
        print(f"  [注意] {tid} test 含 train 未见颜色: {set(all_colors) - set(colors)} (严格只用 train 颜色表)")

    # 检查是否尺寸不变
    for p in data["train"] + data["test"]:
        if (len(p["input"]), len(p["input"][0])) != (len(p["output"]), len(p["output"][0])):
            return {"task_id": tid, "skipped": True, "reason": "shape_change"}

    train_pairs = [
        (torch.tensor(p["input"], dtype=torch.long, device=device), torch.tensor(p["output"], dtype=torch.long, device=device))
        for p in data["train"]
    ]
    test_pairs = [
        (torch.tensor(p["input"], dtype=torch.long, device=device), torch.tensor(p["output"], dtype=torch.long, device=device))
        for p in data["test"]
    ]

    in_dim = 7 * len(colors) + 5
    out_dim = len(colors) + 1
    in_names = [f"{t}:{c}" for t in ("self", "up", "dn", "lt", "rt", "diag", "orth") for c in colors] + ["border", "bias", "sig", "s_max", "s_mean"]
    out_names = [f"c:{c}" for c in colors] + ["d_sig"]

    torch.manual_seed(seed)
    pop = CellBrainPop(pop_size, in_dim, out_dim, MAX_H, device)
    # 死规则: 强脑代谢税迫使网络寻找最泛化、最简短的通用规则 (防过拟合 0d3d703e 等颜色映射题!)
    c_conn, c_node = 0.025, 0.06
    elite_k = max(6, int(pop_size * 0.06))
    pool_k = max(16, int(pop_size * 0.25))

    t0 = time.perf_counter()
    perfect_streak = 0
    solved_gen = -1
    bi = 0

    for gen in range(max_gens):
        m = eval_pop_on_pairs(pop, train_pairs, colors, nca_steps, c_conn, c_node)
        order_idx = torch.argsort(m["fitness"], descending=True)
        bi = int(order_idx[0])
        ex = float(m["exact_rate"][bi])
        pa = float(m["pixel_acc"][bi])
        ca = float(m["changed_acc"][bi])
        bh, bc = int(m["nh"][bi]), int(m["nc"][bi])

        if ex >= 1.0:
            perfect_streak += 1
            if solved_gen < 0:
                solved_gen = gen
            # train 全满分后再多进化 60 代做“极端脑代谢瘦身”，逼出真正抽象泛化的最小突触!
            if perfect_streak >= 60:
                break
        else:
            perfect_streak = 0

        if gen % 50 == 0 or gen == max_gens - 1:
            print(f"  [{tid}] Gen {gen:3d} | trainEx={ex*100:5.1f}% px={pa*100:5.1f}% chg={ca*100:5.1f}% | brain={bh}H/{bc}C | {time.perf_counter()-t0:4.1f}s", flush=True)

        if gen == max_gens - 1:
            break

        new_src = torch.empty(pop_size, dtype=torch.long, device=device)
        new_src[:elite_k] = order_idx[:elite_k]
        pool = order_idx[:pool_k]
        new_src[elite_k:] = pool[torch.randint(0, pool_k, (pop_size - elite_k,), device=device)]
        pop.copy_from(new_src)
        em = torch.zeros(pop_size, dtype=torch.bool, device=device); em[:elite_k] = True
        pop.mutate(em, gen)

    elapsed = time.perf_counter() - t0
    # 盲考官方 test 测试集 (进化期间从未见过!)
    tr_final = eval_pop_on_pairs(pop, train_pairs, colors, nca_steps, c_conn, c_node, only_idx=bi)
    te_final = eval_pop_on_pairs(pop, test_pairs, colors, nca_steps, c_conn, c_node, only_idx=bi)

    genome = pop.export_one(bi, in_names, out_names)
    tr_ex = float(tr_final["exact_rate"][bi])
    te_ex = float(te_final["exact_rate"][bi])
    te_px = float(te_final["pixel_acc"][bi])
    status = "PASS" if te_ex >= 1.0 else ("TRAIN_ONLY" if tr_ex >= 1.0 else "FAIL")

    print(
        f"==> [{tid}] {status:10s} | solved@Gen{solved_gen:3d} ({elapsed:4.1f}s) | "
        f"brain={genome['num_hidden']}H/{genome['num_conns']}C | "
        f"train={tr_ex*100:.0f}% | TEST_EXACT={te_ex*100:.0f}% (px={te_px*100:.1f}%)",
        flush=True,
    )
    return {
        "task_id": tid,
        "status": status,
        "colors": colors,
        "nca_steps": nca_steps,
        "solved_gen": solved_gen,
        "seconds": round(elapsed, 2),
        "train_exact": round(tr_ex, 4),
        "test_exact": round(te_ex, 4),
        "test_pixel_acc": round(te_px, 4),
        "brain": genome,
        "train_preds": tr_final["preds"],
        "test_preds": te_final["preds"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--tasks", default="25ff71a9:2,0ca9ddb6:1,00d62c1b:18,0520fde7:1,0d3d703e:1")
    p.add_argument("--pop", type=int, default=1024)
    p.add_argument("--gens", type=int, default=350)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="arc_nca_results.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    base = Path(__file__).resolve().parent
    task_dir = base / "arc_tasks"
    results = []
    for item in args.tasks.split(","):
        tid, steps_s = item.strip().split(":")
        print(f"\n--- 正在用死亡驱力生长神经细胞自动机攻克官方真题 {tid} (T={steps_s} 步演化) ---", flush=True)
        res = solve_task(task_dir / f"{tid}.json", args.pop, args.gens, int(steps_s), args.seed, device)
        results.append(res)

    passed = sum(1 for r in results if r.get("status") == "PASS")
    summary = {"device": str(device), "passed": passed, "total": len(results), "results": results}
    out_p = base / args.out
    out_p.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print(f"\n🎯 [ARC-AGI 官方真题盲考总结] PASS {passed} / {len(results)} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
