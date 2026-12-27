#!/usr/bin/env python3
"""
Death-Drive JEPA v3 — 无脚手架端到端全裸感知 (Scaffold-Free 24D Attention Emergence)

彻底拆掉两个人工脚手架:
1. 不再替网络计算 "最乱方块 focus"!
   直接把 J/E/P/A 全部 4 个方块的 (dx_k, dy_k, ex_k, ey_k, held_k) 与自身 (ax, ay, energy, bias)
   共 24 维原始状态一股脑裸喂给神经网络!
2. 抓取物理不再 "优先抓未归位方块"!
   纯物理规则: 空手且 grip > 0.15 时，抓取物理距离最近的任何方块 (哪怕它已经摆好了)!

网络必须从 0 隐藏神经元 / 0 突触 / 0 权重 的空白胚芽起步，在纯死亡驱力下自己进化出:
- 4 路多目标视觉注意力 (决定先追哪一块)
- 避开/跳过已对齐方块
- 抓 -> 运 -> 放 -> 自动切向下一块 的完整状态机
- 半途被踢乱任意块时，自己从 24 维裸感知里发现并回去纠错!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

LETTERS = ["J", "E", "P", "A"]
TARGET_SLOTS = torch.tensor(
    [
        [-0.48, 0.0],
        [-0.16, 0.0],
        [0.16, 0.0],
        [0.48, 0.0],
    ],
    dtype=torch.float32,
)

# 24 维全裸输入:
# [0:4]   = ax, ay, energy_norm, bias
# [4:9]   = J: (dx, dy, ex, ey, held)
# [9:14]  = E: (dx, dy, ex, ey, held)
# [14:19] = P: (dx, dy, ex, ey, held)
# [19:24] = A: (dx, dy, ex, ey, held)
IN_DIM = 24
IN_NAMES = ["ax", "ay", "energy", "bias"]
for _L in LETTERS:
    IN_NAMES.extend([f"dx_{_L}", f"dy_{_L}", f"ex_{_L}", f"ey_{_L}", f"h_{_L}"])

OUT_DIM = 3
OUT_NAMES = ["vx", "vy", "grip"]
MAX_H = 24

MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.095
WORLD_BOUND = 0.88


class RawPopulation:
    def __init__(self, pop_size: int, max_h: int, device: torch.device):
        self.pop_size = pop_size
        self.max_h = max_h
        self.device = device

        # 第 0 代严格 0 隐藏节点 / 0 条连接 / 0 权重
        self.node_mask = torch.zeros(pop_size, max_h, dtype=torch.bool, device=device)
        self.m_io = torch.zeros(pop_size, OUT_DIM, IN_DIM, dtype=torch.bool, device=device)
        self.w_io = torch.zeros(pop_size, OUT_DIM, IN_DIM, dtype=torch.float32, device=device)
        self.m_ih = torch.zeros(pop_size, max_h, IN_DIM, dtype=torch.bool, device=device)
        self.w_ih = torch.zeros(pop_size, max_h, IN_DIM, dtype=torch.float32, device=device)
        self.m_hh = torch.zeros(pop_size, max_h, max_h, dtype=torch.bool, device=device)
        self.w_hh = torch.zeros(pop_size, max_h, max_h, dtype=torch.float32, device=device)
        self.m_ho = torch.zeros(pop_size, OUT_DIM, max_h, dtype=torch.bool, device=device)
        self.w_ho = torch.zeros(pop_size, OUT_DIM, max_h, dtype=torch.float32, device=device)
        self.b_h = torch.zeros(pop_size, max_h, dtype=torch.float32, device=device)
        self.b_o = torch.zeros(pop_size, OUT_DIM, dtype=torch.float32, device=device)

    def copy_from_indices(self, src_idx: torch.Tensor) -> None:
        self.node_mask = self.node_mask[src_idx].clone()
        self.m_io = self.m_io[src_idx].clone(); self.w_io = self.w_io[src_idx].clone()
        self.m_ih = self.m_ih[src_idx].clone(); self.w_ih = self.w_ih[src_idx].clone()
        self.m_hh = self.m_hh[src_idx].clone(); self.w_hh = self.w_hh[src_idx].clone()
        self.m_ho = self.m_ho[src_idx].clone(); self.w_ho = self.w_ho[src_idx].clone()
        self.b_h = self.b_h[src_idx].clone(); self.b_o = self.b_o[src_idx].clone()

    def load_single_genome(self, g: Dict, idx: int = 0) -> None:
        self.node_mask[idx].zero_()
        self.m_io[idx].zero_(); self.w_io[idx].zero_()
        self.m_ih[idx].zero_(); self.w_ih[idx].zero_()
        self.m_hh[idx].zero_(); self.w_hh[idx].zero_()
        self.m_ho[idx].zero_(); self.w_ho[idx].zero_()
        self.b_h[idx].zero_(); self.b_o[idx].zero_()
        for h in range(min(self.max_h, g["num_hidden"])):
            self.node_mask[idx, h] = True
            self.b_h[idx, h] = float(g["b_h"][h])
        for o in range(OUT_DIM):
            self.b_o[idx, o] = float(g["b_o"][o])
        for c in g["conns"]:
            st, si = c["src"].split(":"); si = int(si)
            dt, di = c["dst"].split(":"); di = int(di)
            w = float(c["w"])
            if st == "in" and dt == "out":
                self.m_io[idx, di, si] = True; self.w_io[idx, di, si] = w
            elif st == "in" and dt == "h" and di < self.max_h:
                self.m_ih[idx, di, si] = True; self.w_ih[idx, di, si] = w
            elif st == "h" and dt == "h" and di < self.max_h and si < self.max_h:
                self.m_hh[idx, di, si] = True; self.w_hh[idx, di, si] = w
            elif st == "h" and dt == "out" and si < self.max_h:
                self.m_ho[idx, di, si] = True; self.w_ho[idx, di, si] = w

    def active_counts(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n_nodes = self.node_mask.sum(dim=1)
        n_conns = (
            self.m_io.sum(dim=(1, 2))
            + self.m_ih.sum(dim=(1, 2))
            + self.m_hh.sum(dim=(1, 2))
            + self.m_ho.sum(dim=(1, 2))
        )
        return n_nodes, n_conns

    def prepared_weights(self, lesion_drop_prob: float = 0.0, lesion_apply_prob: float = 0.0):
        w_io = self.w_io * self.m_io
        w_ih = self.w_ih * self.m_ih
        w_hh = self.w_hh * self.m_hh
        w_ho = self.w_ho * self.m_ho
        if lesion_drop_prob > 0.0 and lesion_apply_prob > 0.0:
            a1 = torch.ones(self.pop_size, 1, 1, dtype=torch.bool, device=self.device) if lesion_apply_prob >= 1.0 else (torch.rand(self.pop_size, 1, 1, device=self.device) < lesion_apply_prob)
            w_io = w_io * ((~a1) | (torch.rand_like(w_io) >= lesion_drop_prob))
            w_ih = w_ih * ((~a1) | (torch.rand_like(w_ih) >= lesion_drop_prob))
            w_hh = w_hh * ((~a1) | (torch.rand_like(w_hh) >= lesion_drop_prob))
            w_ho = w_ho * ((~a1) | (torch.rand_like(w_ho) >= lesion_drop_prob))
        nm = self.node_mask.float()
        return w_io.transpose(1, 2), w_ih.transpose(1, 2), w_hh.transpose(1, 2), w_ho.transpose(1, 2), self.b_h * nm, self.b_o, nm

    def _add_one_conn(self, c_idx: torch.Tensor) -> None:
        if c_idx.numel() == 0:
            return
        dev = self.device
        k = c_idx.numel()
        has_h = self.node_mask[c_idx].any(dim=1)
        # 24维输入更依赖隐藏路由层! 适当提升 ih / ho 萌芽占比
        r = torch.rand(k, device=dev)
        # 0: io(25%), 1: ih(40%), 2: hh(15%), 3: ho(20%)
        ctype = torch.where(r < 0.25, 0, torch.where(r < 0.65, 1, torch.where(r < 0.80, 2, 3)))
        ctype = torch.where(has_h, ctype, torch.zeros_like(ctype))
        new_w = torch.clamp(torch.randn(k, device=dev) * 1.15, -3.5, 3.5)

        sel = ctype == 0
        if sel.any():
            ii = c_idx[sel]
            o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
            i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
            can = ~self.m_io[ii, o, i]
            if can.any():
                self.m_io[ii[can], o[can], i[can]] = True
                self.w_io[ii[can], o[can], i[can]] = new_w[sel][can]
        sel = ctype == 1
        if sel.any():
            ii = c_idx[sel]
            hp = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
            i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
            can = ~self.m_ih[ii, hp, i]
            if can.any():
                self.m_ih[ii[can], hp[can], i[can]] = True
                self.w_ih[ii[can], hp[can], i[can]] = new_w[sel][can]
        sel = ctype == 2
        if sel.any():
            ii = c_idx[sel]
            probs = self.node_mask[ii].float()
            hd = torch.multinomial(probs, 1).squeeze(-1)
            hs = torch.multinomial(probs, 1).squeeze(-1)
            can = ~self.m_hh[ii, hd, hs]
            if can.any():
                self.m_hh[ii[can], hd[can], hs[can]] = True
                self.w_hh[ii[can], hd[can], hs[can]] = new_w[sel][can] * 0.55
        sel = ctype == 3
        if sel.any():
            ii = c_idx[sel]
            hs = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
            o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
            can = ~self.m_ho[ii, o, hs]
            if can.any():
                self.m_ho[ii[can], o[can], hs[can]] = True
                self.w_ho[ii[can], o[can], hs[can]] = new_w[sel][can]

    def mutate(self, elite_mask: torch.Tensor, gen: int, stage: int) -> None:
        dev = self.device
        idx_pool = torch.nonzero(~elite_mask, as_tuple=False).squeeze(-1)
        if idx_pool.numel() == 0:
            return
        M = idx_pool.numel()

        early_boost = 1.6 if gen < 50 else 1.0
        p_add_conn = min(0.95, 0.65 * early_boost)
        p_add_conn_2 = 0.38 if gen < 180 else 0.22  # 24维大搜索空间允许一次长 2 条突触加速探索
        p_add_node = min(0.42, 0.20 * early_boost)
        p_prune = 0.26
        p_mut_w = 0.90
        p_mut_b = 0.50

        # 权重漂移 (微弱退火)
        do_w = torch.rand(M, device=dev) < p_mut_w
        if do_w.any():
            w_idx = idx_pool[do_w]
            scale = 0.42 if stage <= 1 else (0.30 if gen < 400 else 0.20)
            for w, m in (
                (self.w_io, self.m_io), (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh), (self.w_ho, self.m_ho),
            ):
                noise = torch.randn_like(w[w_idx]) * scale
                upd = (torch.rand_like(w[w_idx]) < 0.26) & m[w_idx]
                w[w_idx] = torch.clamp(w[w_idx] + noise * upd.float(), -6.0, 6.0)
                reset = (torch.rand_like(w[w_idx]) < 0.02) & m[w_idx]
                if reset.any():
                    w[w_idx] = torch.where(reset, torch.rand_like(w[w_idx]) * 4.5 - 2.25, w[w_idx])

        do_b = torch.rand(M, device=dev) < p_mut_b
        if do_b.any():
            b_idx = idx_pool[do_b]
            bh_upd = (torch.rand_like(self.b_h[b_idx]) < 0.30) & self.node_mask[b_idx]
            self.b_h[b_idx] = torch.clamp(self.b_h[b_idx] + torch.randn_like(self.b_h[b_idx]) * 0.24 * bh_upd.float(), -4.0, 4.0)
            bo_upd = torch.rand_like(self.b_o[b_idx]) < 0.45
            self.b_o[b_idx] = torch.clamp(self.b_o[b_idx] + torch.randn_like(self.b_o[b_idx]) * 0.22 * bo_upd.float(), -4.0, 4.0)

        # 新增突触 (1~2 条)
        do_c1 = torch.rand(M, device=dev) < p_add_conn
        if do_c1.any():
            self._add_one_conn(idx_pool[do_c1])
        do_c2 = torch.rand(M, device=dev) < p_add_conn_2
        if do_c2.any():
            self._add_one_conn(idx_pool[do_c2])

        # 新增隐藏神经元
        do_n = torch.rand(M, device=dev) < p_add_node
        if do_n.any():
            n_idx = idx_pool[do_n]
            free_mask = ~self.node_mask[n_idx]
            n_idx = n_idx[free_mask.any(dim=1)]
            if n_idx.numel() > 0:
                free_mask = ~self.node_mask[n_idx]
                h_new = torch.argmax(free_mask.int(), dim=1)
                k = n_idx.numel()
                # 新神经元直接接入 2 个随机输入和 1 个随机输出，避免刚长出就成孤立死节点
                i1 = torch.randint(0, IN_DIM, (k,), device=dev)
                i2 = torch.randint(0, IN_DIM, (k,), device=dev)
                o_dst = torch.randint(0, OUT_DIM, (k,), device=dev)
                self.node_mask[n_idx, h_new] = True
                self.b_h[n_idx, h_new] = torch.randn(k, device=dev) * 0.30
                self.m_ih[n_idx, h_new, i1] = True
                self.w_ih[n_idx, h_new, i1] = torch.clamp(torch.randn(k, device=dev) * 1.1, -3.5, 3.5)
                self.m_ih[n_idx, h_new, i2] = True
                self.w_ih[n_idx, h_new, i2] = torch.clamp(torch.randn(k, device=dev) * 1.1, -3.5, 3.5)
                self.m_ho[n_idx, o_dst, h_new] = True
                self.w_ho[n_idx, o_dst, h_new] = torch.clamp(torch.randn(k, device=dev) * 1.1, -3.5, 3.5)

        # 凋亡剪枝 (帮大脑保持极简高效)
        do_p = torch.rand(M, device=dev) < p_prune
        if do_p.any():
            p_idx = idx_pool[do_p]
            for w, m in (
                (self.w_io, self.m_io), (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh), (self.w_ho, self.m_ho),
            ):
                drop = m[p_idx] & (torch.rand_like(w[p_idx]) < 0.025)
                if drop.any():
                    ms = m[p_idx]; ws = w[p_idx]
                    ms[drop] = False; ws[drop] = 0.0
                    m[p_idx] = ms; w[p_idx] = ws

    def export_individual(self, idx: int) -> Dict:
        i = int(idx)
        active_h = torch.nonzero(self.node_mask[i], as_tuple=False).squeeze(-1).cpu().tolist()
        h_remap = {old: new for new, old in enumerate(active_h)}
        conns = []
        for o, inp in torch.nonzero(self.m_io[i], as_tuple=False).cpu().tolist():
            conns.append({"src": f"in:{inp}", "dst": f"out:{o}", "w": round(float(self.w_io[i, o, inp]), 5)})
        for h, inp in torch.nonzero(self.m_ih[i], as_tuple=False).cpu().tolist():
            if h in h_remap:
                conns.append({"src": f"in:{inp}", "dst": f"h:{h_remap[h]}", "w": round(float(self.w_ih[i, h, inp]), 5)})
        for hd, hs in torch.nonzero(self.m_hh[i], as_tuple=False).cpu().tolist():
            if hd in h_remap and hs in h_remap:
                conns.append({"src": f"h:{h_remap[hs]}", "dst": f"h:{h_remap[hd]}", "w": round(float(self.w_hh[i, hd, hs]), 5)})
        for o, hs in torch.nonzero(self.m_ho[i], as_tuple=False).cpu().tolist():
            if hs in h_remap:
                conns.append({"src": f"h:{h_remap[hs]}", "dst": f"out:{o}", "w": round(float(self.w_ho[i, o, hs]), 5)})
        return {
            "mode": "scaffold_free_24d",
            "in_dim": IN_DIM, "out_dim": OUT_DIM,
            "in_names": IN_NAMES, "out_names": OUT_NAMES,
            "num_hidden": len(active_h), "num_conns": len(conns),
            "max_possible_conns": IN_DIM * OUT_DIM + IN_DIM * MAX_H + MAX_H * MAX_H + MAX_H * OUT_DIM,
            "b_h": [round(float(self.b_h[i, h]), 5) for h in active_h],
            "b_o": [round(float(self.b_o[i, o]), 5) for o in range(OUT_DIM)],
            "conns": conns,
        }


def init_worlds_pe(P: int, E: int, active_letters: int, device: torch.device):
    targets = TARGET_SLOTS.to(device).view(1, 1, 4, 2).expand(P, E, 4, 2)
    rand_pos = torch.empty(P, E, 4, 2, device=device)
    rand_pos[..., 0].uniform_(-0.74, 0.74)
    rand_pos[..., 1].uniform_(-0.68, 0.68)
    dist = torch.norm(rand_pos - targets, dim=-1)
    push = (dist < 0.28).float()
    rand_pos[..., 1] = torch.clamp(
        rand_pos[..., 1] + push * torch.where(rand_pos[..., 1] >= 0, 0.36, -0.36),
        -0.78, 0.78,
    )
    if active_letters >= 4:
        blocks = rand_pos
    else:
        scores = torch.rand(P, E, 4, device=device)
        topk_idx = torch.topk(scores, active_letters, dim=-1).indices
        smask = torch.zeros(P, E, 4, dtype=torch.bool, device=device)
        smask.scatter_(2, topk_idx, True)
        blocks = torch.where(smask.unsqueeze(-1), rand_pos, targets)

    agent = torch.empty(P, E, 2, device=device)
    agent[..., 0].uniform_(-0.65, 0.65)
    agent[..., 1].uniform_(-0.65, 0.65)
    held = torch.full((P, E), -1, dtype=torch.long, device=device)
    return agent, blocks, held, targets


def evaluate_raw(
    pop: RawPopulation,
    episodes: int,
    steps: int,
    active_letters: int,
    c_base: float,
    c_conn: float,
    c_node: float,
    perturb_steps: List[int] | None = None,
    lesion_drop_prob: float = 0.0,
    lesion_apply_prob: float = 0.0,
) -> Dict:
    """全裸 24 维 + 纯物理无偏心抓取，全张量一次 torch.bmm 并行评估!"""
    dev = pop.device
    P, E = pop.pop_size, episodes
    p_steps = set(perturb_steps or [])
    n_nodes, n_conns = pop.active_counts()
    brain_tax = (c_conn * n_conns.float() + c_node * n_nodes.float()).unsqueeze(1)

    w_io_t, w_ih_t, w_hh_t, w_ho_t, b_h, b_o, nm = pop.prepared_weights(lesion_drop_prob, lesion_apply_prob)
    b_h = b_h.unsqueeze(1); b_o = b_o.unsqueeze(1); nm = nm.unsqueeze(1)

    agent, blocks, held, targets = init_worlds_pe(P, E, active_letters, dev)
    energy = torch.ones(P, E, device=dev)
    alive = torch.ones(P, E, dtype=torch.bool, device=dev)
    h = torch.zeros(P, E, pop.max_h, device=dev)

    ever_aligned = torch.norm(blocks - targets, dim=-1) < ALIGN_RADIUS
    prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=-1) / 0.85, 0.0, 1.0)
    # 极其微弱的接近引导(仅奖励往未归位方块移动，防止全员在 24 维里原地发呆饿死，绝不提供方向向量提示)
    prev_min_unaligned_d = torch.zeros(P, E, device=dev)
    init_err = torch.norm(blocks - targets, dim=-1)
    init_d = torch.norm(blocks - agent.unsqueeze(2), dim=-1)
    prev_min_unaligned_d = torch.min(torch.where(init_err >= ALIGN_RADIUS, init_d, init_d + 10.0), dim=-1).values

    ep_surv = torch.zeros(P, E, device=dev)
    ep_snaps = torch.zeros(P, E, device=dev)
    ep_solved = torch.zeros(P, E, device=dev)
    ep_hold = torch.zeros(P, E, device=dev)
    ep_wasted_grab = torch.zeros(P, E, device=dev)
    ep_good_grab = torch.zeros(P, E, device=dev)

    bias = torch.ones(P, E, device=dev)
    neg_one = torch.full((P, E), -1, dtype=torch.long, device=dev)
    four_ar = torch.arange(4, device=dev).view(1, 1, 4)

    for t in range(steps):
        if t in p_steps:
            pick = torch.randint(0, 4, (P, E), device=dev)
            pm = four_ar == pick.unsqueeze(-1)
            kick_x = torch.empty(P, E, device=dev).uniform_(-0.72, 0.72)
            kick_y = torch.where(
                torch.rand(P, E, device=dev) > 0.5,
                torch.empty(P, E, device=dev).uniform_(0.36, 0.68),
                torch.empty(P, E, device=dev).uniform_(-0.68, -0.36),
            )
            blocks = torch.where(pm.unsqueeze(-1), torch.stack([kick_x, kick_y], dim=-1).unsqueeze(2), blocks)
            held = torch.where(held == pick, neg_one, held)
            ever_aligned = ever_aligned & (~pm)
            prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=-1) / 0.85, 0.0, 1.0)

        # ==== 24 维全裸原始输入 (零人工注意焦点!) ====
        d_all = blocks - agent.unsqueeze(2)      # [P, E, 4, 2]
        e_all = targets - blocks                 # [P, E, 4, 2]
        h_all = (four_ar == held.unsqueeze(-1)).float().unsqueeze(-1) * 2.0 - 1.0  # [P, E, 4, 1]
        per_block = torch.cat([d_all, e_all, h_all], dim=-1).reshape(P, E, 20)
        e_norm = torch.clamp(energy * 2.0 - 1.0, -1.0, 1.0)
        x = torch.cat([agent, e_norm.unsqueeze(-1), bias.unsqueeze(-1), per_block], dim=-1)  # [P, E, 24]

        h_in = torch.bmm(x, w_ih_t) + torch.bmm(h, w_hh_t) + b_h
        h_new = torch.tanh(h_in) * nm
        y = torch.tanh(torch.bmm(x, w_io_t) + torch.bmm(h_new, w_ho_t) + b_o)
        h = torch.where(alive.unsqueeze(-1), h_new, h)

        alive_f = alive.float()
        agent = torch.clamp(agent + y[..., :2] * (MAX_SPEED * alive_f.unsqueeze(-1)), -WORLD_BOUND, WORLD_BOUND)

        grip = y[..., 2]
        # 松手
        held = torch.where(alive & (held >= 0) & (grip < -0.15), neg_one, held)

        # 纯物理无偏心抓取: 只抓离夹爪物理最近的方块! 不管它是否已经对齐!
        dists_all = torch.norm(blocks - agent.unsqueeze(2), dim=-1)
        nearest_dist, nearest_idx = torch.min(dists_all, dim=-1)
        can_grab = alive & (held < 0) & (grip > 0.15) & (nearest_dist < GRAB_RADIUS)
        if can_grab.any():
            slot_err_before = torch.norm(blocks - targets, dim=-1)
            nm_pick = (four_ar == nearest_idx.unsqueeze(-1)).float()
            picked_err = (slot_err_before * nm_pick).sum(dim=-1)
            # 统计它是聪明地抓了歪方块，还是蠢蠢地误抓了已归位方块!
            good = can_grab & (picked_err >= ALIGN_RADIUS)
            bad = can_grab & (picked_err < ALIGN_RADIUS)
            ep_good_grab += good.float()
            ep_wasted_grab += bad.float()
            held = torch.where(can_grab, nearest_idx, held)

        hm = (four_ar == held.unsqueeze(-1)) & alive.unsqueeze(-1)
        blocks = torch.where(hm.unsqueeze(-1), torch.clamp(agent, -0.82, 0.82).unsqueeze(2), blocks)

        new_err = torch.norm(blocks - targets, dim=-1)
        new_chaos = torch.clamp(new_err.mean(dim=-1) / 0.85, 0.0, 1.0)
        delta_order = prev_chaos - new_chaos
        prev_chaos = new_chaos

        now_aligned = (new_err < ALIGN_RADIUS) & (held.unsqueeze(-1) != four_ar)
        snap_count = (now_aligned & (~ever_aligned)).float().sum(dim=-1)
        ever_aligned = (ever_aligned | now_aligned) & (new_err < ALIGN_RADIUS * 1.4)
        all_aligned = (new_err < ALIGN_RADIUS).all(dim=-1)

        # 微弱热力学寻物能量(空手接近任一未归位方块给微量负熵激励，防早期全死)
        cur_d = torch.norm(blocks - agent.unsqueeze(2), dim=-1)
        cur_min_d = torch.min(torch.where(new_err >= ALIGN_RADIUS, cur_d, cur_d + 10.0), dim=-1).values
        approach_delta = torch.clamp(prev_min_unaligned_d - cur_min_d, -0.15, 0.15) * (held < 0).float() * (~all_aligned).float()
        prev_min_unaligned_d = cur_min_d

        move_cost = 0.0022 * (y[..., 0] ** 2 + y[..., 1] ** 2)
        dE = (
            -c_base
            - brain_tax
            - move_cost
            + 2.10 * delta_order
            + 0.32 * snap_count
            + 0.18 * approach_delta
            + 0.015 * all_aligned.float()
        )
        energy = torch.clamp(energy + dE * alive_f, 0.0, 1.6)

        ep_surv += alive_f
        ep_snaps += snap_count * alive_f
        ep_hold += (alive & all_aligned).float()
        ep_solved = torch.where(alive & all_aligned, torch.ones_like(ep_solved), ep_solved)
        alive = alive & (energy > 0.0)

        if t % 20 == 19 and not alive.any():
            break

    avg_surv = ep_surv.mean(dim=1) / steps
    avg_order = (1.0 - prev_chaos).mean(dim=1)
    avg_solved = ep_solved.mean(dim=1)
    avg_snaps = ep_snaps.mean(dim=1)
    avg_hold = ep_hold.mean(dim=1) / steps
    avg_good = ep_good_grab.mean(dim=1)
    avg_bad = ep_wasted_grab.mean(dim=1)

    # 自然选择适应度 (严惩蠢抓已归位方块，鼓励高效自主注意力切换)
    fitness = (
        0.70 * avg_surv
        + 2.60 * avg_order
        + 1.60 * avg_solved
        + 0.65 * avg_hold
        + 0.35 * torch.clamp(avg_snaps / 4.0, 0.0, 1.0)
        + 0.06 * torch.clamp(avg_good / 4.0, 0.0, 1.0)
        - 0.05 * torch.clamp(avg_bad, 0.0, 6.0)
        - 0.0012 * n_conns.float()
        - 0.0035 * n_nodes.float()
    )
    return {
        "fitness": fitness, "survival": avg_surv, "order": avg_order,
        "solved": avg_solved, "hold_ratio": avg_hold,
        "good_grab": avg_good, "bad_grab": avg_bad,
        "n_nodes": n_nodes, "n_conns": n_conns,
    }


def eval_suite_raw(genome: Dict, steps: int, eval_eps: int, device: torch.device) -> Dict:
    pop = RawPopulation(1, MAX_H, device)
    pop.load_single_genome(genome, 0)
    r_1 = evaluate_raw(pop, eval_eps, steps, 1, 0.0072, 0.00002, 0.00008, [])
    r_2 = evaluate_raw(pop, eval_eps, steps, 2, 0.0078, 0.00002, 0.00008, [])
    r_4 = evaluate_raw(pop, eval_eps, steps, 4, 0.0082, 0.00002, 0.00008, [])
    r_p1 = evaluate_raw(pop, eval_eps, steps, 4, 0.0088, 0.00002, 0.00008, [int(steps * 0.48)])
    r_p2 = evaluate_raw(pop, eval_eps, steps, 4, 0.0092, 0.00002, 0.00008, [int(steps * 0.35), int(steps * 0.68)])

    good = float(r_4["good_grab"][0])
    bad = float(r_4["bad_grab"][0])
    selectivity = good / max(1e-6, good + bad)
    return {
        "eval_1letter": {"solved_rate": round(float(r_1["solved"][0]), 4), "order": round(float(r_1["order"][0]), 4)},
        "eval_2letter": {"solved_rate": round(float(r_2["solved"][0]), 4), "order": round(float(r_2["order"][0]), 4)},
        "eval_4letter_clean": {
            "solved_rate": round(float(r_4["solved"][0]), 4),
            "order": round(float(r_4["order"][0]), 4),
            "hold_ratio": round(float(r_4["hold_ratio"][0]), 4),
            "good_grab": round(good, 2),
            "bad_grab": round(bad, 2),
            "attention_selectivity": round(selectivity, 4),
        },
        "eval_4letter_perturb": {"solved_rate": round(float(r_p1["solved"][0]), 4), "order": round(float(r_p1["order"][0]), 4)},
        "eval_4letter_double_perturb": {"solved_rate": round(float(r_p2["solved"][0]), 4), "order": round(float(r_p2["order"][0]), 4)},
    }


def run_seed(args: argparse.Namespace, seed: int, device: torch.device) -> Dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    pop = RawPopulation(args.pop, MAX_H, device)
    # 从 1 个随机方块开始 (逼它必须同时认出 J/E/P/A 四个字母身份)
    stage = 0; active_letters = 1
    c_base = 0.0062; c_conn = 0.000022; c_node = 0.00009
    perturb_steps: List[int] = []
    stage_streak = 0

    history: List[Dict] = []
    snapshots: List[Dict] = []
    t_start = time.perf_counter()
    elite_k = max(6, int(args.pop * 0.05))
    parent_pool_k = max(16, int(args.pop * 0.25))
    snap_gens = set([0, 5, 20, 50, 100, 180, 280, 400, 550, args.gens - 1])

    print(f"\n===== [无脚手架 24D · seed={seed}] pop={args.pop} × gens={args.gens} × eps={args.episodes} ({args.pop*args.episodes} 平行宇宙/代) =====", flush=True)
    for gen in range(args.gens):
        gt0 = time.perf_counter()
        metrics = evaluate_raw(
            pop, args.episodes, args.steps, active_letters,
            c_base, c_conn, c_node, perturb_steps,
        )
        fit = metrics["fitness"]
        order_idx = torch.argsort(fit, descending=True)
        bi = int(order_idx[0])

        best_ord = float(metrics["order"][bi])
        best_sol = float(metrics["solved"][bi])
        best_hold = float(metrics["hold_ratio"][bi])
        best_good = float(metrics["good_grab"][bi])
        best_bad = float(metrics["bad_grab"][bi])
        best_h = int(metrics["n_nodes"][bi])
        best_c = int(metrics["n_conns"][bi])
        mean_ord = float(metrics["order"].mean())
        mean_sol = float(metrics["solved"].mean())
        mean_h = float(metrics["n_nodes"].float().mean())
        mean_c = float(metrics["n_conns"].float().mean())
        dead = float((metrics["survival"] < 0.98).float().mean())
        gen_ms = (time.perf_counter() - gt0) * 1000.0

        history.append({
            "gen": gen, "stage": stage, "active_letters": active_letters,
            "best_order": round(best_ord, 4), "best_solved": round(best_sol, 4),
            "mean_order": round(mean_ord, 4), "mean_solved": round(mean_sol, 4),
            "best_nodes": best_h, "best_conns": best_c,
            "mean_nodes": round(mean_h, 2), "mean_conns": round(mean_c, 2),
            "death_rate": round(dead, 3), "good_grab": round(best_good, 2), "bad_grab": round(best_bad, 2),
        })
        if gen in snap_gens or (stage_streak == 1 and gen > 0):
            snapshots.append({
                "gen": gen, "stage": stage, "active_letters": active_letters,
                "best_order": round(best_ord, 4), "best_solved": round(best_sol, 4),
                "genome": pop.export_individual(bi),
            })

        if gen % args.log_every == 0 or gen == args.gens - 1:
            print(
                f"Gen {gen:3d} | S{stage}({active_letters}L) | ord={best_ord:.3f} sol={best_sol:.2f} "
                f"(avgSol={mean_sol:.2f}) good/bad={best_good:.1f}/{best_bad:.1f} dead={dead*100:4.1f}% | "
                f"brain={best_h}H/{best_c}C (avg {mean_h:.1f}H/{mean_c:.1f}C) | {gen_ms:4.0f}ms | {time.perf_counter()-t_start:5.1f}s",
                flush=True,
            )

        # 五阶生态阶梯升级 (1随机块 -> 2 -> 3 -> 4全乱 -> 单踢 -> 双踢)
        if stage == 0 and best_sol >= 0.75 and mean_ord >= 0.78:
            stage_streak += 1
            if stage_streak >= 4:
                stage = 1; active_letters = 2; c_base = 0.0068; stage_streak = 0
                print(f"  >>> [S1] 升至 2 随机字母! 开始考验多目标注意力切换!", flush=True)
        elif stage == 1 and best_sol >= 0.60 and mean_sol >= 0.25:
            stage_streak += 1
            if stage_streak >= 4:
                stage = 2; active_letters = 3; c_base = 0.0074; stage_streak = 0
                print(f"  >>> [S2] 升至 3 随机字母!", flush=True)
        elif stage == 2 and best_sol >= 0.55 and mean_ord >= 0.65:
            stage_streak += 1
            if stage_streak >= 4:
                stage = 3; active_letters = 4; c_base = 0.0080; stage_streak = 0
                print(f"  >>> [S3] 完整 JEPA 4 字母全裸乱丢!!", flush=True)
        elif stage == 3 and best_sol >= 0.65 and best_ord >= 0.80:
            stage_streak += 1
            if stage_streak >= 5:
                stage = 4; c_base = 0.0088; perturb_steps = [int(args.steps * 0.48)]; stage_streak = 0
                print(f"  >>> [S4 严冬] 无脚手架 + 半途踢乱 1 字母!", flush=True)
        elif stage == 4 and best_sol >= 0.65 and best_ord >= 0.82:
            stage_streak += 1
            if stage_streak >= 5:
                stage = 5; c_base = 0.0094; perturb_steps = [int(args.steps * 0.35), int(args.steps * 0.68)]; stage_streak = 0
                print(f"  >>> [S5 地狱] 无脚手架 + 双次踢乱!", flush=True)
        else:
            stage_streak = max(0, stage_streak - 1)

        if gen == args.gens - 1:
            break

        new_src = torch.empty(args.pop, dtype=torch.long, device=device)
        new_src[:elite_k] = order_idx[:elite_k]
        pool = order_idx[:parent_pool_k]
        new_src[elite_k:] = pool[torch.randint(0, parent_pool_k, (args.pop - elite_k,), device=device)]
        pop.copy_from_indices(new_src)
        elite_mask = torch.zeros(args.pop, dtype=torch.bool, device=device)
        elite_mask[:elite_k] = True
        pop.mutate(elite_mask, gen, stage)

    t_total = time.perf_counter() - t_start
    best_cand = None
    for pos_i in range(min(6, args.pop)):
        g = pop.export_individual(int(order_idx[pos_i]))
        ev = eval_suite_raw(g, args.steps, args.eval_episodes, device)
        score = 0.15 * ev["eval_2letter"]["solved_rate"] + 0.40 * ev["eval_4letter_clean"]["solved_rate"] + 0.25 * ev["eval_4letter_perturb"]["solved_rate"] + 0.20 * ev["eval_4letter_double_perturb"]["solved_rate"]
        if best_cand is None or score > best_cand["score"]:
            best_cand = {"genome": g, "eval": ev, "score": round(score, 4)}

    ev = best_cand["eval"]; g = best_cand["genome"]
    print(
        f"[seed={seed} 完赛] {t_total:.1f}s | S{stage} | {g['num_hidden']}H/{g['num_conns']}C | "
        f"1L={ev['eval_1letter']['solved_rate']*100:.1f}% 2L={ev['eval_2letter']['solved_rate']*100:.1f}% "
        f"4L={ev['eval_4letter_clean']['solved_rate']*100:.1f}%(序{ev['eval_4letter_clean']['order']*100:.1f}%) "
        f"选择性={ev['eval_4letter_clean']['attention_selectivity']*100:.1f}% "
        f"单踢={ev['eval_4letter_perturb']['solved_rate']*100:.1f}% 双踢={ev['eval_4letter_double_perturb']['solved_rate']*100:.1f}%",
        flush=True,
    )
    return {
        "meta": {
            "title": "Death-Drive JEPA v3 (Scaffold-Free 24D End-to-End Attention)",
            "letters": LETTERS, "target_slots": TARGET_SLOTS.tolist(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "pop_size": args.pop, "generations": args.gens,
            "steps_per_ep": args.steps, "episodes_per_gen": args.episodes,
            "total_seconds": round(t_total, 2),
            "final_stage": stage, "seed": seed,
            "composite_score": best_cand["score"],
        },
        **ev,
        "champion": g, "snapshots": snapshots, "history": history,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--pop", type=int, default=2048)
    p.add_argument("--gens", type=int, default=650)
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seeds", type=str, default="7,2026")
    p.add_argument("--log-every", type=int, default=40)
    p.add_argument("--out", type=str, default="champion_raw_t4.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    print(f"[启动 v3 无脚手架 24D 端到端进化] GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | seeds={seeds}", flush=True)
    t_all = time.perf_counter()
    results = [run_seed(args, s, device) for s in seeds]
    best = max(results, key=lambda r: r["meta"]["composite_score"])
    best["meta"]["tournament_seeds"] = seeds
    best["meta"]["tournament_total_seconds"] = round(time.perf_counter() - t_all, 2)
    Path(args.out).write_text(json.dumps(best, ensure_ascii=False), encoding="utf-8")
    print(f"\n🏆 [无脚手架总冠军 seed={best['meta']['seed']}] score={best['meta']['composite_score']:.4f} | 总耗时={best['meta']['tournament_total_seconds']:.1f}s")
    print(f"[已导出] {args.out} ({Path(args.out).stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
