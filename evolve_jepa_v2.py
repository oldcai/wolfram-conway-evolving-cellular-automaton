#!/usr/bin/env python3
"""
Death-Drive JEPA Self-Organizing Growing Neural Network (v2.1 — T4 全张量极速向量化版)

性能突破:
- 把 [pop × episodes] 全部平铺进单一 CUDA 大批次并行执行，彻底消除 for ep in range(E) 串行开销!
- 只在有死亡且全部阵亡时早停 (每 15 步查一次 .any()，避免每步 GPU->CPU 同步阻塞!)
- 五阶生态压力 (S0 -> S4 地狱模式: 双次踢乱 + 高熵增 + 35% 个体承受 16% 随机断线考验)
- 多轮独立物种赛马 + 80 局终考 + 全面脑损体检!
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

IN_DIM = 11
IN_NAMES = [
    "lx", "ly", "sx", "sy",
    "hold", "near", "aligned",
    "chaos", "energy", "wall", "bias",
]
OUT_DIM = 3
OUT_NAMES = ["vx", "vy", "grip"]
MAX_H = 12

MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.09
WORLD_BOUND = 0.88


class PopulationGenomes:
    def __init__(self, pop_size: int, max_h: int, device: torch.device):
        self.pop_size = pop_size
        self.max_h = max_h
        self.device = device

        # 第 0 代严格为 0 隐藏神经元, 0 突触, 0 权重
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
            if lesion_apply_prob >= 1.0:
                a1 = torch.ones(self.pop_size, 1, 1, dtype=torch.bool, device=self.device)
            else:
                a1 = (torch.rand(self.pop_size, 1, 1, device=self.device) < lesion_apply_prob)
            w_io = w_io * ((~a1) | (torch.rand_like(w_io) >= lesion_drop_prob))
            w_ih = w_ih * ((~a1) | (torch.rand_like(w_ih) >= lesion_drop_prob))
            w_hh = w_hh * ((~a1) | (torch.rand_like(w_hh) >= lesion_drop_prob))
            w_ho = w_ho * ((~a1) | (torch.rand_like(w_ho) >= lesion_drop_prob))
        nm = self.node_mask.float()
        return w_io.transpose(1, 2), w_ih.transpose(1, 2), w_hh.transpose(1, 2), w_ho.transpose(1, 2), self.b_h * nm, self.b_o, nm

    def mutate(self, elite_mask: torch.Tensor, gen: int) -> None:
        dev = self.device
        idx_pool = torch.nonzero(~elite_mask, as_tuple=False).squeeze(-1)
        if idx_pool.numel() == 0:
            return
        M = idx_pool.numel()

        early_boost = 1.6 if gen < 28 else 1.0
        p_add_conn = min(0.88, 0.52 * early_boost)
        p_add_node = min(0.36, 0.16 * early_boost)
        p_prune = 0.24
        p_mut_w = 0.88
        p_mut_b = 0.45

        do_w = torch.rand(M, device=dev) < p_mut_w
        if do_w.any():
            w_idx = idx_pool[do_w]
            scale = 0.36 if gen < 140 else 0.22
            for w, m in (
                (self.w_io, self.m_io), (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh), (self.w_ho, self.m_ho),
            ):
                noise = torch.randn_like(w[w_idx]) * scale
                upd = (torch.rand_like(w[w_idx]) < 0.30) & m[w_idx]
                w[w_idx] = torch.clamp(w[w_idx] + noise * upd.float(), -5.5, 5.5)
                reset = (torch.rand_like(w[w_idx]) < 0.02) & m[w_idx]
                if reset.any():
                    w[w_idx] = torch.where(reset, torch.rand_like(w[w_idx]) * 4.0 - 2.0, w[w_idx])

        do_b = torch.rand(M, device=dev) < p_mut_b
        if do_b.any():
            b_idx = idx_pool[do_b]
            bh_upd = (torch.rand_like(self.b_h[b_idx]) < 0.35) & self.node_mask[b_idx]
            self.b_h[b_idx] = torch.clamp(self.b_h[b_idx] + torch.randn_like(self.b_h[b_idx]) * 0.22 * bh_upd.float(), -3.5, 3.5)
            bo_upd = torch.rand_like(self.b_o[b_idx]) < 0.45
            self.b_o[b_idx] = torch.clamp(self.b_o[b_idx] + torch.randn_like(self.b_o[b_idx]) * 0.20 * bo_upd.float(), -3.5, 3.5)

        do_add_c = torch.rand(M, device=dev) < p_add_conn
        if do_add_c.any():
            c_idx = idx_pool[do_add_c]
            k = c_idx.numel()
            has_h = self.node_mask[c_idx].any(dim=1)
            conn_type = torch.where(has_h, torch.randint(0, 4, (k,), device=dev), torch.zeros(k, dtype=torch.long, device=dev))
            new_w = torch.clamp(torch.randn(k, device=dev) * 1.1, -3.0, 3.0)

            sel = conn_type == 0
            if sel.any():
                ii = c_idx[sel]
                o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
                i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
                can = ~self.m_io[ii, o, i]
                if can.any():
                    self.m_io[ii[can], o[can], i[can]] = True
                    self.w_io[ii[can], o[can], i[can]] = new_w[sel][can]
            sel = conn_type == 1
            if sel.any():
                ii = c_idx[sel]
                h_pick = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
                i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
                can = ~self.m_ih[ii, h_pick, i]
                if can.any():
                    self.m_ih[ii[can], h_pick[can], i[can]] = True
                    self.w_ih[ii[can], h_pick[can], i[can]] = new_w[sel][can]
            sel = conn_type == 2
            if sel.any():
                ii = c_idx[sel]
                probs = self.node_mask[ii].float()
                h_dst = torch.multinomial(probs, 1).squeeze(-1)
                h_src = torch.multinomial(probs, 1).squeeze(-1)
                can = ~self.m_hh[ii, h_dst, h_src]
                if can.any():
                    self.m_hh[ii[can], h_dst[can], h_src[can]] = True
                    self.w_hh[ii[can], h_dst[can], h_src[can]] = new_w[sel][can] * 0.6
            sel = conn_type == 3
            if sel.any():
                ii = c_idx[sel]
                h_src = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
                o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
                can = ~self.m_ho[ii, o, h_src]
                if can.any():
                    self.m_ho[ii[can], o[can], h_src[can]] = True
                    self.w_ho[ii[can], o[can], h_src[can]] = new_w[sel][can]

        do_add_n = torch.rand(M, device=dev) < p_add_node
        if do_add_n.any():
            n_idx = idx_pool[do_add_n]
            free_mask = ~self.node_mask[n_idx]
            n_idx = n_idx[free_mask.any(dim=1)]
            if n_idx.numel() > 0:
                free_mask = ~self.node_mask[n_idx]
                h_new = torch.argmax(free_mask.int(), dim=1)
                k = n_idx.numel()
                i_src = torch.randint(0, IN_DIM, (k,), device=dev)
                o_dst = torch.randint(0, OUT_DIM, (k,), device=dev)
                self.node_mask[n_idx, h_new] = True
                self.b_h[n_idx, h_new] = torch.randn(k, device=dev) * 0.25
                had_io = self.m_io[n_idx, o_dst, i_src]
                old_w = self.w_io[n_idx, o_dst, i_src]
                self.m_ih[n_idx, h_new, i_src] = True
                self.w_ih[n_idx, h_new, i_src] = torch.clamp(torch.where(had_io, torch.ones(k, device=dev), torch.randn(k, device=dev)), -3.0, 3.0)
                self.m_ho[n_idx, o_dst, h_new] = True
                self.w_ho[n_idx, o_dst, h_new] = torch.clamp(torch.where(had_io, old_w, torch.randn(k, device=dev)), -3.0, 3.0)
                if had_io.any():
                    self.m_io[n_idx[had_io], o_dst[had_io], i_src[had_io]] = False
                    self.w_io[n_idx[had_io], o_dst[had_io], i_src[had_io]] = 0.0

        do_p = torch.rand(M, device=dev) < p_prune
        if do_p.any():
            p_idx = idx_pool[do_p]
            for w, m in (
                (self.w_io, self.m_io), (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh), (self.w_ho, self.m_ho),
            ):
                drop = m[p_idx] & (torch.rand_like(w[p_idx]) < 0.035)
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
    rand_pos[..., 0].uniform_(-0.76, 0.76)
    rand_pos[..., 1].uniform_(-0.70, 0.70)
    dist = torch.norm(rand_pos - targets, dim=-1)
    push = (dist < 0.25).float()
    rand_pos[..., 1] = torch.clamp(
        rand_pos[..., 1] + push * torch.where(rand_pos[..., 1] >= 0, 0.35, -0.35),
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
    agent[..., 0].uniform_(-0.68, 0.68)
    agent[..., 1].uniform_(-0.68, 0.68)
    held = torch.full((P, E), -1, dtype=torch.long, device=device)
    return agent, blocks, held, targets


def evaluate_generation_fast(
    pop: PopulationGenomes,
    episodes: int,
    steps: int,
    active_letters: int,
    c_base: float,
    c_conn: float,
    c_node: float,
    perturb_steps: List[int] | None = None,
    lesion_drop_prob: float = 0.0,
    lesion_apply_prob: float = 0.0,
    record_trace: bool = False,
) -> Dict:
    """全张量并行: 一次 torch.bmm 同时推进所有 P 个个体 × E 局平行宇宙!"""
    dev = pop.device
    P, E = pop.pop_size, episodes
    p_steps = set(perturb_steps or [])
    n_nodes, n_conns = pop.active_counts()
    brain_tax = (c_conn * n_conns.float() + c_node * n_nodes.float()).unsqueeze(1)  # [P, 1]

    w_io_t, w_ih_t, w_hh_t, w_ho_t, b_h, b_o, nm = pop.prepared_weights(lesion_drop_prob, lesion_apply_prob)
    b_h = b_h.unsqueeze(1)  # [P, 1, H]
    b_o = b_o.unsqueeze(1)  # [P, 1, O]
    nm = nm.unsqueeze(1)    # [P, 1, H]

    agent, blocks, held, targets = init_worlds_pe(P, E, active_letters, dev)
    energy = torch.ones(P, E, device=dev)
    alive = torch.ones(P, E, dtype=torch.bool, device=dev)
    h = torch.zeros(P, E, pop.max_h, device=dev)
    ever_aligned = torch.norm(blocks - targets, dim=-1) < ALIGN_RADIUS
    prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=-1) / 0.85, 0.0, 1.0)
    ep_surv = torch.zeros(P, E, device=dev)
    ep_snaps = torch.zeros(P, E, device=dev)
    ep_solved = torch.zeros(P, E, device=dev)
    ep_hold = torch.zeros(P, E, device=dev)

    bias = torch.ones(P, E, device=dev)
    neg_one = torch.full((P, E), -1, dtype=torch.long, device=dev)
    four_ar = torch.arange(4, device=dev).view(1, 1, 4)
    trace_frames = [] if record_trace else None

    for t in range(steps):
        if t in p_steps:
            pick = torch.randint(0, 4, (P, E), device=dev)
            pm = (four_ar == pick.unsqueeze(-1))  # [P, E, 4]
            kick_x = torch.empty(P, E, device=dev).uniform_(-0.74, 0.74)
            kick_y = torch.where(
                torch.rand(P, E, device=dev) > 0.5,
                torch.empty(P, E, device=dev).uniform_(0.35, 0.70),
                torch.empty(P, E, device=dev).uniform_(-0.70, -0.35),
            )
            kick = torch.stack([kick_x, kick_y], dim=-1).unsqueeze(2)
            blocks = torch.where(pm.unsqueeze(-1), kick, blocks)
            held = torch.where(held == pick, neg_one, held)
            ever_aligned = ever_aligned & (~pm)
            prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=-1) / 0.85, 0.0, 1.0)

        slot_err = torch.norm(blocks - targets, dim=-1)  # [P, E, 4]
        worst_idx = torch.argmax(slot_err, dim=-1)
        focus_idx = torch.where(held >= 0, held, worst_idx)
        fm = (four_ar == focus_idx.unsqueeze(-1)).float()  # [P, E, 4]
        focus_pos = (blocks * fm.unsqueeze(-1)).sum(dim=2)
        focus_target = (targets * fm.unsqueeze(-1)).sum(dim=2)
        focus_err = (slot_err * fm).sum(dim=2)

        d_letter = focus_pos - agent
        d_slot = focus_target - focus_pos
        dist_letter = torch.norm(d_letter, dim=-1)
        is_hold = (held >= 0).float() * 2.0 - 1.0
        is_near = (dist_letter < GRAB_RADIUS).float() * 2.0 - 1.0
        is_aligned = (focus_err < ALIGN_RADIUS).float() * 2.0 - 1.0
        chaos = torch.clamp(slot_err.mean(dim=-1) / 0.85, 0.0, 1.0)
        e_norm = torch.clamp(energy * 2.0 - 1.0, -1.0, 1.0)
        wall = torch.clamp(torch.norm(agent, dim=-1) / 1.15, 0.0, 1.0)

        x = torch.stack(
            [
                d_letter[..., 0], d_letter[..., 1],
                d_slot[..., 0], d_slot[..., 1],
                is_hold, is_near, is_aligned,
                chaos, e_norm, wall, bias,
            ],
            dim=-1,
        )  # [P, E, 11]

        h_in = torch.bmm(x, w_ih_t) + torch.bmm(h, w_hh_t) + b_h
        h_new = torch.tanh(h_in) * nm
        y = torch.tanh(torch.bmm(x, w_io_t) + torch.bmm(h_new, w_ho_t) + b_o)
        h = torch.where(alive.unsqueeze(-1), h_new, h)

        alive_f = alive.float()
        agent = torch.clamp(agent + y[..., :2] * (MAX_SPEED * alive_f.unsqueeze(-1)), -WORLD_BOUND, WORLD_BOUND)

        grip = y[..., 2]
        held = torch.where(alive & (held >= 0) & (grip < -0.15), neg_one, held)

        dists_all = torch.norm(blocks - agent.unsqueeze(2), dim=-1)
        pick_dists = torch.where(slot_err >= ALIGN_RADIUS, dists_all, dists_all + 0.5)
        _, nearest_idx = torch.min(pick_dists, dim=-1)
        nmask = (four_ar == nearest_idx.unsqueeze(-1)).float()
        true_near_dist = (dists_all * nmask).sum(dim=-1)
        grab = alive & (held < 0) & (grip > 0.15) & (true_near_dist < GRAB_RADIUS)
        held = torch.where(grab, nearest_idx, held)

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
        move_cost = 0.0025 * (y[..., 0] ** 2 + y[..., 1] ** 2)
        approach_bonus = 0.003 * (dist_letter < GRAB_RADIUS).float() * (held < 0).float()

        dE = -c_base - brain_tax - move_cost + 1.65 * delta_order + 0.28 * snap_count + approach_bonus + 0.012 * all_aligned.float()
        energy = torch.clamp(energy + dE * alive_f, 0.0, 1.6)

        ep_surv += alive_f
        ep_snaps += snap_count * alive_f
        ep_hold += (alive & all_aligned).float()
        ep_solved = torch.where(alive & all_aligned, torch.ones_like(ep_solved), ep_solved)
        alive = alive & (energy > 0.0)

        if trace_frames is not None:
            trace_frames.append({
                "a": [round(float(agent[0, 0, 0]), 3), round(float(agent[0, 0, 1]), 3)],
                "b": [[round(float(blocks[0, 0, k, 0]), 3), round(float(blocks[0, 0, k, 1]), 3)] for k in range(4)],
                "h": int(held[0, 0]),
                "e": round(float(energy[0, 0]), 3),
                "al": bool(alive[0, 0]),
                "c": round(float(new_chaos[0, 0]), 3),
            })

        if t % 20 == 19 and not alive.any():
            break

    avg_surv = ep_surv.mean(dim=1) / steps
    avg_order = (1.0 - prev_chaos).mean(dim=1)
    avg_solved = ep_solved.mean(dim=1)
    avg_snaps = ep_snaps.mean(dim=1)
    avg_hold = ep_hold.mean(dim=1) / steps

    fitness = (
        0.90 * avg_surv
        + 2.30 * avg_order
        + 1.35 * avg_solved
        + 0.65 * avg_hold
        + 0.20 * torch.clamp(avg_snaps / 4.0, 0.0, 1.0)
        - 0.0018 * n_conns.float()
        - 0.006 * n_nodes.float()
    )
    return {
        "fitness": fitness, "survival": avg_surv, "order": avg_order,
        "solved": avg_solved, "hold_ratio": avg_hold,
        "n_nodes": n_nodes, "n_conns": n_conns, "trace": trace_frames,
    }


def evaluate_champion_suite(genome: Dict, steps: int, eval_eps: int, device: torch.device) -> Dict:
    pop = PopulationGenomes(1, MAX_H, device)
    pop.load_single_genome(genome, 0)
    r_clean = evaluate_generation_fast(pop, eval_eps, steps, 4, 0.0085, 0.000045, 0.00018, [], record_trace=True)
    r_p1 = evaluate_generation_fast(pop, eval_eps, steps, 4, 0.0092, 0.000045, 0.00018, [int(steps * 0.45)])
    r_p2 = evaluate_generation_fast(pop, eval_eps, steps, 4, 0.0098, 0.000045, 0.00018, [int(steps * 0.35), int(steps * 0.68)])

    # 20% 突触随机剪断: 直接并行 24 个脑损副本 × eval_eps//2 局!
    copies = 24
    pop_l = PopulationGenomes(copies, MAX_H, device)
    for k in range(copies):
        pop_l.load_single_genome(genome, k)
    rl = evaluate_generation_fast(
        pop_l, max(12, eval_eps // 2), steps, 4, 0.0085, 0.000045, 0.00018,
        lesion_drop_prob=0.20, lesion_apply_prob=1.0,
    )
    les_sol = float(rl["solved"].mean())
    les_ord = float(rl["order"].mean())

    clean_sol = float(r_clean["solved"][0])
    p1_sol = float(r_p1["solved"][0])
    p2_sol = float(r_p2["solved"][0])
    hold_clean = float(r_clean["hold_ratio"][0])
    composite = 0.28 * clean_sol + 0.24 * p1_sol + 0.26 * p2_sol + 0.17 * les_sol + 0.05 * hold_clean

    return {
        "eval_4letter_clean": {
            "order": round(float(r_clean["order"][0]), 4),
            "solved_rate": round(clean_sol, 4),
            "survival_rate": round(float(r_clean["survival"][0]), 4),
            "hold_ratio": round(hold_clean, 4),
        },
        "eval_4letter_perturb": {
            "order": round(float(r_p1["order"][0]), 4),
            "solved_rate": round(p1_sol, 4),
            "survival_rate": round(float(r_p1["survival"][0]), 4),
        },
        "eval_4letter_double_perturb": {
            "order": round(float(r_p2["order"][0]), 4),
            "solved_rate": round(p2_sol, 4),
            "survival_rate": round(float(r_p2["survival"][0]), 4),
        },
        "eval_4letter_lesion20": {
            "order": round(les_ord, 4),
            "solved_rate": round(les_sol, 4),
        },
        "composite_score": round(composite, 4),
        "trace": r_clean["trace"],
    }


def run_single_seed(args: argparse.Namespace, seed: int, device: torch.device) -> Dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    pop = PopulationGenomes(args.pop, MAX_H, device)
    stage = 0; active_letters = 2
    c_base = 0.0065; c_conn = 0.000040; c_node = 0.00016
    perturb_steps: List[int] = []
    lesion_drop = 0.0; lesion_apply = 0.0
    stage_streak = 0

    history: List[Dict] = []
    snapshots: List[Dict] = []
    t_start = time.perf_counter()

    elite_k = max(4, int(args.pop * 0.05))
    parent_pool_k = max(12, int(args.pop * 0.25))
    snap_gens = set([0, 1, 5, 15, 30, 50, 80, 120, 160, 220, args.gens - 1])

    print(f"\n===== [物种 seed={seed}] pop={args.pop} × gens={args.gens} × eps={args.episodes} ({args.pop*args.episodes} 平行世界/代) =====", flush=True)
    for gen in range(args.gens):
        gt0 = time.perf_counter()
        metrics = evaluate_generation_fast(
            pop, args.episodes, args.steps, active_letters,
            c_base, c_conn, c_node, perturb_steps, lesion_drop, lesion_apply,
        )
        fit = metrics["fitness"]
        order_idx = torch.argsort(fit, descending=True)
        best_i = int(order_idx[0])

        best_ord = float(metrics["order"][best_i])
        best_sol = float(metrics["solved"][best_i])
        best_hold = float(metrics["hold_ratio"][best_i])
        best_surv = float(metrics["survival"][best_i])
        best_nodes = int(metrics["n_nodes"][best_i])
        best_conns = int(metrics["n_conns"][best_i])
        mean_ord = float(metrics["order"].mean())
        mean_nodes = float(metrics["n_nodes"].float().mean())
        mean_conns = float(metrics["n_conns"].float().mean())
        death_rate = float((metrics["survival"] < 0.98).float().mean())
        gen_ms = (time.perf_counter() - gt0) * 1000.0

        history.append({
            "gen": gen, "stage": stage, "active_letters": active_letters,
            "c_base": round(c_base, 5), "best_fit": round(float(fit[best_i]), 4),
            "best_order": round(best_ord, 4), "best_solved": round(best_sol, 4),
            "best_survival": round(best_surv, 4), "mean_order": round(mean_ord, 4),
            "best_nodes": best_nodes, "best_conns": best_conns,
            "mean_nodes": round(mean_nodes, 2), "mean_conns": round(mean_conns, 2),
            "death_rate": round(death_rate, 3), "gen_ms": round(gen_ms, 1),
        })

        if gen in snap_gens or (stage_streak == 1 and gen > 0):
            snapshots.append({
                "gen": gen, "stage": stage, "active_letters": active_letters,
                "best_order": round(best_ord, 4), "best_solved": round(best_sol, 4),
                "genome": pop.export_individual(best_i),
            })

        if gen % args.log_every == 0 or gen == args.gens - 1:
            elapsed = time.perf_counter() - t_start
            print(
                f"Gen {gen:3d} | S{stage}({active_letters}L) | ord={best_ord:.3f} sol={best_sol:.2f} "
                f"hold={best_hold:.2f} dead={death_rate*100:4.1f}% | "
                f"brain={best_nodes}H/{best_conns}C (avg {mean_nodes:.1f}H/{mean_conns:.1f}C) | "
                f"{gen_ms:5.0f}ms | {elapsed:5.1f}s",
                flush=True,
            )

        if stage == 0 and best_sol >= 0.70 and mean_ord >= 0.62:
            stage_streak += 1
            if stage_streak >= 3:
                stage = 1; active_letters = 3; c_base = 0.0075; stage_streak = 0
                print(f"  >>> [S1] 升至 3 字母随机乱丢, 熵增={c_base:.4f}", flush=True)
        elif stage == 1 and best_sol >= 0.68 and mean_ord >= 0.58:
            stage_streak += 1
            if stage_streak >= 3:
                stage = 2; active_letters = 4; c_base = 0.0084; stage_streak = 0
                print(f"  >>> [S2] 完整 JEPA 4 字母随机乱丢, 熵增={c_base:.4f}", flush=True)
        elif stage == 2 and best_sol >= 0.78 and best_ord >= 0.86:
            stage_streak += 1
            if stage_streak >= 4:
                stage = 3; c_base = 0.0094; perturb_steps = [int(args.steps * 0.45)]; stage_streak = 0
                print(f"  >>> [S3 严冬] 半途踢乱 1 字母 + 熵增={c_base:.4f}", flush=True)
        elif stage == 3 and best_sol >= 0.80 and best_ord >= 0.87:
            stage_streak += 1
            if stage_streak >= 4:
                stage = 4; c_base = 0.0100
                perturb_steps = [int(args.steps * 0.35), int(args.steps * 0.68)]
                lesion_drop = 0.16; lesion_apply = 0.35
                stage_streak = 0
                print(f"  >>> [S4 地狱] 双次踢乱 + 35%个体承受16%断线考验 + 熵增={c_base:.4f}", flush=True)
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
        pop.mutate(elite_mask, gen)

    t_total = time.perf_counter() - t_start
    best_cand = None
    for cand_pos in range(min(6, args.pop)):
        ci = int(order_idx[cand_pos])
        g = pop.export_individual(ci)
        suite = evaluate_champion_suite(g, args.steps, args.eval_episodes, device)
        if best_cand is None or suite["composite_score"] > best_cand["suite"]["composite_score"]:
            best_cand = {"genome": g, "suite": suite}

    s, g = best_cand["suite"], best_cand["genome"]
    print(
        f"[seed={seed} 完赛] {t_total:.1f}s | S{stage} | {g['num_hidden']}H/{g['num_conns']}C | "
        f"纯净={s['eval_4letter_clean']['solved_rate']*100:.1f}% "
        f"单踢={s['eval_4letter_perturb']['solved_rate']*100:.1f}% "
        f"双踢={s['eval_4letter_double_perturb']['solved_rate']*100:.1f}% "
        f"脑损20%={s['eval_4letter_lesion20']['solved_rate']*100:.1f}% "
        f"综合={s['composite_score']:.4f}",
        flush=True,
    )
    return {
        "meta": {
            "title": "Death-Drive JEPA Self-Organizing Growing NN (v2.1 T4 Tournament)",
            "letters": LETTERS, "target_slots": TARGET_SLOTS.tolist(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "pop_size": args.pop, "generations": args.gens,
            "steps_per_ep": args.steps, "episodes_per_gen": args.episodes,
            "total_seconds": round(t_total, 2),
            "avg_gen_ms": round((t_total / max(1, args.gens)) * 1000.0, 2),
            "final_stage": stage, "seed": seed,
            "composite_score": s["composite_score"],
        },
        "eval_4letter_clean": s["eval_4letter_clean"],
        "eval_4letter_perturb": s["eval_4letter_perturb"],
        "eval_4letter_double_perturb": s["eval_4letter_double_perturb"],
        "eval_4letter_lesion20": s["eval_4letter_lesion20"],
        "champion": g, "trace": s["trace"],
        "snapshots": snapshots, "history": history,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--pop", type=int, default=2048)
    p.add_argument("--gens", type=int, default=260)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seeds", type=str, default="42,137,2026")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--out", type=str, default="champion_t4.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    print(f"[启动 v2.1 全张量极速赛马] GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | seeds={seeds}", flush=True)

    t_all = time.perf_counter()
    results = [run_single_seed(args, seed, device) for seed in seeds]
    best = max(results, key=lambda r: r["meta"]["composite_score"])
    best["meta"]["tournament_seeds"] = seeds
    best["meta"]["tournament_total_seconds"] = round(time.perf_counter() - t_all, 2)
    best["meta"]["tournament_summary"] = [
        {
            "seed": r["meta"]["seed"], "stage": r["meta"]["final_stage"],
            "brain": f"{r['champion']['num_hidden']}H/{r['champion']['num_conns']}C",
            "clean": r["eval_4letter_clean"]["solved_rate"],
            "p1": r["eval_4letter_perturb"]["solved_rate"],
            "p2": r["eval_4letter_double_perturb"]["solved_rate"],
            "lesion20": r["eval_4letter_lesion20"]["solved_rate"],
            "composite": r["meta"]["composite_score"],
            "seconds": r["meta"]["total_seconds"],
        }
        for r in results
    ]
    out_path = Path(args.out)
    out_path.write_text(json.dumps(best, ensure_ascii=False), encoding="utf-8")
    print(f"\n🏆 [总冠军 seed={best['meta']['seed']}] 综合分={best['meta']['composite_score']:.4f} | 总耗时={best['meta']['tournament_total_seconds']:.1f}s")
    print(json.dumps(best["meta"]["tournament_summary"], ensure_ascii=False, indent=2))
    print(f"[已导出] {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
