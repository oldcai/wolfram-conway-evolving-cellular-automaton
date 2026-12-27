#!/usr/bin/env python3
"""
Death-Drive JEPA v4 — 真正无脚手架 · 自组织软注意力双小脑 (Emergent Entity Attention)

彻底拆掉人工 argmax(err) 脚手架与偏心抓取，同时用生物视网膜对称性实现极简泛化:
1. 👁️ 注意力小脑 Attn (从 0 连接 / 0 权重起步):
   对每个方块 k ∈ {J, E, P, A} 共享同一套稀疏神经突触，输入纯局部特征:
     f_k = [dx_k, dy_k, ex_k, ey_k, held_k, dist_k, err_k, bias] (8 维)
   输出标量显著性打分 score_k -> 经生物侧抑制 softmax(score_k) 得到注意力权重 α_k!
   完全没有人为写 "选最歪的" 或 "选抓着的" — 选谁、何时切换、忽略谁全靠死亡驱力自己进化!
2. 🦾 运动与抓放小脑 Motor (从 0 连接 / 0 权重起步):
   接收聚合视觉 ctx = Σ α_k · f_k (前 7 维) + [energy, wall, bias] (共 10 维)
   输出 [vx, vy, grip]。
3. 物理抓取零偏心:
   空手且 grip > 0.15 时，纯粹抓物理距离最近的方块 (不管它是不是已经归位!)
4. 斩杀躺平僵尸:
   适应度严格以 "低熵净改善 Δorder" 为核心，一动不动的躺平僵尸直接淘汰!
5. 额外惊喜验证:
   在 4 字母 JEPA 上进化完成后，直接 **零重训** 迁移测试 6 字母 (如 J-E-P-A-V-2) 泛化能力!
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
    [[-0.48, 0.0], [-0.16, 0.0], [0.16, 0.0], [0.48, 0.0]],
    dtype=torch.float32,
)

# 每个方块的局部原始感知特征 (8 维)
ATTN_IN = 8
ATTN_NAMES = ["dx", "dy", "ex", "ey", "held", "dist", "err", "bias"]
ATTN_MAX_H = 6

# 聚合后送给 Motor 小脑的特征 (10 维)
MOTOR_IN = 10
MOTOR_NAMES = ["ctx_dx", "ctx_dy", "ctx_ex", "ctx_ey", "ctx_held", "ctx_dist", "ctx_err", "energy", "wall", "bias"]
MOTOR_OUT = 3
MOTOR_OUT_NAMES = ["vx", "vy", "grip"]
MOTOR_MAX_H = 10

MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.09
WORLD_BOUND = 0.88


class SparseNetPop:
    """通用批量稀疏自生长循环/前馈神经网络种群 (严格从 0H / 0C / 0权重起步)。"""

    def __init__(self, pop_size: int, in_dim: int, out_dim: int, max_h: int, device: torch.device, recurrent: bool = False):
        self.P = pop_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.max_h = max_h
        self.device = device
        self.recurrent = recurrent

        self.node_mask = torch.zeros(pop_size, max_h, dtype=torch.bool, device=device)
        self.m_io = torch.zeros(pop_size, out_dim, in_dim, dtype=torch.bool, device=device)
        self.w_io = torch.zeros(pop_size, out_dim, in_dim, dtype=torch.float32, device=device)
        self.m_ih = torch.zeros(pop_size, max_h, in_dim, dtype=torch.bool, device=device)
        self.w_ih = torch.zeros(pop_size, max_h, in_dim, dtype=torch.float32, device=device)
        self.m_ho = torch.zeros(pop_size, out_dim, max_h, dtype=torch.bool, device=device)
        self.w_ho = torch.zeros(pop_size, out_dim, max_h, dtype=torch.float32, device=device)
        self.m_hh = torch.zeros(pop_size, max_h, max_h, dtype=torch.bool, device=device)
        self.w_hh = torch.zeros(pop_size, max_h, max_h, dtype=torch.float32, device=device)
        self.b_h = torch.zeros(pop_size, max_h, dtype=torch.float32, device=device)
        self.b_o = torch.zeros(pop_size, out_dim, dtype=torch.float32, device=device)

    def copy_from(self, idx: torch.Tensor) -> None:
        self.node_mask = self.node_mask[idx].clone()
        self.m_io = self.m_io[idx].clone(); self.w_io = self.w_io[idx].clone()
        self.m_ih = self.m_ih[idx].clone(); self.w_ih = self.w_ih[idx].clone()
        self.m_ho = self.m_ho[idx].clone(); self.w_ho = self.w_ho[idx].clone()
        self.m_hh = self.m_hh[idx].clone(); self.w_hh = self.w_hh[idx].clone()
        self.b_h = self.b_h[idx].clone(); self.b_o = self.b_o[idx].clone()

    def load_one(self, g: Dict, idx: int = 0) -> None:
        self.node_mask[idx].zero_()
        self.m_io[idx].zero_(); self.w_io[idx].zero_()
        self.m_ih[idx].zero_(); self.w_ih[idx].zero_()
        self.m_ho[idx].zero_(); self.w_ho[idx].zero_()
        self.m_hh[idx].zero_(); self.w_hh[idx].zero_()
        self.b_h[idx].zero_(); self.b_o[idx].zero_()
        for h in range(min(self.max_h, g["num_hidden"])):
            self.node_mask[idx, h] = True; self.b_h[idx, h] = float(g["b_h"][h])
        for o in range(self.out_dim):
            self.b_o[idx, o] = float(g["b_o"][o])
        for c in g["conns"]:
            st, si = c["src"].split(":"); si = int(si)
            dt, di = c["dst"].split(":"); di = int(di)
            w = float(c["w"])
            if st == "in" and dt == "out": self.m_io[idx, di, si] = True; self.w_io[idx, di, si] = w
            elif st == "in" and dt == "h": self.m_ih[idx, di, si] = True; self.w_ih[idx, di, si] = w
            elif st == "h" and dt == "h": self.m_hh[idx, di, si] = True; self.w_hh[idx, di, si] = w
            elif st == "h" and dt == "out": self.m_ho[idx, di, si] = True; self.w_ho[idx, di, si] = w

    def counts(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n_h = self.node_mask.sum(dim=1)
        n_c = self.m_io.sum(dim=(1, 2)) + self.m_ih.sum(dim=(1, 2)) + self.m_ho.sum(dim=(1, 2)) + self.m_hh.sum(dim=(1, 2))
        return n_h, n_c

    def prepared(self):
        nm = self.node_mask.float()
        return (
            (self.w_io * self.m_io).transpose(1, 2),
            (self.w_ih * self.m_ih).transpose(1, 2),
            (self.w_ho * self.m_ho).transpose(1, 2),
            (self.w_hh * self.m_hh).transpose(1, 2),
            self.b_h * nm, self.b_o, nm,
        )

    def mutate(self, elite_mask: torch.Tensor, gen: int) -> None:
        dev = self.device
        idx_pool = torch.nonzero(~elite_mask, as_tuple=False).squeeze(-1)
        if idx_pool.numel() == 0:
            return
        M = idx_pool.numel()
        boost = 1.65 if gen < 35 else 1.0

        # 权重漂移
        do_w = torch.rand(M, device=dev) < 0.88
        if do_w.any():
            wi = idx_pool[do_w]
            scale = 0.45 if gen < 140 else 0.25
            for w, m in ((self.w_io, self.m_io), (self.w_ih, self.m_ih), (self.w_ho, self.m_ho), (self.w_hh, self.m_hh)):
                noise = torch.randn_like(w[wi]) * scale
                upd = (torch.rand_like(w[wi]) < 0.35) & m[wi]
                w[wi] = torch.clamp(w[wi] + noise * upd.float(), -8.0, 8.0)
                reset = (torch.rand_like(w[wi]) < 0.025) & m[wi]
                if reset.any():
                    w[wi] = torch.where(reset, torch.rand_like(w[wi]) * 6.0 - 3.0, w[wi])

        do_b = torch.rand(M, device=dev) < 0.45
        if do_b.any():
            bi = idx_pool[do_b]
            bh_u = (torch.rand_like(self.b_h[bi]) < 0.35) & self.node_mask[bi]
            self.b_h[bi] = torch.clamp(self.b_h[bi] + torch.randn_like(self.b_h[bi]) * 0.25 * bh_u.float(), -4.0, 4.0)
            bo_u = torch.rand_like(self.b_o[bi]) < 0.45
            self.b_o[bi] = torch.clamp(self.b_o[bi] + torch.randn_like(self.b_o[bi]) * 0.25 * bo_u.float(), -4.0, 4.0)

        # 加连接
        do_c = torch.rand(M, device=dev) < min(0.85, 0.48 * boost)
        if do_c.any():
            ci = idx_pool[do_c]
            k = ci.numel()
            has_h = self.node_mask[ci].any(dim=1)
            max_t = 4 if self.recurrent else 3
            ct = torch.where(has_h, torch.randint(0, max_t, (k,), device=dev), torch.zeros(k, dtype=torch.long, device=dev))
            nw = torch.clamp(torch.randn(k, device=dev) * 1.4, -4.5, 4.5)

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
            s = ct == 3
            if s.any() and self.recurrent:
                ii = ci[s]; probs = self.node_mask[ii].float()
                hd = torch.multinomial(probs, 1).squeeze(-1); hs = torch.multinomial(probs, 1).squeeze(-1)
                can = ~self.m_hh[ii, hd, hs]
                if can.any(): self.m_hh[ii[can], hd[can], hs[can]] = True; self.w_hh[ii[can], hd[can], hs[can]] = nw[s][can] * 0.55

        # 加隐藏神经元
        do_n = torch.rand(M, device=dev) < min(0.32, 0.14 * boost)
        if do_n.any():
            ni = idx_pool[do_n]
            free = ~self.node_mask[ni]
            ni = ni[free.any(dim=1)]
            if ni.numel() > 0:
                hn = torch.argmax((~self.node_mask[ni]).int(), dim=1)
                k = ni.numel()
                inp = torch.randint(0, self.in_dim, (k,), device=dev)
                o = torch.randint(0, self.out_dim, (k,), device=dev)
                self.node_mask[ni, hn] = True
                self.b_h[ni, hn] = torch.randn(k, device=dev) * 0.3
                self.m_ih[ni, hn, inp] = True; self.w_ih[ni, hn, inp] = torch.clamp(torch.randn(k, device=dev) * 1.2, -4.0, 4.0)
                self.m_ho[ni, o, hn] = True; self.w_ho[ni, o, hn] = torch.clamp(torch.randn(k, device=dev) * 1.2, -4.0, 4.0)

        # 凋亡剪枝
        do_p = torch.rand(M, device=dev) < 0.24
        if do_p.any():
            pi = idx_pool[do_p]
            for w, m in ((self.w_io, self.m_io), (self.w_ih, self.m_ih), (self.w_ho, self.m_ho), (self.w_hh, self.m_hh)):
                drop = m[pi] & (torch.rand_like(w[pi]) < 0.04)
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
            conns.append({"src": f"in:{inp}", "dst": f"out:{o}", "w": round(float(self.w_io[i, o, inp]), 5)})
        for h, inp in torch.nonzero(self.m_ih[i], as_tuple=False).cpu().tolist():
            if h in hmap: conns.append({"src": f"in:{inp}", "dst": f"h:{hmap[h]}", "w": round(float(self.w_ih[i, h, inp]), 5)})
        for hd, hs in torch.nonzero(self.m_hh[i], as_tuple=False).cpu().tolist():
            if hd in hmap and hs in hmap: conns.append({"src": f"h:{hmap[hs]}", "dst": f"h:{hmap[hd]}", "w": round(float(self.w_hh[i, hd, hs]), 5)})
        for o, hs in torch.nonzero(self.m_ho[i], as_tuple=False).cpu().tolist():
            if hs in hmap: conns.append({"src": f"h:{hmap[hs]}", "dst": f"out:{o}", "w": round(float(self.w_ho[i, o, hs]), 5)})
        return {
            "in_dim": self.in_dim, "out_dim": self.out_dim,
            "in_names": in_names, "out_names": out_names,
            "num_hidden": len(active_h), "num_conns": len(conns),
            "b_h": [round(float(self.b_h[i, h]), 5) for h in active_h],
            "b_o": [round(float(self.b_o[i, o]), 5) for o in range(self.out_dim)],
            "conns": conns,
        }


def make_targets(n_blocks: int, device: torch.device) -> torch.Tensor:
    if n_blocks == 4:
        return TARGET_SLOTS.to(device)
    xs = torch.linspace(-0.68, 0.68, n_blocks, device=device)
    ys = torch.zeros(n_blocks, device=device)
    return torch.stack([xs, ys], dim=-1)


def init_worlds(P: int, E: int, n_blocks: int, active_letters: int, device: torch.device):
    t_base = make_targets(n_blocks, device)
    targets = t_base.view(1, 1, n_blocks, 2).expand(P, E, n_blocks, 2)
    rand_pos = torch.empty(P, E, n_blocks, 2, device=device)
    rand_pos[..., 0].uniform_(-0.74, 0.74)
    rand_pos[..., 1].uniform_(-0.68, 0.68)
    dist = torch.norm(rand_pos - targets, dim=-1)
    push = (dist < 0.28).float()
    rand_pos[..., 1] = torch.clamp(rand_pos[..., 1] + push * torch.where(rand_pos[..., 1] >= 0, 0.36, -0.36), -0.78, 0.78)
    if active_letters >= n_blocks:
        blocks = rand_pos
    else:
        scores = torch.rand(P, E, n_blocks, device=device)
        topk = torch.topk(scores, active_letters, dim=-1).indices
        smask = torch.zeros(P, E, n_blocks, dtype=torch.bool, device=device)
        smask.scatter_(2, topk, True)
        blocks = torch.where(smask.unsqueeze(-1), rand_pos, targets)

    agent = torch.empty(P, E, 2, device=device)
    agent[..., 0].uniform_(-0.65, 0.65)
    agent[..., 1].uniform_(-0.65, 0.65)
    held = torch.full((P, E), -1, dtype=torch.long, device=device)
    return agent, blocks, held, targets


def evaluate_dual(
    attn_pop: SparseNetPop,
    motor_pop: SparseNetPop,
    episodes: int,
    steps: int,
    n_blocks: int,
    active_letters: int,
    c_base: float,
    c_conn: float,
    c_node: float,
    perturb_steps: List[int] | None = None,
    record_attn_trace: bool = False,
) -> Dict:
    dev = attn_pop.device
    P, E, K = attn_pop.P, episodes, n_blocks
    p_steps = set(perturb_steps or [])

    ah, ac = attn_pop.counts()
    mh, mc = motor_pop.counts()
    tot_h = ah + mh
    tot_c = ac + mc
    brain_tax = (c_conn * tot_c.float() + c_node * tot_h.float()).unsqueeze(1)

    a_io, a_ih, a_ho, _, a_bh, a_bo, a_nm = attn_pop.prepared()
    m_io, m_ih, m_ho, m_hh, m_bh, m_bo, m_nm = motor_pop.prepared()
    a_bh = a_bh.unsqueeze(1); a_bo = a_bo.unsqueeze(1); a_nm = a_nm.unsqueeze(1)
    m_bh = m_bh.unsqueeze(1); m_bo = m_bo.unsqueeze(1); m_nm = m_nm.unsqueeze(1)

    agent, blocks, held, targets = init_worlds(P, E, K, active_letters, dev)
    energy = torch.ones(P, E, device=dev)
    alive = torch.ones(P, E, dtype=torch.bool, device=dev)
    h_m = torch.zeros(P, E, motor_pop.max_h, device=dev)

    init_err = torch.norm(blocks - targets, dim=-1)
    init_chaos = torch.clamp(init_err.mean(dim=-1) / 0.85, 0.0, 1.0)
    prev_chaos = init_chaos.clone()
    ever_aligned = init_err < ALIGN_RADIUS

    ep_surv = torch.zeros(P, E, device=dev)
    ep_snaps = torch.zeros(P, E, device=dev)
    ep_solved = torch.zeros(P, E, device=dev)
    ep_hold = torch.zeros(P, E, device=dev)
    ep_good_grab = torch.zeros(P, E, device=dev)
    ep_bad_grab = torch.zeros(P, E, device=dev)
    ep_attn_purity = torch.zeros(P, E, device=dev)
    ep_attn_steps = torch.zeros(P, E, device=dev)

    bias_k = torch.ones(P, E * K, 1, device=dev)
    bias_e = torch.ones(P, E, 1, device=dev)
    neg_one = torch.full((P, E), -1, dtype=torch.long, device=dev)
    k_ar = torch.arange(K, device=dev).view(1, 1, K)
    trace = [] if record_attn_trace else None

    for t in range(steps):
        if t in p_steps:
            pick = torch.randint(0, K, (P, E), device=dev)
            pm = k_ar == pick.unsqueeze(-1)
            kx = torch.empty(P, E, device=dev).uniform_(-0.72, 0.72)
            ky = torch.where(torch.rand(P, E, device=dev) > 0.5, torch.empty(P, E, device=dev).uniform_(0.36, 0.68), torch.empty(P, E, device=dev).uniform_(-0.68, -0.36))
            blocks = torch.where(pm.unsqueeze(-1), torch.stack([kx, ky], dim=-1).unsqueeze(2), blocks)
            held = torch.where(held == pick, neg_one, held)
            ever_aligned = ever_aligned & (~pm)
            prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=-1) / 0.85, 0.0, 1.0)

        # ==== 1) 共享视觉注意力小脑 Attn (零人工 argmax!) ====
        d_all = blocks - agent.unsqueeze(2)                 # [P, E, K, 2]
        e_all = targets - blocks                            # [P, E, K, 2]
        held_all = ((k_ar == held.unsqueeze(-1)).float() * 2.0 - 1.0).unsqueeze(-1)  # [P, E, K, 1]
        dist_all = torch.norm(d_all, dim=-1, keepdim=True)  # [P, E, K, 1]
        err_all = torch.norm(e_all, dim=-1, keepdim=True)   # [P, E, K, 1]
        f_flat = torch.cat([d_all, e_all, held_all, dist_all, err_all], dim=-1).reshape(P, E * K, 7)
        f_in = torch.cat([f_flat, bias_k], dim=-1)          # [P, E*K, 8]

        ha = torch.tanh(torch.bmm(f_in, a_ih) + a_bh) * a_nm
        score = (torch.bmm(f_in, a_io) + torch.bmm(ha, a_ho) + a_bo).reshape(P, E, K)
        # 生物侧抑制 softmax (温度固定为 1，尖锐度完全靠 Attn 自己进化出的权重决定!)
        alpha = torch.softmax(torch.clamp(score, -15.0, 15.0), dim=-1)  # [P, E, K]

        # 统计自发涌现出来的“注意力纯度” (看它有多专注未归位或手中方块 — 仅用于观测指标，不喂给网络!)
        true_need = (err_all.squeeze(-1) >= ALIGN_RADIUS) | (k_ar == held.unsqueeze(-1))
        need_mass = (alpha * true_need.float()).sum(dim=-1)
        ep_attn_purity += need_mass * alive.float()
        ep_attn_steps += alive.float()

        # 软聚合视觉上下文 ctx = Σ α_k · f_k
        f_7 = f_flat.reshape(P, E, K, 7)
        ctx = (alpha.unsqueeze(-1) * f_7).sum(dim=2)        # [P, E, 7]

        # ==== 2) 运动与抓放小脑 Motor ====
        e_norm = torch.clamp(energy * 2.0 - 1.0, -1.0, 1.0).unsqueeze(-1)
        wall = torch.clamp(torch.norm(agent, dim=-1, keepdim=True) / 1.15, 0.0, 1.0)
        x_m = torch.cat([ctx, e_norm, wall, bias_e], dim=-1)  # [P, E, 10]
        hm_new = torch.tanh(torch.bmm(x_m, m_ih) + torch.bmm(h_m, m_hh) + m_bh) * m_nm
        y_m = torch.tanh(torch.bmm(x_m, m_io) + torch.bmm(hm_new, m_ho) + m_bo)
        h_m = torch.where(alive.unsqueeze(-1), hm_new, h_m)

        alive_f = alive.float()
        agent = torch.clamp(agent + y_m[..., :2] * (MAX_SPEED * alive_f.unsqueeze(-1)), -WORLD_BOUND, WORLD_BOUND)

        grip = y_m[..., 2]
        held = torch.where(alive & (held >= 0) & (grip < -0.15), neg_one, held)

        # 纯物理无偏心抓取: 只抓离夹爪最近的任何方块!
        d_norm = dist_all.squeeze(-1)
        nearest_dist, nearest_idx = torch.min(d_norm, dim=-1)
        can_grab = alive & (held < 0) & (grip > 0.15) & (nearest_dist < GRAB_RADIUS)
        if can_grab.any():
            e_norm_blk = err_all.squeeze(-1)
            picked_err = (e_norm_blk * (k_ar == nearest_idx.unsqueeze(-1)).float()).sum(dim=-1)
            ep_good_grab += (can_grab & (picked_err >= ALIGN_RADIUS)).float()
            ep_bad_grab += (can_grab & (picked_err < ALIGN_RADIUS)).float()
            held = torch.where(can_grab, nearest_idx, held)

        hm_blk = (k_ar == held.unsqueeze(-1)) & alive.unsqueeze(-1)
        blocks = torch.where(hm_blk.unsqueeze(-1), torch.clamp(agent, -0.82, 0.82).unsqueeze(2), blocks)

        new_err = torch.norm(blocks - targets, dim=-1)
        new_chaos = torch.clamp(new_err.mean(dim=-1) / 0.85, 0.0, 1.0)
        delta_order = prev_chaos - new_chaos
        prev_chaos = new_chaos

        now_aligned = (new_err < ALIGN_RADIUS) & (held.unsqueeze(-1) != k_ar)
        snap_count = (now_aligned & (~ever_aligned)).float().sum(dim=-1)
        ever_aligned = (ever_aligned | now_aligned) & (new_err < ALIGN_RADIUS * 1.4)
        all_aligned = (new_err < ALIGN_RADIUS).all(dim=-1)

        move_cost = 0.0022 * (y_m[..., 0] ** 2 + y_m[..., 1] ** 2)
        dE = -c_base - brain_tax - move_cost + 2.0 * delta_order + 0.30 * snap_count + 0.015 * all_aligned.float()
        energy = torch.clamp(energy + dE * alive_f, 0.0, 1.6)

        ep_surv += alive_f
        ep_snaps += snap_count * alive_f
        ep_hold += (alive & all_aligned).float()
        ep_solved = torch.where(alive & all_aligned, torch.ones_like(ep_solved), ep_solved)
        alive = alive & (energy > 0.0)

        if trace is not None:
            trace.append({
                "t": t,
                "a": [round(float(agent[0, 0, 0]), 3), round(float(agent[0, 0, 1]), 3)],
                "b": [[round(float(blocks[0, 0, k, 0]), 3), round(float(blocks[0, 0, k, 1]), 3)] for k in range(K)],
                "alpha": [round(float(alpha[0, 0, k]), 3) for k in range(K)],
                "held": int(held[0, 0]),
                "order": round(float(1.0 - new_chaos[0, 0]), 3),
                "aligned": int((new_err[0, 0] < ALIGN_RADIUS).sum()),
            })

        if t % 20 == 19 and not alive.any():
            break

    avg_surv = ep_surv.mean(dim=1) / steps
    avg_order = (1.0 - prev_chaos).mean(dim=1)
    # 净改善 Δorder (彻底斩杀躺平僵尸!)
    net_gain = (init_chaos - prev_chaos).mean(dim=1)
    avg_solved = ep_solved.mean(dim=1)
    avg_hold = ep_hold.mean(dim=1) / steps
    avg_good = ep_good_grab.mean(dim=1)
    avg_bad = ep_bad_grab.mean(dim=1)
    avg_purity = (ep_attn_purity / torch.clamp(ep_attn_steps, min=1.0)).mean(dim=1)

    fitness = (
        0.55 * avg_surv
        + 3.20 * net_gain
        + 1.65 * avg_solved
        + 0.75 * avg_hold
        + 0.30 * torch.clamp(ep_snaps.mean(dim=1) / max(1.0, active_letters), 0.0, 1.0)
        - 0.06 * torch.clamp(avg_bad, 0.0, 5.0)
        - 0.0018 * tot_c.float()
        - 0.006 * tot_h.float()
    )
    return {
        "fitness": fitness, "survival": avg_surv, "order": avg_order,
        "net_gain": net_gain, "solved": avg_solved, "hold_ratio": avg_hold,
        "good_grab": avg_good, "bad_grab": avg_bad, "attn_purity": avg_purity,
        "tot_h": tot_h, "tot_c": tot_c, "trace": trace,
    }


def eval_champion_full(attn_g: Dict, motor_g: Dict, steps: int, eval_eps: int, device: torch.device) -> Dict:
    a = SparseNetPop(1, ATTN_IN, 1, ATTN_MAX_H, device, recurrent=False)
    m = SparseNetPop(1, MOTOR_IN, MOTOR_OUT, MOTOR_MAX_H, device, recurrent=True)
    a.load_one(attn_g, 0); m.load_one(motor_g, 0)

    r_4 = evaluate_dual(a, m, eval_eps, steps, 4, 4, 0.0085, 0.00003, 0.00012, [], record_attn_trace=True)
    r_p1 = evaluate_dual(a, m, eval_eps, steps, 4, 4, 0.0092, 0.00003, 0.00012, [int(steps * 0.45)])
    r_p2 = evaluate_dual(a, m, eval_eps, steps, 4, 4, 0.0096, 0.00003, 0.00012, [int(steps * 0.35), int(steps * 0.68)])
    # 零重训惊艳迁移测试: 直接从 4 字母扔进 6 字母混乱桌面!!
    r_6 = evaluate_dual(a, m, eval_eps, int(steps * 1.45), 6, 6, 0.0080, 0.00003, 0.00012, [])
    # 零重训迁移测试: 8 字母!
    r_8 = evaluate_dual(a, m, eval_eps, int(steps * 1.85), 8, 8, 0.0078, 0.00003, 0.00012, [])

    good = float(r_4["good_grab"][0]); bad = float(r_4["bad_grab"][0])
    return {
        "eval_4letter_clean": {
            "solved_rate": round(float(r_4["solved"][0]), 4),
            "order": round(float(r_4["order"][0]), 4),
            "hold_ratio": round(float(r_4["hold_ratio"][0]), 4),
            "attn_purity": round(float(r_4["attn_purity"][0]), 4),
            "good_grab": round(good, 2), "bad_grab": round(bad, 2),
            "selectivity": round(good / max(1e-6, good + bad), 4),
        },
        "eval_4letter_perturb": {"solved_rate": round(float(r_p1["solved"][0]), 4), "order": round(float(r_p1["order"][0]), 4)},
        "eval_4letter_double_perturb": {"solved_rate": round(float(r_p2["solved"][0]), 4), "order": round(float(r_p2["order"][0]), 4)},
        "eval_6letter_zeroshot": {"solved_rate": round(float(r_6["solved"][0]), 4), "order": round(float(r_6["order"][0]), 4)},
        "eval_8letter_zeroshot": {"solved_rate": round(float(r_8["solved"][0]), 4), "order": round(float(r_8["order"][0]), 4)},
        "attn_trace": r_4["trace"],
    }


def run_seed(args: argparse.Namespace, seed: int, device: torch.device) -> Dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    attn_pop = SparseNetPop(args.pop, ATTN_IN, 1, ATTN_MAX_H, device, recurrent=False)
    motor_pop = SparseNetPop(args.pop, MOTOR_IN, MOTOR_OUT, MOTOR_MAX_H, device, recurrent=True)

    stage = 0; active_letters = 1
    c_base = 0.0062; c_conn = 0.00003; c_node = 0.00012
    perturb_steps: List[int] = []
    stage_streak = 0

    history: List[Dict] = []
    t0 = time.perf_counter()
    elite_k = max(6, int(args.pop * 0.05))
    pool_k = max(16, int(args.pop * 0.25))

    print(f"\n===== [v4 自组织软注意力双小脑 · seed={seed}] pop={args.pop} × gens={args.gens} × eps={args.episodes} =====", flush=True)
    for gen in range(args.gens):
        gt0 = time.perf_counter()
        m = evaluate_dual(attn_pop, motor_pop, args.episodes, args.steps, 4, active_letters, c_base, c_conn, c_node, perturb_steps)
        fit = m["fitness"]
        order_idx = torch.argsort(fit, descending=True)
        bi = int(order_idx[0])

        best_ord = float(m["order"][bi])
        best_sol = float(m["solved"][bi])
        best_gain = float(m["net_gain"][bi])
        best_pur = float(m["attn_purity"][bi])
        best_good = float(m["good_grab"][bi])
        best_bad = float(m["bad_grab"][bi])
        best_h = int(m["tot_h"][bi]); best_c = int(m["tot_c"][bi])
        mean_gain = float(m["net_gain"].mean())
        dead = float((m["survival"] < 0.98).float().mean())
        ms = (time.perf_counter() - gt0) * 1000.0

        history.append({
            "gen": gen, "stage": stage, "active_letters": active_letters,
            "best_order": round(best_ord, 4), "best_solved": round(best_sol, 4),
            "best_gain": round(best_gain, 4), "attn_purity": round(best_pur, 4),
            "best_nodes": best_h, "best_conns": best_c, "death_rate": round(dead, 3),
        })

        if gen % args.log_every == 0 or gen == args.gens - 1:
            print(
                f"Gen {gen:3d} | S{stage}({active_letters}L) | sol={best_sol:.2f} ord={best_ord:.3f} gain={best_gain:+.3f} "
                f"attnPur={best_pur*100:4.1f}% g/b={best_good:.1f}/{best_bad:.1f} dead={dead*100:4.1f}% | "
                f"brain={best_h}H/{best_c}C | {ms:4.0f}ms | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

        if stage == 0 and best_sol >= 0.75 and mean_gain >= 0.04:
            if (stage_streak := stage_streak + 1) >= 3:
                stage = 1; active_letters = 2; c_base = 0.0070; stage_streak = 0
                print("  >>> [S1] 升至 2 随机字母! 自组织注意力开始切换目标!", flush=True)
        elif stage == 1 and best_sol >= 0.70 and best_ord >= 0.85:
            if (stage_streak := stage_streak + 1) >= 3:
                stage = 2; active_letters = 3; c_base = 0.0078; stage_streak = 0
                print("  >>> [S2] 升至 3 随机字母!", flush=True)
        elif stage == 2 and best_sol >= 0.70 and best_ord >= 0.85:
            if (stage_streak := stage_streak + 1) >= 3:
                stage = 3; active_letters = 4; c_base = 0.0085; stage_streak = 0
                print("  >>> [S3] 完整 JEPA 4 字母无脚手架全乱!", flush=True)
        elif stage == 3 and best_sol >= 0.78 and best_ord >= 0.88:
            if (stage_streak := stage_streak + 1) >= 4:
                stage = 4; c_base = 0.0092; perturb_steps = [int(args.steps * 0.45)]; stage_streak = 0
                print("  >>> [S4 严冬] 无脚手架 + 半途踢乱 1 字母!", flush=True)
        elif stage == 4 and best_sol >= 0.78 and best_ord >= 0.88:
            if (stage_streak := stage_streak + 1) >= 4:
                stage = 5; c_base = 0.0098; perturb_steps = [int(args.steps * 0.35), int(args.steps * 0.68)]; stage_streak = 0
                print("  >>> [S5 地狱] 无脚手架 + 双次踢乱!", flush=True)
        else:
            stage_streak = max(0, stage_streak - 1)

        if gen == args.gens - 1:
            break

        new_src = torch.empty(args.pop, dtype=torch.long, device=device)
        new_src[:elite_k] = order_idx[:elite_k]
        pool = order_idx[:pool_k]
        new_src[elite_k:] = pool[torch.randint(0, pool_k, (args.pop - elite_k,), device=device)]
        attn_pop.copy_from(new_src); motor_pop.copy_from(new_src)
        em = torch.zeros(args.pop, dtype=torch.bool, device=device); em[:elite_k] = True
        attn_pop.mutate(em, gen); motor_pop.mutate(em, gen)

    t_tot = time.perf_counter() - t0
    best_cand = None
    for pos in range(min(5, args.pop)):
        ci = int(order_idx[pos])
        ag = attn_pop.export_one(ci, ATTN_NAMES, ["attn_score"])
        mg = motor_pop.export_one(ci, MOTOR_NAMES, MOTOR_OUT_NAMES)
        ev = eval_champion_full(ag, mg, args.steps, args.eval_episodes, device)
        sc = 0.30 * ev["eval_4letter_clean"]["solved_rate"] + 0.25 * ev["eval_4letter_perturb"]["solved_rate"] + 0.25 * ev["eval_4letter_double_perturb"]["solved_rate"] + 0.12 * ev["eval_6letter_zeroshot"]["solved_rate"] + 0.08 * ev["eval_8letter_zeroshot"]["solved_rate"]
        if best_cand is None or sc > best_cand["score"]:
            best_cand = {"attn": ag, "motor": mg, "eval": ev, "score": round(sc, 4)}

    ev, ag, mg = best_cand["eval"], best_cand["attn"], best_cand["motor"]
    print(
        f"[seed={seed} 完赛] {t_tot:.1f}s | S{stage} | Attn={ag['num_hidden']}H/{ag['num_conns']}C + Motor={mg['num_hidden']}H/{mg['num_conns']}C | "
        f"4L={ev['eval_4letter_clean']['solved_rate']*100:.1f}%(注意纯度{ev['eval_4letter_clean']['attn_purity']*100:.1f}%, 选择性{ev['eval_4letter_clean']['selectivity']*100:.1f}%) "
        f"单踢={ev['eval_4letter_perturb']['solved_rate']*100:.1f}% 双踢={ev['eval_4letter_double_perturb']['solved_rate']*100:.1f}% "
        f"6L零重训={ev['eval_6letter_zeroshot']['solved_rate']*100:.1f}% 8L零重训={ev['eval_8letter_zeroshot']['solved_rate']*100:.1f}%",
        flush=True,
    )
    return {
        "meta": {
            "title": "Death-Drive JEPA v4 (Scaffold-Free Self-Organized Attention + Motor)",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "pop_size": args.pop, "generations": args.gens,
            "steps_per_ep": args.steps, "episodes_per_gen": args.episodes,
            "total_seconds": round(t_tot, 2), "final_stage": stage,
            "seed": seed, "composite_score": best_cand["score"],
        },
        **ev,
        "attn_net": ag, "motor_net": mg, "history": history,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--pop", type=int, default=2048)
    p.add_argument("--gens", type=int, default=320)
    p.add_argument("--steps", type=int, default=190)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seeds", type=str, default="42,137,2026")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--out", type=str, default="champion_attn_t4.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    print(f"[启动 v4 自组织软注意力双小脑赛马] GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | seeds={seeds}", flush=True)
    t_all = time.perf_counter()
    results = [run_seed(args, s, device) for s in seeds]
    best = max(results, key=lambda r: r["meta"]["composite_score"])
    best["meta"]["tournament_seeds"] = seeds
    best["meta"]["tournament_total_seconds"] = round(time.perf_counter() - t_all, 2)
    best["meta"]["tournament_summary"] = [
        {
            "seed": r["meta"]["seed"], "stage": r["meta"]["final_stage"],
            "attn": f"{r['attn_net']['num_hidden']}H/{r['attn_net']['num_conns']}C",
            "motor": f"{r['motor_net']['num_hidden']}H/{r['motor_net']['num_conns']}C",
            "clean4": r["eval_4letter_clean"]["solved_rate"],
            "p1": r["eval_4letter_perturb"]["solved_rate"],
            "p2": r["eval_4letter_double_perturb"]["solved_rate"],
            "zero6": r["eval_6letter_zeroshot"]["solved_rate"],
            "zero8": r["eval_8letter_zeroshot"]["solved_rate"],
            "attn_purity": r["eval_4letter_clean"]["attn_purity"],
            "score": r["meta"]["composite_score"],
        }
        for r in results
    ]
    Path(args.out).write_text(json.dumps(best, ensure_ascii=False), encoding="utf-8")
    print(f"\n🏆 [v4 总冠军 seed={best['meta']['seed']}] 综合={best['meta']['composite_score']:.4f} | 总耗时={best['meta']['tournament_total_seconds']:.1f}s")
    print(json.dumps(best["meta"]["tournament_summary"], ensure_ascii=False, indent=2))
    print(f"[已导出] {args.out} ({Path(args.out).stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
