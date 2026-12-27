#!/usr/bin/env python3
"""
Death-Drive JEPA Self-Organizing Growing Neural Network (PyTorch Tensor-Masked Engine)

核心原则:
1. 从零生长: 第 0 代为 0 隐藏神经元、0 突触连接、全 0 权重的空白胚芽。
2. 零梯度下降: 无反向传播、无 loss 求导、纯达尔文死亡驱力 + 热力学能量代谢。
3. 按需生长: 活跃神经元与突触越多，每步代谢扣血越重，逼迫网络长出极简高智商回路。
4. 生态阶梯: 环境根据物种存活/有序度自动从 2 字母升级到 4 字母 (J-E-P-A) + 随机踢乱扰动。
5. GPU/CPU 通用: 用掩码张量并行模拟成百上千个桌面世界，Colab 免费 T4 可直接跑数千种群。
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
    "lx", "ly",       # 到当前最乱字母的相对方向
    "sx", "sy",       # 该字母(或手中字母)到秩序槽位的相对方向
    "hold",           # 是否抓着字母 (+1 / -1)
    "near",           # 是否贴近字母可抓 (+1 / -1)
    "aligned",        # 当前字母是否已对齐槽位 (+1 / -1)
    "chaos",          # 桌面整体混乱度/熵 [0, 1]
    "energy",         # 自身剩余能量 [-1, 1] (死亡本体感觉)
    "wall",           # 离桌面中心距离 [0, 1]
    "bias",           # 基础常量 1.0
]
OUT_DIM = 3
OUT_NAMES = ["vx", "vy", "grip"]
MAX_H = 12

# 物理常量 (与 index.html 保持 100% 一致)
MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.09
WORLD_BOUND = 0.88


class PopulationGenomes:
    """用固定槽位张量 + 布尔活跃掩码表达真正的稀疏自生长神经网络。"""

    def __init__(self, pop_size: int, max_h: int, device: torch.device):
        self.pop_size = pop_size
        self.max_h = max_h
        self.device = device

        # 全部从 0 开始: 0 个活跃隐藏神经元, 0 条活跃连接, 0 权重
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
        self.m_io = self.m_io[src_idx].clone()
        self.w_io = self.w_io[src_idx].clone()
        self.m_ih = self.m_ih[src_idx].clone()
        self.w_ih = self.w_ih[src_idx].clone()
        self.m_hh = self.m_hh[src_idx].clone()
        self.w_hh = self.w_hh[src_idx].clone()
        self.m_ho = self.m_ho[src_idx].clone()
        self.w_ho = self.w_ho[src_idx].clone()
        self.b_h = self.b_h[src_idx].clone()
        self.b_o = self.b_o[src_idx].clone()

    def active_counts(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n_nodes = self.node_mask.sum(dim=1)
        n_conns = (
            self.m_io.sum(dim=(1, 2))
            + self.m_ih.sum(dim=(1, 2))
            + self.m_hh.sum(dim=(1, 2))
            + self.m_ho.sum(dim=(1, 2))
        )
        return n_nodes, n_conns

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """批量前向: [B, IN_DIM], [B, MAX_H] -> [B, OUT_DIM], [B, MAX_H]"""
        w_io = self.w_io * self.m_io
        w_ih = self.w_ih * self.m_ih
        w_hh = self.w_hh * self.m_hh
        w_ho = self.w_ho * self.m_ho
        nm = self.node_mask.float()

        h_in = torch.bmm(w_ih, x.unsqueeze(-1)).squeeze(-1)
        h_in = h_in + torch.bmm(w_hh, h_prev.unsqueeze(-1)).squeeze(-1)
        h_in = h_in + self.b_h * nm
        h_new = torch.tanh(h_in) * nm

        y_in = torch.bmm(w_io, x.unsqueeze(-1)).squeeze(-1)
        y_in = y_in + torch.bmm(w_ho, h_new.unsqueeze(-1)).squeeze(-1)
        y_in = y_in + self.b_o
        y = torch.tanh(y_in)
        return y, h_new

    def mutate(self, elite_mask: torch.Tensor, gen: int) -> None:
        """纯达尔文结构生长/凋亡/漂移变异，绝不修改精英个体。"""
        dev = self.device
        P = self.pop_size
        H = self.max_h
        non_elite = ~elite_mask
        idx_pool = torch.nonzero(non_elite, as_tuple=False).squeeze(-1)
        if idx_pool.numel() == 0:
            return
        M = idx_pool.numel()

        # 早期稍微积极萌芽，帮助走出“零连接死胎”阶段；后期稳健生长与剪枝
        early_boost = 1.6 if gen < 25 else 1.0
        p_add_conn = min(0.85, 0.50 * early_boost)
        p_add_node = min(0.35, 0.16 * early_boost)
        p_prune = 0.22
        p_mut_w = 0.85
        p_mut_b = 0.45

        # 1) 权重漂移 (只作用于已长出的活跃连接)
        do_w = torch.rand(M, device=dev) < p_mut_w
        if do_w.any():
            w_idx = idx_pool[do_w]
            k = w_idx.numel()
            scale = 0.35
            for w, m in (
                (self.w_io, self.m_io),
                (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh),
                (self.w_ho, self.m_ho),
            ):
                noise = torch.randn_like(w[w_idx]) * scale
                sparse_update = (torch.rand_like(w[w_idx]) < 0.32) & m[w_idx]
                w[w_idx] = torch.clamp(w[w_idx] + noise * sparse_update.float(), -5.0, 5.0)
                # 极小概率符号翻转/重置，跳出局部高原
                reset = (torch.rand_like(w[w_idx]) < 0.025) & m[w_idx]
                if reset.any():
                    rand_vals = (torch.rand_like(w[w_idx]) * 4.0 - 2.0)
                    w[w_idx] = torch.where(reset, rand_vals, w[w_idx])
                _ = k

        # 偏置微调 (只调活跃隐藏节点和输出端口)
        do_b = torch.rand(M, device=dev) < p_mut_b
        if do_b.any():
            b_idx = idx_pool[do_b]
            bh_upd = (torch.rand_like(self.b_h[b_idx]) < 0.35) & self.node_mask[b_idx]
            self.b_h[b_idx] = torch.clamp(
                self.b_h[b_idx] + torch.randn_like(self.b_h[b_idx]) * 0.25 * bh_upd.float(),
                -3.5, 3.5,
            )
            bo_upd = torch.rand_like(self.b_o[b_idx]) < 0.45
            self.b_o[b_idx] = torch.clamp(
                self.b_o[b_idx] + torch.randn_like(self.b_o[b_idx]) * 0.22 * bo_upd.float(),
                -3.5, 3.5,
            )

        # 2) 新增连接 (每个被选中个体长出 1 条突触)
        do_add_c = torch.rand(M, device=dev) < p_add_conn
        if do_add_c.any():
            c_idx = idx_pool[do_add_c]
            k = c_idx.numel()
            has_h = self.node_mask[c_idx].any(dim=1)
            # 0: io, 1: ih, 2: hh, 3: ho
            conn_type = torch.randint(0, 4, (k,), device=dev)
            conn_type = torch.where(has_h, conn_type, torch.zeros_like(conn_type))
            new_w = torch.randn(k, device=dev) * 1.1
            new_w = torch.clamp(new_w, -3.0, 3.0)

            # io
            sel = conn_type == 0
            if sel.any():
                ii = c_idx[sel]
                o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
                i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
                can = ~self.m_io[ii, o, i]
                if can.any():
                    self.m_io[ii[can], o[can], i[can]] = True
                    self.w_io[ii[can], o[can], i[can]] = new_w[sel][can]

            # ih
            sel = conn_type == 1
            if sel.any():
                ii = c_idx[sel]
                # 随机选一个已激活的隐藏节点
                h_pick = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
                i = torch.randint(0, IN_DIM, (ii.numel(),), device=dev)
                can = ~self.m_ih[ii, h_pick, i]
                if can.any():
                    self.m_ih[ii[can], h_pick[can], i[can]] = True
                    self.w_ih[ii[can], h_pick[can], i[can]] = new_w[sel][can]

            # hh (循环短期记忆连接)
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

            # ho
            sel = conn_type == 3
            if sel.any():
                ii = c_idx[sel]
                h_src = torch.multinomial(self.node_mask[ii].float(), 1).squeeze(-1)
                o = torch.randint(0, OUT_DIM, (ii.numel(),), device=dev)
                can = ~self.m_ho[ii, o, h_src]
                if can.any():
                    self.m_ho[ii[can], o[can], h_src[can]] = True
                    self.w_ho[ii[can], o[can], h_src[can]] = new_w[sel][can]

        # 3) 裂变生长新隐藏神经元 (唤醒一个未激活槽位并接通一条 IO 或直接萌芽连接)
        do_add_n = torch.rand(M, device=dev) < p_add_node
        if do_add_n.any():
            n_idx = idx_pool[do_add_n]
            free_mask = ~self.node_mask[n_idx]
            has_free = free_mask.any(dim=1)
            n_idx = n_idx[has_free]
            if n_idx.numel() > 0:
                free_mask = ~self.node_mask[n_idx]
                h_new = torch.argmax(free_mask.int(), dim=1)
                k = n_idx.numel()
                i_src = torch.randint(0, IN_DIM, (k,), device=dev)
                o_dst = torch.randint(0, OUT_DIM, (k,), device=dev)
                self.node_mask[n_idx, h_new] = True
                self.b_h[n_idx, h_new] = torch.randn(k, device=dev) * 0.25
                # 如果该 (i_src -> o_dst) 已有直连，则裂变插入中间 (NEAT 经典机制)
                had_io = self.m_io[n_idx, o_dst, i_src]
                old_w = self.w_io[n_idx, o_dst, i_src]
                w_in = torch.where(had_io, torch.ones(k, device=dev), torch.randn(k, device=dev) * 1.0)
                w_out = torch.where(had_io, old_w, torch.randn(k, device=dev) * 1.0)
                self.m_ih[n_idx, h_new, i_src] = True
                self.w_ih[n_idx, h_new, i_src] = torch.clamp(w_in, -3.0, 3.0)
                self.m_ho[n_idx, o_dst, h_new] = True
                self.w_ho[n_idx, o_dst, h_new] = torch.clamp(w_out, -3.0, 3.0)
                # 稍微保留弱直连或断开均可，这里按 NEAT 经典方式断开被分裂的旧线
                if had_io.any():
                    self.m_io[n_idx[had_io], o_dst[had_io], i_src[had_io]] = False
                    self.w_io[n_idx[had_io], o_dst[had_io], i_src[had_io]] = 0.0

        # 4) 凋亡剪枝 (去掉冗余突触，帮生物省脑能耗)
        do_p = torch.rand(M, device=dev) < p_prune
        if do_p.any():
            p_idx = idx_pool[do_p]
            for w, m in (
                (self.w_io, self.m_io),
                (self.w_ih, self.m_ih),
                (self.w_hh, self.m_hh),
                (self.w_ho, self.m_ho),
            ):
                active = m[p_idx]
                drop = active & (torch.rand_like(w[p_idx]) < 0.04)
                if drop.any():
                    m_slice = m[p_idx]
                    w_slice = w[p_idx]
                    m_slice[drop] = False
                    w_slice[drop] = 0.0
                    m[p_idx] = m_slice
                    w[p_idx] = w_slice

    def export_individual(self, idx: int) -> Dict:
        """导出单个个体的完整稀疏生长拓扑 JSON (只含已活跃神经元与连接!)"""
        i = int(idx)
        active_h = torch.nonzero(self.node_mask[i], as_tuple=False).squeeze(-1).cpu().tolist()
        h_remap = {old: new for new, old in enumerate(active_h)}

        conns = []
        # io
        for o, inp in torch.nonzero(self.m_io[i], as_tuple=False).cpu().tolist():
            conns.append({"src": f"in:{inp}", "dst": f"out:{o}", "w": round(float(self.w_io[i, o, inp]), 5)})
        # ih
        for h, inp in torch.nonzero(self.m_ih[i], as_tuple=False).cpu().tolist():
            if h in h_remap:
                conns.append({"src": f"in:{inp}", "dst": f"h:{h_remap[h]}", "w": round(float(self.w_ih[i, h, inp]), 5)})
        # hh
        for hd, hs in torch.nonzero(self.m_hh[i], as_tuple=False).cpu().tolist():
            if hd in h_remap and hs in h_remap:
                conns.append({"src": f"h:{h_remap[hs]}", "dst": f"h:{h_remap[hd]}", "w": round(float(self.w_hh[i, hd, hs]), 5)})
        # ho
        for o, hs in torch.nonzero(self.m_ho[i], as_tuple=False).cpu().tolist():
            if hs in h_remap:
                conns.append({"src": f"h:{h_remap[hs]}", "dst": f"out:{o}", "w": round(float(self.w_ho[i, o, hs]), 5)})

        b_h = [round(float(self.b_h[i, h]), 5) for h in active_h]
        b_o = [round(float(self.b_o[i, o]), 5) for o in range(OUT_DIM)]

        return {
            "in_dim": IN_DIM,
            "out_dim": OUT_DIM,
            "in_names": IN_NAMES,
            "out_names": OUT_NAMES,
            "num_hidden": len(active_h),
            "num_conns": len(conns),
            "max_possible_conns": IN_DIM * OUT_DIM + IN_DIM * MAX_H + MAX_H * MAX_H + MAX_H * OUT_DIM,
            "b_h": b_h,
            "b_o": b_o,
            "conns": conns,
        }


def init_batch_worlds(
    batch_size: int,
    active_letters: int,
    device: torch.device,
    seed_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    初始化 batch_size 个随机桌面世界。
    active_letters < 4 时，未参与本阶段的字母预先整齐放置在槽位，降低冷启动灭绝风险。
    """
    targets = TARGET_SLOTS.to(device).unsqueeze(0).expand(batch_size, 4, 2).clone()
    blocks = targets.clone()

    # 随机选择哪些字母要被撒乱 (前 active_letters 个，或者随机子集)
    # 使用随机散落，避免死记硬背开局坐标
    rand_pos = torch.empty(batch_size, 4, 2, device=device)
    rand_pos[..., 0].uniform_(-0.74, 0.74)
    rand_pos[..., 1].uniform_(-0.68, 0.68)

    # 确保初始不是刚好躺在目标槽位
    dist = torch.norm(rand_pos - targets, dim=-1, keepdim=True)
    push = (dist < 0.25).float()
    rand_pos[..., 1] = torch.clamp(
        rand_pos[..., 1] + push.squeeze(-1) * torch.where(rand_pos[..., 1] >= 0, 0.35, -0.35),
        -0.76, 0.76,
    )

    if active_letters >= 4:
        blocks = rand_pos
    else:
        # 每个世界随机选 active_letters 个字母打乱，防止物种只背死 J/E
        scores = torch.rand(batch_size, 4, device=device)
        topk_idx = torch.topk(scores, active_letters, dim=1).indices
        scramble_mask = torch.zeros(batch_size, 4, dtype=torch.bool, device=device)
        scramble_mask.scatter_(1, topk_idx, True)
        blocks = torch.where(scramble_mask.unsqueeze(-1), rand_pos, targets)

    agent = torch.empty(batch_size, 2, device=device)
    agent[:, 0].uniform_(-0.65, 0.65)
    agent[:, 1].uniform_(-0.65, 0.65)

    held = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    return agent, blocks, held, targets


def evaluate_generation(
    pop: PopulationGenomes,
    episodes: int,
    steps: int,
    active_letters: int,
    c_base: float,
    c_conn: float,
    c_node: float,
    perturb_step: int = -1,
    record_best_idx: int | None = None,
) -> Dict:
    """在死亡驱力能量法则下并行运行所有个体的一生。"""
    dev = pop.device
    P = pop.pop_size
    n_nodes, n_conns = pop.active_counts()
    brain_tax = c_conn * n_conns.float() + c_node * n_nodes.float()

    total_survival = torch.zeros(P, device=dev)
    total_final_order = torch.zeros(P, device=dev)
    total_solved = torch.zeros(P, device=dev)
    total_snaps = torch.zeros(P, device=dev)

    best_trace = None
    best_ep_score = -1e9

    for ep in range(episodes):
        agent, blocks, held, targets = init_batch_worlds(P, active_letters, dev, seed_offset=ep)
        energy = torch.ones(P, device=dev)
        alive = torch.ones(P, dtype=torch.bool, device=dev)
        h = torch.zeros(P, pop.max_h, device=dev)
        ever_aligned = (torch.norm(blocks - targets, dim=-1) < ALIGN_RADIUS)
        prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=1) / 0.85, 0.0, 1.0)
        ep_surv = torch.zeros(P, device=dev)
        ep_snaps = torch.zeros(P, device=dev)
        ep_solved = torch.zeros(P, device=dev)

        trace_frames = [] if record_best_idx is not None else None

        for t in range(steps):
            # 天降横祸: 扰动测试 (随机踢乱 1 个字母，检验真·闭环自修复能力)
            if perturb_step > 0 and t == perturb_step:
                pick = torch.randint(0, 4, (P,), device=dev)
                b_idx = torch.arange(P, device=dev)
                kick_x = torch.empty(P, device=dev).uniform_(-0.72, 0.72)
                kick_y = torch.where(
                    torch.rand(P, device=dev) > 0.5,
                    torch.empty(P, device=dev).uniform_(0.35, 0.68),
                    torch.empty(P, device=dev).uniform_(-0.68, -0.35),
                )
                blocks[b_idx, pick, 0] = kick_x
                blocks[b_idx, pick, 1] = kick_y
                # 如果手里刚好抓着那个被踢飞的，松手
                held = torch.where(held == pick, torch.full_like(held, -1), held)
                ever_aligned[b_idx, pick] = False
                prev_chaos = torch.clamp(torch.norm(blocks - targets, dim=-1).mean(dim=1) / 0.85, 0.0, 1.0)

            # 1) 视觉焦点: 没抓时盯最乱(离目标位最远)的字母; 抓着时盯手里那个字母
            slot_err = torch.norm(blocks - targets, dim=-1)  # [P, 4]
            worst_idx = torch.argmax(slot_err, dim=1)
            focus_idx = torch.where(held >= 0, held, worst_idx)
            batch_ar = torch.arange(P, device=dev)
            focus_pos = blocks[batch_ar, focus_idx]          # [P, 2]
            focus_target = targets[batch_ar, focus_idx]      # [P, 2]
            focus_err = slot_err[batch_ar, focus_idx]        # [P]

            # 2) 构建 11 维局部感知向量
            d_letter = focus_pos - agent                     # [P, 2]
            d_slot = focus_target - focus_pos                # [P, 2]
            dist_letter = torch.norm(d_letter, dim=-1)
            is_hold = (held >= 0).float() * 2.0 - 1.0
            is_near = (dist_letter < GRAB_RADIUS).float() * 2.0 - 1.0
            is_aligned = (focus_err < ALIGN_RADIUS).float() * 2.0 - 1.0
            chaos = torch.clamp(slot_err.mean(dim=1) / 0.85, 0.0, 1.0)
            e_norm = torch.clamp(energy * 2.0 - 1.0, -1.0, 1.0)
            wall = torch.clamp(torch.norm(agent, dim=-1) / 1.15, 0.0, 1.0)
            bias = torch.ones(P, device=dev)

            x = torch.stack(
                [
                    d_letter[:, 0], d_letter[:, 1],
                    d_slot[:, 0], d_slot[:, 1],
                    is_hold, is_near, is_aligned,
                    chaos, e_norm, wall, bias,
                ],
                dim=1,
            )

            # 3) 神经前向 (活着的个体才运动)
            y, h_new = pop.forward(x, h)
            h = torch.where(alive.unsqueeze(-1), h_new, h)

            vx = y[:, 0] * MAX_SPEED
            vy = y[:, 1] * MAX_SPEED
            grip = y[:, 2]

            alive_f = alive.float()
            agent[:, 0] = torch.clamp(agent[:, 0] + vx * alive_f, -WORLD_BOUND, WORLD_BOUND)
            agent[:, 1] = torch.clamp(agent[:, 1] + vy * alive_f, -WORLD_BOUND, WORLD_BOUND)

            # 4) 抓取 / 放下物理
            # 松手
            release = alive & (held >= 0) & (grip < -0.15)
            held = torch.where(release, torch.full_like(held, -1), held)

            # 抓取 (空手且 grip > 0.15 且靠近某个字母)
            dists_all = torch.norm(blocks - agent.unsqueeze(1), dim=-1)  # [P, 4]
            # 优先抓未归位中最近的，避免抓着已经摆好的乱挪
            unaligned = (slot_err >= ALIGN_RADIUS)
            pick_dists = torch.where(unaligned, dists_all, dists_all + 0.5)
            nearest_dist, nearest_idx = torch.min(pick_dists, dim=1)
            true_near_dist = dists_all[batch_ar, nearest_idx]
            grab = alive & (held < 0) & (grip > 0.15) & (true_near_dist < GRAB_RADIUS)
            held = torch.where(grab, nearest_idx, held)

            # 手中字母跟随移动
            has_block = alive & (held >= 0)
            if has_block.any():
                hb_idx = batch_ar[has_block]
                hb_blk = held[has_block]
                blocks[hb_idx, hb_blk, 0] = torch.clamp(agent[hb_idx, 0], -0.82, 0.82)
                blocks[hb_idx, hb_blk, 1] = torch.clamp(agent[hb_idx, 1], -0.82, 0.82)

            # 5) 死亡驱力 & 热力学能量账本
            new_err = torch.norm(blocks - targets, dim=-1)
            new_chaos = torch.clamp(new_err.mean(dim=1) / 0.85, 0.0, 1.0)
            delta_order = prev_chaos - new_chaos  # >0 表示桌面更整齐(降低熵)
            prev_chaos = new_chaos

            # 刚归位捕获负熵奖励
            now_aligned = (new_err < ALIGN_RADIUS) & (held.unsqueeze(1) != torch.arange(4, device=dev).unsqueeze(0))
            newly_snapped = now_aligned & (~ever_aligned)
            snap_count = newly_snapped.float().sum(dim=1)
            ever_aligned = ever_aligned | now_aligned
            # 如果字母又被挪歪了，清除标记，防重复刷分
            ever_aligned = ever_aligned & (new_err < ALIGN_RADIUS * 1.4)

            all_aligned = (new_err < ALIGN_RADIUS).all(dim=1)
            move_cost = 0.0025 * (y[:, 0] ** 2 + y[:, 1] ** 2)

            # 接近歪字母给极其微弱的寻物维持能量(防零连接死局), 一旦摆齐持续稳态回血
            approach_bonus = 0.003 * (dist_letter < GRAB_RADIUS).float() * (held < 0).float()

            dE = (
                -c_base
                - brain_tax
                - move_cost
                + 1.65 * delta_order
                + 0.28 * snap_count
                + approach_bonus
                + 0.012 * all_aligned.float()
            )
            energy = torch.clamp(energy + dE * alive_f, 0.0, 1.6)

            ep_surv += alive_f
            ep_snaps += snap_count * alive_f
            ep_solved = torch.where(alive & all_aligned, torch.ones_like(ep_solved), ep_solved)

            # 死亡判定: 能量耗尽立刻死亡!
            alive = alive & (energy > 0.0)

            if trace_frames is not None and ep == 0:
                ri = int(record_best_idx)
                trace_frames.append({
                    "a": [round(float(agent[ri, 0]), 3), round(float(agent[ri, 1]), 3)],
                    "b": [[round(float(blocks[ri, k, 0]), 3), round(float(blocks[ri, k, 1]), 3)] for k in range(4)],
                    "h": int(held[ri]),
                    "e": round(float(energy[ri]), 3),
                    "al": bool(alive[ri]),
                    "c": round(float(new_chaos[ri]), 3),
                })

            if not alive.any():
                break

        final_order = 1.0 - prev_chaos
        total_survival += ep_surv / steps
        total_final_order += final_order
        total_solved += ep_solved
        total_snaps += ep_snaps

        if trace_frames is not None and ep == 0:
            best_trace = trace_frames

    avg_surv = total_survival / episodes
    avg_order = total_final_order / episodes
    avg_solved = total_solved / episodes
    avg_snaps = total_snaps / episodes

    # 综合自然选择适应度: 存活 + 最终低熵秩序 + 全部排齐 + 轻量脑省能微弱偏置
    fitness = (
        0.95 * avg_surv
        + 2.40 * avg_order
        + 1.25 * avg_solved
        + 0.25 * torch.clamp(avg_snaps / 4.0, 0.0, 1.0)
        - 0.0025 * n_conns.float()
        - 0.008 * n_nodes.float()
    )

    return {
        "fitness": fitness,
        "survival": avg_surv,
        "order": avg_order,
        "solved": avg_solved,
        "n_nodes": n_nodes,
        "n_conns": n_conns,
        "trace": best_trace,
    }


def run_evolution(args: argparse.Namespace) -> Dict:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print(f"[Death-Drive JEPA] device={device} | pop={args.pop} | gens={args.gens} | steps={args.steps} | episodes={args.episodes}")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}")

    pop = PopulationGenomes(args.pop, MAX_H, device)

    # 生态阶梯初始状态
    stage = 0
    active_letters = 2 if not args.full_start else 4
    c_base = 0.0065
    c_conn = 0.000045
    c_node = 0.00018
    perturb_step = -1
    stage_streak = 0

    history: List[Dict] = []
    snapshots: List[Dict] = []
    t_start = time.perf_counter()

    elite_k = max(2, int(args.pop * 0.06))
    parent_pool_k = max(8, int(args.pop * 0.28))

    # 在特定节点保存冠军成长快照，方便在网页里拖时间轴回看“如何从 0 长成小脑”
    snap_gens = set([0, 1, 5, 15, 30, 60, 100, 150, 200, 300, 500, 800, 1200, args.gens - 1])

    for gen in range(args.gens):
        gt0 = time.perf_counter()
        metrics = evaluate_generation(
            pop,
            episodes=args.episodes,
            steps=args.steps,
            active_letters=active_letters,
            c_base=c_base,
            c_conn=c_conn,
            c_node=c_node,
            perturb_step=perturb_step,
        )
        fit = metrics["fitness"]
        order_idx = torch.argsort(fit, descending=True)
        best_i = int(order_idx[0])

        best_fit = float(fit[best_i])
        best_ord = float(metrics["order"][best_i])
        best_sol = float(metrics["solved"][best_i])
        best_surv = float(metrics["survival"][best_i])
        best_nodes = int(metrics["n_nodes"][best_i])
        best_conns = int(metrics["n_conns"][best_i])
        mean_ord = float(metrics["order"].mean())
        mean_nodes = float(metrics["n_nodes"].float().mean())
        mean_conns = float(metrics["n_conns"].float().mean())
        death_rate = float((metrics["survival"] < 0.98).float().mean())

        gen_ms = (time.perf_counter() - gt0) * 1000.0
        history.append({
            "gen": gen,
            "stage": stage,
            "active_letters": active_letters,
            "c_base": round(c_base, 5),
            "best_fit": round(best_fit, 4),
            "best_order": round(best_ord, 4),
            "best_solved": round(best_sol, 4),
            "best_survival": round(best_surv, 4),
            "mean_order": round(mean_ord, 4),
            "best_nodes": best_nodes,
            "best_conns": best_conns,
            "mean_nodes": round(mean_nodes, 2),
            "mean_conns": round(mean_conns, 2),
            "death_rate": round(death_rate, 3),
            "gen_ms": round(gen_ms, 1),
        })

        if gen in snap_gens or (stage_streak == 1 and gen > 0):
            snapshots.append({
                "gen": gen,
                "stage": stage,
                "active_letters": active_letters,
                "best_order": round(best_ord, 4),
                "best_solved": round(best_sol, 4),
                "genome": pop.export_individual(best_i),
            })

        if gen % args.log_every == 0 or gen == args.gens - 1:
            elapsed = time.perf_counter() - t_start
            print(
                f"Gen {gen:4d} | S{stage}({active_letters}L) | "
                f"bestOrd={best_ord:.3f} solved={best_sol:.2f} surv={best_surv:.2f} "
                f"death={death_rate*100:4.1f}% | brain={best_nodes}H/{best_conns}C "
                f"(avg {mean_nodes:.1f}H/{mean_conns:.1f}C) | {gen_ms:6.1f}ms | {elapsed:5.1f}s"
            )

        # 生态阶梯升级: 物种变强后，环境自动加大死亡压力与乱度!
        if not args.full_start:
            if stage == 0 and best_sol >= 0.65 and mean_ord >= 0.62:
                stage_streak += 1
                if stage_streak >= 3:
                    stage = 1
                    active_letters = 3
                    c_base = 0.0075
                    stage_streak = 0
                    print(f"  >>> [生态升级] Stage 1: 升至 3 字母随机乱丢, 基础熵增={c_base:.4f}")
            elif stage == 1 and best_sol >= 0.60 and mean_ord >= 0.58:
                stage_streak += 1
                if stage_streak >= 3:
                    stage = 2
                    active_letters = 4
                    c_base = 0.0082
                    stage_streak = 0
                    print(f"  >>> [生态升级] Stage 2: 完整 JEPA 4 字母随机乱丢, 基础熵增={c_base:.4f}")
            elif stage == 2 and best_sol >= 0.65 and best_ord >= 0.85:
                stage_streak += 1
                if stage_streak >= 4:
                    stage = 3
                    c_base = 0.0092
                    perturb_step = int(args.steps * 0.45)
                    stage_streak = 0
                    print(f"  >>> [生态升级] Stage 3: 严冬模式! 半途踢乱 1 字母扰动 + 更高熵增={c_base:.4f}")
            else:
                stage_streak = max(0, stage_streak - 1)

        if gen == args.gens - 1:
            break

        # 自然选择 & 繁殖下一代 (精英原样保留)
        new_src = torch.empty(args.pop, dtype=torch.long, device=device)
        new_src[:elite_k] = order_idx[:elite_k]

        pool = order_idx[:parent_pool_k]
        pick_idx = torch.randint(0, parent_pool_k, (args.pop - elite_k,), device=device)
        new_src[elite_k:] = pool[pick_idx]

        pop.copy_from_indices(new_src)
        elite_mask = torch.zeros(args.pop, dtype=torch.bool, device=device)
        elite_mask[:elite_k] = True
        pop.mutate(elite_mask, gen)

    # 最终在完整 4 字母 JEPA + 严苛随机开局下验收最佳个体!
    t_total = time.perf_counter() - t_start
    final_eval = evaluate_generation(
        pop,
        episodes=max(16, args.eval_episodes),
        steps=args.steps,
        active_letters=4,
        c_base=0.0085,
        c_conn=c_conn,
        c_node=c_node,
        perturb_step=int(args.steps * 0.5) if args.eval_perturb else -1,
    )
    f_idx = int(torch.argmax(final_eval["fitness"]))
    champion_genome = pop.export_individual(f_idx)
    eval_clean = evaluate_generation(
        pop,
        episodes=max(16, args.eval_episodes),
        steps=args.steps,
        active_letters=4,
        c_base=0.0085,
        c_conn=c_conn,
        c_node=c_node,
        perturb_step=-1,
        record_best_idx=f_idx,
    )
    eval_perturb = evaluate_generation(
        pop,
        episodes=max(16, args.eval_episodes),
        steps=args.steps,
        active_letters=4,
        c_base=0.0085,
        c_conn=c_conn,
        c_node=c_node,
        perturb_step=int(args.steps * 0.45),
    )

    result = {
        "meta": {
            "title": "Death-Drive JEPA Self-Organizing Growing NN",
            "letters": LETTERS,
            "target_slots": TARGET_SLOTS.tolist(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "pop_size": args.pop,
            "generations": args.gens,
            "steps_per_ep": args.steps,
            "episodes_per_gen": args.episodes,
            "total_seconds": round(t_total, 2),
            "avg_gen_ms": round((t_total / max(1, args.gens)) * 1000.0, 2),
            "final_stage": stage,
            "seed": args.seed,
        },
        "eval_4letter_clean": {
            "order": round(float(eval_clean["order"][f_idx]), 4),
            "solved_rate": round(float(eval_clean["solved"][f_idx]), 4),
            "survival_rate": round(float(eval_clean["survival"][f_idx]), 4),
        },
        "eval_4letter_perturb": {
            "order": round(float(eval_perturb["order"][f_idx]), 4),
            "solved_rate": round(float(eval_perturb["solved"][f_idx]), 4),
            "survival_rate": round(float(eval_perturb["survival"][f_idx]), 4),
        },
        "champion": champion_genome,
        "trace": eval_clean["trace"],
        "snapshots": snapshots,
        "history": history,
    }

    print(
        f"\n[完成] 总耗时={t_total:.2f}s (均每代 {result['meta']['avg_gen_ms']:.1f}ms) | "
        f"冠军大脑={champion_genome['num_hidden']}隐藏/{champion_genome['num_conns']}连接 "
        f"(占最大容量 {champion_genome['num_conns']/champion_genome['max_possible_conns']*100:.1f}%) | "
        f"4字母纯净成功率={result['eval_4letter_clean']['solved_rate']*100:.1f}% "
        f"(秩序={result['eval_4letter_clean']['order']:.3f}) | "
        f"半途踢乱自修复成功率={result['eval_4letter_perturb']['solved_rate']*100:.1f}% "
        f"(秩序={result['eval_4letter_perturb']['order']:.3f})"
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(f"[已导出] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Death-Drive JEPA 自组织生长神经网络")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--pop", type=int, default=256)
    p.add_argument("--gens", type=int, default=120)
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-perturb", action="store_true")
    p.add_argument("--full-start", action="store_true", help="直接从 4 字母起跑(对比用)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out", type=str, default="champion.json")
    return p.parse_args()


if __name__ == "__main__":
    run_evolution(parse_args())
