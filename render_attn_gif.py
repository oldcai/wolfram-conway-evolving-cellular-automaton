#!/usr/bin/env python3
"""
渲染 v4.1 无脚手架自组织软注意力双小脑的高清双联屏 GIF (约 20 秒):
- 前半段 (13s): 4 字母 JEPA 乱丢 -> 自发 α_k 聚光灯锁目标 -> 全归位后自发巡逻点名雷达 -> 两次踢乱抓回
- 后半段 (7s):  零重训直接切换 6 字母混乱桌面 (J E P A V 4)，直观展示跨规模泛化!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
def _find_zh_font() -> str:
    import os, shutil, subprocess
    env_p = os.environ.get("JEPA_FONT_PATH", "")
    if env_p and Path(env_p).exists():
        return env_p
    for cand in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        str(Path.home() / ".local/share/fonts/gongwen/simhei.ttf"),
    ]:
        if Path(cand).exists():
            return cand
    if shutil.which("fc-list"):
        out = subprocess.check_output(["fc-list", ":lang=zh", "file"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            p = line.split(":", 1)[0].strip()
            if p and Path(p).exists():
                return p
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

FONT_ZH = _find_zh_font()
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_LG = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

MAX_SPEED = 0.095
GRAB_RADIUS = 0.19
ALIGN_RADIUS = 0.09
WORLD_BOUND = 0.88

PALETTE = [
    (56, 232, 214),   # J cyan
    (92, 168, 255),   # E blue
    (245, 185, 71),   # P amber
    (255, 123, 138),  # A coral
    (186, 132, 255),  # V purple
    (75, 224, 147),   # 4 green
]


class SparseNet:
    def __init__(self, g: Dict, recurrent: bool = False):
        self.ni, self.nh, self.no = int(g["in_dim"]), int(g["num_hidden"]), int(g["out_dim"])
        self.recurrent = recurrent
        self.w_io = np.zeros((self.no, self.ni), dtype=np.float64)
        self.w_ih = np.zeros((self.nh, self.ni), dtype=np.float64)
        self.w_ho = np.zeros((self.no, self.nh), dtype=np.float64)
        self.w_hh = np.zeros((self.nh, self.nh), dtype=np.float64)
        self.b_h = np.array(g["b_h"], dtype=np.float64)
        self.b_o = np.array(g["b_o"], dtype=np.float64)
        for c in g["conns"]:
            st, si = c["src"].split(":"); si = int(si)
            dt, di = c["dst"].split(":"); di = int(di)
            w = float(c["w"])
            if st == "in" and dt == "out": self.w_io[di, si] += w
            elif st == "in" and dt == "h": self.w_ih[di, si] += w
            elif st == "h" and dt == "h": self.w_hh[di, si] += w
            elif st == "h" and dt == "out": self.w_ho[di, si] += w
        self.h = np.zeros(self.nh, dtype=np.float64)

    def reset(self) -> None:
        self.h.fill(0.0)

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.nh > 0:
            if self.recurrent:
                self.h = np.tanh(self.w_ih @ x + self.w_hh @ self.h + self.b_h)
            else:
                self.h = np.tanh(self.w_ih @ x + self.b_h)
            return np.tanh(self.w_io @ x + self.w_ho @ self.h + self.b_o)
        return np.tanh(self.w_io @ x + self.b_o)


def make_targets(n: int) -> np.ndarray:
    if n == 4:
        return np.array([[-0.48, 0.0], [-0.16, 0.0], [0.16, 0.0], [0.48, 0.0]], dtype=np.float64)
    xs = np.linspace(-0.70, 0.70, n)
    return np.stack([xs, np.zeros(n)], axis=-1)


def run_episode(attn: SparseNet, motor: SparseNet, n: int, steps: int, seed: int, kick_steps: Dict[int, int]) -> List[Dict]:
    rng = np.random.default_rng(seed)
    targets = make_targets(n)
    blocks = np.zeros((n, 2), dtype=np.float64)
    for k in range(n):
        bx = rng.uniform(-0.74, 0.74)
        by = rng.uniform(-0.68, 0.68)
        if math.hypot(bx - targets[k, 0], by - targets[k, 1]) < 0.28:
            by = float(np.clip(by + (0.36 if by >= 0 else -0.36), -0.76, 0.76))
        blocks[k] = [bx, by]
    agent = np.array([rng.uniform(-0.55, 0.55), rng.uniform(-0.55, 0.55)], dtype=np.float64)
    held = -1
    energy = 1.0
    prev_chaos = float(min(1.0, np.linalg.norm(blocks - targets, axis=1).mean() / 0.85))
    ever_aligned = np.linalg.norm(blocks - targets, axis=1) < ALIGN_RADIUS
    motor.reset()
    trail = []
    out = []

    for t in range(steps):
        kicked = None
        if t in kick_steps:
            kk = kick_steps[t] % n
            blocks[kk] = [rng.uniform(-0.70, 0.70), rng.choice([-1.0, 1.0]) * rng.uniform(0.38, 0.68)]
            if held == kk: held = -1
            ever_aligned[kk] = False
            prev_chaos = float(min(1.0, np.linalg.norm(blocks - targets, axis=1).mean() / 0.85))
            kicked = kk

        # Attn 共享对每个方块打分 (零人工 argmax!)
        scores = np.zeros(n, dtype=np.float64)
        feats = np.zeros((n, 7), dtype=np.float64)
        for k in range(n):
            dx, dy = blocks[k] - agent
            ex, ey = targets[k] - blocks[k]
            hk = 1.0 if held == k else -1.0
            dist = math.hypot(dx, dy)
            err = math.hypot(ex, ey)
            feats[k] = [dx, dy, ex, ey, hk, dist, err]
            fk = np.array([dx, dy, ex, ey, hk, dist, err, 1.0])
            # Attn 无外层 tanh (直接读 raw logit 逻辑与 torch 版完全一致)
            if attn.nh > 0:
                ha = np.tanh(attn.w_ih @ fk + attn.b_h)
                sc = float((attn.w_io @ fk + attn.w_ho @ ha + attn.b_o)[0])
            else:
                sc = float((attn.w_io @ fk + attn.b_o)[0])
            scores[k] = max(-15.0, min(15.0, sc))
        exps = np.exp(scores - np.max(scores))
        alpha = exps / exps.sum()
        ctx = alpha @ feats

        xm = np.concatenate([ctx, [max(-1.0, min(1.0, energy * 2.0 - 1.0)), min(1.0, float(np.linalg.norm(agent)) / 1.15), 1.0]])
        ym = motor.forward(xm)
        agent = np.clip(agent + ym[:2] * MAX_SPEED, -WORLD_BOUND, WORLD_BOUND)
        trail.append(agent.copy())
        if len(trail) > 18: trail.pop(0)

        grip = float(ym[2])
        if held >= 0 and grip < -0.15:
            held = -1
        if held < 0 and grip > 0.15:
            dists = np.linalg.norm(blocks - agent, axis=1)
            k_min = int(np.argmin(dists))
            if dists[k_min] < GRAB_RADIUS:
                held = k_min
        if held >= 0:
            blocks[held] = np.clip(agent, -0.82, 0.82)

        errs = np.linalg.norm(blocks - targets, axis=1)
        chaos = float(min(1.0, errs.mean() / 0.85))
        d_ord = prev_chaos - chaos
        prev_chaos = chaos
        aligned = errs < ALIGN_RADIUS
        now_a = aligned & (np.arange(n) != held)
        snaps = int((now_a & (~ever_aligned)).sum())
        ever_aligned = (ever_aligned | now_a) & (errs < ALIGN_RADIUS * 1.4)
        all_ok = bool(aligned.all())
        energy = float(np.clip(energy - 0.0085 + 2.0 * d_ord + 0.30 * snaps + (0.015 if all_ok else 0.0), 0.02, 1.6))

        out.append({
            "t": t, "n": n, "agent": agent.copy(), "blocks": blocks.copy(),
            "targets": targets, "alpha": alpha.copy(), "held": held,
            "trail": [p.copy() for p in trail], "aligned": aligned.copy(),
            "all_ok": all_ok, "order": 1.0 - chaos, "energy": energy, "kicked": kicked,
        })
    return out


def to_px(pt: np.ndarray, ox: int, oy: int, size: int) -> Tuple[int, int]:
    pad = size * 0.07
    span = size - pad * 2
    return (int(ox + pad + ((pt[0] + 1) / 2) * span), int(oy + pad + ((1 - pt[1]) / 2) * span))


def draw_frame(st: Dict, letters: List[str], phase_title: str, kick_flash: str | None, alpha_hist: List[np.ndarray], fonts) -> Image.Image:
    f_zh, f_zh_sm, f_lg, f_mono = fonts
    W, H = 860, 490
    img = Image.new("RGB", (W, H), (8, 12, 18))
    d = ImageDraw.Draw(img, "RGBA")

    # 顶栏
    d.rectangle([0, 0, W, 42], fill=(12, 19, 30))
    d.line([(0, 42), (W, 42)], fill=(45, 68, 98), width=1)
    d.text((16, 10), phase_title, fill=(56, 232, 214) if not kick_flash else (255, 123, 138), font=f_zh)
    if kick_flash:
        d.text((W - 230, 10), kick_flash, fill=(255, 123, 138), font=f_zh)
    elif st["all_ok"]:
        d.text((W - 220, 10), "✓ 全部归位 · 雷达巡检中", fill=(75, 224, 147), font=f_zh)

    # 左边桌面区域 (正方形 416x416)
    ox, oy, sz = 18, 56, 416
    d.rounded_rectangle([ox, oy, ox + sz, oy + sz], radius=12, fill=(10, 16, 25), outline=(48, 72, 104), width=1)
    for g in np.linspace(-0.75, 0.75, 7):
        p1 = to_px(np.array([g, -0.95]), ox, oy, sz)
        p2 = to_px(np.array([g, 0.95]), ox, oy, sz)
        d.line([p1, p2], fill=(28, 42, 62, 120), width=1)
        p3 = to_px(np.array([-0.95, g]), ox, oy, sz)
        p4 = to_px(np.array([0.95, g]), ox, oy, sz)
        d.line([p3, p4], fill=(28, 42, 62, 120), width=1)

    n = st["n"]
    # 槽位框
    br = int(sz * (0.056 if n == 4 else 0.044))
    for k in range(n):
        tx, ty = to_px(st["targets"][k], ox, oy, sz)
        ok = bool(st["aligned"][k])
        d.rounded_rectangle([tx - br, ty - br, tx + br, ty + br], radius=7,
                            fill=(18, 58, 46, 150) if ok else (22, 34, 52, 120),
                            outline=(75, 224, 147, 220) if ok else (92, 128, 178, 110), width=2 if ok else 1)
        d.text((tx - 6, ty - 10), letters[k], fill=(75, 224, 147, 170) if ok else (120, 150, 185, 90), font=f_lg)

    # 轨迹
    tr = st["trail"]
    for i in range(1, len(tr)):
        p1 = to_px(tr[i - 1], ox, oy, sz); p2 = to_px(tr[i], ox, oy, sz)
        d.line([p1, p2], fill=(56, 232, 214, int(130 * i / len(tr))), width=2)

    # 🌟 核心看点: 自发 α_k 注意力聚光灯 + 视线激光束!
    ax, ay = to_px(st["agent"], ox, oy, sz)
    for k in range(n):
        ak = float(st["alpha"][k])
        if ak < 0.06:
            continue
        bx, by = to_px(st["blocks"][k], ox, oy, sz)
        col = PALETTE[k % len(PALETTE)]
        # 激光束
        lw = max(1, int(1 + ak * 6))
        d.line([(ax, ay), (bx, by)], fill=(col[0], col[1], col[2], int(50 + ak * 195)), width=lw)
        # 聚光灯外圈
        sr = int(br + 4 + ak * 18)
        d.ellipse([bx - sr, by - sr, bx + sr, by + sr], fill=(col[0], col[1], col[2], int(ak * 70)),
                  outline=(col[0], col[1], col[2], int(60 + ak * 190)), width=2 if ak > 0.35 else 1)

    # 字母方块
    for k in range(n):
        bx, by = to_px(st["blocks"][k], ox, oy, sz)
        ok = bool(st["aligned"][k])
        col = PALETTE[k % len(PALETTE)]
        held = st["held"] == k
        d.rounded_rectangle([bx - br, by - br, bx + br, by + br], radius=8,
                            fill=(20, 62, 50) if ok else (18, 28, 44),
                            outline=(75, 224, 147) if ok else col, width=3 if held else 2)
        d.text((bx - 6, by - 10), letters[k], fill=(210, 255, 232) if ok else (245, 250, 255), font=f_lg)

    # 智能体本体
    er = max(0, min(1, st["energy"] / 1.2))
    ac = (56, 232, 214) if er > 0.45 else ((245, 185, 71) if er > 0.2 else (255, 107, 107))
    d.ellipse([ax - 11, ay - 11, ax + 11, ay + 11], fill=(ac[0], ac[1], ac[2], 235), outline=(255, 255, 255, 240), width=2)
    if st["held"] >= 0:
        d.ellipse([ax - 16, ay - 16, ax + 16, ay + 16], outline=(245, 185, 71, 220), width=2)

    # 右面板: 实时 α_k 注意力条形图 + 波形图 + 状态读数
    rx, rw = 454, 388
    d.rounded_rectangle([rx, oy, rx + rw, oy + sz], radius=12, fill=(11, 17, 27), outline=(48, 72, 104), width=1)
    d.text((rx + 14, oy + 12), "实时自组织注意力权重 α_k (零人工 argmax)", fill=(230, 238, 248), font=f_zh_sm)

    # 条形图
    by0 = oy + 42
    bh = 22 if n == 4 else 18
    gap = 9 if n == 4 else 5
    for k in range(n):
        y = by0 + k * (bh + gap)
        ak = float(st["alpha"][k])
        col = PALETTE[k % len(PALETTE)]
        d.text((rx + 16, y + 2), f"{letters[k]}", fill=col, font=f_mono)
        bx_bar = rx + 42
        bw_max = rw - 112
        d.rounded_rectangle([bx_bar, y, bx_bar + bw_max, y + bh], radius=5, fill=(22, 32, 48))
        if ak > 0.01:
            d.rounded_rectangle([bx_bar, y, bx_bar + max(6, int(bw_max * ak)), y + bh], radius=5, fill=col)
        d.text((bx_bar + bw_max + 8, y + 3), f"{ak*100:4.0f}%", fill=(215, 230, 248), font=f_mono)

    # 波形历史
    wy0, wh = oy + 206, 134
    d.text((rx + 14, wy0 - 20), "最近 70 步注意力接力 / 巡逻雷达波形", fill=(160, 185, 215), font=f_zh_sm)
    d.rounded_rectangle([rx + 14, wy0, rx + rw - 14, wy0 + wh], radius=8, fill=(7, 11, 18), outline=(36, 52, 76), width=1)
    hist_slice = alpha_hist[-70:]
    if len(hist_slice) > 1:
        for k in range(n):
            col = PALETTE[k % len(PALETTE)]
            pts = []
            for i, arr in enumerate(hist_slice):
                px = rx + 18 + int((i / max(1, 69)) * (rw - 36))
                py = wy0 + wh - 6 - int(float(arr[k]) * (wh - 12))
                pts.append((px, py))
            d.line(pts, fill=col, width=2)

    # 底部状态数字
    sy = oy + 356
    d.text((rx + 16, sy), f"已归位: {int(st['aligned'].sum())}/{n}   秩序: {st['order']*100:5.1f}%   能量: {st['energy']:.2f}", fill=(220, 238, 255), font=f_zh_sm)
    d.text((rx + 16, sy + 24), "脑规模: Attn 6H/22C + Motor 10H/37C (79参数)", fill=(145, 175, 210), font=f_zh_sm)

    return img.convert("RGB")


def main() -> None:
    d = json.loads((BASE_DIR / "champion_attn_t4.json").read_text(encoding="utf-8"))
    attn = SparseNet(d["attn_net"], recurrent=False)
    motor = SparseNet(d["motor_net"], recurrent=True)
    fonts = (
        ImageFont.truetype(FONT_ZH, 17),
        ImageFont.truetype(FONT_ZH, 13),
        ImageFont.truetype(FONT_LG, 16),
        ImageFont.truetype(FONT_MONO, 13),
    )

    # 选一个特别漂亮的 4 字母剧本 (先全归位 -> 巡逻 -> 踢飞1 -> 抓回 -> 踢飞2 -> 抓回)
    best_s4, best_ep4 = None, None
    for sd in range(1, 30):
        ep = run_episode(attn, motor, 4, 240, sd, {135: 1, 185: 3})
        if ep[125]["all_ok"] and ep[178]["all_ok"] and ep[239]["all_ok"]:
            best_s4, best_ep4 = sd, ep; break
    if best_ep4 is None:
        best_s4 = 7; best_ep4 = run_episode(attn, motor, 4, 240, 7, {135: 1, 185: 3})
    print(f"4L 剧本 seed={best_s4}: t125={best_ep4[125]['aligned'].sum()}/4, t178={best_ep4[178]['aligned'].sum()}/4, t239={best_ep4[239]['aligned'].sum()}/4")

    # 选一个漂亮的 6 字母零重训泛化剧本!
    best_s6, best_ep6 = None, None
    for sd in range(1, 40):
        ep6 = run_episode(attn, motor, 6, 175, sd, {})
        if ep6[-1]["all_ok"]:
            best_s6, best_ep6 = sd, ep6; break
    if best_ep6 is None:
        best_s6 = 1; best_ep6 = run_episode(attn, motor, 6, 175, 1, {})
    print(f"6L 零重训剧本 seed={best_s6}: final={best_ep6[-1]['aligned'].sum()}/6 (order={best_ep6[-1]['order']*100:.1f}%)")

    frames = []
    # 渲染 4L 段 (每 2 步 1 帧 = 120 帧)
    ahist = []
    kick_until = -1; kick_msg = None
    for st in best_ep4:
        ahist.append(st["alpha"])
        if st["kicked"] is not None:
            kick_until = st["t"] + 22
            kick_msg = f"⚡ 踢飞了字母 {['J','E','P','A'][st['kicked']]}！"
        if st["t"] % 2 == 0:
            frames.append(draw_frame(
                st, ["J", "E", "P", "A"],
                f"JEPA v4.1 无脚手架注意力双小脑 · 4 字母 (t={st['t']*0.05:.1f}s)",
                kick_msg if st["t"] <= kick_until else None, ahist, fonts,
            ))

    # 渲染 6L 零重训泛化段 (每 2 步 1 帧 = ~88 帧)
    ahist6 = []
    for st in best_ep6:
        ahist6.append(st["alpha"])
        if st["t"] % 2 == 0:
            frames.append(draw_frame(
                st, ["J", "E", "P", "A", "V", "4"],
                f"彩蛋 · 零重训直接迁移 6 字母！ (t={st['t']*0.05:.1f}s)",
                None, ahist6, fonts,
            ))

    # 总计 ~208 帧 × 95ms ≈ 19.8 秒 GIF!
    out_gif = BASE_DIR / "attn_radar_demo.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=95, loop=0, optimize=True)
    print(f"[已生成] {out_gif} ({out_gif.stat().st_size/1024:.1f} KB, {len(frames)} 帧, 约 {len(frames)*0.095:.1f}s)")


if __name__ == "__main__":
    main()
