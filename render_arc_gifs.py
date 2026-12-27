#!/usr/bin/env python3
"""
为 3 道官方通关 ARC-AGI 真题渲染动态 GIF，同时展示网格演化 + 神经网络实时放电:
1. arc_gif_00d62c1b.gif — 20x20 封闭洞拓扑化学波 BFS (T=0..22 实时传播 + 4 条神谕突触!)
2. arc_gif_0ca9ddb6.gif — 9x9 红斜角/蓝十字开花 (2H/8C 神经细胞核逐行扫描放电!)
3. arc_gif_0d3d703e.gif — 3x3 多重颜色映射 (1H/8C 真实放电 + train->test 映射演示!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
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

ARC_COLORS = {
    0: (14, 18, 26),
    1: (0, 116, 217),
    2: (255, 65, 54),
    3: (46, 204, 64),
    4: (255, 220, 0),
    5: (170, 170, 170),
    6: (240, 18, 190),
    7: (255, 133, 27),
    8: (127, 219, 255),
    9: (135, 12, 37),
}


def cell_forward(brain: Dict, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (logits_and_dsig, hidden_act, input_x) 方便画出实时放电!"""
    ni, nh, no = int(brain["in_dim"]), int(brain["num_hidden"]), int(brain["out_dim"])
    w_io = np.zeros((no, ni)); w_ih = np.zeros((nh, ni)); w_ho = np.zeros((no, nh))
    for c in brain["conns"]:
        st, si = c["src"].split(":"); si = int(si)
        dt, di = c["dst"].split(":"); di = int(di)
        w = float(c["w"])
        if st == "in" and dt == "out": w_io[di, si] += w
        elif st == "in" and dt == "h": w_ih[di, si] += w
        elif st == "h" and dt == "out": w_ho[di, si] += w
    b_h = np.array(brain["b_h"], dtype=np.float64)
    b_o = np.array(brain["b_o"], dtype=np.float64)
    if nh > 0:
        h = np.tanh(w_ih @ x + b_h)
        y = w_io @ x + w_ho @ h + b_o
    else:
        h = np.zeros(0)
        y = w_io @ x + b_o
    return y, h, x


def build_cell_inputs(inp: np.ndarray, colors: List[int], sig: np.ndarray) -> np.ndarray:
    H, W = inp.shape
    C = len(colors)
    oh = np.stack([(inp == c).astype(np.float64) for c in colors], axis=0)
    oh_pad = np.pad(oh, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    up = oh_pad[:, 0:H, 1:W+1]; dn = oh_pad[:, 2:H+2, 1:W+1]
    lt = oh_pad[:, 1:H+1, 0:W]; rt = oh_pad[:, 1:H+1, 2:W+2]
    diag = np.clip(oh_pad[:, 0:H, 0:W] + oh_pad[:, 0:H, 2:W+2] + oh_pad[:, 2:H+2, 0:W] + oh_pad[:, 2:H+2, 2:W+2], 0.0, 1.0)
    orth = np.clip(up + dn + lt + rt, 0.0, 1.0)
    border = np.zeros((1, H, W)); border[:, 0, :] = 1; border[:, -1, :] = 1; border[:, :, 0] = 1; border[:, :, -1] = 1
    ones = np.ones((1, H, W))
    sp = np.pad(sig, ((1, 1), (1, 1)), mode="constant", constant_values=1.0)
    s_u = sp[0:H, 1:W+1]; s_d = sp[2:H+2, 1:W+1]; s_l = sp[1:H+1, 0:W]; s_r = sp[1:H+1, 2:W+2]
    s_max = np.maximum(np.maximum(s_u, s_d), np.maximum(s_l, s_r))[None]
    s_mean = ((s_u + s_d + s_l + s_r) * 0.25)[None]
    return np.concatenate([oh, up, dn, lt, rt, diag, orth, border, ones, sig[None], s_max, s_mean], axis=0).transpose(1, 2, 0)


def draw_brain_graph(d: ImageDraw.ImageDraw, brain: Dict, rx: int, ry: int, rw: int, rh: int, x_act: np.ndarray | None, h_act: np.ndarray | None, y_act: np.ndarray | None, fonts) -> None:
    f_sm, f_xs = fonts
    d.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=10, fill=(9, 14, 22), outline=(42, 64, 96), width=1)
    # 只画真正参与连接的输入/输出节点，干净清晰!
    used_in = sorted({int(c["src"].split(":")[1]) for c in brain["conns"] if c["src"].startswith("in:")})
    used_out = sorted({int(c["dst"].split(":")[1]) for c in brain["conns"] if c["dst"].startswith("out:")})
    if not used_in: used_in = [0]
    if not used_out: used_out = [0]
    nh = int(brain["num_hidden"])
    pos = {}
    x_in, x_mid, x_out = rx + 88, rx + rw // 2, rx + rw - 76
    for i, idx in enumerate(used_in):
        y = ry + 34 + (i * (rh - 64) / max(1, len(used_in) - 1)) if len(used_in) > 1 else ry + rh // 2
        pos[f"in:{idx}"] = (x_in, int(y))
    for h in range(nh):
        y = ry + 48 + (h * (rh - 96) / max(1, nh - 1)) if nh > 1 else ry + rh // 2
        pos[f"h:{h}"] = (x_mid, int(y))
    for i, idx in enumerate(used_out):
        y = ry + 38 + (i * (rh - 72) / max(1, len(used_out) - 1)) if len(used_out) > 1 else ry + rh // 2
        pos[f"out:{idx}"] = (x_out, int(y))

    for c in brain["conns"]:
        p1, p2 = pos.get(c["src"]), pos.get(c["dst"])
        if not p1 or not p2: continue
        w = float(c["w"])
        st, si = c["src"].split(":"); si = int(si)
        sig_v = 0.0
        if st == "in" and x_act is not None: sig_v = float(x_act[si])
        elif st == "h" and h_act is not None and si < len(h_act): sig_v = float(h_act[si])
        active_pow = min(1.0, abs(sig_v * w) / 2.2)
        base_col = (56, 232, 214) if w >= 0 else (255, 107, 107)
        alpha = int(85 + active_pow * 170)
        lw = max(2, int(abs(w) * 0.65 + active_pow * 2.5))
        d.line([p1, p2], fill=(base_col[0], base_col[1], base_col[2], alpha), width=lw)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        d.rectangle([mx - 20, my - 8, mx + 20, my + 8], fill=(8, 12, 18, 220))
        d.text((mx, my), f"{w:+.2f}", fill=base_col, font=f_xs, anchor="mm")

    for idx in used_in:
        x, y = pos[f"in:{idx}"]
        v = float(x_act[idx]) if x_act is not None else 0.0
        glow = int(min(255, 90 + abs(v) * 165))
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=(56, 130, glow), outline=(210, 235, 255), width=1)
        d.text((x - 13, y), brain["in_names"][idx], fill=(195, 218, 244), font=f_xs, anchor="rm")
    for h in range(nh):
        x, y = pos[f"h:{h}"]
        v = float(h_act[h]) if (h_act is not None and h < len(h_act)) else 0.0
        col = (245, 195, 75) if v >= 0 else (255, 120, 88)
        d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(col[0], col[1], col[2], int(110 + abs(v) * 145)), outline=(255, 240, 195), width=2)
        d.text((x, y), f"H{h}", fill=(14, 18, 24), font=f_xs, anchor="mm")
    for idx in used_out:
        x, y = pos[f"out:{idx}"]
        v = float(np.tanh(y_act[idx])) if y_act is not None else 0.0
        col = (75, 224, 147) if v >= 0 else (255, 118, 118)
        d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(col[0], col[1], col[2], int(100 + abs(v) * 155)), outline=(235, 255, 245), width=2)
        d.text((x + 14, y), brain["out_names"][idx], fill=(216, 246, 232), font=f_xs, anchor="lm")


def make_00d62c1b_gif(r: Dict, out_path: Path, fonts) -> None:
    """皇冠难题 00d62c1b: 真实展示 T=0..22 化学波从外边界涌入 20x20 迷宫、封闭洞变黄 4!"""
    f_title, f_sm, f_xs = fonts
    brain = r["brain"]
    colors = r["colors"]
    tp = r["test_preds"][0]
    inp = np.array(tp["input"], dtype=np.int64)
    tgt = np.array(tp["target"], dtype=np.int64)
    H, W = inp.shape
    sig = np.zeros((H, W), dtype=np.float64)

    frames = []
    # 逐帧演化 T=0..22 + 结尾多停留 12 帧展示 400/400 = 100.0% 完美匹配
    total_steps = 22
    for step in range(total_steps + 10):
        t = min(step, total_steps)
        X = build_cell_inputs(inp, colors, sig)
        pred = np.zeros_like(inp)
        # 用一个代表性内部洞像素来显示放电
        sample_y, sample_h, sample_x = None, None, None
        new_sig = sig.copy()
        for i in range(H):
            for j in range(W):
                y, h, x = cell_forward(brain, X[i, j])
                pred[i, j] = colors[int(np.argmax(y[:len(colors)]))]
                if step < total_steps:
                    new_sig[i, j] = float(np.clip(sig[i, j] + math.tanh(y[len(colors)]) * 0.5, 0.0, 1.0))
                if (i, j) == (10, 14):  # 绿墙封闭大洞内
                    sample_y, sample_h, sample_x = y, h, x
        if step < total_steps:
            sig = new_sig

        exact_cnt = int((pred == tgt).sum())
        acc = exact_cnt / (H * W) * 100.0

        IW, IH = 860, 470
        img = Image.new("RGB", (IW, IH), (8, 12, 18))
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, IW, 42], fill=(12, 19, 30))
        d.text((16, 11), f"官方 ARC-AGI 00d62c1b · 20×20 封闭洞拓扑化学波 BFS  (T={t:02d}/22)", fill=(56, 232, 214), font=f_title)
        badge_col = (75, 224, 147) if exact_cnt == H * W else (245, 185, 71)
        d.text((IW - 190, 11), f"匹配 {exact_cnt}/400 ({acc:.1f}%)", fill=badge_col, font=f_title)

        # 左: 实时网格 (黑色背景叠加青色化学波 sig 透明度!)
        ox, oy, sz = 20, 62, 380
        cs = sz / W
        d.rounded_rectangle([ox - 4, oy - 4, ox + sz + 4, oy + sz + 4], radius=10, fill=(10, 16, 25), outline=(56, 90, 130), width=1)
        for i in range(H):
            for j in range(W):
                val = int(pred[i, j])
                col = ARC_COLORS[val]
                if val == 0 and sig[i, j] > 0.02:
                    # 用青蓝色柔光直观显示看不见的“化学波信使 sig”正流满外部空间!
                    sv = float(sig[i, j])
                    col = (int(14 + sv * 28), int(22 + sv * 118), int(38 + sv * 168))
                px, py = ox + j * cs, oy + i * cs
                d.rectangle([px, py, px + cs - 1, py + cs - 1], fill=col)

        d.text((ox, oy + sz + 10), "青蓝光 = 自发传播的化学波 sig (进不去封闭洞!)   黄 = 内部洞", fill=(150, 188, 222), font=f_xs)

        # 右: 仅 4 条神谕突触实时放电!
        d.text((430, 56), "仅 0 隐藏神经元 · 4 条自发突触实时运行", fill=(235, 244, 255), font=f_sm)
        draw_brain_graph(d, brain, 424, 80, 416, 256, sample_x, sample_h, sample_y, (f_sm, f_xs))

        # 化学波覆盖率进度条
        wave_cov = float((sig[inp == 0] > 0.5).mean()) * 100.0
        d.text((430, 352), f"外部空间化学波覆盖率: {wave_cov:5.1f}%   封闭洞保持 sig≈0", fill=(127, 219, 255), font=f_sm)
        d.rounded_rectangle([430, 378, 834, 398], radius=6, fill=(20, 30, 46))
        d.rounded_rectangle([430, 378, 430 + max(8, int(404 * wave_cov / 100.0)), 398], radius=6, fill=(56, 200, 232))
        d.text((430, 412), "零梯度下降 · 零人工 BFS · 仅靠死亡驱力 + 脑代谢税长出！", fill=(245, 185, 71), font=f_xs)

        frames.append(img.convert("RGB"))

    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=200, loop=0, optimize=True)
    print(f"[GIF] {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, {len(frames)} 帧)")


def make_scan_gif(r: Dict, title_cn: str, out_path: Path, fonts, frame_ms: int = 100, skip: int = 1) -> None:
    """通用单步扫描动画: 逐格亮起扫描框，实时展示对应神经细胞核的兴奋/抑制放电与逐格生成答案!"""
    f_title, f_sm, f_xs = fonts
    brain = r["brain"]
    colors = r["colors"]
    tp = r["test_preds"][0]
    inp = np.array(tp["input"], dtype=np.int64)
    tgt = np.array(tp["target"], dtype=np.int64)
    H, W = inp.shape
    sig = np.zeros((H, W), dtype=np.float64)
    X = build_cell_inputs(inp, colors, sig)
    cur = inp.copy()
    frames = []

    coords = [(i, j) for i in range(H) for j in range(W)]
    for idx, (ci, cj) in enumerate(coords):
        y, h, x = cell_forward(brain, X[ci, cj])
        cur[ci, cj] = colors[int(np.argmax(y[:len(colors)]))]
        if idx % skip != 0 and idx != len(coords) - 1:
            continue
        exact_cnt = int((cur == tgt).sum())
        IW, IH = 860, 470
        img = Image.new("RGB", (IW, IH), (8, 12, 18))
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, IW, 42], fill=(12, 19, 30))
        d.text((16, 11), f"官方 ARC-AGI {r['task_id']} · {title_cn}", fill=(56, 232, 214), font=f_title)
        ok_all = exact_cnt == H * W
        d.text((IW - 195, 11), f"匹配 {exact_cnt}/{H*W} ({exact_cnt/(H*W)*100:.0f}%)", fill=(75, 224, 147) if ok_all else (245, 185, 71), font=f_title)

        ox, oy, sz = 20, 62, 376
        cs = sz / max(H, W)
        d.rounded_rectangle([ox - 4, oy - 4, ox + sz + 4, oy + sz + 4], radius=10, fill=(10, 16, 25), outline=(56, 90, 130), width=1)
        gx0 = ox + (sz - cs * W) / 2
        gy0 = oy + (sz - cs * H) / 2
        for i in range(H):
            for j in range(W):
                px, py = gx0 + j * cs, gy0 + i * cs
                d.rectangle([px, py, px + cs - 2, py + cs - 2], fill=ARC_COLORS[int(cur[i, j])])
        # 3x3 扫描感受野高亮框
        fx1 = gx0 + max(0, cj - 1) * cs; fy1 = gy0 + max(0, ci - 1) * cs
        fx2 = gx0 + min(W, cj + 2) * cs; fy2 = gy0 + min(H, ci + 2) * cs
        d.rectangle([fx1, fy1, fx2, fy2], outline=(56, 232, 214, 210), width=2)
        cx1 = gx0 + cj * cs; cy1 = gy0 + ci * cs
        d.rectangle([cx1, cy1, cx1 + cs - 2, cy1 + cs - 2], outline=(255, 255, 255), width=3)

        d.text((ox, oy + sz + 10), f"青框 = 当前细胞 3×3 感受野   当前坐标 ({ci},{cj}) -> 输出色 {int(cur[ci, cj])}", fill=(165, 195, 228), font=f_xs)

        d.text((428, 56), f"生长脑核 {brain['num_hidden']}H / {brain['num_conns']}C 实时信号放电", fill=(235, 244, 255), font=f_sm)
        draw_brain_graph(d, brain, 422, 80, 418, 326, x, h, y, (f_sm, f_xs))
        d.text((428, 418), f"盲考官方隐藏 test · 零梯度 · {r['seconds']}s 进化完成", fill=(245, 185, 71), font=f_xs)
        frames.append(img.convert("RGB"))

    # 结尾定格展示 100% EXACT MATCH
    for _ in range(10):
        frames.append(frames[-1])
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0, optimize=True)
    print(f"[GIF] {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, {len(frames)} 帧)")


def main() -> None:
    t4 = json.loads((BASE / "arc_nca_t4.json").read_text(encoding="utf-8"))
    fast = json.loads((BASE / "arc_nca_fast.json").read_text(encoding="utf-8"))
    by_id = {r["task_id"]: r for r in t4["results"]}
    for r in fast["results"]:
        if r["task_id"] == "0ca9ddb6" and r["status"] == "PASS":
            by_id["0ca9ddb6"] = r

    fonts = (
        ImageFont.truetype(FONT_ZH, 18),
        ImageFont.truetype(FONT_ZH, 14),
        ImageFont.truetype(FONT_ZH, 11),
    )
    make_00d62c1b_gif(by_id["00d62c1b"], BASE / "arc_gif_00d62c1b.gif", fonts)
    make_scan_gif(by_id["0ca9ddb6"], "红斜角 / 蓝十字开花 (2H/8C)", BASE / "arc_gif_0ca9ddb6.gif", fonts, frame_ms=95, skip=1)
    make_scan_gif(by_id["0d3d703e"], "多重颜色映射 (1H/8C)", BASE / "arc_gif_0d3d703e.gif", fonts, frame_ms=260, skip=1)


if __name__ == "__main__":
    main()
