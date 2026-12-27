#!/usr/bin/env python3
"""
将 Death-Drive JEPA T4 总冠军 (seed=2026) 的真实稀疏循环神经网络彻底“解剖”并可视化:
1. 左大图: 11 输入 -> 9 隐藏 (含循环记忆弧线) -> 3 输出完整拓扑图 + 真实权重数字
2. 右上: 四块稀疏权重矩阵热力图 (直观对比满屏 0 空位 vs 仅亮 33 格!)
3. 右中: 隐藏/输出偏置向量柱状图
4. 右下: 从第 0 代 (0H/0C) 到第 259 代 (9H/33C) 按需生长曲线 + 五阶生态压力升级线
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
import numpy as np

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

_zh_font_path = _find_zh_font()
font_manager.fontManager.addfont(_zh_font_path)
_zh_name = font_manager.FontProperties(fname=_zh_font_path).get_name()
plt.rcParams["font.sans-serif"] = [_zh_name, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IN_CN = [
    "lx (字母X向)", "ly (字母Y向)", "sx (槽位X向)", "sy (槽位Y向)",
    "hold (抓取中)", "near (贴近)", "align (已对齐)",
    "chaos (混乱度)", "energy (生命)", "wall (离中心)", "bias (常1)",
]
OUT_CN = ["vx (水平速度)", "vy (垂直速度)", "grip (抓/放)"]
IN_SHORT = ["lx", "ly", "sx", "sy", "hold", "near", "align", "chaos", "energy", "wall", "bias"]
OUT_SHORT = ["vx", "vy", "grip"]


def main() -> None:
    base = Path(__file__).resolve().parent
    data = json.loads((base / "champion_t4.json").read_text(encoding="utf-8"))
    g = data["champion"]
    meta = data["meta"]
    hist = data["history"]

    nh = int(g["num_hidden"])
    conns = g["conns"]
    b_h = g["b_h"]
    b_o = g["b_o"]

    # 打印完整真实权重清单
    print(f"=== 总冠军 seed={meta['seed']} ({meta['gpu_name']}) 真实神经网络清单 ===")
    print(f"隐藏神经元: {nh} 个 | 活跃突触: {len(conns)} 条 | 总参数(含偏置): {len(conns) + nh + 3} 个浮点数")
    print(f"稀疏度: 仅占槽位最大容量 {g['max_possible_conns']} 的 {len(conns)/g['max_possible_conns']*100:.1f}%\n")
    groups = {"in->out": [], "in->h": [], "h->h": [], "h->out": []}
    for c in conns:
        k = c["src"].split(":")[0] + "->" + c["dst"].split(":")[0]
        groups[k].append(c)
    for k, lst in groups.items():
        print(f"--- {k} ({len(lst)} 条) ---")
        for c in sorted(lst, key=lambda x: -abs(x["w"])):
            st, si = c["src"].split(":"); si = int(si)
            dt, di = c["dst"].split(":"); di = int(di)
            sn = IN_SHORT[si] if st == "in" else f"H{si}"
            dn = OUT_SHORT[di] if dt == "out" else f"H{di}"
            sign = "兴奋+" if c["w"] >= 0 else "抑制−"
            print(f"  {sn:6s} ──▶ {dn:5s}   w = {c['w']:+8.4f}  ({sign})")
    print("\n--- 偏置 bias ---")
    print("  隐藏层 b_h:", [round(v, 3) for v in b_h])
    print("  输出层 b_o:", {OUT_SHORT[i]: round(v, 3) for i, v in enumerate(b_o)})

    # 拼装矩阵用于热力图
    W_io = np.zeros((3, 11))
    W_ih = np.zeros((nh, 11))
    W_hh = np.zeros((nh, nh))
    W_ho = np.zeros((3, nh))
    for c in conns:
        st, si = c["src"].split(":"); si = int(si)
        dt, di = c["dst"].split(":"); di = int(di)
        w = float(c["w"])
        if st == "in" and dt == "out": W_io[di, si] = w
        elif st == "in" and dt == "h": W_ih[di, si] = w
        elif st == "h" and dt == "h": W_hh[di, si] = w
        elif st == "h" and dt == "out": W_ho[di, si] = w

    # 识别每个隐藏神经元的真实连通度 (输入度 / 输出度)
    in_deg = [0] * nh
    out_deg = [0] * nh
    rec_deg = [0] * nh
    for c in conns:
        st, si = c["src"].split(":"); si = int(si)
        dt, di = c["dst"].split(":"); di = int(di)
        if st == "in" and dt == "h": in_deg[di] += 1
        elif st == "h" and dt == "out": out_deg[si] += 1
        elif st == "h" and dt == "h":
            rec_deg[si] += 1; rec_deg[di] += 1

    # ==================== 开始绘制高清解剖图 ====================
    bg = "#080d14"
    panel_bg = "#0e1522"
    fig = plt.figure(figsize=(20, 11.5), dpi=130, facecolor=bg)

    # 总标题
    fig.text(
        0.5, 0.968,
        f"JEPA 自组织生长神经网络 · 真实内部解剖图  (T4 总冠军 seed={meta['seed']} | {nh} 隐藏神经元 / {len(conns)} 条突触 / {len(conns)+nh+3} 个参数)",
        ha="center", va="center", color="#eef5ff", fontsize=19, fontweight="bold",
    )
    fig.text(
        0.5, 0.938,
        f"100% 稀疏循环神经网络 (Sparse RNN): h_t = tanh(W_ih·x_t + W_hh·h_{{t-1}} + b_h),   y_t = tanh(W_io·x_t + W_ho·h_t + b_o)   |   零梯度下降 · 100局纯净/单踢/双踢全部 100.0%",
        ha="center", va="center", color="#7fdcd2", fontsize=11.5,
    )

    # 左侧大面板: 神经拓扑图
    ax = fig.add_axes([0.025, 0.05, 0.56, 0.82], facecolor=panel_bg)
    ax.set_xlim(-0.25, 1.24)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#2a3c59"); sp.set_linewidth(1.2)
    ax.set_title("① 完整神经连接拓扑（只画真正长出来的突触；数字为真实权重 w）", color="#e6eef8", fontsize=13.5, pad=10, fontweight="bold")

    pos = {}
    for i in range(11):
        pos[f"in:{i}"] = (0.14, 0.92 - i * (0.84 / 10))
    for i in range(nh):
        y = 0.88 - i * (0.76 / max(1, nh - 1))
        x = 0.54 + (-0.065 if i % 2 == 0 else 0.065)
        pos[f"h:{i}"] = (x, y)
    for i in range(3):
        pos[f"out:{i}"] = (0.98, 0.72 - i * 0.22)

    # 先画连接 + 权重标注
    for c in sorted(conns, key=lambda x: abs(x["w"])):
        s, d, w = c["src"], c["dst"], float(c["w"])
        p1, p2 = pos[s], pos[d]
        is_hh = s.startswith("h:") and d.startswith("h:")
        is_io = s.startswith("in:") and d.startswith("out:")
        if is_hh:
            col = "#f5b947" if w >= 0 else "#ff8e66"
            alpha = 0.78
        else:
            col = "#38e8d6" if w >= 0 else "#ff6b6b"
            alpha = min(0.95, 0.28 + abs(w) / 4.2)
        lw = max(0.9, min(5.0, abs(w) * 1.15))

        if s == d:
            # 自循环记忆环
            circ = Circle((p1[0], p1[1] + 0.036), 0.022, fill=False, edgecolor=col, linewidth=lw, alpha=alpha, zorder=2)
            ax.add_patch(circ)
            ax.text(p1[0], p1[1] + 0.065, f"{w:+.2f}", color=col, fontsize=7.5, ha="center", va="bottom", fontweight="bold")
            continue

        rad = 0.22 if is_hh else (0.06 if is_io else 0.02)
        arrow = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5,head_width=3",
            linewidth=lw, color=col, alpha=alpha, zorder=2,
            shrinkA=14, shrinkB=14,
        )
        ax.add_patch(arrow)

        # 只给最强/核心连接标文字，避免画面糊成一团
        if is_io or abs(w) >= 1.05:
            t_pos = 0.42 if is_io else 0.50
            mx = p1[0] + (p2[0] - p1[0]) * t_pos
            my = p1[1] + (p2[1] - p1[1]) * t_pos + (0.015 if rad > 0 else -0.012)
            ax.text(
                mx, my, f"{w:+.2f}",
                color="#f4fbff", fontsize=7.8, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#080d14", edgecolor=col, linewidth=0.6, alpha=0.88),
                zorder=5,
            )

    # 输入节点
    for i in range(11):
        x, y = pos[f"in:{i}"]
        ax.add_patch(Circle((x, y), 0.020, facecolor="#244b7c", edgecolor="#8bc2ff", linewidth=1.6, zorder=4))
        ax.text(x, y, str(i), color="#eef6ff", fontsize=8, ha="center", va="center", fontweight="bold", zorder=5)
        ax.text(x - 0.032, y, IN_CN[i], color="#b7cbe6", fontsize=9.2, ha="right", va="center")

    # 隐藏节点
    for i in range(nh):
        x, y = pos[f"h:{i}"]
        dead_node = (in_deg[i] == 0 and rec_deg[i] == 0) or (out_deg[i] == 0 and rec_deg[i] == 0)
        fc = "#3c3424" if dead_node else "#a67014"
        ec = "#7d725b" if dead_node else "#ffe29c"
        ax.add_patch(Circle((x, y), 0.025, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=4))
        ax.text(x, y, f"H{i}", color="#fff8e6", fontsize=8.5, ha="center", va="center", fontweight="bold", zorder=5)
        ax.text(x, y - 0.038, f"b={b_h[i]:+.2f}", color="#a79873", fontsize=7, ha="center", va="top")

    # 输出节点
    for i in range(3):
        x, y = pos[f"out:{i}"]
        ax.add_patch(Circle((x, y), 0.027, facecolor="#185a43", edgecolor="#5ef0aa", linewidth=2.0, zorder=4))
        ax.text(x, y, OUT_SHORT[i], color="#e8fff4", fontsize=7.8, ha="center", va="center", fontweight="bold", zorder=5)
        ax.text(x + 0.036, y + 0.009, OUT_CN[i], color="#d8f6e8", fontsize=9.8, ha="left", va="center", fontweight="bold")
        ax.text(x + 0.036, y - 0.019, f"偏置 b = {b_o[i]:+.3f}", color="#78c49e", fontsize=8, ha="left", va="center")

    # 图例说明
    legend_y = 0.015
    ax.text(-0.22, legend_y, "青线=兴奋突触(+)   红线=抑制突触(-)   黄弧=循环记忆(h→h)   线越粗权重绝对值越大   (仅部分强突触与反射弧标数值)", color="#8ea3be", fontsize=8.6, va="center")

    # 右上: 合并稀疏权重矩阵热力图 (直观展示“满屏是0，只亮33格”!)
    ax_hm = fig.add_axes([0.625, 0.54, 0.345, 0.32], facecolor=panel_bg)
    # 拼成 (nh + 3) x (11 + nh) 的总权重矩阵 [ [W_ih, W_hh], [W_io, W_ho] ]
    M = np.zeros((nh + 3, 11 + nh))
    M[:nh, :11] = W_ih
    M[:nh, 11:] = W_hh
    M[nh:, :11] = W_io
    M[nh:, 11:] = W_ho
    im = ax_hm.imshow(M, cmap="RdBu", vmin=-4.5, vmax=4.5, aspect="auto", interpolation="nearest")
    # 画出零值空位的淡淡网格
    for r in range(M.shape[0]):
        for c_i in range(M.shape[1]):
            if M[r, c_i] == 0:
                ax_hm.add_patch(Rectangle((c_i - 0.5, r - 0.5), 1, 1, facecolor="#0b111c", edgecolor="#182334", linewidth=0.5))
            else:
                ax_hm.text(c_i, r, f"{M[r, c_i]:+.1f}", color="#ffffff" if abs(M[r, c_i]) > 1.8 else "#0b111c",
                           fontsize=6.5, ha="center", va="center", fontweight="bold")
    # 分界线
    ax_hm.axhline(nh - 0.5, color="#f5b947", linewidth=1.6, linestyle="--")
    ax_hm.axvline(11 - 0.5, color="#f5b947", linewidth=1.6, linestyle="--")
    ax_hm.set_xticks(range(11 + nh))
    ax_hm.set_xticklabels(IN_SHORT + [f"H{i}" for i in range(nh)], fontsize=7.6, color="#b8cae0", rotation=45, ha="right")
    ax_hm.set_yticks(range(nh + 3))
    ax_hm.set_yticklabels([f"H{i}" for i in range(nh)] + OUT_SHORT, fontsize=8, color="#b8cae0")
    ax_hm.set_title("② 真实稀疏权重矩阵热力图（深黑=未生长的0，仅亮33格！）", color="#e6eef8", fontsize=12.5, pad=22, fontweight="bold")
    ax_hm.text(5, -0.78, "来自 11 个输入", color="#7ab8ff", fontsize=8, ha="center")
    ax_hm.text(11 + nh / 2 - 0.5, -0.78, "来自循环记忆 H", color="#f5b947", fontsize=8, ha="center")
    for sp in ax_hm.spines.values():
        sp.set_color("#2a3c59")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cbar.ax.tick_params(colors="#a8bdd6", labelsize=8)
    cbar.set_label("权重 w (红=负/抑制, 蓝=正/兴奋)", color="#a8bdd6", fontsize=8)

    # 右中: 偏置向量 + 参数对比
    ax_b = fig.add_axes([0.625, 0.30, 0.345, 0.16], facecolor=panel_bg)
    b_labels = [f"H{i}" for i in range(nh)] + OUT_SHORT
    b_vals = list(b_h) + list(b_o)
    b_cols = ["#38e8d6" if v >= 0 else "#ff6b6b" for v in b_vals]
    bars = ax_b.bar(range(len(b_vals)), b_vals, color=b_cols, alpha=0.88, edgecolor="#1c2738")
    ax_b.axhline(0, color="#6d829f", linewidth=0.9)
    ax_b.axvline(nh - 0.5, color="#f5b947", linewidth=1.2, linestyle="--")
    ax_b.set_xticks(range(len(b_vals)))
    ax_b.set_xticklabels(b_labels, color="#b8cae0", fontsize=8.5)
    ax_b.tick_params(axis="y", colors="#8ea3be", labelsize=8)
    ax_b.set_title("③ 神经元偏置参数 b（与 33 个突触权重合计仅 45 个浮点数）", color="#e6eef8", fontsize=11.5, pad=6, fontweight="bold")
    for sp in ax_b.spines.values():
        sp.set_color("#2a3c59")

    # 右下: 按需生长曲线 (Gen 0 -> 259)
    ax_g = fig.add_axes([0.625, 0.05, 0.345, 0.185], facecolor=panel_bg)
    gens = [d["gen"] for d in hist]
    conns_h = [d["best_conns"] for d in hist]
    nodes_h = [d["best_nodes"] for d in hist]
    ord_h = [d["best_order"] * 100 for d in hist]
    ax_g.plot(gens, conns_h, color="#f5b947", linewidth=2.1, label="活跃突触数 C")
    ax_g.plot(gens, nodes_h, color="#5ca8ff", linewidth=1.9, label="隐藏神经元 H")
    ax_g2 = ax_g.twinx()
    ax_g2.plot(gens, ord_h, color="#38e8d6", linewidth=1.8, linestyle="--", label="秩序度 %")
    ax_g2.set_ylim(0, 108)
    ax_g2.tick_params(axis="y", colors="#38e8d6", labelsize=8)
    ax_g.tick_params(colors="#b8cae0", labelsize=8)
    ax_g.set_xlabel("进化代数 (Generation) — 严格从 0H / 0C 起步", color="#9bb2cc", fontsize=8.5)
    ax_g.set_ylabel("数量", color="#f5b947", fontsize=8.5)
    ax_g.set_title("④ 它不是“大网络剪枝”，而是从 0 按需长出来的", color="#e6eef8", fontsize=11.5, pad=6, fontweight="bold")
    # 标注生态阶段升级
    last_s = -1
    for d in hist:
        if d["stage"] > last_s:
            last_s = d["stage"]
            if last_s > 0:
                ax_g.axvline(d["gen"], color="#ff7b8a", alpha=0.35, linestyle=":")
                ax_g.text(d["gen"] + 2, max(conns_h) * 0.90, f"S{last_s}", color="#ff9ea8", fontsize=7.5, fontweight="bold")
    ax_g.legend(loc="lower right", fontsize=7.8, facecolor="#0b111c", edgecolor="#2a3c59", labelcolor="#dce8f8")
    for sp in ax_g.spines.values():
        sp.set_color("#2a3c59")
    for sp in ax_g2.spines.values():
        sp.set_color("#2a3c59")

    out_exp = base / "jepa_brain_anatomy.png"
    fig.savefig(out_exp, facecolor=bg)
    plt.close(fig)
    print(f"\n[已生成高清解剖图] {out_exp} ({out_exp.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
