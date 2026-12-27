#!/usr/bin/env python3
"""解剖并可视化 v4.1 无脚手架自组织软注意力双小脑 (champion_attn_t4.json)。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch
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
plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_zh_font_path).get_name(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw_net_panel(ax, net: dict, title: str, accent: str) -> None:
    ax.set_facecolor("#0e1522")
    ax.set_xlim(-0.22, 1.24)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#2a3c59"); sp.set_linewidth(1.2)
    ax.set_title(title, color="#eef5ff", fontsize=12.5, fontweight="bold", pad=10)

    in_names = net["in_names"]
    out_names = net["out_names"]
    ni, nh, no = net["in_dim"], net["num_hidden"], net["out_dim"]
    pos = {}
    for i in range(ni):
        pos[f"in:{i}"] = (0.14, 0.90 - i * (0.80 / max(1, ni - 1)))
    for i in range(nh):
        y = 0.50 if nh == 1 else (0.88 - i * (0.76 / (nh - 1)))
        x = 0.54 + (-0.07 if i % 2 == 0 else 0.07)
        pos[f"h:{i}"] = (x, y)
    for i in range(no):
        y = 0.50 if no == 1 else (0.72 - i * (0.44 / (no - 1)))
        pos[f"out:{i}"] = (0.98, y)

    for c in sorted(net["conns"], key=lambda x: abs(x["w"])):
        s, d, w = c["src"], c["dst"], float(c["w"])
        p1, p2 = pos[s], pos[d]
        is_hh = s.startswith("h:") and d.startswith("h:")
        col = ("#f5b947" if w >= 0 else "#ff9966") if is_hh else ("#38e8d6" if w >= 0 else "#ff6b6b")
        lw = max(0.9, min(4.2, abs(w) * 0.72))
        alpha = min(0.95, 0.28 + abs(w) / 6.0)
        if s == d:
            ax.add_patch(Circle((p1[0], p1[1] + 0.033), 0.020, fill=False, edgecolor=col, linewidth=lw, alpha=alpha, zorder=2))
            continue
        rad = 0.20 if is_hh else (0.05 if s.startswith("in:") and d.startswith("out:") else 0.02)
        ax.add_patch(FancyArrowPatch(
            p1, p2, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            linewidth=lw, color=col, alpha=alpha, zorder=2, shrinkA=12, shrinkB=12,
        ))
        if abs(w) >= 2.2 or (s.startswith("in:") and d.startswith("out:") and abs(w) >= 1.2):
            mx = p1[0] + (p2[0] - p1[0]) * 0.45
            my = p1[1] + (p2[1] - p1[1]) * 0.45 + (0.012 if rad > 0 else -0.010)
            ax.text(mx, my, f"{w:+.1f}", color="#f5fbff", fontsize=6.8, ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#080d14", edgecolor=col, linewidth=0.5, alpha=0.88), zorder=5)

    for i in range(ni):
        x, y = pos[f"in:{i}"]
        ax.add_patch(Circle((x, y), 0.019, facecolor="#244b7c", edgecolor="#8bc2ff", linewidth=1.4, zorder=4))
        ax.text(x - 0.030, y, in_names[i], color="#b7cbe6", fontsize=8.4, ha="right", va="center")
    for i in range(nh):
        x, y = pos[f"h:{i}"]
        ax.add_patch(Circle((x, y), 0.023, facecolor="#996712", edgecolor="#ffe29c", linewidth=1.5, zorder=4))
        ax.text(x, y, f"H{i}", color="#fff8e6", fontsize=7.5, ha="center", va="center", fontweight="bold", zorder=5)
    for i in range(no):
        x, y = pos[f"out:{i}"]
        ax.add_patch(Circle((x, y), 0.026, facecolor="#185a43", edgecolor=accent, linewidth=1.9, zorder=4))
        ax.text(x + 0.034, y, out_names[i], color="#e3fff1", fontsize=8.8, ha="left", va="center", fontweight="bold")


def main() -> None:
    base = Path(__file__).resolve().parent
    d = json.loads((base / "champion_attn_t4.json").read_text(encoding="utf-8"))
    ag, mg = d["attn_net"], d["motor_net"]
    hist = d["history"]
    trace = d["attn_trace"]

    print("=== Attn 注意力小脑关键直连/强突触 ===")
    for c in sorted(ag["conns"], key=lambda x: -abs(x["w"]))[:10]:
        st, si = c["src"].split(":"); dt, di = c["dst"].split(":")
        sn = ag["in_names"][int(si)] if st == "in" else f"H{si}"
        dn = ag["out_names"][int(di)] if dt == "out" else f"H{di}"
        print(f"  Attn: {sn:6s} -> {dn:10s} w={c['w']:+7.3f}")

    print("\n=== Motor 运动小脑关键直连/强突触 ===")
    for c in sorted(mg["conns"], key=lambda x: -abs(x["w"]))[:12]:
        st, si = c["src"].split(":"); dt, di = c["dst"].split(":")
        sn = mg["in_names"][int(si)] if st == "in" else f"H{si}"
        dn = mg["out_names"][int(di)] if dt == "out" else f"H{di}"
        print(f"  Motor: {sn:9s} -> {dn:5s} w={c['w']:+7.3f}")

    bg = "#080d14"
    fig = plt.figure(figsize=(20, 11.2), dpi=130, facecolor=bg)
    tot_h = ag["num_hidden"] + mg["num_hidden"]
    tot_c = ag["num_conns"] + mg["num_conns"]
    c4 = d["eval_4letter_clean"]
    fig.text(
        0.5, 0.966,
        f"JEPA v4.1 无脚手架自组织注意力双小脑解剖  (Attn {ag['num_hidden']}H/{ag['num_conns']}C + Motor {mg['num_hidden']}H/{mg['num_conns']}C = {tot_c} 突触)",
        ha="center", va="center", color="#eef5ff", fontsize=18.5, fontweight="bold",
    )
    fig.text(
        0.5, 0.935,
        f"零人工 argmax · 零偏心抓取 | 4L纯净={c4['solved_rate']*100:.1f}% (选择性={c4['selectivity']*100:.1f}%) · 单踢={d['eval_4letter_perturb']['solved_rate']*100:.1f}% · 双踢={d['eval_4letter_double_perturb']['solved_rate']*100:.1f}% · 6L零重训={d['eval_6letter_zeroshot']['solved_rate']*100:.1f}% · 8L零重训={d['eval_8letter_zeroshot']['solved_rate']*100:.1f}%",
        ha="center", va="center", color="#7fdcd2", fontsize=11.5,
    )

    ax_a = fig.add_axes([0.025, 0.42, 0.455, 0.46])
    draw_net_panel(ax_a, ag, f"① 视觉注意力小脑 Attn (共享应用于每个方块 | {ag['num_hidden']}H/{ag['num_conns']}C)", "#f5b947")
    ax_m = fig.add_axes([0.515, 0.42, 0.46, 0.46])
    draw_net_panel(ax_m, mg, f"② 运动抓放小脑 Motor (循环记忆 RNN | {mg['num_hidden']}H/{mg['num_conns']}C)", "#5ef0aa")

    # 下左: 真实局内 α_k 注意力权重动态切换曲线
    ax_t = fig.add_axes([0.045, 0.06, 0.44, 0.30], facecolor="#0e1522")
    ts = [f["t"] for f in trace]
    cols = ["#38e8d6", "#5ca8ff", "#f5b947", "#ff7b8a"]
    labels = ["J", "E", "P", "A"]
    for k in range(4):
        al = [f["alpha"][k] for f in trace]
        ax_t.plot(ts, al, color=cols[k], linewidth=1.8, label=f"α({labels[k]})", alpha=0.9)
    ax_t2 = ax_t.twinx()
    ax_t2.plot(ts, [f["aligned"] for f in trace], color="#4be093", linewidth=1.6, linestyle="--", alpha=0.85, label="已归位块数")
    ax_t2.set_ylim(-0.2, 4.4); ax_t2.tick_params(axis="y", colors="#4be093", labelsize=8)
    ax_t.set_ylim(-0.02, 1.05); ax_t.tick_params(colors="#b8cae0", labelsize=8)
    ax_t.set_xlabel("时间步 t (单局真实回放)", color="#9bb2cc", fontsize=9)
    ax_t.set_ylabel("自发注意力权重 α_k", color="#dce8f8", fontsize=9)
    ax_t.set_title("③ 单局内自组织注意力 α_k 动态演进 (零人工 argmax)", color="#eef5ff", fontsize=12, fontweight="bold", pad=8)
    ax_t.legend(loc="upper left", ncol=4, fontsize=7.8, facecolor="#080d14", edgecolor="#2a3c59", labelcolor="#dce8f8")
    for sp in ax_t.spines.values(): sp.set_color("#2a3c59")
    for sp in ax_t2.spines.values(): sp.set_color("#2a3c59")

    # 下右: 680 代生长与归位率曲线
    ax_g = fig.add_axes([0.535, 0.06, 0.43, 0.30], facecolor="#0e1522")
    gens = [x["gen"] for x in hist]
    ax_g.plot(gens, [x["best_order"] * 100 for x in hist], color="#38e8d6", linewidth=1.8, label="最佳秩序 %")
    ax_g.plot(gens, [x["attn_purity"] * 100 for x in hist], color="#f5b947", linewidth=1.6, label="注意纯度 %")
    ax_g.plot(gens, [x["death_rate"] * 100 for x in hist], color="#ff6b6b", linewidth=1.2, linestyle=":", alpha=0.8, label="死亡率 %")
    ax_g2 = ax_g.twinx()
    ax_g2.plot(gens, [x["best_conns"] for x in hist], color="#5ca8ff", linewidth=1.6, alpha=0.9, label="总突触数 C")
    ax_g2.tick_params(axis="y", colors="#5ca8ff", labelsize=8)
    ax_g.tick_params(colors="#b8cae0", labelsize=8)
    ax_g.set_xlabel("进化代数 (Gen 0-319 种子2026 | Gen 320-679 S5精炼)", color="#9bb2cc", fontsize=9)
    ax_g.set_ylabel("百分比 %", color="#38e8d6", fontsize=9)
    ax_g.set_ylim(0, 108)
    ax_g.axvline(320, color="#c2d4ec", linestyle="--", alpha=0.45)
    ax_g.text(326, 98, "S5 精炼续进化", color="#dce8f8", fontsize=8)
    ax_g.set_title("④ 680 代从 0H/0C 自组织生长全过程", color="#eef5ff", fontsize=12, fontweight="bold", pad=8)
    ax_g.legend(loc="lower right", fontsize=7.8, facecolor="#080d14", edgecolor="#2a3c59", labelcolor="#dce8f8")
    for sp in ax_g.spines.values(): sp.set_color("#2a3c59")
    for sp in ax_g2.spines.values(): sp.set_color("#2a3c59")

    out_path = base / "jepa_attn_anatomy.png"
    fig.savefig(out_path, facecolor=bg)
    plt.close(fig)
    print(f"\n[已生成] {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
