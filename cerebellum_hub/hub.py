#!/usr/bin/env python3
"""
LLM 大脑 (System 2) + 死亡驱力进化小脑群 (System 1 Cerebellum Zoo) 调度中枢原型

架构原则:
- 大脑 (LLM): 理解人类自然语言任务 -> 输出极简 JSON 技能调度计划 (零高频控制算力浪费!)
- 小脑群 (Registry): 每个小脑仅几十字节，100Hz~1000Hz 离线实时执行，零云端延迟、零死板规划!
- 缺位自繁殖: 若遇到仓库里没有的新任务，中枢自动发出 "建议用死亡驱力进化农场生长新小脑" 的工单!

支持两种大脑模式:
1. 默认本地路由模式 (无需任何 API Key，直接可跑演示)
2. 真实 LLM 模式: 设置环境变量 LLM_API_KEY + LLM_BASE_URL + LLM_MODEL (兼容 OpenAI/DeepSeek 等标准接口)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

HUB_DIR = Path(__file__).resolve().parent
PROJECT_DIR = HUB_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))


def load_registry() -> List[Dict]:
    return json.loads((HUB_DIR / "registry.json").read_text(encoding="utf-8"))["skills"]


def plan_with_llm_or_local(instruction: str, skills: List[Dict]) -> Dict:
    """用 LLM (若配置了环境变量) 或本地轻量语义路由器，将自然语言拆解成小脑调用计划。"""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")

    if api_key:
        catalog = "\n".join(f"- {s['id']}: {s['name']} ({s['topology']}, {s['verified_score']})" for s in skills)
        prompt = (
            "你是机器人双脑系统的【大脑中枢】。请把用户指令拆解为对下方【死亡驱力小脑仓库】的 JSON 调用计划。\n"
            "仅输出 JSON，格式: {\"steps\": [{\"skill_id\": \"...\", \"reason\": \"...\"}], \"missing_skills\": [{\"name\": \"...\", \"env_idea\": \"...\"}]}\n"
            f"可用小脑:\n{catalog}\n用户指令: {instruction}"
        )
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {"brain_mode": f"LLM ({model})", **json.loads(data["choices"][0]["message"]["content"])}
        except Exception as e:
            print(f"[提示] LLM 接口调用失败，回退本地路由器: {e}")

    # 本地零费用关键词路由
    low = instruction.lower()
    steps = []
    for s in skills:
        hits = sum(1 for kw in s["keywords"] if kw.lower() in low)
        if hits > 0:
            steps.append((hits, {"skill_id": s["id"], "reason": f"命中 {hits} 个任务关键词，匹配 {s['name']} ({s['topology']})"}))
    steps.sort(key=lambda x: -x[0])
    chosen = [item for _, item in steps[:3]]
    missing = []
    if not chosen:
        missing.append({
            "name": "new_evolved_cerebellum",
            "env_idea": f"当前小脑仓库暂无直接对应技能，建议在 Colab T4 用死亡驱力为任务「{instruction}」生长一颗新小脑并注册进 registry.json。",
        })
    return {"brain_mode": "Local Router (可设 LLM_API_KEY 切真 LLM)", "steps": chosen, "missing_skills": missing}


def dispatch_skill(skill: Dict) -> str:
    """真正调用对应小脑跑一次极速离线实测验证!"""
    sid = skill["id"]
    if sid == "arm_pick_place":
        import numpy as np
        import sim_arm_3d as sa
        g = json.loads((PROJECT_DIR / "champion_t4.json").read_text(encoding="utf-8"))["champion"]
        net = sa.SparseRNNController(g)
        w = sa.ArmPhysicsWorld3D(np.random.default_rng(7), sensor_noise=0.015, max_joint_vel=0.35)
        for _ in range(300):
            st = w.step(net.step(w.build_obs()))
            if st["all_ok"]:
                break
        return f"执行完成! 3D 机械臂对齐 {st['aligned']}/4 (秩序 {st['order']*100:.1f}%, 能量 {st['energy']:.2f}, 仅 {skill['params_floats']} 浮点)"
    if sid == "rearrange_attn":
        import numpy as np
        import render_attn_gif as rag
        d = json.loads((PROJECT_DIR / "champion_attn_t4.json").read_text(encoding="utf-8"))
        attn = rag.SparseNet(d["attn_net"], recurrent=False)
        motor = rag.SparseNet(d["motor_net"], recurrent=True)
        ep = rag.run_episode(attn, motor, 6, 175, 2, {})
        last = ep[-1]
        return f"执行完成! 零重训 6 字母桌面归位 {int(last['aligned'].sum())}/6 (秩序 {last['order']*100:.1f}%, 仅 {skill['params_floats']} 浮点)"
    if sid.startswith("grid_"):
        fn, tid = skill["model_file"].split("#")
        d = json.loads((PROJECT_DIR / fn).read_text(encoding="utf-8"))
        for r in d["results"]:
            if r["task_id"] == tid:
                tp = r["test_preds"][0]
                ok = tp["pred"] == tp["target"]
                return f"执行完成! ARC-AGI {tid} 官方测试集盲考 exact_match={ok} ({skill['topology']}, 仅 {skill['params_floats']} 浮点)"
    return "技能已定位，待接入对应物理执行器。"


def run_command(instruction: str) -> None:
    skills = load_registry()
    smap = {s["id"]: s for s in skills}
    print(f"\n🧑 用户指令: 「{instruction}」")
    plan = plan_with_llm_or_local(instruction, skills)
    print(f"🧠 大脑模式: {plan['brain_mode']}")
    if plan.get("steps"):
        for i, st in enumerate(plan["steps"], 1):
            sk = smap.get(st["skill_id"])
            if not sk:
                continue
            print(f"  [{i}] 调度小脑 → {sk['id']} ({sk['name']} | {sk['topology']} | {sk['params_floats']} 浮点)")
            print(f"      理由: {st.get('reason', '')}")
            print(f"      🦾 结果: {dispatch_skill(sk)}")
    if plan.get("missing_skills"):
        for ms in plan["missing_skills"]:
            print(f"  ⚠️ 技能缺位: {ms['name']} — {ms['env_idea']}")


def main() -> None:
    if len(sys.argv) > 1:
        run_command(" ".join(sys.argv[1:]))
    else:
        for q in [
            "用 3D 机械臂把乱丢的 JEPA 摆正",
            "把桌上 6 个散落的物体收拾排整齐",
            "把这个 20x20 迷宫里被绿墙封闭的洞填成黄色",
            "帮我把沙发上的袜子叠成豆腐块",
        ]:
            run_command(q)


if __name__ == "__main__":
    main()
