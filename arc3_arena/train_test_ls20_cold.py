#!/usr/bin/env python3
"""
Strict ZERO-PRIOR Train / Test Split Benchmark on Official ARC-AGI-3 `ls20-9607627b`!

- TRAIN SET: Real levels Lv1..Lv4 ONLY (`stop_after_level=4`).
  Starts completely EMPTY (`priors_path=None`, `instinct_bank=None`).
  Zero human-injected game rules, zero reading game source code, zero DeepSeek API spend.
  Runs from-scratch Death-Drive evolution (pop=4, gens=2) where EVERY individual starts
  from `0` rules and must discover physics rules live by trial, error, and resets!
  Saves the champion's OWN self-discovered priors & redundant bone-etched memory bank.

- TEST SET: Unseen real levels Lv5..Lv7 (played end-to-end Lv1..Lv7 with `0` manual edits!).
  Loads ONLY the champion's own self-discovered priors & memory bank from TRAIN (`Lv1..4`),
  with zero human modifications, and verifies whether it generalizes zero-shot to the
  unseen Lv5 (portal slingshot + moving P=4), Lv6 (dual lock + three P=8 orbits),
  and Lv7 (69% Fog-of-War flashlight darkness)!
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List

import arc3_nca_brain as N


def random_genome(rng: random.Random) -> N.DeathDrivePolicyGenome:
    return N.DeathDrivePolicyGenome({
        "w_unknown_gadget": rng.uniform(0.8, 3.2),
        "w_energy_urgency": rng.uniform(1.0, 3.6),
        "w_step_cost": rng.uniform(0.03, 0.22),
        "w_key_sim": rng.uniform(0.5, 2.6),
        "energy_panic_ratio": rng.uniform(0.18, 0.48),
        "orbit_obs_steps": float(rng.choice([12, 14, 16, 18, 20])),
        "portal_probe_bias": rng.uniform(0.6, 1.8),
        "revisit_decay": rng.uniform(0.5, 1.6),
    })


def score_train(rep: Dict) -> float:
    useful = [r for r in rep.get("discovered_rules", []) if r.get("kind") not in ("UNKNOWN", "INERT")]
    return (
        rep["levels_completed"] * 10000.0
        - rep["total_steps"] * 1.0
        - rep["resets"] * 300.0
        + len(useful) * 400.0
    )


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    rng = random.Random(20261227)
    pop_size = 4
    gens = 2
    t0 = time.time()

    print("=== [阶段 1 · 纯 0 先验训练集] 仅开放真实关卡 Lv1..Lv4 (绝不接触 Lv5..Lv7!) ===", flush=True)
    pop = [random_genome(rng) for _ in range(pop_size)]
    train_history: List[Dict] = []
    best = None

    self_priors = out_dir / "ls20_train_self_priors.json"
    self_memory = out_dir / "ls20_train_self_memory.json"

    for g in range(gens):
        scored = []
        for i, genome in enumerate(pop):
            rep = N.run_campaign(
                "ls20",
                max_total_steps=600,
                genome=genome,
                record_gif=False,
                verbose=False,
                priors_path=None,        # STRICT 0-PRIOR!
                instinct_bank=None,      # STRICT EMPTY BANK!
                stop_after_level=4,      # STRICT TRAIN SPLIT: Lv1..Lv4 ONLY!
            )
            fit = score_train(rep)
            useful_n = len([r for r in rep.get("discovered_rules", []) if r.get("kind") not in ("UNKNOWN", "INERT")])
            scored.append((fit, genome, rep))
            splits = [s["steps_used"] for s in rep["level_splits"]]
            print(
                f"  [TRAIN Gen {g+1}/{gens} · #{i+1}] 过关={rep['levels_completed']}/4 "
                f"| 步数={rep['total_steps']:3d} | 重置={rep['resets']} | 自发现规则={useful_n}类 "
                f"| panic={genome.w['energy_panic_ratio']:.2f} obs={int(genome.w['orbit_obs_steps'])} "
                f"| 分关={splits} | fit={fit:.1f}",
                flush=True,
            )
            if best is None or fit > best[0]:
                best = (fit, genome, rep)
        scored.sort(key=lambda x: -x[0])
        train_history.append({
            "gen": g + 1,
            "best_fitness": round(scored[0][0], 2),
            "best_levels": scored[0][2]["levels_completed"],
            "best_steps": scored[0][2]["total_steps"],
            "best_splits": [s["steps_used"] for s in scored[0][2]["level_splits"]],
            "best_genome": scored[0][1].w,
        })
        elites = [scored[0][1], scored[1][1]]
        new_pop = [elites[0], elites[1]]
        while len(new_pop) < pop_size:
            new_pop.append(rng.choice(elites).mutate(rng, scale=0.22))
        pop = new_pop

    assert best is not None
    champ_fit, champ_genome, _ = best
    print(f"\n[阶段 1 完成] 用训练集冠军 (0 先验) 在 Lv1..Lv4 自主固化自己的规律库与骨刻本能库...", flush=True)
    train_final = N.run_campaign(
        "ls20",
        max_total_steps=700,
        genome=champ_genome,
        record_gif=False,
        verbose=True,
        priors_path=None,
        instinct_bank=None,
        save_priors_path=self_priors,
        save_instinct_path=self_memory,
        stop_after_level=4,
    )

    print("\n=== [阶段 2 · 冻结盲打测试集] 加载训练集自发现记忆，直打全 7 关（考核未见 Lv5..Lv7!）===", flush=True)
    test_bank = N.InstinctMemoryBank.from_jsonable(json.loads(self_memory.read_text(encoding="utf-8")))
    test_rep = N.run_campaign(
        "ls20",
        max_total_steps=2000,
        genome=champ_genome,
        record_gif=True,
        verbose=True,
        priors_path=self_priors,
        instinct_bank=test_bank,
        stop_after_level=None,
        gif_name="ls20_cold_traintest_7of7.gif",
        report_name="ls20_cold_traintest_report.json",
    )

    print("\n=== [阶段 3 · 纯 0 先验单局直通对照] 不加载任何记忆库，单局硬刚全 7 关 ===", flush=True)
    zero_rep = N.run_campaign(
        "ls20",
        max_total_steps=2000,
        genome=champ_genome,
        record_gif=False,
        verbose=True,
        priors_path=None,
        instinct_bank=None,
        stop_after_level=None,
    )

    human_splits = [22, 123, 73, 84, 96, 192, 186]
    summary = {
        "game": "ls20-9607627b",
        "protocol": "Strict Zero-Prior Train(Lv1-4) -> Frozen Unseen Test(Lv5-7) + Pure 0-Prior Full Run",
        "api_cost_cny": 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
        "human_baseline_splits": human_splits,
        "human_baseline_total": sum(human_splits),
        "champion_genome": champ_genome.w,
        "train_history": train_history,
        "train_self_consolidation": {
            "levels_completed": train_final["levels_completed"],
            "total_steps": train_final["total_steps"],
            "resets": train_final["resets"],
            "splits": [s["steps_used"] for s in train_final["level_splits"]],
            "rules_discovered": [r for r in train_final["discovered_rules"] if r["kind"] not in ("UNKNOWN", "INERT")],
            "instinct_stats": train_final["instinct_memory_stats"],
        },
        "test_frozen_full_run": {
            "levels_completed": test_rep["levels_completed"],
            "win_levels": test_rep["win_levels"],
            "total_steps": test_rep["total_steps"],
            "resets": test_rep["resets"],
            "final_state": test_rep["final_state"],
            "splits": [s["steps_used"] for s in test_rep["level_splits"]],
            "unseen_lv5_7_steps": sum(s["steps_used"] for s in test_rep["level_splits"] if s["level"] >= 5),
            "human_lv5_7_steps": sum(human_splits[4:]),
            "scorecard_id": (test_rep.get("scorecard") or {}).get("card_id"),
        },
        "pure_zero_prior_full_run": {
            "levels_completed": zero_rep["levels_completed"],
            "win_levels": zero_rep["win_levels"],
            "total_steps": zero_rep["total_steps"],
            "resets": zero_rep["resets"],
            "final_state": zero_rep["final_state"],
            "splits": [s["steps_used"] for s in zero_rep["level_splits"]],
            "scorecard_id": (zero_rep.get("scorecard") or {}).get("card_id"),
        },
    }
    sp = out_dir / "ls20_traintest_summary.json"
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[汇总已保存] {sp}", flush=True)
    print(json.dumps({
        "train_Lv1-4": summary["train_self_consolidation"]["splits"],
        "test_frozen_Lv1-7": f"{test_rep['levels_completed']}/7 steps={test_rep['total_steps']} resets={test_rep['resets']} splits={summary['test_frozen_full_run']['splits']}",
        "pure_0prior_Lv1-7": f"{zero_rep['levels_completed']}/7 steps={zero_rep['total_steps']} resets={zero_rep['resets']} splits={summary['pure_zero_prior_full_run']['splits']}",
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
