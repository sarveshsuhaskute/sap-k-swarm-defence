"""Modern-baseline study for the IEEE Access submission.

    python run_access_study.py              # full study (~20 min)
    python run_access_study.py --runs 10 --iters 3    # quick check

1. Trains the learned priority policy (bbo) with a cross-entropy evolution strategy on
   training seeds 300000+ over the same eight case configurations as the test. This favours
   the baseline, so the comparison is conservative for SAP-K.
2. Compares SAP-K with exact per-step WTA (Hungarian), the criticality-driven assignment
   adapted from Pandey and Muniraj (2026), the learned policy, greedy WTA and SAP-3, on 200
   paired test raids per case (seeds from 0), with Holm-corrected paired tests.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sds import Scenario, run_once, summarise
from sds.baselines import DEFAULT_BBO, PARAMS_FILE, LearnedPriorityPolicy
from sds.config import with_package
from sds.experiments import mean_ci, monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
CASES = [("C-100-passive", "conservative", 100, "passive"),
         ("C-140-passive", "conservative", 140, "passive"),
         ("C-140-scripted", "conservative", 140, "scripted"),
         ("A-160-passive", "akash_l70_d4", 160, "passive"),
         ("A-160-scripted", "akash_l70_d4", 160, "scripted"),
         ("A-160-reactive", "akash_l70_d4", 160, "reactive"),
         ("A-220-reactive", "akash_l70_d4", 220, "reactive"),
         ("H-300-scripted", "heavy", 300, "scripted")]
POLICIES = ["cost_aware", "wta_greedy", "wta_opt", "cridaa", "bbo", "sap3", "sapk"]
TRAIN_SEEDS = range(300000, 300006)


def scenario(pkg, size, beh):
    sc = Scenario() if pkg == "conservative" else with_package(Scenario(), pkg)
    return sc.with_(swarm_size=size, decoy_behaviour=beh)


def _train_job(args):
    params, sc, seed = args
    return summarise(run_once(sc, LearnedPriorityPolicy(params), seed=seed))["leaked_real"]


def train_bbo(iters: int, pop: int, elite: int, workers=None) -> tuple[list[float], list[float]]:
    """Cross-entropy method over the eight policy weights; objective = mean real leaks."""
    rng = np.random.default_rng(42)
    mean = np.array(DEFAULT_BBO, dtype=float)
    std = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.2, 0.3])
    scenarios = [scenario(*c[1:]) for c in CASES]
    history = []
    best_params, best_score = mean.copy(), float("inf")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for it in range(iters):
            cands = [mean] + [mean + std * rng.standard_normal(len(mean)) for _ in range(pop - 1)]
            cands = [np.concatenate([c[:6], [np.clip(c[6], 0.05, 1.0)], [c[7]]]) for c in cands]
            jobs = [(list(c), sc, s) for c in cands for sc in scenarios for s in TRAIN_SEEDS]
            leaks = np.array(list(pool.map(_train_job, jobs, chunksize=8)))
            scores = leaks.reshape(len(cands), -1).mean(axis=1)
            order = np.argsort(scores)
            elites = np.array([cands[i] for i in order[:elite]])
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), 0.03)
            if scores[order[0]] < best_score:
                best_score, best_params = float(scores[order[0]]), cands[order[0]].copy()
            history.append(float(scores[order[0]]))
            print(f"  iter {it + 1:2d}: best training leaks {scores[order[0]]:.3f} (overall {best_score:.3f})")
    return [float(x) for x in best_params], history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    print(f"[1/2] training the learned policy: {args.iters} iterations x {args.pop} candidates")
    params, history = train_bbo(args.iters, args.pop, elite=4, workers=args.workers)
    PARAMS_FILE.write_text(json.dumps({"params": params, "history": history,
                                       "train_seeds": list(TRAIN_SEEDS)}, indent=1))
    print(f"  learned weights: {[round(p, 3) for p in params]}")

    jobs = []
    for case, pkg, size, beh in CASES:
        sc = scenario(pkg, size, beh)
        for p in POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": case}) for s in range(args.runs)]
    print(f"\n[2/2] test comparison: {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)
    summary = mean_ci(df, ["param", "variant"], ["leaked_real", "missiles_on_decoys", "cost_per_real_kill",
                                                 "classification_accuracy"])
    summary.to_csv(OUT / "access_main.csv", index=False)
    table = summary.pivot(index="variant", columns="param", values="leaked_real")
    print("\nReal drones leaked (mean of", args.runs, "paired raids)")
    print(table.loc[POLICIES, [c[0] for c in CASES]].round(2).to_string())

    rows = []
    for b in ["wta_greedy", "wta_opt", "cridaa", "bbo", "sap3"]:
        d = paired_difference(df, "leaked_real", b, "sapk")   # b - sapk: drones saved by SAP-K
        d.insert(0, "contrast", f"sapk vs {b}")
        rows.append(d)
    c = pd.concat(rows, ignore_index=True)
    p = c["p_value"].fillna(1.0)
    order = p.sort_values().index
    adj, running = {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min((len(p) - i) * p[idx], 1.0))
        adj[idx] = running
    c["p_holm"] = pd.Series(adj)
    c.to_csv(OUT / "access_contrasts.csv", index=False)
    print("\nSAP-K vs each baseline (mean_diff > 0: SAP-K saves real drones; Holm-adjusted p)")
    for contrast, g in c.groupby("contrast", sort=False):
        print(f"  {contrast}")
        for _, r in g.iterrows():
            print(f"    {r['param']:16s} {r['mean_diff']:+.2f} ± {r['ci95']:.2f}  p_holm={r['p_holm']:.2e}")
    print("\nwrote results/access_main.csv, access_contrasts.csv, bbo_params.json")


if __name__ == "__main__":
    main()
