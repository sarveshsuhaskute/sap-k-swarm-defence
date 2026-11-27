"""Global sensitivity analysis (Sobol indices) and non-parametric checks of the main results.

    python run_sobol.py              # full run (~25 min)
    python run_sobol.py --n 16 --runs 10   # quick check

1. Sobol indices (SALib, Saltelli sampling) of SAP-K's advantage over greedy WTA with respect
   to nine true-world parameters (Akash package, scripted decoys with a variable jink rate;
   jink rate 0 means passive decoys). S1 is the share of the variance a parameter explains on
   its own; ST includes its interactions with the others.
2. Wilcoxon signed-rank tests of SAP-K against every engagement baseline on the eight test cases.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from sds.config import effector_types_for
from sds.experiments import monte_carlo, paired_difference
from sds.rl_env import MODEL_FILE, TRAIN_CASES, case_scenario

OUT = Path(__file__).parent / "results"
PROBLEM = {
    "num_vars": 9,
    "names": ["decoy_fraction", "swarm_size", "jink_rate", "react_real", "react_decoy",
              "weather", "classify_noise_x", "pk_x", "magazine_x"],
    "bounds": [[0.2, 0.7], [100, 240], [0.0, 0.8], [0.6, 0.95], [0.05, 0.3],
               [0.5, 1.0], [0.7, 1.3], [0.75, 1.25], [0.6, 1.4]],
}
LABELS = {"decoy_fraction": "Decoy share", "swarm_size": "Swarm size", "jink_rate": "Decoy jink rate",
          "react_real": "Real response rate", "react_decoy": "Decoy response rate",
          "weather": "Visibility", "classify_noise_x": "Classifier noise", "pk_x": "Kill probability",
          "magazine_x": "Magazine depth"}
CASE_IDS = ["C-100-passive", "C-140-passive", "C-140-scripted", "A-160-passive", "A-160-scripted",
            "A-160-reactive", "A-220-reactive", "H-300-scripted"]


def world(x) -> object:
    df, size, jink, rr, rd, wv, noise, pkx, magx = x
    base = case_scenario("akash_l70_d4", int(round(size)), "scripted" if jink > 0.02 else "passive")
    overrides = {}
    for name, et in effector_types_for(base).items():
        overrides[name] = dict(base.effector_overrides.get(name, {}))
        overrides[name]["pk"] = min(et.pk * pkx, 1.0)
    sensor = replace(base.sensor, classify_noise=base.sensor.classify_noise * noise)
    return base.with_(decoy_fraction=float(df), jink_rate=float(jink), react_real=float(rr),
                      react_decoy=float(rd), weather_visibility=float(wv), sensor=sensor,
                      effector_overrides=overrides, effector_scale={"missile": magx, "gun": magx})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128, help="Sobol base sample size (power of 2)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    # 1. Sobol indices.
    X = sobol_sample.sample(PROBLEM, args.n, calc_second_order=False, seed=20261106)
    jobs = []
    for i, x in enumerate(X):
        sc = world(x)
        for p in ("wta_greedy", "sapk"):
            jobs += [(sc, p, 900_000 + s, {"variant": p, "param": i}) for s in range(args.seeds)]
    print(f"[1/2] Sobol: {len(X)} parameter points, {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)
    per = df.groupby(["param", "variant"])["leaked_real"].mean().unstack().sort_index()
    gain = (per["wta_greedy"] - per["sapk"]).to_numpy()
    res = sobol_analyze.analyze(PROBLEM, gain, calc_second_order=False, seed=1)
    table = pd.DataFrame({"parameter": PROBLEM["names"], "S1": res["S1"], "S1_conf": res["S1_conf"],
                          "ST": res["ST"], "ST_conf": res["ST_conf"]}).sort_values("ST", ascending=False)
    table.to_csv(OUT / "sobol_indices.csv", index=False)
    pd.DataFrame(X, columns=PROBLEM["names"]).assign(gain=gain).to_csv(OUT / "sobol_samples.csv", index=False)
    print(f"  mean advantage over the sample: {gain.mean():+.2f} drones per raid; "
          f"share of points with advantage >= 0: {(gain >= 0).mean():.0%}")
    print(table.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = np.arange(len(table))
    ax.barh(y + 0.18, table.ST, 0.36, xerr=table.ST_conf, color="#D55E00", label="Total (ST)",
            error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.barh(y - 0.18, table.S1, 0.36, xerr=table.S1_conf, color="#0072B2", label="First order (S1)",
            error_kw={"elinewidth": 0.6, "capsize": 1.5})
    ax.set_yticks(y, [LABELS[n] for n in table.parameter], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Sobol index of SAP-K's advantage", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig19_sobol.png", dpi=200)   # the paper's version: paper/make_figures.py

    # 2. Wilcoxon signed-rank against every engagement baseline.
    baselines = ["wta_greedy", "wta_opt", "cridaa", "bbo"] + (["drl"] if MODEL_FILE.exists() else [])
    jobs = []
    for case_id, case in zip(CASE_IDS, TRAIN_CASES):
        sc = case_scenario(*case)
        for p in baselines + ["sapk"]:
            jobs += [(sc, p, s, {"variant": p, "param": case_id}) for s in range(args.runs)]
    print(f"\n[2/2] Wilcoxon checks: {len(jobs)} runs")
    dw = monte_carlo(jobs, args.workers)
    rows = []
    for b in baselines:
        d = paired_difference(dw, "leaked_real", b, "sapk")
        d.insert(0, "contrast", f"sapk vs {b}")
        rows.append(d)
    w = pd.concat(rows, ignore_index=True)
    w.to_csv(OUT / "wilcoxon_checks.csv", index=False)
    print(f"  largest Wilcoxon p over {len(w)} contrasts: {w.p_wilcoxon.max():.2e}; "
          f"largest t-based p: {w.p_value.max():.2e}")
    for contrast, g in w.groupby("contrast", sort=False):
        print(f"  {contrast}: saved {g.mean_diff.min():+.2f} to {g.mean_diff.max():+.2f}, "
              f"max Wilcoxon p {g.p_wilcoxon.max():.1e}")
    print("\nwrote results/sobol_indices.csv, sobol_samples.csv, wilcoxon_checks.csv, fig19_sobol.png")


if __name__ == "__main__":
    main()
