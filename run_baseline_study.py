"""Stronger-baseline study: is the probing layer still worth it on a standard WTA engagement layer?

    python run_baseline_study.py              # full study (~10 min)
    python run_baseline_study.py --runs 20    # quick check

Adds the baselines a reviewer would ask for:
  wta_greedy  greedy maximum marginal return weapon-target assignment, no probing
  voi         myopic value-of-information probing (money and leaks only)
and runs the probing rules on both engagement layers (SAP's and greedy WTA), so the effect of
the probing layer is separated from the effect of the engagement rule. Paired seeds throughout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sds import Scenario
from sds.config import with_package
from sds.experiments import mean_ci, monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
POLICIES = ["cost_aware", "wta_greedy", "voi", "sap_price", "sap2", "sap3",
            "wta_always", "wta_sap2", "wta_price", "wta_sap3"]
LABELS = {"cost_aware": "Cost-aware", "wta_greedy": "Greedy WTA (no probing)",
          "voi": "Myopic VoI probing", "sap_price": "Shadow-priced VoI (SAP engagement)",
          "sap2": "SAP-2", "sap3": "SAP-3",
          "wta_always": "WTA + probing always on", "wta_sap2": "WTA + SAP-2 probing",
          "wta_price": "WTA + shadow-priced VoI", "wta_sap3": "WTA + SAP-3 probing"}
CASES = [  # (case id, package, swarm size, decoy behaviour)
    ("C-100-passive", "conservative", 100, "passive"),
    ("C-120-passive", "conservative", 120, "passive"),
    ("C-140-passive", "conservative", 140, "passive"),
    ("C-140-scripted", "conservative", 140, "scripted"),
    ("A-160-passive", "akash_l70_d4", 160, "passive"),
    ("A-160-scripted", "akash_l70_d4", 160, "scripted"),
    ("A-220-scripted", "akash_l70_d4", 220, "scripted"),
]
# (a, b, question): paired difference in real drones leaked, b - a = drones saved by a.
CONTRASTS = [
    ("wta_sap2", "wta_greedy", "Probing layer on WTA engagement"),
    ("wta_sap3", "wta_greedy", "SAP-3 probing layer on WTA engagement"),
    ("wta_sap2", "wta_always", "Saturation gating on WTA engagement"),
    ("wta_sap2", "wta_price", "Hard SI gate vs shadow-priced VoI (WTA)"),
    ("sap2", "voi", "SAP-2 vs myopic VoI probing"),
    ("wta_sap3", "sap3", "WTA vs SAP engagement under SAP-3 probing"),
]


def scenario(pkg: str, size: int, beh: str) -> Scenario:
    sc = with_package(Scenario(), pkg) if pkg != "conservative" else Scenario()
    return sc.with_(swarm_size=size, decoy_behaviour=beh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    jobs = []
    for case, pkg, size, beh in CASES:
        sc = scenario(pkg, size, beh)
        for p in POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": case}) for s in range(args.runs)]
    print(f"baseline study: {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)

    metrics = ["leaked_real", "missiles_on_decoys", "probes", "classification_accuracy",
               "cost_per_real_kill"]
    summary = mean_ci(df, ["param", "variant"], metrics)
    summary.to_csv(OUT / "baseline_study.csv", index=False)

    table = summary.pivot(index="variant", columns="param", values="leaked_real")
    table = table.loc[POLICIES, [c[0] for c in CASES]]
    print("\nReal drones leaked (mean of", args.runs, "paired attacks)")
    print(table.round(2).to_string())

    rows = []
    for a, b, question in CONTRASTS:
        d = paired_difference(df, "leaked_real", b, a)   # b - a: drones saved by a
        d.insert(0, "contrast", f"{a} vs {b}")
        d.insert(1, "question", question)
        rows.append(d)
    contrasts = pd.concat(rows, ignore_index=True)
    contrasts.to_csv(OUT / "baseline_contrasts.csv", index=False)
    print("\nPaired contrasts (mean_diff > 0 means the first policy saves real drones)")
    for (contrast, question), g in contrasts.groupby(["contrast", "question"], sort=False):
        print(f"\n{question} ({contrast})")
        for _, r in g.iterrows():
            print(f"  {r['param']:16s} {r['mean_diff']:+.2f} ± {r['ci95']:.2f}  p={r['p_value']:.4f}")

    # Figure: leaks per case for the main policies.
    show = ["cost_aware", "wta_greedy", "wta_always", "wta_sap2", "wta_sap3", "sap3"]
    colors = ["#26a69a", "#8d6e63", "#90a4ae", "#1e88e5", "#7b1fa2", "#e65100"]
    cases = [c[0] for c in CASES]
    x = np.arange(len(cases))
    w = 0.8 / len(show)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, p in enumerate(show):
        sub = summary[summary.variant == p].set_index("param").loc[cases]
        ax.bar(x + (i - len(show) / 2 + 0.5) * w, sub["leaked_real"], w,
               yerr=sub["leaked_real_ci"], capsize=2, label=LABELS[p], color=colors[i])
    ax.set_xticks(x, cases)
    ax.set_ylabel("Real drones leaked per attack")
    ax.set_title("Probing layers on a standard greedy WTA engagement layer (paired attacks, 95% CI)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig15_strong_baselines.png", dpi=150)
    print("\nwrote results/baseline_study.csv, baseline_contrasts.csv, fig15_strong_baselines.png")


if __name__ == "__main__":
    main()
