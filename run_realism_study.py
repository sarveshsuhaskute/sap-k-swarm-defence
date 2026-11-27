"""Realistic-environment study: SAP-4 (kinematic response signature) vs earlier methods.

    python run_realism_study.py              # full study (~20 min)
    python run_realism_study.py --runs 20    # quick check

Realistic environment: altitude bands, terrain masking of low flyers, weaving approach paths
and route turns. All policies face the same attacks (same seeds), so differences are paired.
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
from sds.config import PACKAGE_LABELS, with_package
from sds.experiments import mean_ci, monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
POLICIES = ["cost_aware", "sap2", "sap3", "sap4"]
LABELS = {"cost_aware": "Cost-aware", "sap2": "SAP-2 (time-locked)", "sap3": "SAP-3 (baseline)",
          "sap4": "SAP-4 (kinematic signature)"}
COLORS = {"cost_aware": "#26a69a", "sap2": "#1e88e5", "sap3": "#7b1fa2", "sap4": "#e65100"}
PACKAGE_SIZES = {"akash_l70_d4": [160, 220], "heavy": [220, 300]}
BEHAVIOURS = ["passive", "scripted", "reactive"]
SEPARATIONS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
MASK_HEIGHTS = [1.0, 40.0, 80.0, 150.0]


def realistic(pkg: str, **kw) -> Scenario:
    return with_package(Scenario(), pkg).with_(environment="realistic", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    n = args.runs

    # 1. Packages x size x decoy behaviour, realistic environment.
    jobs = []
    for pkg, sizes in PACKAGE_SIZES.items():
        for size in sizes:
            for beh in BEHAVIOURS:
                sc = realistic(pkg, swarm_size=size, decoy_behaviour=beh)
                for p in POLICIES:
                    jobs += [(sc, p, s, {"variant": p, "package": pkg, "behaviour": beh, "param": size})
                             for s in range(n)]
    print(f"[1/3] realistic packages: {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)
    df.to_csv(OUT / "realism_runs.csv", index=False)
    summ = mean_ci(df, ["package", "behaviour", "param", "policy"],
                   ["leaked_real", "classification_accuracy", "missiles_on_decoys"])
    summ.to_csv(OUT / "realism_summary.csv", index=False)
    rows = []
    for (pkg, beh), sub in df.groupby(["package", "behaviour"]):
        for a, b in (("sap3", "sap4"), ("sap2", "sap4"), ("cost_aware", "sap4")):
            r = paired_difference(sub, "leaked_real", a, b)
            r.insert(0, "comparison", f"{a} - {b}")
            r.insert(0, "behaviour", beh)
            r.insert(0, "package", pkg)
            rows.append(r)
    pair = pd.concat(rows, ignore_index=True)
    pair.to_csv(OUT / "realism_paired.csv", index=False)
    print(summ.pivot_table(index=["package", "behaviour", "param"], columns="policy",
                           values="leaked_real").round(2).to_string())
    print(pair[["package", "behaviour", "comparison", "param", "mean_diff", "ci95", "p_value"]]
          .round(4).to_string(index=False))

    # 2. Kinematic separation sweep against reactive decoys (defender assumes d' = 1).
    jobs = []
    for sep in SEPARATIONS:
        sc = realistic("akash_l70_d4", swarm_size=160, decoy_behaviour="reactive", sig_sep=sep)
        for p in ("sap2", "sap3", "sap4"):
            jobs += [(sc, p, s, {"variant": p, "param": sep}) for s in range(n)]
    print(f"[2/3] separation sweep: {len(jobs)} runs")
    sw = monte_carlo(jobs, args.workers)
    sw.to_csv(OUT / "realism_separation_runs.csv", index=False)
    sw_sum = mean_ci(sw, ["policy", "param"], ["leaked_real", "classification_accuracy"])
    sw_sum.to_csv(OUT / "realism_separation.csv", index=False)
    sw_pair = paired_difference(sw, "leaked_real", "sap3", "sap4")
    sw_pair.to_csv(OUT / "realism_separation_paired.csv", index=False)
    print(sw_sum.pivot(index="param", columns="policy", values="leaked_real").round(2).to_string())
    print(sw_pair[["param", "mean_diff", "ci95", "p_value"]].round(4).to_string(index=False))

    # 3. Terrain roughness sweep (scripted decoys).
    jobs = []
    for h in MASK_HEIGHTS:
        sc = realistic("akash_l70_d4", swarm_size=160, decoy_behaviour="scripted", terrain_mask_height=h)
        for p in POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": h}) for s in range(n)]
    print(f"[3/3] terrain sweep: {len(jobs)} runs")
    tr = monte_carlo(jobs, args.workers)
    tr.to_csv(OUT / "realism_terrain_runs.csv", index=False)
    tr_sum = mean_ci(tr, ["policy", "param"], ["leaked_real", "t_detect", "undetected_leaks"])
    tr_sum.to_csv(OUT / "realism_terrain.csv", index=False)
    print(tr_sum.pivot(index="param", columns="policy", values="leaked_real").round(2).to_string())
    print(tr_sum.pivot(index="param", columns="policy", values="t_detect").round(1).to_string())

    # Figures
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for i, pkg in enumerate(PACKAGE_SIZES):
        sizes = PACKAGE_SIZES[pkg]
        for j, beh in enumerate(BEHAVIOURS):
            ax = axes[i, j]
            t = summ[(summ["package"] == pkg) & (summ["behaviour"] == beh)]
            for k, p in enumerate(POLICIES):
                r = t[t["policy"] == p].set_index("param").loc[sizes]
                ax.bar(np.arange(len(sizes)) + (k - 1.5) * 0.2, r["leaked_real"], 0.2,
                       yerr=r["leaked_real_ci"], capsize=3, color=COLORS[p], label=LABELS[p])
            ax.set_xticks(range(len(sizes)), [f"{s} drones" for s in sizes])
            ax.set_title(f"{PACKAGE_LABELS[pkg]}\n{beh} decoys", fontsize=10)
            ax.set_ylabel("real drones that got through")
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Realistic environment: terrain masking, weaving paths, route turns ({n} paired attacks)")
    fig.tight_layout()
    fig.savefig(OUT / "fig13_realistic_packages.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for p in ("sap2", "sap3", "sap4"):
        r = sw_sum[sw_sum["policy"] == p].sort_values("param")
        for ax, col in zip(axes, ("leaked_real", "classification_accuracy")):
            ax.plot(r["param"], r[col], marker="o", color=COLORS[p], label=LABELS[p])
            ax.fill_between(r["param"], r[col] - r[col + "_ci"], r[col] + r[col + "_ci"],
                            color=COLORS[p], alpha=0.15)
    axes[0].set_ylabel("real drones that got through")
    axes[1].set_ylabel("real/decoy classified correctly")
    for ax in axes:
        ax.axvline(1.0, ls="--", c="grey", lw=1)
        ax.set_xlabel("true kinematic separation d' of decoy responses (defender assumes 1.0)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Reactive decoys: SAP-4 gains grow as decoy response kinematics differ more")
    fig.tight_layout()
    fig.savefig(OUT / "fig14_signature_separation.png", dpi=150)
    plt.close(fig)
    print("wrote results/fig13_realistic_packages.png, fig14_signature_separation.png")


if __name__ == "__main__":
    main()
