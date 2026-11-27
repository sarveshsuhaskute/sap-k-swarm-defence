"""Final study: real-unit defence packages, the decoy-design dilemma, and adaptive attackers.

    python run_final_study.py              # full study (~20 min)
    python run_final_study.py --runs 20    # quick check

All policies face the same attacks (same seeds), so differences are paired.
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
POLICIES = ["cost_aware", "sap", "sap2", "sap3"]
LABELS = {"cost_aware": "Cost-aware", "sap_no_probe": "No probing", "sap": "SAP (basic probing)",
          "sap2": "SAP-2 (time-locked)", "sap3": "SAP-3 (behavioural baseline)"}
COLORS = {"cost_aware": "#26a69a", "sap_no_probe": "#ffb74d", "sap": "#d84315",
          "sap2": "#1e88e5", "sap3": "#7b1fa2"}
PACKAGE_SIZES = {"conservative": [100, 140], "akash_l70_d4": [160, 220], "heavy": [220, 300]}
JINK_RATES = [0.0, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 1.6]


def adaptive_scenarios(base: Scenario) -> dict[str, Scenario]:
    sc = with_package(base, "akash_l70_d4").with_(swarm_size=160)
    return {
        "Scripted decoys": sc.with_(decoy_behaviour="scripted"),
        "+ radar attacked by leakers": sc.with_(decoy_behaviour="scripted", sensor_attack=True),
        "+ real drones also jink": sc.with_(decoy_behaviour="scripted", real_jink_rate=0.35),
        "Decoys that truly react (0.6)": sc.with_(react_decoy=0.6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    base = Scenario()
    n = args.runs

    # 1. Defence packages x swarm size x decoy behaviour.
    jobs = []
    for pkg, sizes in PACKAGE_SIZES.items():
        for size in sizes:
            for beh in ("passive", "scripted"):
                sc = with_package(base, pkg).with_(swarm_size=size, decoy_behaviour=beh)
                for p in POLICIES:
                    jobs += [(sc, p, s, {"variant": p, "package": pkg, "behaviour": beh, "param": size})
                             for s in range(n)]
    print(f"[1/3] packages: {len(jobs)} runs")
    pk = monte_carlo(jobs, args.workers)
    pk.to_csv(OUT / "final_packages_runs.csv", index=False)
    pk_sum = mean_ci(pk, ["package", "behaviour", "param", "policy"],
                     ["leaked_real", "missiles_on_decoys", "classification_accuracy", "cost_per_real_kill"])
    pk_sum.to_csv(OUT / "final_packages.csv", index=False)
    rows = []
    for (pkg, beh), sub in pk.groupby(["package", "behaviour"]):
        for a, b in (("sap2", "sap3"), ("sap", "sap3"), ("cost_aware", "sap3")):
            r = paired_difference(sub, "leaked_real", a, b)
            r.insert(0, "comparison", f"{a} - {b}")
            r.insert(0, "behaviour", beh)
            r.insert(0, "package", pkg)
            rows.append(r)
    pk_pair = pd.concat(rows, ignore_index=True)
    pk_pair.to_csv(OUT / "final_packages_paired.csv", index=False)
    print(pk_sum.pivot_table(index=["package", "behaviour", "param"], columns="policy",
                             values="leaked_real").round(2).to_string())
    print(pk_pair[["package", "behaviour", "comparison", "param", "mean_diff", "ci95", "p_value"]]
          .round(4).to_string(index=False))

    # 2. Decoy-design dilemma: sweep the decoys' jink rate.
    jobs = []
    for rate in JINK_RATES:
        sc = base.with_(decoy_behaviour="scripted" if rate > 0 else "passive", jink_rate=rate)
        for p in ["sap_no_probe", "sap", "sap2", "sap3"]:
            jobs += [(sc, p, s, {"variant": p, "param": rate}) for s in range(n)]
    print(f"[2/3] dilemma sweep: {len(jobs)} runs")
    dl = monte_carlo(jobs, args.workers)
    dl.to_csv(OUT / "final_dilemma_runs.csv", index=False)
    dl_sum = mean_ci(dl, ["policy", "param"], ["leaked_real", "classification_accuracy"])
    dl_sum.to_csv(OUT / "final_dilemma.csv", index=False)
    print(dl_sum.pivot(index="param", columns="policy", values="leaked_real").round(2).to_string())

    # 3. Adaptive attackers.
    jobs = []
    for name, sc in adaptive_scenarios(base).items():
        for p in POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": name}) for s in range(n)]
    print(f"[3/3] adaptive attackers: {len(jobs)} runs")
    ad = monte_carlo(jobs, args.workers)
    ad.to_csv(OUT / "final_adaptive_runs.csv", index=False)
    ad_sum = mean_ci(ad, ["param", "policy"], ["leaked_real", "classification_accuracy"])
    ad_sum.to_csv(OUT / "final_adaptive.csv", index=False)
    ad_pair = paired_difference(ad, "leaked_real", "sap2", "sap3")
    ad_pair.to_csv(OUT / "final_adaptive_paired.csv", index=False)
    print(ad_sum.pivot(index="param", columns="policy", values="leaked_real").round(2).to_string())
    print(ad_pair[["param", "mean_diff", "ci95", "p_value"]].round(4).to_string(index=False))

    # Figures
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharey=False)
    for j, (pkg, sizes) in enumerate(PACKAGE_SIZES.items()):
        for i, beh in enumerate(("passive", "scripted")):
            ax = axes[i, j]
            t = pk_sum[(pk_sum["package"] == pkg) & (pk_sum["behaviour"] == beh)]
            width = 0.2
            for k, p in enumerate(POLICIES):
                r = t[t["policy"] == p].set_index("param").loc[sizes]
                x = np.arange(len(sizes)) + (k - 1.5) * width
                ax.bar(x, r["leaked_real"], width, yerr=r["leaked_real_ci"], capsize=3,
                       color=COLORS[p], label=LABELS[p])
            ax.set_xticks(range(len(sizes)), [f"{s} drones" for s in sizes])
            ax.set_title(f"{PACKAGE_LABELS[pkg]}\n{beh} decoys", fontsize=10)
            ax.set_ylabel("real drones that got through")
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Real-unit defence packages ({n} paired attacks per bar, 95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "fig10_packages.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for p in ["sap_no_probe", "sap", "sap2", "sap3"]:
        r = dl_sum[dl_sum["policy"] == p].sort_values("param")
        for ax, col in zip(axes, ("leaked_real", "classification_accuracy")):
            ax.plot(r["param"], r[col], marker="o", color=COLORS[p], label=LABELS[p])
            ax.fill_between(r["param"], r[col] - r[col + "_ci"], r[col] + r[col + "_ci"],
                            color=COLORS[p], alpha=0.15)
    axes[0].set_ylabel("real drones that got through")
    axes[1].set_ylabel("real/decoy classified correctly")
    for ax in axes:
        ax.set_xlabel("decoy jink rate (manoeuvres per second; 0 = passive decoys)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("The decoy-design dilemma: no jink rate lets a decoy escape SAP-3 (100 drones)")
    fig.tight_layout()
    fig.savefig(OUT / "fig11_dilemma.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    names = list(adaptive_scenarios(base))
    width = 0.2
    for k, p in enumerate(POLICIES):
        r = ad_sum[ad_sum["policy"] == p].set_index("param").loc[names]
        x = np.arange(len(names)) + (k - 1.5) * width
        ax.bar(x, r["leaked_real"], width, yerr=r["leaked_real_ci"], capsize=3, color=COLORS[p], label=LABELS[p])
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("real drones that got through")
    ax.set_title(f"Adaptive attackers (Akash + L-70 + D4 package, 160 drones, {n} paired attacks)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig12_adaptive_attackers.png", dpi=150)
    plt.close(fig)
    print("wrote results/fig10_packages.png, fig11_dilemma.png, fig12_adaptive_attackers.png")


if __name__ == "__main__":
    main()
