"""Mimic-decoy study: time-locked challenge-response probing (sap2) vs basic probing (sap).

    python run_mimic_study.py              # full study (~15-20 min)
    python run_mimic_study.py --runs 50    # quick check

Decoys are either "passive" (no manoeuvres) or "scripted" (random timer-driven jinks that
imitate a reaction to probing). Every policy faces the same attacks (same seeds), so the
differences are paired. sap2's parameters were set from the reaction-latency model before
this study and were not tuned on it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sds import Scenario
from sds.experiments import mean_ci, monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
POLICIES = ["cost_aware", "sap_no_probe", "sap", "sap2_single", "sap2"]
LABELS = {"cost_aware": "Cost-aware", "sap_no_probe": "No probing", "sap": "Basic probing (SAP)",
          "sap2_single": "Time-locked, 1 challenge", "sap2": "Time-locked + re-challenge (SAP-2)"}
COLORS = {"cost_aware": "#26a69a", "sap_no_probe": "#ffb74d", "sap": "#d84315",
          "sap2_single": "#7e57c2", "sap2": "#1e88e5"}
SIZES = [80, 100, 120, 140]
JINK_RATES = [0.0, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--sweep-runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    base = Scenario()

    # 1. Swarm size x decoy behaviour.
    jobs = []
    for beh in ("passive", "scripted"):
        for n in SIZES:
            sc = base.with_(swarm_size=n, decoy_behaviour=beh)
            for p in POLICIES:
                jobs += [(sc, p, s, {"variant": p, "behaviour": beh, "param": n})
                         for s in range(args.runs)]
    print(f"[1/2] size x behaviour: {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)
    df.to_csv(OUT / "mimic_runs.csv", index=False)
    table = mean_ci(df, ["behaviour", "policy", "param"],
                    ["leaked_real", "missiles_on_decoys", "classification_accuracy", "probes"])
    table.to_csv(OUT / "mimic_summary.csv", index=False)

    paired = []
    for beh in ("passive", "scripted"):
        sub = df[df["behaviour"] == beh]
        for a, b in (("sap", "sap2"), ("sap_no_probe", "sap2"), ("sap_no_probe", "sap"),
                     ("sap2_single", "sap2")):
            r = paired_difference(sub, "leaked_real", a, b)
            r.insert(0, "comparison", f"{a} - {b}")
            r.insert(0, "behaviour", beh)
            paired.append(r)
    paired = pd.concat(paired, ignore_index=True)
    paired.to_csv(OUT / "mimic_paired.csv", index=False)
    print(paired[["behaviour", "comparison", "param", "mean_diff", "ci95", "p_value"]]
          .round(4).to_string(index=False))

    # 2. Jink-rate sweep at 100 drones (how hard does the attacker have to try?).
    jobs = []
    for rate in JINK_RATES:
        sc = base.with_(decoy_behaviour="scripted", jink_rate=rate)
        for p in POLICIES[1:]:
            jobs += [(sc, p, s, {"variant": p, "param": rate}) for s in range(args.sweep_runs)]
    print(f"[2/2] jink-rate sweep: {len(jobs)} runs")
    sw = monte_carlo(jobs, args.workers)
    sw.to_csv(OUT / "mimic_jink_runs.csv", index=False)
    sweep = mean_ci(sw, ["policy", "param"], ["leaked_real", "classification_accuracy"])
    sweep.to_csv(OUT / "mimic_jink_sweep.csv", index=False)
    print(sweep.pivot(index="param", columns="policy", values="leaked_real").round(2).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, beh in zip(axes[:2], ("passive", "scripted")):
        t = table[table["behaviour"] == beh]
        for p in POLICIES:
            r = t[t["policy"] == p].sort_values("param")
            ax.errorbar(r["param"], r["leaked_real"], yerr=r["leaked_real_ci"], marker="o",
                        capsize=3, label=LABELS[p], color=COLORS[p])
        ax.set_title(f"{beh.capitalize()} decoys ({args.runs} paired attacks per point)")
        ax.set_xlabel("swarm size")
        ax.set_ylabel("real drones that got through")
        ax.grid(alpha=0.3)
    axes[0].legend()
    ax = axes[2]
    for p in POLICIES[1:]:
        r = sweep[sweep["policy"] == p].sort_values("param")
        ax.plot(r["param"], r["leaked_real"], marker="o", label=LABELS[p], color=COLORS[p])
        ax.fill_between(r["param"], r["leaked_real"] - r["leaked_real_ci"],
                        r["leaked_real"] + r["leaked_real_ci"], color=COLORS[p], alpha=0.15)
    ax.set_title("Decoy jink rate (100 drones)")
    ax.set_xlabel("scripted decoy manoeuvres per second")
    ax.set_ylabel("real drones that got through")
    ax.grid(alpha=0.3)
    fig.suptitle("Time-locked challenge-response probing against decoys that imitate a reaction")
    fig.tight_layout()
    fig.savefig(OUT / "fig9_mimic_decoys.png", dpi=150)
    plt.close(fig)
    print("wrote results/fig9_mimic_decoys.png")


if __name__ == "__main__":
    main()
