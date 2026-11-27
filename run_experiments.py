"""Run every experiment and write tables (CSV) and figures (PNG) to results/.

    python run_experiments.py           # full run (several minutes)
    python run_experiments.py --quick   # fewer Monte Carlo runs, for a fast check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sds import Scenario, make_policy, run_once
from sds.experiments import ALL_POLICIES, compare_policies, decoy_sweep, mean_ci, saturation_sweep, sensitivity
from sds.metrics import KILL_CHAIN_STEPS

OUT = Path(__file__).parent / "results"
LABELS = {
    "naive": "Naive (FCFS)",
    "threat": "Threat-first",
    "cost_aware": "Cost-aware",
    "sap_no_probe": "Proposed, no probing",
    "sap_fixed": "Proposed, probing always on",
    "sap": "Proposed (SAP)",
}
COLORS = {
    "naive": "#9e9e9e", "threat": "#5c6bc0", "cost_aware": "#26a69a",
    "sap_no_probe": "#ffb74d", "sap_fixed": "#f06292", "sap": "#d84315",
}
METRICS = ["leaked_real", "leak_rate_real", "killed_real", "missiles_used", "missiles_on_decoys", "probes",
           "defence_cost", "cost_exchange_ratio", "cost_per_real_kill",
           "classification_accuracy", "peak_si", "time_in_collapse",
           "t_detect", "t_track", "t_decision", "engagements_per_kill",
           "undetected_leaks", "unengaged_real_leaks"]


def bar(ax, table, col, title, ylabel):
    order = [p for p in ALL_POLICIES if p in set(table["policy"])]
    t = table.set_index("policy").loc[order]
    ax.bar([LABELS[p] for p in order], t[col], yerr=t[col + "_ci"], capsize=4,
           color=[COLORS[p] for p in order])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")


def line(ax, table, col, title, xlabel, ylabel):
    for p in table["policy"].unique():
        t = table[table["policy"] == p].sort_values("param")
        ax.plot(t["param"], t[col], marker="o", label=LABELS[p], color=COLORS[p])
        ax.fill_between(t["param"], t[col] - t[col + "_ci"], t[col] + t[col + "_ci"],
                        color=COLORS[p], alpha=0.15)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    runs_main, runs_sweep = (40, 15) if args.quick else (300, 80)
    OUT.mkdir(exist_ok=True)
    base = Scenario()

    # 1. Policy comparison at the baseline scenario.
    print(f"[1/5] Policy comparison ({runs_main} runs per policy)")
    raw = compare_policies(base, runs_main, workers=args.workers)
    raw.to_csv(OUT / "policy_comparison_runs.csv", index=False)
    table = mean_ci(raw, ["policy"], METRICS)
    table.to_csv(OUT / "policy_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    bar(axes[0], table, "leaked_real", "Real drones that reached the base", "drones")
    bar(axes[1], table, "missiles_on_decoys", "Missiles wasted on decoys", "missiles")
    bar(axes[2], table, "cost_per_real_kill", "Defence cost per real drone killed", "INR lakh")
    fig.suptitle(f"Policy comparison: {base.swarm_size} drones, "
                 f"{int(base.decoy_fraction * 100)}% decoys ({runs_main} runs each, 95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_policy_comparison.png", dpi=150)
    plt.close(fig)

    # Kill-chain step table for the two main contenders.
    rows = []
    for step, col, desc in KILL_CHAIN_STEPS:
        r = {"step": step, "measure": desc}
        for p in ("cost_aware", "sap"):
            t = table.set_index("policy").loc[p]
            r[LABELS[p]] = f"{t[col]:.2f} ± {t[col + '_ci']:.2f}"
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "kill_chain_steps.csv", index=False)

    # 2. Saturation sweep.
    sizes = list(range(20, 221, 20))
    pols = ["threat", "cost_aware", "sap_fixed", "sap"]
    print(f"[2/5] Saturation sweep ({len(sizes)} sizes x {len(pols)} policies x {runs_sweep} runs)")
    sweep = mean_ci(saturation_sweep(base, sizes, runs_sweep, pols, workers=args.workers),
                    ["policy", "param"], METRICS)
    sweep.to_csv(OUT / "saturation_sweep.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    line(axes[0], sweep, "leaked_real", "Saturation point: real drones that got through",
         "swarm size", "drones")
    line(axes[1], sweep, "peak_si", "Peak saturation index", "swarm size", "SI")
    axes[1].axhline(base.sap.theta_stress, ls="--", c="orange", lw=1)
    axes[1].axhline(base.sap.theta_collapse, ls="--", c="red", lw=1)
    line(axes[2], sweep, "cost_exchange_ratio", "Cost-exchange ratio (defence / attacker)",
         "swarm size", "ratio")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_saturation_sweep.png", dpi=150)
    plt.close(fig)

    # 3. Decoy share sweep.
    fracs = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]
    pols = ["threat", "cost_aware", "sap_no_probe", "sap"]
    print(f"[3/5] Decoy share sweep ({len(fracs)} levels)")
    dsweep = mean_ci(decoy_sweep(base, fracs, runs_sweep, pols, workers=args.workers),
                     ["policy", "param"], METRICS)
    dsweep.to_csv(OUT / "decoy_sweep.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    line(axes[0], dsweep, "missiles_on_decoys", "Missiles wasted on decoys", "decoy share", "missiles")
    line(axes[1], dsweep, "leaked_real", "Real drones that got through", "decoy share", "drones")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_decoy_sweep.png", dpi=150)
    plt.close(fig)

    # 4. Sensitivity (tornado) for the proposed policy.
    print("[4/5] Sensitivity analysis (+/-30%)")
    sens = sensitivity(base, runs_sweep, workers=args.workers)
    sens.to_csv(OUT / "sensitivity_runs.csv", index=False)
    baseline = sens[sens["param"] == "baseline"]["leaked_real"].mean()
    s = sens[sens["param"] != "baseline"].groupby(["param", "level"])["leaked_real"].mean().unstack()
    s = (s - baseline)
    s["span"] = (s["high"] - s["low"]).abs()
    s = s.sort_values("span")
    s.to_csv(OUT / "sensitivity.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = range(len(s))
    ax.barh(y, s["low"], color="#4fc3f7", label="parameter -30%")
    ax.barh(y, s["high"], color="#e57373", label="parameter +30%")
    ax.set_yticks(list(y), s.index)
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel(f"change in real drones leaked (baseline {baseline:.1f})")
    ax.set_title("Sensitivity of the proposed policy (tornado chart)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig4_sensitivity.png", dpi=150)
    plt.close(fig)

    # 5. Saturation index over time, one illustrative run.
    print("[5/5] Saturation index timeline")
    res = run_once(base.with_(swarm_size=140), make_policy("sap"), seed=7)
    t = [x[0] for x in res.si_trace]
    si = [x[1] for x in res.si_trace]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, si, c="#d84315")
    ax.axhspan(0, base.sap.theta_stress, color="green", alpha=0.08, label="NORMAL: probe freely")
    ax.axhspan(base.sap.theta_stress, base.sap.theta_collapse, color="orange", alpha=0.1,
               label="STRESS: probe the most uncertain only")
    ax.axhspan(base.sap.theta_collapse, max(max(si), 1.2) * 1.05, color="red", alpha=0.08,
               label="COLLAPSE: stop probing, triage")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("saturation index")
    ax.set_title("Saturation index during one 140-drone attack (proposed policy)")
    ax.legend(loc="upper right")
    ax.set_xlim(0, max(t))
    fig.tight_layout()
    fig.savefig(OUT / "fig5_si_timeline.png", dpi=150)
    plt.close(fig)

    print("\nBaseline comparison (mean of", runs_main, "runs):")
    cols = ["policy", "leaked_real", "missiles_used", "missiles_on_decoys",
            "probes", "defence_cost", "cost_per_real_kill", "classification_accuracy"]
    print(table[cols].round(2).to_string(index=False))
    print(f"\nWrote tables and figures to {OUT}")


if __name__ == "__main__":
    main()
