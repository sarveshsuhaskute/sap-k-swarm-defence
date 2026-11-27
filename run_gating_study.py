"""Studies that test the saturation-gating part of the proposed method.

    python run_gating_study.py --stage tune      # 1. tune SI thresholds on tuning seeds
    python run_gating_study.py --stage paired    # 2. paired test on separate evaluation seeds
    python run_gating_study.py --stage reaction  # 3. probe-reaction-rate sensitivity
    python run_gating_study.py --stage all

Tuning uses seeds 100000+ and evaluation uses seeds 0..N-1, so the thresholds are never
judged on the same attacks they were chosen on.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sds import Scenario
from sds.experiments import monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
SIZES = [100, 120, 140, 160, 180]
TUNE_SEED0 = 100_000
TUNED_FILE = OUT / "tuned_thresholds.json"


def sap_variant(base: Scenario, theta_stress: float, theta_collapse: float,
                stress_max_probes: int = 1) -> Scenario:
    return base.with_(sap=replace(base.sap, theta_stress=theta_stress,
                                  theta_collapse=theta_collapse,
                                  stress_max_probes=stress_max_probes))


def stage_tune(runs: int, workers):
    base = Scenario()
    stresses = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    gaps = [0.5, 1.0, 2.0]
    caps = [0, 1]
    jobs = []
    for ts in stresses:
        for gap in gaps:
            for cap in caps:
                tag = {"theta_stress": ts, "gap": gap, "stress_max_probes": cap,
                       "variant": f"{ts}/{ts + gap}/cap{cap}"}
                for n in SIZES:
                    sc = sap_variant(base.with_(swarm_size=n), ts, ts + gap, cap)
                    jobs += [(sc, "sap", TUNE_SEED0 + s, {**tag, "param": n}) for s in range(runs)]
    for n in SIZES:
        jobs += [(base.with_(swarm_size=n), "sap_fixed", TUNE_SEED0 + s,
                  {"variant": "fixed", "param": n}) for s in range(runs)]
    print(f"[tune] {len(jobs)} runs")
    df = monte_carlo(jobs, workers)
    df.to_csv(OUT / "gating_tuning_runs.csv", index=False)

    scores = (df[df["variant"] != "fixed"]
              .groupby(["theta_stress", "gap", "stress_max_probes", "variant"])["leaked_real"]
              .mean().reset_index().sort_values("leaked_real"))
    fixed = df[df["variant"] == "fixed"]["leaked_real"].mean()
    scores["vs_fixed"] = scores["leaked_real"] - fixed
    scores.to_csv(OUT / "gating_tuning.csv", index=False)
    best = scores.iloc[0]
    chosen = {"theta_stress": float(best["theta_stress"]),
              "theta_collapse": float(best["theta_stress"] + best["gap"]),
              "stress_max_probes": int(best["stress_max_probes"]),
              "tuning_mean_leaked": float(best["leaked_real"]),
              "tuning_fixed_mean_leaked": float(fixed)}
    TUNED_FILE.write_text(json.dumps(chosen, indent=2))
    print("[tune] top 8 (mean real drones leaked over sizes", SIZES, ")")
    print(scores.head(8).round(3).to_string(index=False))
    print(f"[tune] probing always on: {fixed:.3f}")
    print("[tune] chosen:", chosen)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, cap in zip(axes, caps):
        grid = (scores[scores["stress_max_probes"] == cap]
                .pivot(index="theta_stress", columns="gap", values="vs_fixed"))
        lim = np.nanmax(np.abs(scores["vs_fixed"]))
        im = ax.imshow(grid.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(grid.columns)), [f"+{g}" for g in grid.columns])
        ax.set_yticks(range(len(grid.index)), grid.index)
        ax.set_xlabel("collapse threshold = stress threshold + ...")
        ax.set_title(f"STRESS mode: {cap} probing channel(s) allowed")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid.values[i, j]:+.2f}", ha="center", va="center", fontsize=9)
    axes[0].set_ylabel("stress threshold")
    fig.colorbar(im, ax=axes, label="leaks vs probing always on (negative = better)")
    fig.suptitle(f"Threshold tuning (tuning seeds, {runs} runs x {len(SIZES)} swarm sizes)")
    fig.savefig(OUT / "fig6_threshold_tuning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return chosen


def stage_paired(runs: int, workers):
    base = Scenario()
    chosen = json.loads(TUNED_FILE.read_text())
    variants = {
        "tuned": sap_variant(base, chosen["theta_stress"], chosen["theta_collapse"],
                             chosen["stress_max_probes"]),
        "original": sap_variant(base, 1.0, 1.5, 1),
    }
    jobs = []
    for n in SIZES:
        for name, sc in variants.items():
            jobs += [(sc.with_(swarm_size=n), "sap", s, {"variant": name, "param": n})
                     for s in range(runs)]
        jobs += [(base.with_(swarm_size=n), "sap_fixed", s, {"variant": "fixed", "param": n})
                 for s in range(runs)]
        jobs += [(base.with_(swarm_size=n), "cost_aware", s, {"variant": "cost_aware", "param": n})
                 for s in range(runs)]
    print(f"[paired] {len(jobs)} runs (evaluation seeds 0..{runs - 1})")
    df = monte_carlo(jobs, workers)
    df.to_csv(OUT / "gating_paired_runs.csv", index=False)

    results = []
    for metric in ("leaked_real", "missiles_on_decoys", "cost_per_real_kill"):
        for a in ("tuned", "original"):
            r = paired_difference(df, metric, "fixed", a)
            r.insert(0, "comparison", f"fixed - {a}")
            r.insert(0, "metric", metric)
            results.append(r)
    table = pd.concat(results, ignore_index=True)
    table.to_csv(OUT / "gating_paired.csv", index=False)
    lk = table[table["metric"] == "leaked_real"]
    print(lk[["comparison", "param", "n", "mean_diff", "ci95", "p_value"]].round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, (a, color) in enumerate((("tuned", "#d84315"), ("original", "#8d6e63"))):
        r = lk[lk["comparison"] == f"fixed - {a}"]
        x = np.array(r["param"]) + (k - 0.5) * 4
        ax.errorbar(x, r["mean_diff"], yerr=r["ci95"], fmt="o", capsize=4, color=color,
                    label=f"{a} thresholds")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xlabel("swarm size")
    ax.set_ylabel("leaks saved per attack vs probing always on")
    ax.set_title(f"Benefit of saturation gating (paired, {runs} attacks per point, 95% CI)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_gating_paired.png", dpi=150)
    plt.close(fig)


def stage_reaction(runs: int, workers):
    base = Scenario()
    reals = [0.5, 0.6, 0.7, 0.8, 0.9]
    decoys = [0.05, 0.15, 0.3, 0.45, 0.6]
    jobs = [(base, "sap_no_probe", s, {"variant": "no_probe", "r_real": np.nan, "r_decoy": np.nan})
            for s in range(runs)]
    for rr in reals:
        for rd in decoys:
            truth = base.with_(react_real=rr, react_decoy=rd)
            calibrated = truth.with_(sap=replace(base.sap, model_react_real=rr, model_react_decoy=rd))
            tag = {"r_real": rr, "r_decoy": rd}
            jobs += [(truth, "sap", s, {**tag, "variant": "fixed_model"}) for s in range(runs)]
            jobs += [(calibrated, "sap", s, {**tag, "variant": "calibrated_model"}) for s in range(runs)]
    print(f"[reaction] {len(jobs)} runs")
    df = monte_carlo(jobs, workers)
    df.to_csv(OUT / "probe_reaction_runs.csv", index=False)
    no_probe = df[df["variant"] == "no_probe"]["leaked_real"].mean()
    grid = (df[df["variant"] != "no_probe"]
            .groupby(["variant", "r_real", "r_decoy"])["leaked_real"].mean().reset_index())
    grid["saved_vs_no_probe"] = no_probe - grid["leaked_real"]
    grid.to_csv(OUT / "probe_reaction.csv", index=False)
    print(f"[reaction] no probing: {no_probe:.3f} real drones leaked")
    for v in ("fixed_model", "calibrated_model"):
        print(f"[reaction] {v}: leaks saved vs no probing")
        print(grid[grid["variant"] == v].pivot(index="r_real", columns="r_decoy",
                                               values="saved_vs_no_probe").round(2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    lim = np.nanmax(np.abs(grid["saved_vs_no_probe"]))
    titles = {"fixed_model": "Defender assumes real 0.80 / decoy 0.15",
              "calibrated_model": "Defender knows the true rates"}
    for ax, v in zip(axes, titles):
        g = grid[grid["variant"] == v].pivot(index="r_real", columns="r_decoy",
                                             values="saved_vs_no_probe")
        im = ax.imshow(g.values, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        ax.set_xticks(range(len(g.columns)), g.columns)
        ax.set_yticks(range(len(g.index)), g.index)
        ax.set_xlabel("true reaction rate of decoys")
        ax.set_title(titles[v])
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, f"{g.values[i, j]:+.1f}", ha="center", va="center", fontsize=9)
    axes[0].set_ylabel("true reaction rate of real drones")
    fig.colorbar(im, ax=axes, label="real drones saved per attack vs no probing")
    fig.suptitle(f"When does probing pay off? (100 drones, {runs} runs per cell; "
                 f"no probing leaks {no_probe:.2f})")
    fig.savefig(OUT / "fig8_probe_reaction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "paired", "reaction", "all"], default="all")
    ap.add_argument("--tune-runs", type=int, default=60)
    ap.add_argument("--paired-runs", type=int, default=1000)
    ap.add_argument("--reaction-runs", type=int, default=150)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage in ("tune", "all"):
        stage_tune(args.tune_runs, args.workers)
    if args.stage in ("paired", "all"):
        stage_paired(args.paired_runs, args.workers)
    if args.stage in ("reaction", "all"):
        stage_reaction(args.reaction_runs, args.workers)


if __name__ == "__main__":
    main()
