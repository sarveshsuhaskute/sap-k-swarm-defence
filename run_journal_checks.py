"""Checks a journal reviewer will ask for.

    python run_journal_checks.py              # full run (~20 min)
    python run_journal_checks.py --runs 10    # quick check

1. SI validation: does the saturation index predict when real drones start to leak?
2. Sensitivity of SAP-K to its own settings, one at a time, paired against the default.
3. Decision-time cost of each policy (real-time feasibility).
4. Holm-Bonferroni correction of the main SAP-K contrasts.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sds import Scenario, make_policy
from sds.config import with_package
from sds.experiments import monte_carlo, paired_difference
from sds.simulation import Simulation

OUT = Path(__file__).parent / "results"
PACKAGES = {"conservative": range(40, 261, 20), "akash_l70_d4": range(80, 361, 40),
            "heavy": range(120, 481, 60)}
SENS_CASES = [("C-140-scripted", "conservative", 140, "scripted"),
              ("A-160-reactive", "akash_l70_d4", 160, "reactive"),
              ("A-220-reactive", "akash_l70_d4", 220, "reactive")]
# (setting, values): SAPConfig fields, plus decoy_key_match handled per scenario.
SETTINGS = [("key_directions", [2, 8]),
            ("key_match_real", [0.8, 0.97]),
            ("model_key_decoy", [0.06, 0.25]),
            ("probe_misfit_max", [0.1, 0.25]),
            ("calib_min_probes", [10, 40]),
            ("pk_prior_n", [3.0, 30.0]),
            ("leak_cost", [300.0, 3000.0]),
            ("tl_window", [0.8, 1.6])]


def scenario(pkg: str, **kw) -> Scenario:
    sc = Scenario() if pkg == "conservative" else with_package(Scenario(), pkg)
    return sc.with_(**kw)


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values."""
    order = p.sort_values().index
    m = len(p)
    adj, running = {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min((m - i) * p[idx], 1.0))
        adj[idx] = running
    return pd.Series(adj).reindex(p.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    # 1. SI validation.
    jobs = []
    for pkg, sizes in PACKAGES.items():
        for size in sizes:
            sc = scenario(pkg, swarm_size=size)
            for p in ("wta_greedy", "sapk"):
                jobs += [(sc, p, s, {"variant": p, "package": pkg, "param": size})
                         for s in range(max(args.runs // 4, 5))]
    print(f"[1/4] SI validation: {len(jobs)} runs")
    dv = monte_carlo(jobs, args.workers)
    dv.to_csv(OUT / "journal_si_validation.csv", index=False)
    bins = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 2, 3, 5, 100]
    dv["si_bin"] = pd.cut(dv["peak_si"], bins)
    tab = dv.groupby(["variant", "si_bin"], observed=True)["leak_rate_real"].agg(["mean", "count"])
    print(tab.round(3).to_string())
    for p, g in dv.groupby("variant"):
        below = g[g.peak_si < 1.0]["leak_rate_real"]
        above = g[g.peak_si >= 1.0]["leak_rate_real"]
        rho = g[["peak_si", "leak_rate_real"]].corr(method="spearman").iloc[0, 1]
        print(f"  {p}: leak rate {below.mean():.3f} with peak SI < 1 (n={len(below)}), "
              f"{above.mean():.3f} with peak SI >= 1 (n={len(above)}); Spearman rho {rho:.2f}")

    # 2. Sensitivity of SAP-K to its own settings.
    jobs = []
    for case, pkg, size, beh in SENS_CASES:
        base = scenario(pkg, swarm_size=size, decoy_behaviour=beh)
        jobs += [(base, "sapk", s, {"variant": "default", "param": case}) for s in range(args.runs)]
        for name, values in SETTINGS:
            for v in values:
                sc = base.with_(sap=replace(base.sap, **{name: v}))
                jobs += [(sc, "sapk", s, {"variant": f"{name}={v}", "param": case})
                         for s in range(args.runs)]
    print(f"\n[2/4] SAP-K setting sensitivity: {len(jobs)} runs")
    ds = monte_carlo(jobs, args.workers)
    rows = []
    for variant in ds.variant.unique():
        if variant == "default":
            continue
        d = paired_difference(ds, "leaked_real", variant, "default")   # variant - default
        d.insert(0, "setting", variant)
        rows.append(d)
    sens = pd.concat(rows, ignore_index=True)
    sens.to_csv(OUT / "journal_sensitivity.csv", index=False)
    print("Change in real drones leaked vs the default setting (+ = worse)")
    piv = sens.pivot(index="setting", columns="param", values="mean_diff").round(2)
    print(piv.to_string())
    print(f"  largest change: {sens['mean_diff'].abs().max():.2f} drones;"
          f" significant at p < 0.01: {(sens.p_value < 0.01).sum()} of {len(sens)}")

    # 3. Decision time per step.
    print("\n[3/4] decision time per simulation step")
    timing = []
    for pkg, size in [("akash_l70_d4", 160), ("heavy", 300), ("heavy", 480)]:
        sc = scenario(pkg, swarm_size=size, decoy_behaviour="reactive")
        for p in ("wta_greedy", "sap3", "sapk"):
            sim = Simulation(sc, make_policy(p), seed=0)
            calls, spent, worst = [0], [0.0], [0.0]
            assign = sim.policy.assign

            def timed(s, t, assign=assign, calls=calls, spent=spent, worst=worst):
                t0 = time.perf_counter()
                out = assign(s, t)
                dt = time.perf_counter() - t0
                spent[0] += dt
                worst[0] = max(worst[0], dt)
                calls[0] += 1
                return out

            sim.policy.assign = timed
            sim.run()
            timing.append({"package": pkg, "swarm": size, "policy": p,
                           "mean_ms": 1000 * spent[0] / calls[0], "max_ms": 1000 * worst[0]})
    timing = pd.DataFrame(timing)
    timing.to_csv(OUT / "journal_timing.csv", index=False)
    print(timing.round(3).to_string(index=False))

    # 4. Holm-Bonferroni on the main SAP-K contrasts.
    print("\n[4/4] Holm-Bonferroni correction of results/sapk_contrasts.csv")
    c = pd.read_csv(OUT / "sapk_contrasts.csv").dropna(subset=["p_value"]).reset_index(drop=True)
    c["p_holm"] = holm(c["p_value"])
    c.to_csv(OUT / "journal_contrasts_holm.csv", index=False)
    main_c = c[c.contrast == "sapk vs wta_greedy"]
    print(f"  SAP-K vs greedy WTA: largest Holm-adjusted p = {main_c.p_holm.max():.2e} over {len(main_c)} cases")
    print(f"  all contrasts: {(c.p_value < 0.05).sum()} significant before, {(c.p_holm < 0.05).sum()} after"
          f" correction (of {len(c)})")

    # Figure: leak rate against peak SI.
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for p, col, lab in [("wta_greedy", "#8d6e63", "Greedy WTA"), ("sapk", "#e65100", "SAP-K")]:
        g = dv[dv.variant == p].groupby("si_bin", observed=True)
        mids = [iv.mid if iv.right < 100 else 7 for iv in g.groups.keys()]
        ax.plot(mids, g["leak_rate_real"].mean().values, marker="o", ms=3, color=col, label=lab)
    ax.axvline(1.0, ls=":", color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Peak saturation index in the raid")
    ax.set_ylabel("Share of real drones leaked")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig18_si_validation.png", dpi=200)
    print("\nwrote results/journal_*.csv and fig18_si_validation.png")


if __name__ == "__main__":
    main()
