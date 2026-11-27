"""Final study of SAP-K: strong baselines, ablations, a key-reading stress test and
parameter uncertainty.

    python run_sapk_study.py              # full study (~25 min)
    python run_sapk_study.py --runs 20 --worlds 40    # quick check

SAP-K combines four parts, each removed in turn in the ablation:
  key        keyed time-locked challenge (a response must start in the latency window AND
             match a random direction)
  baseline   per-track behavioural baseline (SAP-3)
  self-check stop probing for the rest of the raid if the challenge is answered more often
             than the model predicts (decoys reading the key)
  gate       saturation-gated probing (the SI also switches engagement to greedy WTA)
  learned Pk the SI's capacity uses kill rates learned from this raid's kill assessments
Paired seeds throughout. Parameter uncertainty: every "world" redraws the true parameters,
which the defender's model does not know.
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

from sds import Scenario
from sds.config import effector_types_for, with_package
from sds.experiments import mean_ci, monte_carlo, paired_difference

OUT = Path(__file__).parent / "results"
MAIN = ["cost_aware", "wta_greedy", "sap3", "wta_sap3", "sapk",
        "sapk_nokey", "sapk_nobase", "sapk_nocheck", "sapk_nogate", "sapk_cal", "sapk_nolearn"]
LABELS = {"cost_aware": "Cost-aware", "wta_greedy": "Greedy WTA (no probing)", "sap3": "SAP-3",
          "wta_sap3": "WTA + SAP-3 probing", "sapk": "SAP-K (proposed)",
          "sapk_nokey": "SAP-K without key", "sapk_nobase": "SAP-K without baseline",
          "sapk_nocheck": "SAP-K without self-check", "sapk_nogate": "SAP-K without probe gating",
          "sapk_cal": "SAP-K without adaptive engagement",
          "sapk_nolearn": "SAP-K without learned kill rates"}
CASES = [  # (case id, package, swarm size, decoy behaviour)
    ("C-100-passive", "conservative", 100, "passive"),
    ("C-140-passive", "conservative", 140, "passive"),
    ("C-140-scripted", "conservative", 140, "scripted"),
    ("A-160-passive", "akash_l70_d4", 160, "passive"),
    ("A-160-scripted", "akash_l70_d4", 160, "scripted"),
    ("A-160-reactive", "akash_l70_d4", 160, "reactive"),
    ("A-220-reactive", "akash_l70_d4", 220, "reactive"),
    ("H-300-scripted", "heavy", 300, "scripted"),
]
KEY_MATCH = [0.25, 0.4, 0.55, 0.7, 0.9]
KEY_POLICIES = ["wta_greedy", "sapk_nocheck", "sapk"]
WORLD_POLICIES = ["wta_greedy", "wta_sap3", "sapk", "sapk_nolearn"]
SIZES = {"conservative": (80, 180), "akash_l70_d4": (120, 260), "heavy": (200, 360)}


def scenario(pkg: str, **kw) -> Scenario:
    sc = Scenario() if pkg == "conservative" else with_package(Scenario(), pkg)
    return sc.with_(**kw)


def random_world(rng: np.random.Generator) -> tuple[Scenario, dict]:
    """True parameters drawn at random; the defender keeps its fixed model."""
    pkg = str(rng.choice(list(SIZES)))
    lo, hi = SIZES[pkg]
    beh = str(rng.choice(["passive", "scripted", "reactive"]))
    tags = {"package": pkg, "behaviour": beh,
            "swarm_size": int(rng.integers(lo, hi + 1)),
            "decoy_fraction": float(rng.uniform(0.2, 0.7)),
            "jink_rate": float(rng.uniform(0.1, 0.8)),
            "reactive_rate": float(rng.uniform(0.4, 0.9)),
            "react_real": float(rng.uniform(0.6, 0.95)),
            "react_decoy": float(rng.uniform(0.05, 0.3)),
            "weather": float(rng.uniform(0.5, 1.0)),
            "noise_x": float(rng.uniform(0.7, 1.3)),
            "radar_x": float(rng.uniform(0.7, 1.3)),
            "pk_x": float(rng.uniform(0.75, 1.25)),
            "service_x": float(rng.uniform(0.75, 1.25)),
            "magazine_x": float(rng.uniform(0.6, 1.4))}
    sc = scenario(pkg, swarm_size=tags["swarm_size"], decoy_behaviour=beh,
                  decoy_fraction=tags["decoy_fraction"], jink_rate=tags["jink_rate"],
                  reactive_rate=tags["reactive_rate"], react_real=tags["react_real"],
                  react_decoy=tags["react_decoy"], weather_visibility=tags["weather"])
    overrides = {}
    for name, et in effector_types_for(sc).items():
        overrides[name] = dict(sc.effector_overrides.get(name, {}))
        overrides[name]["pk"] = min(et.pk * tags["pk_x"], 1.0)
        overrides[name]["service_time"] = et.service_time * tags["service_x"]
    sensor = replace(sc.sensor, classify_noise=sc.sensor.classify_noise * tags["noise_x"],
                     radar_range=sc.sensor.radar_range * tags["radar_x"])
    scale = {n: tags["magazine_x"] for n in ("missile", "gun")}
    return sc.with_(effector_overrides=overrides, sensor=sensor, effector_scale=scale), tags


def report(df, contrasts, title):
    rows = []
    for a, b in contrasts:
        d = paired_difference(df, "leaked_real", b, a)   # b - a: drones saved by a
        d.insert(0, "contrast", f"{a} vs {b}")
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    print(f"\n{title} (mean_diff > 0: the first policy saves real drones)")
    for contrast, g in out.groupby("contrast", sort=False):
        print(f"  {contrast}")
        for _, r in g.iterrows():
            print(f"    {str(r['param']):16s} {r['mean_diff']:+.2f} ± {r['ci95']:.2f}  p={r['p_value']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--worlds", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    n = args.runs

    # 1. Strong baselines and ablations.
    jobs = []
    for case, pkg, size, beh in CASES:
        sc = scenario(pkg, swarm_size=size, decoy_behaviour=beh)
        for p in MAIN:
            jobs += [(sc, p, s, {"variant": p, "param": case}) for s in range(n)]
    print(f"[1/3] baselines and ablations: {len(jobs)} runs")
    df = monte_carlo(jobs, args.workers)
    summary = mean_ci(df, ["param", "variant"], ["leaked_real", "missiles_on_decoys", "probes",
                                                 "classification_accuracy", "cost_per_real_kill"])
    summary.to_csv(OUT / "sapk_main.csv", index=False)
    table = summary.pivot(index="variant", columns="param", values="leaked_real")
    print("\nReal drones leaked (mean of", n, "paired attacks)")
    print(table.loc[MAIN, [c[0] for c in CASES]].round(2).to_string())
    contrasts = report(df, [("sapk", "wta_greedy"), ("sapk", "sap3"), ("sapk", "sapk_nokey"),
                            ("sapk", "sapk_nobase"), ("sapk", "sapk_nocheck"),
                            ("sapk", "sapk_nogate"), ("sapk", "sapk_cal"), ("sapk", "sapk_nolearn")],
                      "Paired contrasts")
    contrasts.to_csv(OUT / "sapk_contrasts.csv", index=False)

    # 2. Key-reading stress test: decoys that can partly read the key.
    jobs = []
    for m in KEY_MATCH:
        sc = scenario("akash_l70_d4", swarm_size=160, decoy_behaviour="reactive", decoy_key_match=m)
        for p in KEY_POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": m}) for s in range(n)]
    print(f"\n[2/3] key-reading stress test: {len(jobs)} runs")
    dk = monte_carlo(jobs, args.workers)
    mean_ci(dk, ["param", "variant"], ["leaked_real", "probes"]).to_csv(OUT / "sapk_keymatch.csv", index=False)
    key_contrasts = report(dk, [("sapk", "wta_greedy"), ("sapk", "sapk_nocheck")],
                           "Key-reading stress test (Akash, 160 drones, reactive decoys)")
    key_contrasts.to_csv(OUT / "sapk_keymatch_paired.csv", index=False)

    # 3. Parameter uncertainty: random worlds, two paired seeds each.
    rng = np.random.default_rng(20261030)
    jobs, worlds = [], []
    for w in range(args.worlds):
        sc, tags = random_world(rng)
        worlds.append({"world": w, **tags})
        for p in WORLD_POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": w}) for s in (0, 1)]
    print(f"\n[3/3] parameter uncertainty: {args.worlds} worlds, {len(jobs)} runs")
    dw = monte_carlo(jobs, args.workers)
    per_world = dw.groupby(["param", "variant"])["leaked_real"].mean().unstack()
    per_world = per_world.join(pd.DataFrame(worlds).set_index("world"))
    per_world.to_csv(OUT / "sapk_worlds.csv")
    saved = per_world["wta_greedy"] - per_world["sapk"]
    saved3 = per_world["wta_sap3"] - per_world["sapk"]
    print(f"  SAP-K vs greedy WTA: saves {saved.mean():+.2f} ± {1.96 * saved.std() / np.sqrt(len(saved)):.2f}"
          f" real drones per attack; at least as good in {(saved >= 0).mean():.0%} of worlds,"
          f" strictly better in {(saved > 0).mean():.0%}")
    print(f"  SAP-K vs WTA + SAP-3: saves {saved3.mean():+.2f} ± {1.96 * saved3.std() / np.sqrt(len(saved3)):.2f};"
          f" at least as good in {(saved3 >= 0).mean():.0%} of worlds")
    for beh, g in per_world.groupby("behaviour"):
        s = g["wta_greedy"] - g["sapk"]
        print(f"    {beh:9s} worlds {len(g):3d}: saves {s.mean():+.2f}, at least as good in {(s >= 0).mean():.0%}")
    gap = per_world["react_real"] - per_world["react_decoy"]
    for lo, hi in [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9)]:
        g = saved[(gap >= lo) & (gap < hi)]
        if len(g):
            print(f"    true reaction gap {lo:.1f}-{hi:.1f}: saves {g.mean():+.2f} ({len(g)} worlds)")
    worst = per_world.assign(saved=saved).nsmallest(5, "saved")
    print("  Worst five worlds for SAP-K:")
    print(worst[["package", "behaviour", "swarm_size", "decoy_fraction", "react_real", "react_decoy",
                 "wta_greedy", "sapk", "saved"]].round(2).to_string())

    # Figures.
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    show = ["cost_aware", "wta_greedy", "wta_sap3", "sap3", "sapk"]
    colors = ["#26a69a", "#8d6e63", "#7b1fa2", "#90a4ae", "#e65100"]
    cases = [c[0] for c in CASES]
    x = np.arange(len(cases))
    w = 0.8 / len(show)
    for i, p in enumerate(show):
        sub = summary[summary.variant == p].set_index("param").loc[cases]
        axes[0].bar(x + (i - len(show) / 2 + 0.5) * w, sub["leaked_real"], w, yerr=sub["leaked_real_ci"],
                    capsize=2, label=LABELS[p], color=colors[i])
    axes[0].set_xticks(x, cases, rotation=20)
    axes[0].set_ylabel("Real drones leaked per attack")
    axes[0].set_title("SAP-K against strong baselines (paired attacks, 95% CI)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    km = mean_ci(dk, ["param", "variant"], ["leaked_real"])
    for p, c in zip(KEY_POLICIES, ["#8d6e63", "#90a4ae", "#e65100"]):
        sub = km[km.variant == p]
        axes[1].errorbar(sub["param"], sub["leaked_real"], yerr=sub["leaked_real_ci"], marker="o",
                         capsize=3, label=LABELS[p], color=c)
    axes[1].axvline(0.25, ls=":", color="grey")
    axes[1].set_xlabel("Decoys' chance of matching the key (0.25 = guessing)")
    axes[1].set_ylabel("Real drones leaked per attack")
    axes[1].set_title("Decoys that can read the key")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig16_sapk.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(saved, bins=30, color="#e65100", alpha=0.85)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Real drones saved per attack by SAP-K vs greedy WTA")
    ax.set_ylabel("Random worlds")
    ax.set_title(f"Parameter uncertainty: {len(saved)} random worlds")
    fig.tight_layout()
    fig.savefig(OUT / "fig17_parameter_uncertainty.png", dpi=150)
    print("\nwrote results/sapk_*.csv, fig16_sapk.png, fig17_parameter_uncertainty.png")


if __name__ == "__main__":
    main()
