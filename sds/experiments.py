"""Monte Carlo experiments: policy comparison, saturation sweep, decoy sweep, sensitivity."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import Scenario
from .metrics import summarise
from .policies import make_policy
from .simulation import run_once

ALL_POLICIES = ["naive", "threat", "cost_aware", "sap_no_probe", "sap_fixed", "sap"]


def _job(args) -> dict:
    scenario, policy_name, seed, tags = args
    row = summarise(run_once(scenario, make_policy(policy_name), seed=seed))
    row.update(tags)
    row["seed"] = seed
    return row


def monte_carlo(jobs: list[tuple], workers: int | None = None) -> pd.DataFrame:
    """Run (scenario, policy, seed, tags) jobs in parallel and return one row per run."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_job, jobs, chunksize=4))
    return pd.DataFrame(rows)


def mean_ci(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean and 95% confidence half-width for each metric."""
    g = df.groupby(by)[cols]
    mean = g.mean()
    half = 1.96 * g.std(ddof=1) / np.sqrt(g.count())
    out = mean.copy()
    for c in cols:
        out[c + "_ci"] = half[c]
    return out.reset_index()


def paired_difference(df: pd.DataFrame, metric: str, a: str, b: str,
                      by: str = "param", key: str = "variant") -> pd.DataFrame:
    """Per-seed paired difference (a - b) of a metric, with a 95% CI and two-sided p-value.

    Both variants must have been run on the same seeds, so each pair shares its attack plan.
    """
    va = df[df[key] == a].set_index([by, "seed"])[metric]
    vb = df[df[key] == b].set_index([by, "seed"])[metric]
    diff = (va - vb).dropna().rename("diff").reset_index()
    rows = []
    for level, g in diff.groupby(by):
        n = len(g)
        mean = g["diff"].mean()
        sd = g["diff"].std(ddof=1)
        se = sd / math.sqrt(n) if n > 1 else float("nan")
        z = mean / se if se and se > 0 else float("nan")
        p = math.erfc(abs(z) / math.sqrt(2)) if not math.isnan(z) else float("nan")
        # Wilcoxon signed-rank: a check that does not assume normally distributed differences.
        nz = g["diff"][g["diff"] != 0]
        p_w = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")
        rows.append({by: level, "n": n, "mean_diff": mean, "ci95": 1.96 * se, "p_value": p,
                     "p_wilcoxon": p_w,
                     f"mean_{a}": va.loc[level].mean(), f"mean_{b}": vb.loc[level].mean()})
    return pd.DataFrame(rows)


def compare_policies(scenario: Scenario, runs: int, policies=ALL_POLICIES, workers=None) -> pd.DataFrame:
    jobs = [(scenario, p, s, {}) for p in policies for s in range(runs)]
    return monte_carlo(jobs, workers)


def saturation_sweep(base: Scenario, sizes, runs: int, policies, workers=None) -> pd.DataFrame:
    jobs = [(base.with_(swarm_size=n), p, s, {"param": n})
            for n in sizes for p in policies for s in range(runs)]
    return monte_carlo(jobs, workers)


def decoy_sweep(base: Scenario, fractions, runs: int, policies, workers=None) -> pd.DataFrame:
    jobs = [(base.with_(decoy_fraction=f), p, s, {"param": f})
            for f in fractions for p in policies for s in range(runs)]
    return monte_carlo(jobs, workers)


def _vary(base: Scenario, name: str, factor: float) -> Scenario:
    sen = base.sensor
    if name == "radar_range":
        return base.with_(sensor=replace(sen, radar_range=sen.radar_range * factor))
    if name == "classify_noise":
        return base.with_(sensor=replace(sen, classify_noise=sen.classify_noise * factor))
    if name == "reaction_time":
        return base.with_(reaction_time=base.reaction_time * factor)
    if name == "missile_magazine":
        return base.with_(effector_scale={**base.effector_scale, "missile": factor})
    if name == "gun_magazine":
        return base.with_(effector_scale={**base.effector_scale, "gun": factor})
    if name == "decoy_fraction":
        return base.with_(decoy_fraction=min(base.decoy_fraction * factor, 0.95))
    if name == "weather_visibility":
        return base.with_(weather_visibility=min(base.weather_visibility * factor, 1.0))
    if name == "swarm_size":
        return base.with_(swarm_size=int(round(base.swarm_size * factor)))
    raise ValueError(name)


SENSITIVITY_PARAMS = ["swarm_size", "decoy_fraction", "radar_range", "reaction_time",
                      "missile_magazine", "gun_magazine", "classify_noise", "weather_visibility"]


def sensitivity(base: Scenario, runs: int, policy: str = "sap", delta: float = 0.3,
                params=SENSITIVITY_PARAMS, workers=None) -> pd.DataFrame:
    """One-at-a-time sensitivity: each parameter at (1 - delta) and (1 + delta)."""
    jobs = [(base, policy, s, {"param": "baseline", "level": "base"}) for s in range(runs)]
    for name in params:
        for level, f in (("low", 1 - delta), ("high", 1 + delta)):
            jobs += [(_vary(base, name, f), policy, s, {"param": name, "level": level})
                     for s in range(runs)]
    return monte_carlo(jobs, workers)
