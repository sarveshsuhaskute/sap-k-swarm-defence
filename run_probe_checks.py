"""Two reproducibility checks: the probe knock-down effect, and the RL agent as saturated-mode rule."""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import sds.simulation as simulation
from run_sapk_study import CASES, scenario
from sds import make_policy
from sds.experiments import mean_ci, paired_difference
from sds.metrics import summarise

OUT = Path(__file__).parent / "results"
VARIANTS = ["wta_greedy", "sapk", "sapk_nokill", "sapk_rl"]
DEFAULT_KILL_FACTOR = simulation.PROBE_KILL_FACTOR


def _job(args):
    case, pkg, size, beh, variant, seed = args
    import torch

    torch.set_num_threads(1)
    simulation.PROBE_KILL_FACTOR = 0.0 if variant == "sapk_nokill" else DEFAULT_KILL_FACTOR
    policy = "sapk" if variant == "sapk_nokill" else variant
    result = simulation.run_once(scenario(pkg, swarm_size=size, decoy_behaviour=beh),
                                 make_policy(policy), seed=seed)
    row = summarise(result)
    row["real_killed_by_probe"] = sum(d.killed_by == "probe" and not d.is_decoy for d in result.drones)
    row.update(param=case, variant=variant, seed=seed)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    jobs = [(*case, v, s) for case in CASES for v in VARIANTS for s in range(args.runs)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(pool.map(_job, jobs, chunksize=4))
    mean_ci(df, ["param", "variant"], ["leaked_real", "real_killed_by_probe", "probes"]).to_csv(
        OUT / "check_main.csv", index=False)
    rows = []
    for a, b in [("sapk_nokill", "wta_greedy"), ("sapk", "sapk_rl")]:
        d = paired_difference(df, "leaked_real", b, a)      # b - a: drones saved by a
        d.insert(0, "contrast", f"{a} vs {b}")
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "check_contrasts.csv", index=False)
    print(df.groupby(["param", "variant"]).leaked_real.mean().unstack().round(3).to_string())
    print(out[["contrast", "param", "mean_diff", "ci95", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
