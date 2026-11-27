"""Performance metrics for one run, including per-step kill-chain timings."""

from __future__ import annotations

import numpy as np

from .simulation import Result


def _mean(values) -> float:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def summarise(res: Result) -> dict:
    drones = res.drones
    real = [d for d in drones if not d.is_decoy]
    decoys = [d for d in drones if d.is_decoy]
    killed_real = sum(d.state == "killed" for d in real)
    leaked_real = sum(d.state == "leaked" for d in real)
    missiles_on_decoys = sum(d.shots_by.get("missile", 0) for d in decoys)

    # Classification quality: is P(decoy) on the right side of 0.5 at the end?
    tracked = [d for d in drones if d.track_time is not None]
    correct = sum((d.p_decoy >= 0.5) == d.is_decoy for d in tracked)

    out = {
        "policy": res.policy,
        "swarm_size": len(drones),
        "real": len(real),
        "decoys": len(decoys),
        "killed_real": killed_real,
        "leaked_real": leaked_real,
        "leak_rate_real": leaked_real / len(real) if real else 0.0,
        "killed_decoy": sum(d.state == "killed" for d in decoys),
        "leaked_decoy": sum(d.state == "leaked" for d in decoys),
        "missiles_used": res.shots.get("missile", 0),
        "missiles_on_decoys": missiles_on_decoys,
        "gun_bursts": res.shots.get("gun", 0),
        "laser_shots": res.shots.get("laser", 0),
        "jammer_uses": res.shots.get("jammer", 0),
        "probes": res.probes,
        "defence_cost": res.defence_cost,
        "attacker_cost": res.attacker_cost,
        "cost_exchange_ratio": res.defence_cost / res.attacker_cost if res.attacker_cost else float("nan"),
        "cost_per_real_kill": res.defence_cost / killed_real if killed_real else float("nan"),
        "classification_accuracy": correct / len(tracked) if tracked else float("nan"),
        "peak_si": max((s for _, s, _ in res.si_trace), default=0.0),
        "time_in_collapse": sum(1 for *_, m in res.si_trace if m == "COLLAPSE") * res.scenario.dt,
        # Kill-chain step timings (seconds), averaged over drones that reached each step.
        "t_detect": _mean(d.detect_time - d.spawn_time for d in drones if d.detect_time is not None),
        "t_track": _mean(d.track_time - d.detect_time for d in drones if d.track_time is not None),
        "t_decision": _mean(d.first_engage_time - d.track_time for d in drones
                            if d.first_engage_time is not None and d.track_time is not None),
        "engagements_per_kill": _mean(d.engagements for d in drones if d.state == "killed"),
        "undetected_leaks": sum(d.state == "leaked" and d.detect_time is None for d in real),
        "unengaged_real_leaks": sum(d.state == "leaked" and d.engagements == 0 for d in real),
    }
    return out


KILL_CHAIN_STEPS = [
    ("Step 1: Detection", "t_detect", "Mean seconds from launch to radar detection"),
    ("Step 2: Tracking & classification", "t_track", "Mean seconds from detection to firm track"),
    ("Step 3: Decision", "t_decision", "Mean seconds from firm track to first engagement"),
    ("Step 4: Engagement", "engagements_per_kill", "Mean engagements needed per kill"),
    ("Step 5: Kill assessment", "classification_accuracy", "Share of tracks correctly judged real/decoy"),
    ("Step 6: Leak", "leak_rate_real", "Share of real drones that reached the base"),
]
