"""Real-time defence saturation index (Novelty 2).

SI = expected real threats arriving within the look-ahead window
     ------------------------------------------------------------
     expected kills the defence can still deliver in that window

  * SI < theta_stress              -> NORMAL   (spare capacity: probe freely)
  * theta_stress <= SI < collapse  -> STRESS   (probe only the most uncertain targets)
  * SI >= theta_collapse           -> COLLAPSE (stop probing, triage by threat)

Capacity is limited both by engagement rate (channels / service time over the
time a target spends inside the effector's range) and by remaining ammunition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .simulation import Simulation

NORMAL, STRESS, COLLAPSE = "NORMAL", "STRESS", "COLLAPSE"

# Defender's planning estimate of each effector's kill probability against an average threat.
PLANNING_PK = {"jammer": 0.25, "missile": 0.9, "gun": 0.45, "laser": 0.85}


def saturation_index(sim: "Simulation", t: float) -> float:
    cfg = sim.scenario.sap
    tracked = [d for d in sim.active_drones() if d.track_time is not None and t >= d.track_time]
    tracked = [d for d in tracked if d.p_decoy < cfg.ignore_decoy_above]

    threats = 0.0
    speeds = []
    for d in tracked:
        if d.tti(sim.scenario.impact_radius) <= cfg.window:
            threats += 1.0 - d.p_decoy
        speeds.append(d.dtype.speed)
    if threats == 0.0:
        return 0.0
    v_mean = sum(speeds) / len(speeds)

    capacity = 0.0
    for name, etype in sim.effector_types.items():
        in_range_time = max(etype.max_range - etype.min_range, 0.0) / v_mean
        if name == "laser":
            in_range_time *= sim.scenario.weather_visibility
        window = min(cfg.window, in_range_time)
        service = sim.service_time(etype)
        rate_limited = etype.channels * window / service
        ammo = sim.ammo_left(name)
        shots = rate_limited if ammo < 0 else min(rate_limited, ammo)
        pk = PLANNING_PK.get(name, etype.pk)
        if name == "laser":
            pk *= sim.scenario.weather_visibility
        if sim.learn_pk:
            # Kill assessments show how well each weapon is really doing in this raid.
            n_shots, n_kills = sim.assessed[name]
            pk = (n_kills + cfg.pk_prior_n * pk) / (n_shots + cfg.pk_prior_n)
        capacity += shots * pk

    return threats / max(capacity, 1e-6)


def mode_for(si: float, theta_stress: float, theta_collapse: float) -> str:
    if si >= theta_collapse:
        return COLLAPSE
    if si >= theta_stress:
        return STRESS
    return NORMAL
