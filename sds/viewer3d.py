"""Records a run in detail and renders it as an interactive 3D (Three.js) engagement view.

The simulation itself is 2D (ground range). Altitude in the 3D view is a display-only
flight profile per drone type, with a terminal dive near the base.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .config import Scenario
from .metrics import summarise
from .simulation import Simulation

TEMPLATE = Path(__file__).with_name("viewer3d.html")


class RecordingSimulation(Simulation):
    """A Simulation that also logs every engagement, probe, belief change and position."""

    def __init__(self, scenario: Scenario, policy, seed: int | None = None, frame_every: float = 0.6):
        super().__init__(scenario, policy, seed=seed, record_frames=True, frame_every=frame_every)
        self.events: list[list] = []          # [t0, t1, effector, channel, drone, action, outcome]
        self.beliefs: dict[int, list] = {}    # drone id -> [[t, p_decoy], ...]
        self.frame_times: list[float] = []
        self.track_f0: dict[int, int] = {}
        self.track_xy: dict[int, list] = {}
        self.si_samples: list[list] = []
        self.first_probe: dict[int, float] = {}

    def _detect(self, t):
        undetected = [d for d in self.active_drones() if d.detect_time is None]
        super()._detect(t)
        for d in undetected:
            if d.detect_time is not None:
                self.beliefs[d.id] = [[round(d.track_time, 2), round(d.p_decoy, 3)]]

    def _start(self, a, t):
        was_free = a.channel.free(t)
        super()._start(a, t)
        ch = a.channel
        if was_free and ch.target is a.drone and ch.busy_until > t:
            self.events.append([round(t, 2), round(ch.hit_time, 2), ch.etype.name, ch.index,
                                a.drone.id, a.action, bool(ch.outcome)])

    def _resolve(self, t):
        due = [(ch.target, ch.action) for ch in self.channels
               if ch.target is not None and t >= ch.hit_time]
        super()._resolve(t)
        for d, action in due:
            if action == "probe" and d.probed and d.id in self.beliefs:
                self.beliefs[d.id].append([round(t, 2), round(d.p_decoy, 3)])
                self.first_probe.setdefault(d.id, round(t, 2))

    def _record(self, t):
        fi = len(self.frame_times)
        self.frame_times.append(round(t, 2))
        self.si_samples.append([round(t, 2), round(self.si, 3), self.mode])
        for d in self.drones:
            hist = self.beliefs.get(d.id)
            if d.state == "inbound" and hist and abs(hist[-1][1] - d.p_decoy) > 0.04:
                hist.append([round(t, 2), round(d.p_decoy, 3)])   # baseline / EO/IR updates
            if d.state == "inbound":
                if d.id not in self.track_f0:
                    self.track_f0[d.id] = fi
                    self.track_xy[d.id] = []
                self.track_xy[d.id] += [int(round(d.x)), int(round(d.y))]


def build_payload(scenario: Scenario, policy, seed: int | None = None) -> tuple[dict, dict]:
    sim = RecordingSimulation(scenario, policy, seed=seed)
    res = sim.run()
    summary = summarise(res)
    drones = []
    for d in res.drones:
        drones.append({
            "id": d.id, "type": d.dtype.name, "decoy": d.is_decoy,
            "spawn": round(d.spawn_time, 2),
            "detect": None if d.detect_time is None else round(d.detect_time, 2),
            "track": None if d.track_time is None else round(d.track_time, 2),
            "end": round(d.end_time, 2) if d.end_time is not None else None,
            "state": d.state, "killedBy": d.killed_by,
            "f0": sim.track_f0.get(d.id, -1), "xy": sim.track_xy.get(d.id, []),
            "endXY": [int(round(d.x)), int(round(d.y))],
            "belief": sim.beliefs.get(d.id, []),
            "probedAt": sim.first_probe.get(d.id),
            "speed": d.dtype.speed,
            "alt": round(d.alt, 1) if scenario.environment == "realistic" else None,
        })
    ranges = {}
    for name, et in sim.effector_types.items():
        r = et.max_range * (scenario.weather_visibility if name == "laser" else 1.0)
        ranges[name] = {"max": r, "min": et.min_range, "channels": et.channels,
                        "magazine": sim.ammo[name] + sim.shots[name] if et.magazine >= 0 else -1}
    payload = {
        "meta": {
            "policy": res.policy, "swarm": scenario.swarm_size, "package": scenario.package,
            "decoyFraction": scenario.decoy_fraction, "impactRadius": scenario.impact_radius,
            "spawnRadius": scenario.spawn_radius, "radarRange": scenario.sensor.radar_range,
            "weather": scenario.weather_visibility,
            "thetaStress": scenario.sap.theta_stress, "thetaCollapse": scenario.sap.theta_collapse,
            "tEnd": max((d["end"] or 0) for d in drones),
        },
        "ranges": ranges,
        "frameTimes": sim.frame_times,
        "drones": drones,
        "events": sim.events,
        "si": sim.si_samples,
        "summary": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in summary.items()},
    }
    return payload, summary


def render_html(payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":"))
    return TEMPLATE.read_text().replace("__PAYLOAD__", data)
