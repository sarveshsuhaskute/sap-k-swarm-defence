"""Simulation entities: drones, effector channels and the defender's belief model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import DroneType, EffectorType

# Default defender model of how real drones and decoys respond to a probe
# (overridden per scenario by SAPConfig.model_react_real / model_react_decoy).
MODEL_REACT_REAL = 0.8
MODEL_REACT_DECOY = 0.15
DEFENDER_PRIOR_DECOY = 0.3


@dataclass
class Drone:
    id: int
    dtype: DroneType
    x: float
    y: float
    spawn_time: float
    state: str = "pending"          # pending -> inbound -> killed | leaked
    detect_time: float | None = None
    track_time: float | None = None
    first_engage_time: float | None = None
    end_time: float | None = None
    p_decoy: float = DEFENDER_PRIOR_DECOY   # belief used for decisions
    p_core: float = DEFENDER_PRIOR_DECOY    # belief from sensors and probes, before the baseline
    p_sensor: float = DEFENDER_PRIOR_DECOY  # belief from passive sensors only (for self-calibration)
    jinks: int = 0                          # manoeuvres seen outside probes (behavioural baseline)
    obs_time: float = 0.0                   # s of baseline observation
    eo_done: bool = False
    alt: float = 100.0                      # m (realistic environment)
    weave_amp: float = 0.0                  # rad
    weave_phase: float = 0.0
    probed: bool = False
    probes: int = 0
    probe_reacted: bool | None = None
    busy_until: float = -1.0        # an engagement or probe is in progress / being assessed
    evade_until: float = -1.0
    engagements: int = 0
    shots_by: dict = field(default_factory=dict)
    killed_by: str | None = None

    @property
    def is_decoy(self) -> bool:
        return self.dtype.is_decoy

    @property
    def dist(self) -> float:
        return math.hypot(self.x, self.y)

    def speed_now(self, t: float) -> float:
        # A real drone that reacts to a probe manoeuvres, losing closing speed for a while.
        return self.dtype.speed * (0.4 if t < self.evade_until else 1.0)

    def tti(self, impact_radius: float) -> float:
        """Time to impact at full speed (what the defender plans against)."""
        return max(self.dist - impact_radius, 0.0) / self.dtype.speed


@dataclass
class Channel:
    etype: EffectorType
    index: int
    busy_until: float = -1.0
    target: Drone | None = None
    action: str | None = None       # "engage" or "probe"
    hit_time: float = 0.0
    outcome: bool = False           # pre-sampled kill outcome / probe reaction

    def free(self, t: float) -> bool:
        return t >= self.busy_until


def bayes_probe_update(p_decoy: float, reacted: bool, react_real: float = MODEL_REACT_REAL,
                       react_decoy: float = MODEL_REACT_DECOY) -> float:
    """Update P(decoy) after observing whether the target reacted to a probe."""
    if reacted:
        num = p_decoy * react_decoy
        den = num + (1 - p_decoy) * react_real
    else:
        num = p_decoy * (1 - react_decoy)
        den = num + (1 - p_decoy) * (1 - react_real)
    return num / den if den > 0 else p_decoy


def passive_classifier_posterior(score: float, noise: float,
                                 prior: float = DEFENDER_PRIOR_DECOY) -> float:
    """P(decoy | score) where score ~ N(1, noise) for decoys and N(0, noise) for real drones."""
    log_lr = (2 * score - 1) / (2 * noise ** 2)
    log_lr = max(min(log_lr, 50.0), -50.0)
    odds = prior / (1 - prior) * math.exp(log_lr)
    return odds / (1 + odds)
