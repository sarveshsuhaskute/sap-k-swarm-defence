"""Scenario configuration.

All performance and cost values are NOTIONAL. They are chosen to be of a
plausible order of magnitude based on open literature, not taken from any
real system. Costs are in INR lakh (1 lakh = 100,000 INR).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class DroneType:
    name: str
    speed: float            # m/s
    signature: float        # multiplies radar detection range (1.0 = nominal)
    jammable: float         # probability a jamming engagement neutralises it
    gun_pk_factor: float    # multiplies gun kill probability (slow targets are easier)
    unit_cost: float        # attacker cost, INR lakh
    is_decoy: bool
    react_prob: float       # probability it visibly reacts when probed
    bg_jink: float = 0.0    # /s, intrinsic manoeuvres in normal flight (piloted course corrections)
    alt_range: tuple = (60.0, 300.0)   # m, flight altitude band used by the realistic environment


@dataclass(frozen=True)
class EffectorType:
    name: str
    max_range: float        # m
    min_range: float        # m
    channels: int           # simultaneous engagements
    service_time: float     # s the channel is busy per engagement (flight / dwell)
    pk: float               # single-shot kill probability against a nominal target
    magazine: int           # shots available (-1 = unlimited)
    cost_per_shot: float    # INR lakh
    can_probe: bool = False


@dataclass(frozen=True)
class SensorConfig:
    radar_range: float = 5000.0        # m, for signature 1.0
    detect_prob_per_s: float = 0.6     # chance per second of detecting a drone inside range
    track_delay: float = 2.0           # s from first detection to firm track
    classify_noise: float = 0.9        # std-dev of the passive classifier score (higher = worse)
    eo_range: float = 0.0              # m; EO/IR camera range (0 = no EO/IR sensor fitted)
    eo_noise: float = 0.6              # std-dev of the EO/IR classifier score (sharper than radar)


@dataclass(frozen=True)
class SAPConfig:
    """Parameters of the saturation-adaptive probing policy (the novelty)."""
    window: float = 60.0               # s, look-ahead window for the saturation index
    # Tuned on held-out seeds (run_gating_study.py): stop probing once demand meets capacity.
    theta_stress: float = 1.0          # SI above this -> STRESS mode
    theta_collapse: float = 3.0        # SI above this -> COLLAPSE mode
    probe_band_normal: tuple = (0.15, 0.85)   # probe if P(decoy) inside this band
    probe_band_stress: tuple = (0.35, 0.65)
    ignore_decoy_above: float = 0.92   # never spend on a target this likely to be a decoy
    no_missile_decoy_above: float = 0.6
    probe_time: float = 1.5            # s a probing channel is busy
    probe_margin: float = 15.0         # s of time-to-impact that must remain after a probe
    stress_max_probes: int = 0         # probing channels allowed at once in STRESS mode
    # The defender's model of how often real drones / decoys visibly react to a probe.
    model_react_real: float = 0.8
    model_react_decoy: float = 0.15
    # Probe tests. A basic probe counts any manoeuvre in the 3 s after the probe. A time-locked
    # probe starts at a random instant and only counts a manoeuvre inside the latency window in
    # which a real autopilot or operator responds, so timer-driven decoy jinks rarely match.
    basic_window: float = 3.0          # s
    tl_window: float = 1.2             # s (real reaction latency ~0.3-1.3 s after onset)
    model_tl_real: float = 0.8
    model_tl_decoy: float = 0.08
    reprobe_band: tuple = (0.2, 0.8)   # re-probe (spare capacity only) if still this uncertain
    # Behavioural baseline (SAP-3): the defender counts each track's manoeuvres outside probes.
    model_bg_rate: float = 0.05        # /s, manoeuvre rate the defender allows for steady or piloted flight
    bg_prior_time: float = 5.0         # s of pseudo-observation at model_bg_rate (shrinks early estimates)
    decoy_rate_grid: tuple = (0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 1.6)  # jink rates a decoy might use
    # Swarm-level tactic estimate: how much more sensor-flagged decoys jink than flagged real
    # drones, used as the weight of the "scripted decoy" hypothesis. Starts at zero (no
    # baseline evidence) and learns per raid.
    tactic_prior: float = 0.1          # prior share of jinking tracks (same for both groups)
    max_baseline_lr: float = 20.0      # cap on the odds shift from the behavioural baseline
    tactic_margin: float = 0.2         # decoy-minus-real jinking share needed before the baseline counts
    # Kinematic response signature (SAP-4): how a track manoeuvres when it responds. A warhead-
    # carrying drone responds sluggishly; a light decoy faking the response is snappier. The
    # response feature is modelled as N(0, 1) for real drones and N(d', 1) for decoys.
    model_sig_sep: float = 1.0         # d' the defender assumes
    max_signature_lr: float = 20.0
    tactic_min_obs: float = 8.0        # s of baseline before a track counts towards the estimate
    tactic_jink_factor: float = 3.0    # estimated rate above this x model_bg_rate counts as jinking
    # Decision-theoretic probing (VoI baseline and the shadow-priced rule, SAP-P). All values in
    # INR lakh and notional: leak_cost is the defender's value of stopping one real drone.
    leak_cost: float = 1000.0
    voi_min: float = 0.5               # smallest expected saving worth a probe
    # Keyed challenge (SAP-K): the probe also carries a random direction, for example the bearing
    # of a spoofed navigation offset, and only a response in the matching direction counts. A
    # track that closes a navigation loop corrects the right way; a decoy that only senses that
    # it is being probed can match only by chance (1 / key_directions).
    key_directions: int = 4
    key_match_real: float = 0.9        # chance a real drone's response matches the key
    model_key_real: float = 0.72       # defender's model: P(matched response | real)
    model_key_decoy: float = 0.12      # defender's model: P(matched response | decoy), cautious
    # Self-check: per raid, compare the observed probe response rate with the rate the model
    # predicts from each track's sensor-only belief. A large misfit in either direction means
    # the challenge is being answered by decoys or ignored by real drones, so probing stops.
    calib_min_probes: int = 20         # probes before the self-check can act
    probe_misfit_max: float = 0.15     # largest tolerated |observed - predicted| response rate
    pk_prior_n: float = 10.0           # pseudo-shots anchoring the learned kill rates (self-correcting SI)


@dataclass(frozen=True)
class Scenario:
    swarm_size: int = 100
    decoy_fraction: float = 0.5
    mix_real: tuple = (("quad", 0.5), ("kamikaze", 0.5))   # share of real drones by type
    waves: int = 2
    wave_gap: float = 30.0             # s between waves
    spawn_radius: float = 6000.0       # m
    attack_sector_deg: float = 120.0   # width of the attack arc (360 = all directions)
    impact_radius: float = 100.0       # m, a drone this close to the base has "leaked"
    dt: float = 0.2                    # s, time step
    max_time: float = 600.0            # s
    weather_visibility: float = 1.0    # 1 = clear, 0.5 = haze/rain (hurts laser)
    reaction_time: float = 2.0         # s, command decision delay before first engagement
    kill_assess_delay: float = 1.0     # s to confirm the result of an engagement
    react_real: float | None = None    # overrides the TRUE probe-reaction rate of real drones
    react_decoy: float | None = None   # overrides the TRUE probe-reaction rate of decoys
    # "passive" decoys do not manoeuvre; "scripted" decoys jink at random times to imitate a
    # reaction to probing; "reactive" decoys sense the probe and respond at real-drone latency.
    decoy_behaviour: str = "passive"
    jink_rate: float = 0.35            # scripted decoys: random manoeuvres per second
    real_jink_rate: float | None = None  # overrides real drones' background manoeuvre rate
    # Adaptive attacker: each real drone that gets through degrades the radar (sensor attack).
    sensor_attack: bool = False
    radar_degrade_per_leak: float = 0.2
    radar_min_factor: float = 0.4
    # Realistic environment (opt-in, so earlier results stay reproducible): drones fly at an
    # altitude, low flyers are intermittently hidden by terrain, approach paths weave, and real
    # drones make occasional route turns that count as manoeuvres.
    environment: str = "simple"        # "simple" | "realistic"
    terrain_mask_height: float = 40.0  # m; P(hidden by terrain) = exp(-altitude / this)
    weave_amplitude_deg: float = 25.0  # max heading offset of a weaving approach
    weave_period: float = 40.0         # s
    route_turn_rate: float = 0.01      # /s extra manoeuvres of real drones in realistic mode
    # Reactive decoys genuinely sense a probe and manoeuvre at real-drone latency.
    reactive_rate: float = 0.7
    decoy_key_match: float | None = None   # decoys' chance of matching a keyed challenge
    sig_sep: float = 1.0               # true kinematic separation (d') of decoy vs real responses
    package: str = "conservative"      # name of the defence package (for labelling)
    effector_overrides: dict = field(default_factory=dict)  # {"gun": {"channels": 4}, ...}
    sensor: SensorConfig = field(default_factory=SensorConfig)
    sap: SAPConfig = field(default_factory=SAPConfig)
    effector_scale: dict = field(default_factory=dict)  # e.g. {"missile": 0.5} scales magazines

    def with_(self, **kwargs) -> "Scenario":
        return replace(self, **kwargs)


DRONE_TYPES: dict[str, DroneType] = {
    "quad": DroneType("quad", speed=15.0, signature=0.5, jammable=0.6,
                      gun_pk_factor=1.3, unit_cost=1.5, is_decoy=False, react_prob=0.85,
                      bg_jink=0.03, alt_range=(30.0, 120.0)),
    "kamikaze": DroneType("kamikaze", speed=45.0, signature=1.0, jammable=0.1,
                          gun_pk_factor=0.8, unit_cost=20.0, is_decoy=False, react_prob=0.8),
    # Decoys are built to look like kamikaze drones on radar but carry no warhead.
    "decoy": DroneType("decoy", speed=40.0, signature=1.0, jammable=0.3,
                       gun_pk_factor=0.9, unit_cost=1.0, is_decoy=True, react_prob=0.15),
}

EFFECTOR_TYPES: dict[str, EffectorType] = {
    "jammer": EffectorType("jammer", max_range=3000.0, min_range=0.0, channels=2,
                           service_time=3.0, pk=1.0, magazine=-1, cost_per_shot=0.01,
                           can_probe=True),
    "missile": EffectorType("missile", max_range=6000.0, min_range=500.0, channels=2,
                            service_time=5.0, pk=0.9, magazine=12, cost_per_shot=100.0),
    "gun": EffectorType("gun", max_range=1500.0, min_range=0.0, channels=2,
                        service_time=3.0, pk=0.45, magazine=40, cost_per_shot=0.5),
    "laser": EffectorType("laser", max_range=1000.0, min_range=0.0, channels=1,
                          service_time=5.0, pk=0.85, magazine=-1, cost_per_shot=0.005),
}

# Sensor false-manoeuvre detections per second, applied to every track (steady flight looks
# like a small manoeuvre now and then because of wind and track noise).
FALSE_MANOEUVRE_RATE = 0.02

# Defence packages sized after publicly reported units (see docs/ASSUMPTIONS.md).
#  conservative : the original notional set-up (kept for reproducibility of earlier results)
#  akash_l70_d4 : 1 Akash-class battery (4 launchers x 3 = 12 ready missiles; the battery radar
#                 guides up to 8 missiles, at most 2 per target -> 4 simultaneous engagements),
#                 a 4-gun 40 mm battery (upgraded L-70 class), and 1 D4-class kit (jammer,
#                 laser, EO/IR camera)
#  heavy        : QRSAM-scale magazine (4 launchers x 6 = 24 ready missiles), 4 guns with
#                 more ammunition, and 2 D4-class kits
PACKAGES: dict[str, dict] = {
    "conservative": {},
    "akash_l70_d4": {
        "effector_overrides": {
            "missile": {"channels": 4, "magazine": 12},
            "gun": {"channels": 4, "max_range": 3000.0, "magazine": 80},
        },
        "eo_range": 2500.0,
    },
    "heavy": {
        "effector_overrides": {
            "missile": {"channels": 8, "magazine": 24},
            "gun": {"channels": 4, "max_range": 3000.0, "magazine": 160},
            "jammer": {"channels": 4},
            "laser": {"channels": 2},
        },
        "eo_range": 2500.0,
    },
}
PACKAGE_LABELS = {
    "conservative": "Conservative (notional)",
    "akash_l70_d4": "Akash battery + 4 x 40 mm guns + D4 kit",
    "heavy": "Heavy (QRSAM-scale + 2 D4 kits)",
}


def with_package(base: Scenario, name: str) -> Scenario:
    """Return the scenario with a named defence package applied."""
    spec = PACKAGES[name]
    sensor = replace(base.sensor, eo_range=spec.get("eo_range", base.sensor.eo_range))
    return base.with_(package=name, sensor=sensor,
                      effector_overrides=spec.get("effector_overrides", {}))


def effector_types_for(scenario: Scenario) -> dict[str, EffectorType]:
    """Effector definitions with the scenario's package overrides applied."""
    out = dict(EFFECTOR_TYPES)
    for name, changes in scenario.effector_overrides.items():
        out[name] = replace(out[name], **changes)
    return out
