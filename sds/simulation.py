"""Time-stepped simulation of a layered counter-drone defence.

Kill chain modelled for every drone:
  1. Detection        radar picks the drone up (range depends on its signature)
  2. Tracking         firm track and passive classification -> initial P(decoy)
  3. Decision         command delay, then the allocation policy picks effector + target
  4. Engagement       effector busy for its service time, ammunition consumed
  5. Kill assessment  result known after a short delay; misses go back to the pool
  6. Leak             a drone that reaches the impact radius has got through
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import DRONE_TYPES, FALSE_MANOEUVRE_RATE, EffectorType, Scenario, effector_types_for
from .entities import Channel, Drone, bayes_probe_update, passive_classifier_posterior
from .saturation import NORMAL, mode_for, saturation_index

# Mean of the passive classifier score by drone type (decoys imitate kamikaze drones).
CLASSIFIER_MEAN = {"quad": -1.0, "kamikaze": 0.0, "decoy": 1.0}
EVADE_DURATION = 3.0
PROBE_KILL_FACTOR = 0.3   # a short jamming probe is weaker than a full jamming engagement


@dataclass
class Assignment:
    channel: Channel
    drone: Drone
    action: str = "engage"   # or "probe"


@dataclass
class Frame:
    t: float
    drones: list            # (id, x, y, state, is_decoy, p_decoy)
    beams: list             # (effector, x, y, action)
    si: float
    mode: str


@dataclass
class Result:
    scenario: Scenario
    policy: str
    drones: list
    shots: dict
    defence_cost: float
    attacker_cost: float
    probes: int
    si_trace: list = field(default_factory=list)
    frames: list = field(default_factory=list)


class Simulation:
    def __init__(self, scenario: Scenario, policy, seed: int | None = None,
                 record_frames: bool = False, frame_every: float = 1.0):
        self.scenario = scenario
        self.policy = policy
        self.rng = np.random.default_rng(seed)
        # Separate stream for sensor-side randomness added later (EO/IR, manoeuvre counting),
        # so earlier results stay bit-for-bit reproducible.
        self.rng_obs = np.random.default_rng(None if seed is None else seed + 7_777_777)
        self.use_baseline = bool(getattr(policy, "use_baseline", False))
        self.radar_factor = 1.0
        self.tactic_weight = 0.0
        self.calibrate = bool(getattr(policy, "calibrate", False))
        self.probe_log: list[tuple[float, bool]] = []   # (sensor-only P(decoy), reacted)
        self.probe_gap: float | None = None
        self.probe_informative = True
        # Self-correcting SI: learn each effector's real kill rate from kill assessments.
        self.learn_pk = bool(getattr(policy, "learn_pk", False))
        self.assessed = {name: [0, 0] for name in effector_types_for(scenario)}   # [shots, kills]
        self.record_frames = record_frames
        self.frame_every = frame_every
        self.effector_types: dict[str, EffectorType] = effector_types_for(scenario)
        self.ammo: dict[str, int] = {}
        for name, et in self.effector_types.items():
            scale = scenario.effector_scale.get(name, 1.0)
            self.ammo[name] = -1 if et.magazine < 0 else int(round(et.magazine * scale))
        self.channels = [Channel(et, i) for et in self.effector_types.values()
                         for i in range(et.channels)]
        self.shots = {name: 0 for name in self.effector_types}
        self.probes = 0
        self.si = 0.0
        self.mode = NORMAL
        self.si_trace: list[tuple[float, float, str]] = []
        self.frames: list[Frame] = []
        self.drones = self._spawn_plan()
        self.realistic = scenario.environment == "realistic"
        if self.realistic:
            amp = math.radians(scenario.weave_amplitude_deg)
            for d in self.drones:
                d.alt = float(self.rng_obs.uniform(*d.dtype.alt_range))
                d.weave_amp = amp * float(self.rng_obs.uniform(0.3, 1.0))
                d.weave_phase = float(self.rng_obs.uniform(0, 2 * math.pi))

    # ------------------------------------------------------------------ setup
    def _spawn_plan(self) -> list[Drone]:
        sc = self.scenario
        n_decoy = int(round(sc.swarm_size * sc.decoy_fraction))
        n_real = sc.swarm_size - n_decoy
        names, weights = zip(*sc.mix_real)
        weights = np.array(weights, dtype=float) / sum(weights)
        kinds = list(self.rng.choice(names, size=n_real, p=weights)) + ["decoy"] * n_decoy
        self.rng.shuffle(kinds)

        centre = self.rng.uniform(0, 2 * math.pi)
        half = math.radians(sc.attack_sector_deg) / 2
        drones = []
        for i, kind in enumerate(kinds):
            wave = i % max(sc.waves, 1)
            t0 = wave * sc.wave_gap + self.rng.uniform(0, 10.0)
            ang = centre + self.rng.uniform(-half, half)
            r = sc.spawn_radius * self.rng.uniform(0.95, 1.05)
            drones.append(Drone(i, DRONE_TYPES[kind], r * math.cos(ang), r * math.sin(ang), t0))
        return drones

    # --------------------------------------------------------------- helpers
    def active_drones(self) -> list[Drone]:
        return [d for d in self.drones if d.state == "inbound"]

    def ammo_left(self, name: str) -> int:
        return self.ammo[name]

    def service_time(self, etype: EffectorType) -> float:
        if etype.name == "laser":
            return etype.service_time / max(self.scenario.weather_visibility, 0.1)
        return etype.service_time

    def effective_range(self, etype: EffectorType) -> float:
        if etype.name == "laser":
            return etype.max_range * self.scenario.weather_visibility
        return etype.max_range

    def in_range(self, etype: EffectorType, d: Drone) -> bool:
        return etype.min_range <= d.dist <= self.effective_range(etype)

    def kill_prob(self, etype: EffectorType, d: Drone) -> float:
        if etype.name == "jammer":
            return d.dtype.jammable
        if etype.name == "gun":
            return min(etype.pk * d.dtype.gun_pk_factor, 0.95)
        if etype.name == "laser":
            return etype.pk * self.scenario.weather_visibility
        return etype.pk

    def planned_kill_prob(self, etype: EffectorType, d: Drone) -> float:
        """What the defender expects; it cannot see a drone's true jammability."""
        if etype.name == "jammer":
            return 0.6 if d.dtype.name == "quad" else 0.2
        if etype.name == "gun":
            return min(etype.pk * (1.3 if d.dtype.name == "quad" else 0.85), 0.95)
        return self.kill_prob(etype, d)

    def true_react_prob(self, d: Drone) -> float:
        sc = self.scenario
        override = sc.react_decoy if d.is_decoy else sc.react_real
        return d.dtype.react_prob if override is None else override

    @property
    def probe_test(self) -> str:
        return getattr(self.policy, "probe_test", "basic")

    def observed_reaction_prob(self, d: Drone, test: str) -> float:
        """Chance that a probe of the given test type records a 'reaction' from this drone.

        Real drones respond within the latency window, so both tests see their reaction.
        For decoys, the apparent rate over the basic 3 s window (false manoeuvre detections)
        is scaled to the observation window, and scripted jinks add a Poisson chance of a
        manoeuvre happening to fall inside the window.
        """
        sap, sc = self.scenario.sap, self.scenario
        if test == "keyed":
            # A recorded reaction must start inside the latency window and match the key.
            window = self.observed_reaction_prob(d, "timelocked")
            if not d.is_decoy:
                return window * sap.key_match_real
            match = 1 / sap.key_directions if sc.decoy_key_match is None else sc.decoy_key_match
            return window * match
        if not d.is_decoy:
            return self.true_react_prob(d)
        window = sap.basic_window if test == "basic" else sap.tl_window
        base = 1 - (1 - self.true_react_prob(d)) ** (window / sap.basic_window)
        if sc.decoy_behaviour == "scripted":
            return 1 - (1 - base) * math.exp(-sc.jink_rate * window)
        if sc.decoy_behaviour == "reactive":   # responds inside the latency window like a real drone
            return 1 - (1 - base) * (1 - sc.reactive_rate)
        return base

    def probe_model(self, test: str, d: Drone | None = None) -> tuple[float, float]:
        sap = self.scenario.sap
        if test == "basic":
            return sap.model_react_real, sap.model_react_decoy
        base_real, base_decoy = ((sap.model_key_real, sap.model_key_decoy) if test == "keyed"
                                 else (sap.model_tl_real, sap.model_tl_decoy))
        if self.use_baseline and d is not None:
            # Differential test: a manoeuvre in the window only counts as evidence to the extent
            # that it exceeds what this track does anyway (its own background manoeuvre rate).
            # The time-locked rates already include normal-flight manoeuvres, so only this track's
            # excess over that, weighted by how decoy-specific jinking is in this raid, is added.
            # With no decoy-specific jinking (weight 0) this is exactly the SAP-2 test.
            excess = max(self.background_estimate(d) - sap.model_bg_rate, 0.0)
            stay = math.exp(-self.tactic_weight * excess * sap.tl_window)
            return 1 - (1 - base_real) * stay, 1 - (1 - base_decoy) * stay
        return base_real, base_decoy

    # ------------------------------------------------- behavioural baseline (SAP-3)
    def true_background_rate(self, d: Drone) -> float:
        sc = self.scenario
        if d.is_decoy:
            own = sc.jink_rate if sc.decoy_behaviour == "scripted" else 0.0
        else:
            own = d.dtype.bg_jink if sc.real_jink_rate is None else sc.real_jink_rate
            if self.realistic:
                own += sc.route_turn_rate
        return FALSE_MANOEUVRE_RATE + own

    def background_estimate(self, d: Drone) -> float:
        sap = self.scenario.sap
        return (d.jinks + sap.model_bg_rate * sap.bg_prior_time) / (d.obs_time + sap.bg_prior_time)

    def baseline_likelihood_ratio(self, d: Drone) -> float:
        """P(observed manoeuvre count | decoy) / P(count | real drone).

        Real drones are modelled as flying steadily (rate model_bg_rate). A decoy is either
        passive (same rate) or scripted with an unknown extra jink rate from decoy_rate_grid.
        The weight of the scripted hypothesis is the swarm-level tactic estimate, so the
        baseline only carries evidence when this raid's decoys are actually jinking.
        Poisson likelihoods reduce to a closed form.
        """
        sap = self.scenario.sap
        k, T, lam0 = d.jinks, d.obs_time, sap.model_bg_rate
        terms = [math.exp(min(k * math.log1p(lj / lam0) - lj * T, 50.0)) for lj in sap.decoy_rate_grid]
        w = self.tactic_weight
        lr = (1 - w) + w * sum(terms) / len(terms)
        # Bounded evidence: behaviour alone may shift the odds by at most max_baseline_lr, so it
        # can never by itself push a track into the "ignore" region.
        return min(max(lr, 1 / sap.max_baseline_lr), sap.max_baseline_lr)

    def _update_tactic(self) -> None:
        """Estimate how much more this raid's sensor-flagged decoys jink than its flagged real drones.

        Differential on purpose: if the attacker makes real drones jink as well, jinking stops
        being evidence of a decoy, the weight falls to its floor, and the policy reverts to the
        plain time-locked test instead of mislabelling jinking real drones as decoys.
        """
        sap = self.scenario.sap
        counts = {True: [0, 0], False: [0, 0]}   # flagged-as-decoy? -> [tracks, jinking]
        for d in self.active_drones():
            if d.obs_time >= sap.tactic_min_obs:
                c = counts[d.p_core > 0.5]
                c[0] += 1
                if self.background_estimate(d) > sap.tactic_jink_factor * sap.model_bg_rate:
                    c[1] += 1
        prior_n = 4.0   # pseudo-count pulling estimates towards the priors early in the raid
        share_decoy = (counts[True][1] + prior_n * sap.tactic_prior) / (counts[True][0] + prior_n)
        share_real = (counts[False][1] + prior_n * sap.tactic_prior) / (counts[False][0] + prior_n)
        # Only a clear difference switches the baseline on; noise below the margin is ignored.
        diff = share_decoy - share_real - sap.tactic_margin
        self.tactic_weight = min(max(diff / (1 - sap.tactic_margin), 0.0), 0.98)

    def _calibrate(self, w: float, reacted: bool) -> None:
        """Self-checking challenge-response: does this raid answer challenges as the model predicts?

        Under the defender's model a probed track responds with probability
        (1 - w) * r_real + w * r_decoy, where w is its sensor-only P(decoy). If decoys are
        answering the challenge, the observed response rate rises well above that prediction,
        the probe can no longer be trusted, and probing is switched off for the rest of the raid.
        No ground truth is needed. The test is one-sided: probed tracks are mostly the uncertain
        ones, which in practice respond less often than predicted, so a downward misfit is normal.
        """
        sap = self.scenario.sap
        r_real, r_decoy = self.probe_model(self.probe_test)
        self.probe_log.append(((1 - w) * r_real + w * r_decoy, reacted))
        n = len(self.probe_log)
        if n < sap.calib_min_probes:
            return
        pred = sum(q for q, _ in self.probe_log) / n
        obs = sum(o for _, o in self.probe_log) / n
        self.probe_gap = obs - pred
        tol = max(sap.probe_misfit_max, 2 * math.sqrt(pred * (1 - pred) / n))
        self.probe_informative = obs - pred <= tol

    def effective_belief(self, d: Drone) -> float:
        if not self.use_baseline:
            return d.p_core
        odds = d.p_core / max(1 - d.p_core, 1e-9) * self.baseline_likelihood_ratio(d)
        return min(max(odds / (1 + odds), 1e-6), 1 - 1e-6)

    def _signature_update(self, d: Drone) -> float:
        """Kinematic response signature (SAP-4): score how the track responded, not just whether."""
        sc, sap = self.scenario, self.scenario.sap
        x = self.rng_obs.normal(sc.sig_sep if d.is_decoy else 0.0, 1.0)
        m = sap.model_sig_sep
        lr = math.exp(max(min(m * x - m * m / 2, math.log(sap.max_signature_lr)),
                          -math.log(sap.max_signature_lr)))
        odds = d.p_core / max(1 - d.p_core, 1e-9) * lr
        return min(max(odds / (1 + odds), 1e-6), 1 - 1e-6)

    def _observe(self, t: float) -> None:
        """Count manoeuvres of tracked drones outside probes and evasions."""
        dt = self.scenario.dt
        if int(round(t / dt)) % 5 == 0:
            self._update_tactic()
        for d in self.active_drones():
            if d.track_time is None or t < d.track_time or t < d.busy_until or t < d.evade_until:
                continue
            d.obs_time += dt
            jinked = self.rng_obs.random() < self.true_background_rate(d) * dt
            if jinked:
                d.jinks += 1
            if jinked or int(round(d.obs_time / dt)) % 5 == 0:
                d.p_decoy = self.effective_belief(d)

    def ready_targets(self, t: float) -> list[Drone]:
        """Tracked drones past the command delay and not already being engaged."""
        sc = self.scenario
        return [d for d in self.active_drones()
                if d.track_time is not None and t >= d.track_time + sc.reaction_time
                and t >= d.busy_until]

    def free_channels(self, t: float) -> list[Channel]:
        out = []
        for ch in self.channels:
            if not ch.free(t):
                continue
            if self.ammo[ch.etype.name] == 0:
                continue
            out.append(ch)
        return out

    # ------------------------------------------------------------ main loop
    def run(self) -> Result:
        sc = self.scenario
        t = 0.0
        next_frame = 0.0
        while t <= sc.max_time:
            self.advance_world(t)
            for a in self.policy.assign(self, t):
                self._start(a, t)
            if self.record_frames and t >= next_frame:
                self._record(t)
                next_frame += self.frame_every
            if self.finished(t):
                break
            t = round(t + sc.dt, 6)
        return self.finish(t)

    # Step-wise interface (used by run() and by the reinforcement-learning environment).
    def advance_world(self, t: float) -> None:
        """Everything that happens in a time step before the allocation decision."""
        sc = self.scenario
        self._spawn(t)
        self._move(t)
        self._detect(t)
        if self.use_baseline:
            self._observe(t)
        self._resolve(t)
        self.si = saturation_index(self, t)
        self.mode = mode_for(self.si, sc.sap.theta_stress, sc.sap.theta_collapse)
        self.si_trace.append((t, self.si, self.mode))

    def finished(self, t: float) -> bool:
        return all(d.state in ("killed", "leaked") for d in self.drones) and \
            all(ch.free(t) and ch.target is None for ch in self.channels)

    def finish(self, t: float) -> Result:
        for d in self.drones:   # anything still flying at max_time counts as leaked
            if d.state in ("pending", "inbound"):
                d.state, d.end_time = "leaked", t
        return self._result()

    def _spawn(self, t: float) -> None:
        for d in self.drones:
            if d.state == "pending" and t >= d.spawn_time:
                d.state = "inbound"

    def _move(self, t: float) -> None:
        sc = self.scenario
        for d in self.active_drones():
            dist = d.dist
            step = d.speed_now(t) * sc.dt
            if self.realistic:
                # Weaving approach: heading offset that fades out over the last 1.5 km.
                fade = min(1.0, max(dist - sc.impact_radius, 0.0) / 1500.0)
                theta = d.weave_amp * fade * math.sin(2 * math.pi * t / sc.weave_period + d.weave_phase)
                ux, uy = d.x / dist, d.y / dist
                radial, side = step * math.cos(theta), step * math.sin(theta)
                nx, ny = d.x - ux * radial - uy * side, d.y - uy * radial + ux * side
                if math.hypot(nx, ny) > sc.impact_radius:
                    d.x, d.y = nx, ny
                    continue
            if dist - step <= sc.impact_radius:
                d.x, d.y = d.x / dist * sc.impact_radius, d.y / dist * sc.impact_radius
                d.state, d.end_time = "leaked", t
                if sc.sensor_attack and not d.is_decoy:
                    self.radar_factor = max(sc.radar_min_factor,
                                            self.radar_factor * (1 - sc.radar_degrade_per_leak))
            else:
                f = (dist - step) / dist
                d.x, d.y = d.x * f, d.y * f

    def _detect(self, t: float) -> None:
        sc, sen = self.scenario, self.scenario.sensor
        p_step = 1 - math.exp(-sen.detect_prob_per_s * sc.dt)
        for d in self.active_drones():
            if d.detect_time is None and d.dist <= sen.radar_range * self.radar_factor * d.dtype.signature:
                visible = 1.0
                if self.realistic:   # low flyers are intermittently hidden by terrain
                    visible = 1 - math.exp(-d.alt / sc.terrain_mask_height)
                if self.rng.random() < p_step * visible:
                    d.detect_time = t
                    d.track_time = t + sen.track_delay
                    score = self.rng.normal(CLASSIFIER_MEAN[d.dtype.name], sen.classify_noise)
                    d.p_core = passive_classifier_posterior(score, sen.classify_noise)
                    d.p_sensor = d.p_core
                    d.p_decoy = self.effective_belief(d)
            # Sensor fusion: an EO/IR camera gives one sharper look once a track is in range.
            if (sen.eo_range > 0 and not d.eo_done and d.track_time is not None
                    and t >= d.track_time and d.dist <= sen.eo_range):
                d.eo_done = True
                score = self.rng_obs.normal(CLASSIFIER_MEAN[d.dtype.name], sen.eo_noise)
                d.p_core = passive_classifier_posterior(score, sen.eo_noise, prior=d.p_core)
                d.p_sensor = passive_classifier_posterior(score, sen.eo_noise, prior=d.p_sensor)
                d.p_decoy = self.effective_belief(d)

    def _start(self, a: Assignment, t: float) -> None:
        ch, d, et = a.channel, a.drone, a.channel.etype
        if not ch.free(t) or d.state != "inbound" or t < d.busy_until:
            return
        if self.ammo[et.name] == 0 or not self.in_range(et, d):
            return
        if a.action == "probe":
            duration = self.scenario.sap.probe_time
            ch.outcome = bool(self.rng.random() < self.observed_reaction_prob(d, self.probe_test))
            self.probes += 1
        else:
            duration = self.service_time(et)
            ch.outcome = bool(self.rng.random() < self.kill_prob(et, d))
            if self.ammo[et.name] > 0:
                self.ammo[et.name] -= 1
            self.shots[et.name] += 1
            d.shots_by[et.name] = d.shots_by.get(et.name, 0) + 1
            d.engagements += 1
            if d.first_engage_time is None:
                d.first_engage_time = t
        ch.target, ch.action = d, a.action
        ch.hit_time = t + duration
        ch.busy_until = t + duration
        d.busy_until = t + duration + (0.0 if a.action == "probe" else self.scenario.kill_assess_delay)

    def _resolve(self, t: float) -> None:
        for ch in self.channels:
            d = ch.target
            if d is None or t < ch.hit_time:
                continue
            if d.state == "inbound":
                if ch.action == "probe":
                    d.probed = True
                    d.probes += 1
                    d.probe_reacted = ch.outcome
                    if self.calibrate:
                        self._calibrate(d.p_sensor, ch.outcome)
                    r_real, r_decoy = self.probe_model(self.probe_test, d)
                    d.p_core = bayes_probe_update(d.p_core, ch.outcome, r_real, r_decoy)
                    if ch.outcome and getattr(self.policy, "use_signature", False):
                        d.p_core = self._signature_update(d)
                    d.p_decoy = self.effective_belief(d)
                    if ch.outcome:
                        d.evade_until = t + EVADE_DURATION
                    if self.rng.random() < d.dtype.jammable * PROBE_KILL_FACTOR:
                        d.state, d.end_time, d.killed_by = "killed", t, "probe"
                else:
                    self.assessed[ch.etype.name][0] += 1
                    if ch.outcome:
                        self.assessed[ch.etype.name][1] += 1
                        d.state, d.end_time, d.killed_by = "killed", t, ch.etype.name
            ch.target, ch.action = None, None

    def _record(self, t: float) -> None:
        drones = [(d.id, d.x, d.y, d.state, d.is_decoy, d.p_decoy)
                  for d in self.drones if d.state != "pending"]
        beams = [(ch.etype.name, ch.target.x, ch.target.y, ch.action)
                 for ch in self.channels if ch.target is not None and not ch.free(t)]
        self.frames.append(Frame(t, drones, beams, self.si, self.mode))

    def _result(self) -> Result:
        defence_cost = sum(self.shots[n] * et.cost_per_shot for n, et in self.effector_types.items())
        defence_cost += self.probes * self.effector_types["jammer"].cost_per_shot
        attacker_cost = sum(d.dtype.unit_cost for d in self.drones)
        return Result(self.scenario, self.policy.name, self.drones, dict(self.shots),
                      defence_cost, attacker_cost, self.probes, self.si_trace, self.frames)


def run_once(scenario: Scenario, policy, seed: int | None = None, **kwargs) -> Result:
    return Simulation(scenario, policy, seed=seed, **kwargs).run()
