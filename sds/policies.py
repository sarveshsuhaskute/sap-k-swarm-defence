"""Allocation policies: which effector engages which drone, and when.

Baselines
  naive        first come, first served, longest-range weapon first
  threat       closest threat first, highest kill probability first
  cost_aware   closest threat first, cheapest effective weapon first, waits for
               cheaper inner layers when there is time (a static cost-aware greedy,
               in the spirit of published cost-effectiveness WTA work)

Proposed
  wta_greedy   greedy maximum marginal return weapon-target assignment (den Broeder
               et al. 1959): each step, assign the pair with the largest expected value
               of real threat destroyed minus shot cost
  voi          SAP-2 engagement, but probes chosen by a myopic value-of-information rule
               that prices only money and leaks, not defence capacity

Proposed
  sap          saturation-adaptive probing: uses the saturation index to decide
               how much active probing the defence can afford, updates P(decoy)
               from each probe, and picks effectors by expected cost per REAL
               threat neutralised
  sap_price    the same value-of-information rule, but channel time is priced at a shadow
               price that is zero while SI < 1 and positive once demand exceeds capacity
               (the LP-duality reading of the SI = 1 switch, see docs/THEORY.md)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .entities import bayes_probe_update
from .saturation import COLLAPSE, NORMAL, PLANNING_PK, STRESS

if TYPE_CHECKING:
    from .entities import Channel, Drone
    from .simulation import Simulation

from .simulation import Assignment

EXPENSIVE = 10.0      # INR lakh; anything above this is worth saving
DEFER_FACTOR = 2.0    # inner layers need this many service times to be worth waiting for


def _in_range_channels(sim: "Simulation", channels: list["Channel"], d: "Drone") -> list["Channel"]:
    return [ch for ch in channels if sim.in_range(ch.etype, d)]


def _cheap_layer_later(sim: "Simulation", d: "Drone") -> bool:
    """True if a cheap effector is not yet in range but will have enough time once it is."""
    sc = sim.scenario
    for et in sim.effector_types.values():
        if et.cost_per_shot >= EXPENSIVE or et.can_probe:
            continue
        rng = sim.effective_range(et)
        if d.dist <= rng:
            continue
        time_inside = (rng - sc.impact_radius) / d.dtype.speed
        if time_inside >= DEFER_FACTOR * sim.service_time(et):
            return True
    return False


def engage_cost(sim: "Simulation", d: "Drone", price: float = 0.0) -> float:
    """Expected cost of neutralising this track with the best weapon that can still reach it.

    Money per kill (cost / Pk), plus the channel time each kill uses at the given shadow price
    (INR lakh per channel-second). The jammer is excluded because it is the probe itself.
    """
    best = None
    for et in sim.effector_types.values():
        if et.can_probe or sim.ammo_left(et.name) == 0 or d.dist < et.min_range:
            continue
        rng = sim.effective_range(et)
        if d.dist > rng:
            time_inside = (rng - sim.scenario.impact_radius) / d.dtype.speed
            if time_inside < sim.service_time(et):
                continue
        pk = max(sim.planned_kill_prob(et, d), 1e-3)
        c = (et.cost_per_shot + price * sim.service_time(et)) / pk
        best = c if best is None else min(best, c)
    return best if best is not None else 0.0


def probe_value(sim: "Simulation", d: "Drone", price: float = 0.0) -> float:
    """Expected saving from one probe of this track, before paying for the probe.

    The probe informs one decision: engage (cost engage_cost) or let it go (expected loss
    (1 - P(decoy)) x leak_cost). The value is the drop in expected loss from seeing the outcome.
    """
    L = sim.scenario.sap.leak_cost
    c = engage_cost(sim, d, price)
    p = d.p_decoy
    r_real, r_decoy = sim.probe_model(sim.probe_test, d)

    def loss(q):
        return min(c, (1 - q) * L)

    p_react = p * r_decoy + (1 - p) * r_real
    after = (p_react * loss(bayes_probe_update(p, True, r_real, r_decoy))
             + (1 - p_react) * loss(bayes_probe_update(p, False, r_real, r_decoy)))
    return loss(p) - after


def channel_price(sim: "Simulation") -> float:
    """Shadow price of one channel-second, INR lakh.

    In the fluid LP that allocates channel time to maximise expected real kills, the capacity
    constraint is slack while expected demand is below capacity (SI < 1), so its dual price is
    zero. Once SI >= 1 the constraint binds, and a channel-second is worth the real kills it
    would otherwise deliver: leak_cost x mean P(real) x mean real-kill rate per channel-second.
    """
    if sim.si < 1.0:
        return 0.0
    tracked = [d for d in sim.active_drones() if d.track_time is not None]
    p_real = sum(1 - d.p_decoy for d in tracked) / len(tracked) if tracked else 1.0
    rate = sum(PLANNING_PK.get(ch.etype.name, ch.etype.pk) / sim.service_time(ch.etype)
               for ch in sim.channels) / len(sim.channels)
    return sim.scenario.sap.leak_cost * p_real * rate


class Policy:
    name = "base"

    def assign(self, sim: "Simulation", t: float) -> list[Assignment]:
        raise NotImplementedError


class NaivePolicy(Policy):
    name = "naive"
    preference = ("missile", "gun", "laser", "jammer")

    def assign(self, sim, t):
        free = sim.free_channels(t)
        out = []
        for d in sorted(sim.ready_targets(t), key=lambda d: d.track_time):
            options = _in_range_channels(sim, free, d)
            if not options:
                continue
            ch = min(options, key=lambda c: self.preference.index(c.etype.name))
            out.append(Assignment(ch, d))
            free.remove(ch)
        return out


class ThreatPolicy(Policy):
    name = "threat"

    def assign(self, sim, t):
        free = sim.free_channels(t)
        out = []
        r = sim.scenario.impact_radius
        for d in sorted(sim.ready_targets(t), key=lambda d: d.tti(r)):
            options = _in_range_channels(sim, free, d)
            if not options:
                continue
            ch = max(options, key=lambda c: sim.planned_kill_prob(c.etype, d))
            out.append(Assignment(ch, d))
            free.remove(ch)
        return out


class CostAwarePolicy(Policy):
    name = "cost_aware"

    def assign(self, sim, t):
        free = sim.free_channels(t)
        out = []
        r = sim.scenario.impact_radius
        for d in sorted(sim.ready_targets(t), key=lambda d: d.tti(r)):
            options = _in_range_channels(sim, free, d)
            if _cheap_layer_later(sim, d):
                options = [c for c in options if c.etype.cost_per_shot < EXPENSIVE]
            if not options:
                continue
            ch = min(options, key=lambda c: c.etype.cost_per_shot /
                     max(sim.planned_kill_prob(c.etype, d), 1e-3))
            out.append(Assignment(ch, d))
            free.remove(ch)
        return out


def _greedy_wta(sim: "Simulation", free: list["Channel"], targets: list["Drone"]) -> list[Assignment]:
    """Greedy maximum marginal return over the given channels and targets."""
    L = sim.scenario.sap.leak_cost
    pairs = []
    for d in targets:
        for ch in _in_range_channels(sim, free, d):
            gain = (1 - d.p_decoy) * sim.planned_kill_prob(ch.etype, d) * L - ch.etype.cost_per_shot
            if gain > 0:
                pairs.append((gain, ch.index, ch, d))
    out, used_ch, used_d = [], set(), set()
    for _gain, _, ch, d in sorted(pairs, key=lambda x: (-x[0], x[1])):
        if id(ch) in used_ch or d.id in used_d:
            continue
        out.append(Assignment(ch, d))
        used_ch.add(id(ch))
        used_d.add(d.id)
    return out


class GreedyWTAPolicy(Policy):
    """Greedy maximum marginal return: the classic WTA heuristic, applied every step."""

    name = "wta_greedy"

    def assign(self, sim, t):
        return _greedy_wta(sim, sim.free_channels(t), sim.ready_targets(t))


class SAPPolicy(Policy):
    """Saturation-adaptive active probing for decoy discrimination (the proposed method)."""

    name = "sap"

    def __init__(self, probing: bool = True, adaptive: bool = True,
                 probe_test: str = "basic", max_probes: int = 1, name: str | None = None,
                 use_baseline: bool = False, use_signature: bool = False,
                 probe_rule: str = "band", engage_rule: str = "sap", calibrate: bool = False,
                 gate_probing: bool = True, learn_pk: bool = False):
        # The switches allow ablation studies: probing without the index, and vice versa.
        # probe_test="timelocked" with max_probes=2 is the challenge-response variant (Novelty 3).
        self.probing = probing
        self.adaptive = adaptive
        self.probe_test = probe_test
        self.max_probes = max_probes
        # use_baseline: differential challenge-response against each track's own manoeuvre
        # baseline, plus the baseline itself as evidence (Novelty 4, SAP-3).
        self.use_baseline = use_baseline
        # use_signature: also score the kinematics of each probe response (Novelty 5, SAP-4).
        self.use_signature = use_signature
        # probe_rule: "band" probes uncertain tracks and lets the SI mode set the budget;
        # "voi" probes when the expected saving beats the probe's cost, capacity-blind;
        # "priced" is "voi" with channel time charged at the SI-based shadow price.
        self.probe_rule = probe_rule
        # engage_rule: "sap" (expected cost per real threat, with deferral), "wta" (greedy
        # maximum marginal return), or "adaptive" (sap while SI < 1, wta once saturated).
        self.engage_rule = engage_rule
        # calibrate: learn the raid's response rates online and stop probing if uninformative.
        self.calibrate = calibrate
        # gate_probing=False keeps the SI for engagement but probes as if never saturated (ablation).
        self.gate_probing = gate_probing
        # learn_pk: the SI uses kill rates learned from kill assessments in this raid.
        self.learn_pk = learn_pk
        if name:
            self.name = name
        elif not probing:
            self.name = "sap_no_probe"
        elif not adaptive:
            self.name = "sap_fixed"

    def _mode(self, sim) -> str:
        return sim.mode if self.adaptive else NORMAL

    def _wants_probe(self, sim, d, mode) -> bool:
        cfg = sim.scenario.sap
        if self.probe_rule != "band":
            return self._worth_probing(sim, d)
        if not self.gate_probing:
            mode = NORMAL
        if not self.probing or mode == COLLAPSE or d.probes >= self.max_probes:
            return False
        if self.calibrate and not sim.probe_informative:
            return False
        if d.probes == 0:
            lo, hi = cfg.probe_band_normal if mode == NORMAL else cfg.probe_band_stress
        elif mode == NORMAL:
            lo, hi = cfg.reprobe_band      # a second challenge only while there is spare capacity
        else:
            return False
        if not lo <= d.p_decoy <= hi:
            return False
        return d.tti(sim.scenario.impact_radius) > cfg.probe_time + cfg.probe_margin

    def _worth_probing(self, sim, d) -> bool:
        cfg = sim.scenario.sap
        if d.probes >= self.max_probes:
            return False
        if d.tti(sim.scenario.impact_radius) <= cfg.probe_time + cfg.probe_margin:
            return False
        price = self._price if self.probe_rule == "priced" else 0.0
        probe_cost = sim.effector_types["jammer"].cost_per_shot + price * cfg.probe_time
        return probe_value(sim, d, price) - probe_cost > cfg.voi_min

    def assign(self, sim, t):
        cfg = sim.scenario.sap
        mode = self._mode(sim)
        self._price = channel_price(sim) if self.probe_rule == "priced" else 0.0
        r = sim.scenario.impact_radius
        free = sim.free_channels(t)
        targets = sim.ready_targets(t)
        out = []

        # Step A: active probing, budgeted by the saturation mode as a cap on how many
        # channels may be probing at the same time.
        probing = sum(1 for ch in sim.channels if ch.action == "probe" and not ch.free(t))
        cap = {NORMAL: len(sim.channels), STRESS: cfg.stress_max_probes, COLLAPSE: 0}[
            mode if self.gate_probing else NORMAL]
        if self.probe_rule != "band":
            cap = len(sim.channels)   # the rule itself decides; no mode budget
        probe_budget = max(cap - probing, 0)
        to_probe = [d for d in targets if self._wants_probe(sim, d, mode)]
        to_probe.sort(key=lambda d: (d.probes, abs(d.p_decoy - 0.5), d.tti(r)))
        probing_now = set()
        for d in to_probe:
            if probe_budget <= 0:
                break
            options = [c for c in _in_range_channels(sim, free, d) if c.etype.can_probe]
            if not options:
                continue
            ch = options[0]
            out.append(Assignment(ch, d, "probe"))
            free.remove(ch)
            probing_now.add(d.id)
            probe_budget -= 1

        # Step B: engagement, prioritised by expected real threat per second to impact.
        engage = [d for d in targets
                  if d.id not in probing_now
                  and d.p_decoy < cfg.ignore_decoy_above
                  and not (self._wants_probe(sim, d, mode)
                           and (mode == NORMAL or not self.gate_probing))]
        engage.sort(key=lambda d: -(1 - d.p_decoy) / max(d.tti(r), 0.1))
        if self.engage_rule == "adaptive_drl" and mode != NORMAL:
            # Saturated: the trained deep-RL agent engages instead of greedy WTA.
            from .rl_env import drl_assign
            return out + drl_assign(sim, t, free, engage)
        if self.engage_rule == "wta" or (self.engage_rule == "adaptive" and mode != NORMAL):
            # Saturated: maximise expected real kills now instead of saving money for later.
            return out + _greedy_wta(sim, free, engage)

        for d in engage:
            options = _in_range_channels(sim, free, d)
            missile_cap = cfg.no_missile_decoy_above if mode != COLLAPSE else 0.8
            if d.p_decoy >= missile_cap:
                options = [c for c in options if c.etype.cost_per_shot < EXPENSIVE]
            defer = (mode == NORMAL) or (mode == STRESS and d.p_decoy > 0.5)
            if defer and _cheap_layer_later(sim, d):
                options = [c for c in options if c.etype.cost_per_shot < EXPENSIVE]
            if not options:
                continue
            p_real = max(1 - d.p_decoy, 0.05)
            # Expected cost per real threat neutralised (supporting claim).
            ch = min(options, key=lambda c: c.etype.cost_per_shot /
                     (max(sim.planned_kill_prob(c.etype, d), 1e-3) * p_real))
            out.append(Assignment(ch, d))
            free.remove(ch)
        return out


POLICIES = {
    "naive": NaivePolicy,
    "threat": ThreatPolicy,
    "cost_aware": CostAwarePolicy,
    "sap": SAPPolicy,
    "wta_greedy": GreedyWTAPolicy,
}


def make_policy(name: str) -> Policy:
    if name == "sap_no_probe":
        return SAPPolicy(probing=False)
    if name == "sap_fixed":
        return SAPPolicy(adaptive=False)
    if name == "sap2":
        # Time-locked challenge-response probing with an adaptive second challenge.
        return SAPPolicy(probe_test="timelocked", max_probes=2, name="sap2")
    if name == "sap3":
        # SAP-2 plus the behavioural baseline: decoys cannot escape by jinking more.
        return SAPPolicy(probe_test="timelocked", max_probes=2, use_baseline=True, name="sap3")
    if name == "sap4":
        # SAP-3 plus the kinematic response signature: decoys must now copy whether, when,
        # relative to their own baseline, and how a real drone responds.
        return SAPPolicy(probe_test="timelocked", max_probes=2, use_baseline=True,
                         use_signature=True, name="sap4")
    if name == "voi":
        # Reviewer baseline: SAP-2's probe test and engagement, myopic VoI probing.
        return SAPPolicy(probe_test="timelocked", max_probes=2, probe_rule="voi", name="voi")
    if name == "sap_price":
        # Shadow-priced active discrimination: VoI with channel time priced from the SI.
        return SAPPolicy(probe_test="timelocked", max_probes=2, probe_rule="priced", name="sap_price")
    # Probing rules on the greedy WTA engagement layer (the fair test of the probing novelty).
    if name == "wta_sap2":
        return SAPPolicy(probe_test="timelocked", max_probes=2, engage_rule="wta", name="wta_sap2")
    if name == "wta_always":
        return SAPPolicy(probe_test="timelocked", max_probes=2, adaptive=False, engage_rule="wta",
                         name="wta_always")
    if name == "wta_price":
        return SAPPolicy(probe_test="timelocked", max_probes=2, probe_rule="priced",
                         engage_rule="wta", name="wta_price")
    if name == "wta_sap3":
        return SAPPolicy(probe_test="timelocked", max_probes=2, use_baseline=True,
                         engage_rule="wta", name="wta_sap3")
    # SAP-K, the final method: keyed time-locked challenge-response with the behavioural
    # baseline, a per-raid self-check that stops probing if decoys answer the challenge, and
    # one saturation index that gates probing and switches engagement to greedy WTA once SI >= 1.
    if name == "sapk":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="adaptive", learn_pk=True, name="sapk")
    if name == "sapk_rl":
        # SAP-K with the trained deep-RL agent as the saturated-mode engagement rule.
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="adaptive_drl", learn_pk=True, name="sapk_rl")
    if name == "sapk_nolearn":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="adaptive", name="sapk_nolearn")
    # Development steps towards SAP-K, kept for the record.
    if name == "sapk_plain":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, name="sapk_plain")
    if name == "wta_sapk":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, engage_rule="wta",
                         name="wta_sapk")
    if name == "sapk_cal":   # SAP-K without adaptive engagement
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         learn_pk=True, name="sapk_cal")
    if name == "wta_sapk_cal":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="wta", name="wta_sapk_cal")
    # Ablations of SAP-K: remove one component at a time.
    if name == "sapk_nokey":
        return SAPPolicy(probe_test="timelocked", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="adaptive", learn_pk=True,
                         name="sapk_nokey")
    if name == "sapk_nocheck":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True,
                         engage_rule="adaptive", learn_pk=True,
                         name="sapk_nocheck")
    if name == "sapk_nogate":
        return SAPPolicy(probe_test="keyed", max_probes=2, use_baseline=True, calibrate=True,
                         engage_rule="adaptive", gate_probing=False, learn_pk=True,
                         name="sapk_nogate")
    if name == "sapk_nobase":
        return SAPPolicy(probe_test="keyed", max_probes=2, calibrate=True,
                         engage_rule="adaptive", learn_pk=True,
                         name="sapk_nobase")
    if name == "sap2_single":
        return SAPPolicy(probe_test="timelocked", max_probes=1, name="sap2_single")
    if name == "sap_reprobe":
        return SAPPolicy(probe_test="basic", max_probes=2, name="sap_reprobe")
    if name == "drl":
        from .rl_env import DRLPolicy
        return DRLPolicy()
    if name in ("wta_opt", "cridaa", "bbo"):
        from .baselines import CriticalityPolicy, LearnedPriorityPolicy, OptimalWTAPolicy
        return {"wta_opt": OptimalWTAPolicy, "cridaa": CriticalityPolicy,
                "bbo": LearnedPriorityPolicy}[name]()
    return POLICIES[name]()
