"""Modern comparison baselines (added for journal review).

  wta_opt     exact per-step weapon-target assignment: each step, the Hungarian algorithm
              finds the channel-to-track matching with the largest total expected value,
              gain = P(real) * Pk * leak cost - shot cost
  cridaa      criticality-driven assignment adapted from Pandey and Muniraj (2026, arXiv
              2605.26838): tracks are scored by time-to-breach risk and normalized distance,
              blended with a predicted future score, scaled by a confidence factor, and matched
              to channels by the Hungarian algorithm with an interception-time cost
  bbo         a learned priority policy: a parametric scoring rule whose weights are fitted
              by a cross-entropy evolution strategy on training seeds (run_access_study.py)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .policies import EXPENSIVE, Policy, _in_range_channels
from .simulation import Assignment

PARAMS_FILE = Path(__file__).resolve().parents[1] / "results" / "bbo_params.json"


def _match(gain: np.ndarray, channels, targets) -> list[Assignment]:
    """Maximum-weight matching that keeps only pairs with positive gain."""
    if gain.size == 0:
        return []
    rows, cols = linear_sum_assignment(gain, maximize=True)
    return [Assignment(channels[r], targets[c]) for r, c in zip(rows, cols) if gain[r, c] > 0]


class OptimalWTAPolicy(Policy):
    """Exact myopic WTA, solved every step."""

    name = "wta_opt"

    def assign(self, sim, t):
        L = sim.scenario.sap.leak_cost
        channels = sim.free_channels(t)
        targets = sim.ready_targets(t)
        gain = np.full((len(channels), len(targets)), -1.0)
        for i, ch in enumerate(channels):
            for j, d in enumerate(targets):
                if sim.in_range(ch.etype, d):
                    gain[i, j] = (1 - d.p_decoy) * sim.planned_kill_prob(ch.etype, d) * L \
                        - ch.etype.cost_per_shot
        return _match(gain, channels, targets)


class CriticalityPolicy(Policy):
    """Criticality-driven Hungarian assignment, adapted from Pandey and Muniraj (2026).

    Kept from the paper: time-to-breach risk R = 1 / (1 + beta T), normalized distance
    D = 1 - min(d / max d, 1), a multiplicative confidence factor s, blending of the current
    and a predicted future score, and Hungarian matching with an interception-time cost (pairs
    that cannot finish before breach are excluded). Not applicable here and therefore left out:
    the swarm-graph centrality and the Markov breach-risk terms (our attackers form no
    communication graph). The paper does not publish its weights, so equal weights are used;
    the confidence factor is the defender's P(real), since the paper has no decoy model.
    """

    name = "cridaa"

    def __init__(self, beta: float = 0.05, horizon: float = 5.0, w_current: float = 0.5,
                 w_time: float = 0.3, w_crit: float = 0.7):
        self.beta, self.horizon = beta, horizon
        self.w_current, self.w_time, self.w_crit = w_current, w_time, w_crit

    def _criticality(self, d, r, d_max, ahead: float = 0.0) -> float:
        T = max(d.tti(r) - ahead, 0.0)
        dist = max(d.dist - d.dtype.speed * ahead, 0.0)
        risk = 1.0 / (1.0 + self.beta * T)
        closeness = 1.0 - min(dist / d_max, 1.0)
        return (1 - d.p_decoy) * (0.5 * risk + 0.5 * closeness)

    def assign(self, sim, t):
        r = sim.scenario.impact_radius
        channels = sim.free_channels(t)
        targets = sim.ready_targets(t)
        if not channels or not targets:
            return []
        d_max = max(d.dist for d in targets)
        crit = [self.w_current * self._criticality(d, r, d_max)
                + (1 - self.w_current) * self._criticality(d, r, d_max, self.horizon) for d in targets]
        t_max = max(sim.service_time(ch.etype) / max(sim.planned_kill_prob(ch.etype, d), 1e-3)
                    for ch in channels for d in targets)
        gain = np.full((len(channels), len(targets)), -1.0)
        for i, ch in enumerate(channels):
            for j, d in enumerate(targets):
                if not sim.in_range(ch.etype, d):
                    continue
                t_int = sim.service_time(ch.etype) / max(sim.planned_kill_prob(ch.etype, d), 1e-3)
                if t_int >= d.tti(r):
                    continue            # cannot finish before breach: excluded, as in the paper
                gain[i, j] = self.w_crit * crit[j] - self.w_time * t_int / t_max + 1e-6
        return _match(gain, channels, targets)


# Learned priority policy -------------------------------------------------------------------
# score(channel, track) = th0 P(real) + th1 urgency + th2 Pk + th3 P(real) Pk
#                         - th4 cost / 100 + th5 [cheap channel]
# urgency = 1 / (1 + tti / 30). Missiles are allowed only if P(decoy) < th6, and a pair is
# used only if its score exceeds th7. Greedy matching by score.
DEFAULT_BBO = [1.0, 1.0, 0.5, 1.0, 0.5, 0.2, 0.6, 0.0]


def load_bbo_params() -> list[float]:
    try:
        return json.loads(PARAMS_FILE.read_text())["params"]
    except (OSError, ValueError, KeyError):
        return list(DEFAULT_BBO)


class LearnedPriorityPolicy(Policy):
    name = "bbo"

    def __init__(self, params: list[float] | None = None):
        self.th = list(params) if params is not None else load_bbo_params()

    def assign(self, sim, t):
        th = self.th
        r = sim.scenario.impact_radius
        free = sim.free_channels(t)
        pairs = []
        for d in sim.ready_targets(t):
            p_real = 1 - d.p_decoy
            urgency = 1.0 / (1.0 + d.tti(r) / 30.0)
            for ch in _in_range_channels(sim, free, d):
                cheap = ch.etype.cost_per_shot < EXPENSIVE
                if not cheap and d.p_decoy >= th[6]:
                    continue
                pk = sim.planned_kill_prob(ch.etype, d)
                score = (th[0] * p_real + th[1] * urgency + th[2] * pk + th[3] * p_real * pk
                         - th[4] * ch.etype.cost_per_shot / 100.0 + th[5] * cheap)
                if score > th[7]:
                    pairs.append((score, ch.index, ch, d))
        out, used_ch, used_d = [], set(), set()
        for _score, _, ch, d in sorted(pairs, key=lambda x: (-x[0], x[1])):
            if id(ch) in used_ch or d.id in used_d:
                continue
            out.append(Assignment(ch, d))
            used_ch.add(id(ch))
            used_d.add(d.id)
        return out
