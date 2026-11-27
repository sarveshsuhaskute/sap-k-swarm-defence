"""Gymnasium environment for learning engagement decisions, and the trained-agent policy.

Decision-level formulation (as in interception-prioritization work): at every decision point
the agent sees the K most urgent tracks that some free channel can reach, and chooses one of
them together with an effector type (jammer, missile, gun or laser), or passes until the next
time step. (A first version offered only "cheapest" or "highest kill probability" as effector
rules; that could not express choices such as "use the gun", so even perfect imitation of a
good policy wasted missiles.) The environment applies the choice and asks again while
free channels and reachable tracks remain. The agent does not probe; it is an engagement-only
learner, comparable to the other non-probing baselines.

Reward: +1 for every real drone killed and -1 for every real drone that leaks (the kill term
gives credit when the engagement succeeds instead of only when an unengaged drone arrives),
and -SHOT_PENALTY x (shot cost / 100 lakh) per engagement, so a missile costs 2% of a leak.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import Scenario, with_package
from .policies import Policy
from .simulation import Assignment, Simulation

K = 48                 # candidate tracks shown to the agent
TYPES = ("jammer", "missile", "gun", "laser")
NT = len(TYPES)
TRACK_FEATURES = 9
GLOBAL_FEATURES = 9
OBS_SIZE = K * TRACK_FEATURES + GLOBAL_FEATURES
PASS = NT * K
SHOT_PENALTY = 0.02
MODEL_FILE = Path(__file__).resolve().parents[1] / "results" / "drl_ppo.zip"

TRAIN_CASES = [("conservative", 100, "passive"), ("conservative", 140, "passive"),
               ("conservative", 140, "scripted"), ("akash_l70_d4", 160, "passive"),
               ("akash_l70_d4", 160, "scripted"), ("akash_l70_d4", 160, "reactive"),
               ("akash_l70_d4", 220, "reactive"), ("heavy", 300, "scripted")]


def case_scenario(pkg: str, size: int, beh: str) -> Scenario:
    sc = Scenario() if pkg == "conservative" else with_package(Scenario(), pkg)
    return sc.with_(swarm_size=size, decoy_behaviour=beh)


def _options(sim, d, free):
    return [ch for ch in free if sim.in_range(ch.etype, d)]


def candidates(sim: Simulation, t: float, free, exclude: set, targets=None) -> list:
    """Reachable tracks, most urgent first, with their in-range free channels."""
    r = sim.scenario.impact_radius
    out = []
    for d in (sim.ready_targets(t) if targets is None else targets):
        if d.id in exclude:
            continue
        opts = _options(sim, d, free)
        if opts:
            out.append((d, opts))
    out.sort(key=lambda x: x[0].tti(r))
    return out


def choose_channel(sim, d, opts, type_index: int):
    """The first free in-range channel of the chosen effector type (None if there is none)."""
    name = TYPES[type_index]
    for ch in opts:
        if ch.etype.name == name:
            return ch
    return None


def observe(sim: Simulation, t: float, cands: list, free) -> tuple[np.ndarray, np.ndarray]:
    r = sim.scenario.impact_radius
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    mask = np.zeros(NT * K + 1, dtype=bool)
    mask[PASS] = True
    for i, (d, opts) in enumerate(cands[:K]):
        cheap = [c for c in opts if c.etype.cost_per_shot < 10.0]
        pk = max(sim.planned_kill_prob(c.etype, d) for c in opts)
        eff = min(c.etype.cost_per_shot / max(sim.planned_kill_prob(c.etype, d), 1e-3) for c in opts)
        obs[i * TRACK_FEATURES:(i + 1) * TRACK_FEATURES] = [
            1.0, min(d.tti(r) / 60.0, 2.0), d.dist / 6000.0, d.p_decoy, d.dtype.speed / 45.0,
            float(bool(cheap)), float(any(c.etype.name == "missile" for c in opts)), pk,
            min(eff / 100.0, 2.0)]
        names = {c.etype.name for c in opts}
        for k, name in enumerate(TYPES):
            mask[NT * i + k] = name in names
    count = {n: 0 for n in sim.effector_types}
    for ch in free:
        count[ch.etype.name] += 1

    def ammo_frac(name):
        mag = sim.effector_types[name].magazine
        return 1.0 if mag < 0 else sim.ammo[name] / max(mag, 1)

    obs[K * TRACK_FEATURES:] = [min(sim.si / 3.0, 2.0), count["missile"] / 8, count["gun"] / 4,
                                count["laser"] / 2, count["jammer"] / 4, ammo_frac("missile"),
                                ammo_frac("gun"), len(cands) / 50.0, t / sim.scenario.max_time]
    return obs, mask


class _NoPolicy:
    name = "drl"
    use_baseline = False


class SwarmDefenseEnv(gym.Env):
    """One raid per episode; the case is drawn from TRAIN_CASES (or fixed by `case`)."""

    metadata = {"render_modes": []}

    def __init__(self, case: tuple | None = None, seed_offset: int = 400_000):
        self.case = case
        self.seed_offset = seed_offset
        self.observation_space = spaces.Box(-1.0, 3.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(NT * K + 1)
        self.sim = None

    def _score(self) -> int:
        """Real drones killed minus real drones leaked so far."""
        return sum((d.state == "killed") - (d.state == "leaked") for d in self.sim.drones if not d.is_decoy)

    def _advance(self) -> tuple[float, bool]:
        """Move to the next decision point. Returns (reward from kills and leaks, terminated)."""
        sc = self.sim.scenario
        before = self._score()
        while True:
            if self.sim.finished(self.t) or self.t + sc.dt > sc.max_time:
                self.sim.finish(self.t)
                return self._score() - before, True
            self.t = round(self.t + sc.dt, 6)
            self.sim.advance_world(self.t)
            self.free = self.sim.free_channels(self.t)
            self.cands = candidates(self.sim, self.t, self.free, set())
            if self.cands:
                return self._score() - before, False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = self.case or TRAIN_CASES[int(self.np_random.integers(len(TRAIN_CASES)))]
        sim_seed = self.seed_offset + int(self.np_random.integers(1_000_000))
        self.sim = Simulation(case_scenario(*case), _NoPolicy(), seed=sim_seed)
        self.t = 0.0
        self.sim.advance_world(self.t)
        self.free = self.sim.free_channels(self.t)
        self.cands = candidates(self.sim, self.t, self.free, set())
        if not self.cands:
            self._advance()
        obs, self.mask = observe(self.sim, self.t, self.cands, self.free)
        return obs, {}

    def action_masks(self) -> np.ndarray:
        return self.mask

    def step(self, action):
        reward, terminated = 0.0, False
        action = int(action)
        if action == PASS or not self.mask[action]:
            reward, terminated = self._advance()
        else:
            d, opts = self.cands[action // NT]
            ch = choose_channel(self.sim, d, opts, action % NT)
            self.sim._start(Assignment(ch, d), self.t)
            reward -= SHOT_PENALTY * ch.etype.cost_per_shot / 100.0
            self.free = self.sim.free_channels(self.t)
            self.cands = candidates(self.sim, self.t, self.free, set())
            if not self.cands:
                r, terminated = self._advance()
                reward += r
        if terminated:
            obs = np.zeros(OBS_SIZE, dtype=np.float32)
            self.mask = np.zeros(NT * K + 1, dtype=bool)
            self.mask[PASS] = True
        else:
            obs, self.mask = observe(self.sim, self.t, self.cands, self.free)
        return obs, reward, terminated, False, {}


def expert_action(sim: Simulation, cands: list, params: list[float]) -> int:
    """The learned priority policy's choice, expressed as an environment action."""
    th = params
    r = sim.scenario.impact_radius
    best, best_score = PASS, th[7]
    for i, (d, opts) in enumerate(cands[:K]):
        p_real = 1 - d.p_decoy
        urgency = 1.0 / (1.0 + d.tti(r) / 30.0)
        for ch in opts:
            cheap = ch.etype.cost_per_shot < 10.0
            if not cheap and d.p_decoy >= th[6]:
                continue
            pk = sim.planned_kill_prob(ch.etype, d)
            score = (th[0] * p_real + th[1] * urgency + th[2] * pk + th[3] * p_real * pk
                     - th[4] * ch.etype.cost_per_shot / 100.0 + th[5] * cheap)
            if score > best_score:
                best, best_score = NT * i + TYPES.index(ch.etype.name), score
    return best


_MODEL = None


def set_model(model) -> None:
    """Use an in-memory model (for validation during training)."""
    global _MODEL
    _MODEL = model


def _load_model():
    global _MODEL
    if _MODEL is None:
        import torch
        from sb3_contrib import MaskablePPO
        torch.set_num_threads(1)
        _MODEL = MaskablePPO.load(str(MODEL_FILE), device="cpu")
    return _MODEL


def drl_assign(sim: Simulation, t: float, free, targets=None) -> list:
    """Engagements chosen by the trained agent among the given channels and tracks."""
    model = _load_model()
    exclude, out = set(), []
    while True:
        cands = candidates(sim, t, free, exclude, targets)
        if not cands:
            return out
        obs, mask = observe(sim, t, cands, free)
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        action = int(action)
        if action == PASS:
            return out
        d, opts = cands[action // NT]
        ch = choose_channel(sim, d, opts, action % NT)
        out.append(Assignment(ch, d))
        free = [c for c in free if c is not ch]
        exclude.add(d.id)


class DRLPolicy(Policy):
    """The trained PPO agent, used as an allocation policy inside the normal simulation loop."""

    name = "drl"

    def assign(self, sim, t):
        return drl_assign(sim, t, sim.free_channels(t))

