import math

import pytest

from sds import Scenario, make_policy, run_once, summarise
from sds.entities import MODEL_REACT_DECOY, MODEL_REACT_REAL, bayes_probe_update, passive_classifier_posterior
from sds.saturation import COLLAPSE, NORMAL, STRESS, mode_for

POLICIES = ["naive", "threat", "cost_aware", "sap", "sap_no_probe", "sap_fixed"]


@pytest.mark.parametrize("policy", POLICIES)
def test_every_drone_ends_killed_or_leaked(policy):
    res = run_once(Scenario(swarm_size=30), make_policy(policy), seed=1)
    assert all(d.state in ("killed", "leaked") for d in res.drones)
    s = summarise(res)
    assert s["killed_real"] + s["leaked_real"] == s["real"]


def test_runs_are_reproducible_with_a_seed():
    a = summarise(run_once(Scenario(swarm_size=40), make_policy("sap"), seed=3))
    b = summarise(run_once(Scenario(swarm_size=40), make_policy("sap"), seed=3))
    assert a == b


def test_missile_magazine_is_never_exceeded():
    sc = Scenario(swarm_size=150, effector_scale={"missile": 0.5})
    res = run_once(sc, make_policy("threat"), seed=0)
    assert res.shots["missile"] <= 6


def test_probe_update_moves_belief_the_right_way():
    p = 0.5
    assert bayes_probe_update(p, reacted=True) < p      # reacting looks like a real drone
    assert bayes_probe_update(p, reacted=False) > p     # no reaction looks like a decoy
    expected = 0.5 * MODEL_REACT_DECOY / (0.5 * MODEL_REACT_DECOY + 0.5 * MODEL_REACT_REAL)
    assert math.isclose(bayes_probe_update(p, True), expected)


def test_probe_with_equal_reaction_rates_carries_no_information():
    assert math.isclose(bayes_probe_update(0.4, True, 0.5, 0.5), 0.4)
    assert math.isclose(bayes_probe_update(0.4, False, 0.5, 0.5), 0.4)


def test_true_reaction_rate_override():
    res = run_once(Scenario(swarm_size=40, react_real=0.0, react_decoy=0.0),
                   make_policy("sap"), seed=4)
    probed = [d for d in res.drones if d.probed]
    assert probed and all(d.probe_reacted is False for d in probed)


def _sim(**kwargs):
    from sds.simulation import Simulation
    return Simulation(Scenario(swarm_size=20, **kwargs), make_policy("sap"), seed=0)


def test_time_locked_window_suppresses_scripted_jinks():
    sim = _sim(decoy_behaviour="scripted", jink_rate=0.35)
    decoy = next(d for d in sim.drones if d.is_decoy)
    real = next(d for d in sim.drones if not d.is_decoy)
    # 0.70 apparent reaction rate in a 3 s window falls to about 0.38 in the 1.2 s latency window.
    assert sim.observed_reaction_prob(decoy, "timelocked") < 0.6 * sim.observed_reaction_prob(decoy, "basic")
    assert sim.observed_reaction_prob(real, "timelocked") == sim.observed_reaction_prob(real, "basic")


def test_basic_probe_on_passive_decoy_matches_configured_rate():
    sim = _sim()
    decoy = next(d for d in sim.drones if d.is_decoy)
    assert math.isclose(sim.observed_reaction_prob(decoy, "basic"), decoy.dtype.react_prob)


def test_sap2_challenges_each_target_at_most_twice():
    res = run_once(Scenario(swarm_size=60), make_policy("sap2"), seed=1)
    assert max(d.probes for d in res.drones) <= 2
    assert any(d.probes == 2 for d in res.drones)
    single = run_once(Scenario(swarm_size=60), make_policy("sap"), seed=1)
    assert max(d.probes for d in single.drones) <= 1


def test_passive_classifier_is_monotonic():
    assert passive_classifier_posterior(-1.0, 0.9) < passive_classifier_posterior(0.0, 0.9) \
        < passive_classifier_posterior(1.0, 0.9)


def test_mode_thresholds():
    assert mode_for(0.2, 1.0, 1.5) == NORMAL
    assert mode_for(1.2, 1.0, 1.5) == STRESS
    assert mode_for(2.0, 1.0, 1.5) == COLLAPSE


def test_no_probing_policy_never_probes():
    res = run_once(Scenario(swarm_size=60), make_policy("sap_no_probe"), seed=2)
    assert res.probes == 0


def test_probing_improves_classification():
    sc = Scenario(swarm_size=60)
    with_probe = [summarise(run_once(sc, make_policy("sap"), seed=s))["classification_accuracy"]
                  for s in range(8)]
    without = [summarise(run_once(sc, make_policy("sap_no_probe"), seed=s))["classification_accuracy"]
               for s in range(8)]
    assert sum(with_probe) > sum(without)


def test_defence_package_overrides_apply():
    from sds.config import with_package
    from sds.simulation import Simulation
    sim = Simulation(with_package(Scenario(swarm_size=10), "akash_l70_d4"), make_policy("sap"), seed=0)
    assert sim.effector_types["gun"].channels == 4
    assert sim.effector_types["missile"].channels == 4
    assert sum(ch.etype.name == "gun" for ch in sim.channels) == 4
    assert sim.scenario.sensor.eo_range > 0


def test_behavioural_baseline_exposes_jinking_decoys():
    sc = Scenario(swarm_size=60, decoy_behaviour="scripted", jink_rate=0.8)
    acc = {p: sum(summarise(run_once(sc, make_policy(p), seed=k))["classification_accuracy"]
                  for k in range(4)) / 4 for p in ("sap2", "sap3")}
    assert acc["sap3"] > acc["sap2"] + 0.1


def _tactic_history(scenario):
    from sds.simulation import Simulation
    sim = Simulation(scenario, make_policy("sap3"), seed=3)
    history, update = [], sim._update_tactic

    def record():
        update()
        history.append(sim.tactic_weight)

    sim._update_tactic = record
    sim.run()
    return history


def test_tactic_estimate_learns_the_raid():
    passive = _tactic_history(Scenario(swarm_size=60))
    scripted = _tactic_history(Scenario(swarm_size=60, decoy_behaviour="scripted"))
    assert max(passive) < 0.15        # stays near zero when no decoy-specific jinking is seen
    assert max(scripted) > 0.2        # learns that this raid's decoys jink more than real drones


def test_jinking_real_drones_are_not_written_off():
    from sds.config import with_package
    sc = with_package(Scenario(), "akash_l70_d4").with_(swarm_size=120, decoy_behaviour="scripted",
                                                       real_jink_rate=0.35)
    s2 = sum(summarise(run_once(sc, make_policy("sap2"), seed=k))["leaked_real"] for k in range(4))
    s3 = sum(summarise(run_once(sc, make_policy("sap3"), seed=k))["leaked_real"] for k in range(4))
    assert s3 <= s2 * 1.3 + 2      # falls back to SAP-2 behaviour instead of collapsing


def test_sensor_attack_degrades_radar():
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=150, sensor_attack=True), make_policy("cost_aware"), seed=0)
    res = sim.run()
    assert summarise(res)["leaked_real"] > 0
    assert sim.radar_factor < 1.0


def test_realistic_environment_is_opt_in_and_changes_paths():
    simple = run_once(Scenario(swarm_size=30), make_policy("sap"), seed=5)
    again = run_once(Scenario(swarm_size=30, environment="simple"), make_policy("sap"), seed=5)
    assert summarise(simple) == summarise(again)
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=30, environment="realistic"), make_policy("sap"), seed=5)
    assert all(d.weave_amp > 0 and d.alt >= d.dtype.alt_range[0] for d in sim.drones)


def test_terrain_masking_delays_detection():
    flat = Scenario(swarm_size=60, environment="realistic", terrain_mask_height=1.0)
    hilly = flat.with_(terrain_mask_height=200.0)
    t_flat = sum(summarise(run_once(flat, make_policy("sap"), seed=k))["t_detect"] for k in range(3))
    t_hilly = sum(summarise(run_once(hilly, make_policy("sap"), seed=k))["t_detect"] for k in range(3))
    assert t_hilly > t_flat


def test_reactive_decoys_respond_inside_the_latency_window():
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=20, decoy_behaviour="reactive"), make_policy("sap2"), seed=0)
    decoy = next(d for d in sim.drones if d.is_decoy)
    assert sim.observed_reaction_prob(decoy, "timelocked") > 0.7


def test_signature_moves_belief_towards_truth_on_average():
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=40, sig_sep=2.0), make_policy("sap4"), seed=0)
    decoy = next(d for d in sim.drones if d.is_decoy)
    real = next(d for d in sim.drones if not d.is_decoy)
    decoy.p_core = real.p_core = 0.5
    assert sum(sim._signature_update(decoy) for _ in range(200)) / 200 > 0.6
    assert sum(sim._signature_update(real) for _ in range(200)) / 200 < 0.45


@pytest.mark.parametrize("policy", ["wta_greedy", "voi", "sap_price", "wta_sap2", "wta_always",
                                    "wta_price", "wta_sap3"])
def test_new_policies_finish_every_drone(policy):
    res = run_once(Scenario(swarm_size=40), make_policy(policy), seed=2)
    s = summarise(res)
    assert s["killed_real"] + s["leaked_real"] == s["real"]


def test_probe_value_is_never_negative():
    from sds.policies import probe_value
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=20), make_policy("voi"), seed=0)
    d = sim.drones[0]
    d.x, d.y = 2500.0, 0.0
    for p in [0.01, 0.2, 0.5, 0.8, 0.99]:
        d.p_decoy = p
        for price in (0.0, 50.0, 200.0):
            assert probe_value(sim, d, price) >= -1e-9


def test_channel_price_is_zero_below_saturation():
    from sds.policies import channel_price
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=20), make_policy("sap_price"), seed=0)
    sim.si = 0.8
    assert channel_price(sim) == 0.0
    sim.si = 1.2
    assert channel_price(sim) > 0.0


def test_wta_never_fires_when_gain_is_negative():
    from sds.policies import _greedy_wta
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=20), make_policy("wta_greedy"), seed=0)
    d = sim.drones[0]
    d.state, d.x, d.y, d.track_time = "inbound", 2000.0, 0.0, 0.0
    d.p_decoy = 0.999   # missile gain = 0.001 x 0.9 x 1000 - 100 < 0
    out = _greedy_wta(sim, [ch for ch in sim.channels if ch.etype.name == "missile"], [d])
    assert out == []


def test_keyed_challenge_cuts_reactive_decoy_matches():
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=20, decoy_behaviour="reactive"), make_policy("sapk"), seed=0)
    decoy = next(d for d in sim.drones if d.is_decoy)
    real = next(d for d in sim.drones if not d.is_decoy)
    assert sim.observed_reaction_prob(decoy, "keyed") < 0.3 * sim.observed_reaction_prob(decoy, "timelocked")
    assert sim.observed_reaction_prob(real, "keyed") >= 0.85 * sim.observed_reaction_prob(real, "timelocked")


def test_self_check_stops_probing_when_decoys_read_the_key():
    from sds.simulation import Simulation
    honest = Simulation(Scenario(swarm_size=120, decoy_behaviour="reactive"), make_policy("sapk"), seed=1)
    honest.run()
    gamed = Simulation(Scenario(swarm_size=120, decoy_behaviour="reactive", decoy_key_match=0.95),
                       make_policy("sapk"), seed=1)
    gamed.run()
    assert honest.probe_informative
    assert not gamed.probe_informative


def test_learned_kill_rates_raise_the_si_when_weapons_underperform():
    from sds.simulation import Simulation
    weak = Scenario(swarm_size=150, effector_overrides={n: {"pk": 0.3} for n in ("missile", "gun", "laser")})
    learn = Simulation(weak, make_policy("sapk"), seed=0)
    fixed = Simulation(weak, make_policy("sapk_nolearn"), seed=0)
    learn.run()
    fixed.run()
    assert max(s for _, s, _ in learn.si_trace) > max(s for _, s, _ in fixed.si_trace)


def test_ablations_differ_from_sapk_only_in_their_component():
    from sds.policies import make_policy as mp
    full = mp("sapk")
    assert (full.probe_test, full.use_baseline, full.calibrate, full.gate_probing,
            full.engage_rule, full.learn_pk) == ("keyed", True, True, True, "adaptive", True)
    assert mp("sapk_nokey").probe_test == "timelocked"
    assert not mp("sapk_nobase").use_baseline
    assert not mp("sapk_nocheck").calibrate
    assert not mp("sapk_nogate").gate_probing
    assert mp("sapk_cal").engage_rule == "sap"
    assert not mp("sapk_nolearn").learn_pk


@pytest.mark.parametrize("policy", ["wta_opt", "cridaa", "bbo"])
def test_modern_baselines_finish_every_drone(policy):
    res = run_once(Scenario(swarm_size=40), make_policy(policy), seed=3)
    s = summarise(res)
    assert s["killed_real"] + s["leaked_real"] == s["real"]


def test_exact_wta_matches_at_least_greedy_total_gain():
    from sds.baselines import OptimalWTAPolicy
    from sds.policies import _greedy_wta
    from sds.simulation import Simulation
    sim = Simulation(Scenario(swarm_size=60), make_policy("wta_opt"), seed=1)
    for d in sim.drones[:12]:
        d.state, d.track_time = "inbound", 0.0
        d.x, d.y = 900.0 + 40 * d.id, 0.0
    L = sim.scenario.sap.leak_cost

    def total(assignments):
        return sum((1 - a.drone.p_decoy) * sim.planned_kill_prob(a.channel.etype, a.drone) * L
                   - a.channel.etype.cost_per_shot for a in assignments)

    t = sim.scenario.reaction_time
    exact = OptimalWTAPolicy().assign(sim, t)
    greedy = _greedy_wta(sim, sim.free_channels(t), sim.ready_targets(t))
    assert total(exact) >= total(greedy) - 1e-6


def test_rl_environment_follows_the_gymnasium_api():
    from gymnasium.utils.env_checker import check_env

    from sds.rl_env import PASS, SwarmDefenseEnv
    env = SwarmDefenseEnv(case=("conservative", 40, "passive"))
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        mask = env.action_masks()
        obs, r, done, _, _ = env.step(0 if mask[0] else PASS)
        total += r
    assert env.sim.finished(env.t) or env.t + env.sim.scenario.dt > env.sim.scenario.max_time
    from sds.rl_env import SHOT_PENALTY
    real = [d for d in env.sim.drones if not d.is_decoy]
    kills = sum(d.state == "killed" for d in real)
    leaks = sum(d.state == "leaked" for d in real)
    spent = sum(n * env.sim.effector_types[name].cost_per_shot for name, n in env.sim.shots.items())
    assert abs(total - (kills - leaks - SHOT_PENALTY * spent / 100.0)) < 1e-6
