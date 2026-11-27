"""Deep reinforcement-learning baseline: train a maskable PPO agent, then test it against SAP-K.

Training: the policy network is first trained to imitate the learned priority policy
(behaviour cloning, with the value head fitted to the expert's returns), then improved with
PPO. After every PPO chunk the agent is scored on validation raids (seeds 600000+), and the
best checkpoint, possibly the imitation one, is kept. A first attempt without imitation did
not learn (flat returns), which is why the warm start is used.

    python run_drl.py                          # train 3M decisions, then test (~40 min)
    python run_drl.py --steps 50000 --runs 5   # quick check
    python run_drl.py --eval-only              # test the saved agent

Training raids use seeds 400000+ drawn over the same eight case configurations as the test,
which favours the agent. The test uses the usual paired seeds from 0.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sds.baselines import load_bbo_params
from sds.experiments import mean_ci, monte_carlo, paired_difference
from sds.rl_env import MODEL_FILE, PASS, TRAIN_CASES, SwarmDefenseEnv, case_scenario, expert_action, set_model

GAMMA = 0.995

OUT = Path(__file__).parent / "results"
CASE_IDS = ["C-100-passive", "C-140-passive", "C-140-scripted", "A-160-passive", "A-160-scripted",
            "A-160-reactive", "A-220-reactive", "H-300-scripted"]
POLICIES = ["wta_greedy", "bbo", "drl", "sapk"]


def collect_expert(episodes: int, params: list[float], seed: int = 0):
    """Expert transitions from the learned priority policy, and discounted returns."""
    env = SwarmDefenseEnv(seed_offset=700_000)
    obs_l, mask_l, act_l, ret_l = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        rewards, done = [], False
        while not done:
            a = expert_action(env.sim, env.cands, params)
            if not env.action_masks()[a]:
                a = PASS
            obs_l.append(obs)
            mask_l.append(env.action_masks().copy())
            act_l.append(a)
            obs, r, done, _, _ = env.step(a)
            rewards.append(r)
        g, rets = 0.0, []
        for r in reversed(rewards):
            g = r + GAMMA * g
            rets.append(g)
        ret_l += rets[::-1]
    return (np.array(obs_l, dtype=np.float32), np.array(mask_l), np.array(act_l),
            np.array(ret_l, dtype=np.float32))


def behaviour_clone(model, data, epochs: int = 15, batch: int = 1024, lr: float = 1e-3) -> None:
    import torch
    obs, mask, act, ret = (torch.as_tensor(x) for x in data)
    opt = torch.optim.Adam(model.policy.parameters(), lr=lr)
    n = len(act)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        tot_pi = tot_v = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            dist = model.policy.get_distribution(obs[idx], action_masks=mask[idx].numpy())
            loss_pi = -dist.log_prob(act[idx]).mean()
            loss_v = torch.nn.functional.mse_loss(model.policy.predict_values(obs[idx]).squeeze(-1), ret[idx])
            loss = loss_pi + 0.5 * loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_pi += loss_pi.item() * len(idx)
            tot_v += loss_v.item() * len(idx)
        print(f"    imitation epoch {epoch + 1:2d}: policy loss {tot_pi / n:.3f}  value loss {tot_v / n:.3f}",
              flush=True)


def validate(model, seeds=range(600_000, 600_004)) -> float:
    """Mean real leaks of the agent on validation raids (never the test seeds)."""
    from sds import make_policy, run_once, summarise
    set_model(model)
    leaks = [summarise(run_once(case_scenario(*c), make_policy("drl"), seed=s))["leaked_real"]
             for c in TRAIN_CASES for s in seeds]
    return float(np.mean(leaks))


def train(steps: int, n_envs: int, expert_episodes: int, seed: int = 0) -> dict:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    torch.set_num_threads(4)
    params = load_bbo_params()
    print(f"  collecting {expert_episodes} expert episodes (learned priority policy)")
    data = collect_expert(expert_episodes, params)
    print(f"  {len(data[2]):,d} expert decisions")
    env = VecMonitor(SubprocVecEnv([lambda i=i: SwarmDefenseEnv(seed_offset=400_000 + 10_000_000 * i)
                                    for i in range(n_envs)]))
    model = MaskablePPO("MlpPolicy", env, n_steps=1024, batch_size=2048, n_epochs=4,
                        learning_rate=5e-5, clip_range=0.1, gamma=GAMMA, gae_lambda=0.95, ent_coef=0.001,
                        policy_kwargs={"net_arch": [256, 256]}, seed=seed, verbose=0, device="cpu")
    behaviour_clone(model, data)
    torch.set_num_threads(1)
    expert_val = None
    best = validate(model)
    model.save(str(MODEL_FILE))
    curve = [{"steps": 0, "validation_leaks": best, "stage": "imitation"}]
    print(f"  after imitation: validation leaks {best:.2f}", flush=True)
    t0 = time.time()
    chunk = max(steps // 15, n_envs * 1024)
    done = 0
    while done < steps:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        done += chunk
        val = validate(model)
        rets = [ep["r"] for ep in model.ep_info_buffer]
        curve.append({"steps": done, "validation_leaks": val, "stage": "ppo",
                      "train_return": float(np.mean(rets)) if rets else None,
                      "minutes": (time.time() - t0) / 60})
        flag = ""
        if val < best:
            best = val
            model.save(str(MODEL_FILE))
            flag = "  (best, saved)"
        print(f"  {done:>9,d} PPO steps  validation leaks {val:.2f}  train return "
              f"{curve[-1]['train_return']:.2f}  ({curve[-1]['minutes']:.1f} min){flag}", flush=True)
    env.close()
    return {"steps": done, "curve": curve, "n_envs": n_envs, "best_validation_leaks": best,
            "expert_validation_leaks": expert_val}


def evaluate(runs: int, workers=None) -> pd.DataFrame:
    jobs = []
    for case_id, case in zip(CASE_IDS, TRAIN_CASES):
        sc = case_scenario(*case)
        for p in POLICIES:
            jobs += [(sc, p, s, {"variant": p, "param": case_id}) for s in range(runs)]
    print(f"test: {len(jobs)} runs")
    return monte_carlo(jobs, workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--expert-episodes", type=int, default=400)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if not args.eval_only:
        print(f"[1/2] training maskable PPO for {args.steps:,d} decisions on {args.envs} environments")
        info = train(args.steps, args.envs, args.expert_episodes)
        (OUT / "drl_training.json").write_text(json.dumps(info, indent=1))

    print("\n[2/2] paired test")
    df = evaluate(args.runs, args.workers)
    summary = mean_ci(df, ["param", "variant"], ["leaked_real", "missiles_on_decoys", "cost_per_real_kill"])
    summary.to_csv(OUT / "drl_main.csv", index=False)
    table = summary.pivot(index="variant", columns="param", values="leaked_real")
    print(table.loc[POLICIES, CASE_IDS].round(2).to_string())
    rows = []
    for b in ("drl", "bbo", "wta_greedy"):
        d = paired_difference(df, "leaked_real", b, "sapk")
        d.insert(0, "contrast", f"sapk vs {b}")
        rows.append(d)
    c = pd.concat(rows, ignore_index=True)
    p = c["p_value"].fillna(1.0)
    order, adj, running = p.sort_values().index, {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min((len(p) - i) * p[idx], 1.0))
        adj[idx] = running
    c["p_holm"] = pd.Series(adj)
    c.to_csv(OUT / "drl_contrasts.csv", index=False)
    print("\nSAP-K vs each (mean_diff > 0: SAP-K saves real drones)")
    for contrast, g in c.groupby("contrast", sort=False):
        print(f"  {contrast}")
        for _, r in g.iterrows():
            print(f"    {r['param']:16s} {r['mean_diff']:+.2f} ± {r['ci95']:.2f}  p_holm={r['p_holm']:.2e}")
    drl_vs = c[c.contrast == "sapk vs wta_greedy"]
    print(f"\nwrote results/drl_main.csv, drl_contrasts.csv, drl_training.json, drl_ppo.zip "
          f"({len(drl_vs)} cases)")


if __name__ == "__main__":
    main()
