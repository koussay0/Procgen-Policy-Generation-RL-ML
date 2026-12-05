"""Evaluation on fixed level sets.
Levels: train 0-199, validation 200-249, test 250-349.
Used by train.py (periodic eval) and as a CLI for the final eval.
Put this file inside the idaac/ folder.
"""
import argparse, json, math, os
import numpy as np
import torch
from procgen import ProcgenEnv
from baselines.common.vec_env import VecExtractDictObs, VecMonitor, VecNormalize
from ppo_daac_idaac.envs import VecPyTorchProcgen

# Procgen easy-mode min/max returns. Check these against the Procgen paper appendix.
RANGE = {"coinrun": (5.0, 10.0), "starpilot": (2.5, 64.0), "maze": (5.0, 10.0), "bigfish": (1.0, 40.0), "heist": (3.5, 10.0), "dodgeball": (1.5, 19.0), "miner": (1.5, 13.0), "jumper": (3.0, 10.0)}

SPLITS = {"train": (0, 200), "val": (200, 50), "test": (250, 100)}  # (start_level, num_levels)


def run(actor_critic, algo, env_name, start, n_levels, device, n_eps=100, n_envs=20):
    """Mean return over n_eps episodes. Each env collects the same number of
    episodes, so short episodes do not get over-counted."""
    actor_critic.eval()
    quota = math.ceil(n_eps / n_envs)
    venv = ProcgenEnv(num_envs=n_envs, env_name=env_name, num_levels=n_levels,
                      start_level=start, distribution_mode="easy")
    venv = VecExtractDictObs(venv, "rgb")
    venv = VecMonitor(venv=venv, filename=None, keep_buf=100)
    venv = VecNormalize(venv=venv, ob=False)
    envs = VecPyTorchProcgen(venv, device)
    counts = np.zeros(n_envs, dtype=int)
    rets = []
    obs = envs.reset()
    while counts.min() < quota:
        with torch.no_grad():
            out = actor_critic.act(obs)
            action = out[1] if algo == "ppo" else out[2]
        obs, _, _, infos = envs.step(action)
        for i, info in enumerate(infos):
            if "episode" in info and counts[i] < quota:
                rets.append(info["episode"]["r"])
                counts[i] += 1
    envs.close()
    return float(np.mean(rets))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", required=True)
    p.add_argument("--algo", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="best")
    a = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    actor_critic, _ = torch.load(a.model_path, map_location=device)
    actor_critic.to(device).eval()

    r = {s: run(actor_critic, a.algo, a.env_name, st, n, device, n_eps=200)
         for s, (st, n) in SPLITS.items()}
    lo, hi = RANGE[a.env_name]
    res = {"env": a.env_name, "algo": a.algo, "checkpoint": a.tag,
           "train_return": r["train"], "val_return": r["val"], "test_return": r["test"],
           "gap": r["train"] - r["test"],
           "train_norm": (r["train"] - lo) / (hi - lo),
           "test_norm": (r["test"] - lo) / (hi - lo)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(res)