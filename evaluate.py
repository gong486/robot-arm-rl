"""Evaluate all policies on the same seeded Panda resets. Distances in the CSV are mm."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dqn import Policy
from pairs import pairs


def episode(env, policy, seed, width, reset=0.03):
    obs, _ = env.reset(seed=seed, options={"target_jitter": width / 1000, "reset_jitter": reset})
    start = obs[19:22].astype(float)
    tcp = obs[9:12].copy()
    drift = 0.0
    closest = float("inf")
    for step in range(1, 301):
        obs, _, done, timeout, info = env.step(policy.act(obs))
        drift = max(drift, np.linalg.norm(obs[19:22] - start))
        closest = min(closest, info["distance"])
        if done or timeout:
            break
    dx, dy = (start[:2] - [0.615, 0.1]) * 1000
    return {
        "seed": seed,
        "width_mm": width,
        "dx_mm": dx,
        "dy_mm": dy,
        "tcp_start_x": tcp[0],
        "tcp_start_y": tcp[1],
        "tcp_start_z": tcp[2],
        "success": int(done),
        "steps": step,
        "final_mm": 1000 * info["distance"],
        "closest_mm": 1000 * closest,
        "block_drift_mm": 1000 * drift,
        "original_goal_mm": 1000 * np.linalg.norm(obs[9:12] - start),
    }


def evaluate(models, out, episodes=50, first_seed=5000, widths=(0, 10, 30, 60)):
    if episodes < 1 or any(w < 0 for w in widths):
        raise ValueError("Expected positive episodes and nonnegative widths")
    torch.set_num_threads(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as stream:
        writer = None
        for label, policy in models:
            for width in widths:
                with gym.make("PandaEnv-v1") as env:
                    hits = 0
                    for seed in range(first_seed, first_seed + episodes):
                        row = dict(policy=label, **episode(env, policy, seed, width))
                        hits += row["success"]
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                stream.flush()
                print(label, width, hits, "/", episodes, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--pairs", type=Path, help="Directory created by pairs.py")
    cli.add_argument("--out", type=Path, default=Path("runs/eval.csv"))
    cli.add_argument("--episodes", type=int, default=50)
    cli.add_argument("--first-seed", type=int, default=5000)
    cli.add_argument("--widths", nargs="+", type=int, default=[0, 10, 30, 60])
    args = cli.parse_args()
    models = [("base", args.base)] if args.base else []
    if args.pairs:
        models.extend((name, args.pairs / name / "final.pt") for _, _, name in pairs())
    if not models:
        models = [(name, Path("policies") / f"{name}.npz") for _, _, name in pairs()]
    loaded = [(label, Policy.load(path).eval()) for label, path in models]
    evaluate(loaded, args.out, args.episodes, args.first_seed, args.widths)
