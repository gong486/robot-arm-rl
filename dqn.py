"""Train a Panda reaching policy, or start a new replay buffer from a saved Q network."""

import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import panda_env  # noqa: F401
from replay import Replay


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(26, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 7)
        )

    def forward(self, x):
        return self.network(x)

    @torch.inference_mode()
    def act(self, observation):
        return int(self(torch.from_numpy(observation)).argmax())

    @classmethod
    def load(cls, path):
        net = cls()
        if Path(path).suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                weights = {key: torch.from_numpy(arrays[key]) for key in arrays.files}
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(weights)
        return net


def update(policy, target, optimizer, replay):
    states, actions, rewards, future, done = replay.sample()
    with torch.no_grad():
        labels = rewards + 0.99 * (1 - done) * target(future).amax(dim=1)
    values = policy(states).gather(1, actions[:, None]).flatten()
    optimizer.zero_grad()
    F.mse_loss(values, labels).backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 10)
    optimizer.step()


def train(out, seed=42, jitter_mm=0, steps=400_000, init=None):
    if jitter_mm < 0 or steps < 1:
        raise ValueError("Expected nonnegative jitter and positive steps")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    policy = Policy.load(init) if init else Policy()
    target = deepcopy(policy)
    lr, start, end = (5e-5, 0.15, 0.05) if init else (2.5e-4, 1.0, 0.05)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    replay = Replay()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": seed,
        "jitter_mm": jitter_mm,
        "steps": steps,
        "lr": lr,
        "init": Path(init).name if init else None,
        "epsilon": [start, end],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with (
        gym.make("PandaEnv-v1", target_jitter=jitter_mm / 1000) as env,
        (out / "episodes.csv").open("w", newline="") as stream,
    ):
        log = csv.writer(stream)
        log.writerow(["step", "length", "return", "success", "distance_mm"])
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        length, score = 0, 0.0
        for i in range(steps):
            epsilon = start + (end - start) * min(1.0, 2 * i / steps)
            action = env.action_space.sample() if random.random() < epsilon else policy.act(obs)
            new_obs, reward, done, timeout, info = env.step(action)
            replay.add(obs, action, reward, new_obs, done)
            obs = new_obs
            length += 1
            score += reward
            if done or timeout:
                log.writerow([i + 1, length, score, int(done), info["distance"] * 1000])
                obs, _ = env.reset()
                length, score = 0, 0.0
            if i > 2000 and i % 4 == 0:
                update(policy, target, optimizer, replay)
            if i > 2000 and i % 300 == 0:
                target.load_state_dict(policy.state_dict())
            if (i + 1) % 100_000 == 0:
                torch.save(policy.state_dict(), out / f"step-{i + 1}.pt")
            if (i + 1) % 10_000 == 0:
                stream.flush()
                print(out, i + 1, flush=True)
    torch.save(policy.state_dict(), out / "final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jitter-mm", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400_000)
    train(**vars(parser.parse_args()))
