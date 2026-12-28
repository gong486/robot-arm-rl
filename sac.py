"""Dofbot continuous reach. A 5-D action commands increments in joint space."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import dofbot_env  # noqa: F401
from replay import Replay


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, 5)
        self.fc_logstd = nn.Linear(256, 5)
        # These buffers also allow strict loading of the earlier SAC checkpoint.
        self.register_buffer("action_scale", torch.ones(5))
        self.register_buffer("action_bias", torch.zeros(5))

    def forward(self, x):
        h = F.relu(self.fc2(F.relu(self.fc1(x))))
        return self.fc_mean(h), -1.5 + 3.5 * self.fc_logstd(h).tanh()

    def sample(self, states):
        mean, log_std = self(states)
        normal = torch.distributions.Normal(mean, log_std.exp())
        u = normal.rsample()
        action = u.tanh()
        logp = normal.log_prob(u) - torch.log(1 - action.square() + 1e-6)
        return action, logp.sum(1)

    @torch.inference_mode()
    def act(self, obs, explore=False):
        x = torch.from_numpy(obs)[None]
        action = self.sample(x)[0] if explore else self(x)[0].tanh()
        return action[0].numpy()


def critics():
    return nn.ModuleList(
        nn.Sequential(
            nn.Linear(25, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        for _ in range(2)
    )


def values(nets, state, action):
    x = torch.cat((state, action), dim=1)
    return torch.stack([q(x).flatten() for q in nets])


def optimize(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(env, out, steps, seed):
    actor = Actor()
    q = critics()
    slow = deepcopy(q).requires_grad_(False)
    log_alpha = torch.zeros(1, requires_grad=True)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=0.0003)
    opt_q = torch.optim.Adam(q.parameters(), lr=0.001)
    opt_temp = torch.optim.Adam([log_alpha], lr=0.001)
    replay = Replay(100_000, 20, 5)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    length, score = 0, 0.0
    with (out / "training.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["step", "length", "return", "success", "distance_mm"])
        for i in range(steps):
            action = env.action_space.sample() if i < 5000 else actor.act(obs, explore=True)
            new, reward, done, timeout, info = env.step(action)
            replay.add(obs, action, reward, new, done)
            obs = new
            length += 1
            score += reward
            if done or timeout:
                log.writerow([i + 1, length, score, int(done), info["distance"] * 1000])
                obs, _ = env.reset()
                length, score = 0, 0.0
            if i <= 5000 or i % 4:
                continue
            s, a, r, future, terminal = replay.sample()
            alpha = log_alpha.detach().exp()
            with torch.no_grad():
                next_a, logp = actor.sample(future)
                next_v = values(slow, future, next_a).amin(0) - alpha * logp
                target = r + 0.99 * (1 - terminal) * next_v
            optimize(opt_q, (values(q, s, a) - target).square().mean(1).sum())
            q.requires_grad_(False)
            pi, logp = actor.sample(s)
            optimize(opt_actor, (alpha * logp - values(q, s, pi).amin(0)).mean())
            q.requires_grad_(True)
            optimize(opt_temp, -(log_alpha.exp() * (logp.detach() - 5)).mean())
            with torch.no_grad():
                for dest, src in zip(slow.parameters(), q.parameters()):
                    dest.lerp_(src, 0.005)
    torch.save({"actor": actor.state_dict()}, out / "actor.pt")
    return actor


def evaluate(env, actor, out, episodes, seed):
    with (out / "episodes.csv").open("x", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["seed", "success", "steps", "final_mm"])
        for i in range(seed, seed + episodes):
            obs, _ = env.reset(seed=i)
            for step in range(1, 501):
                obs, _, done, timeout, info = env.step(actor.act(obs))
                if done or timeout:
                    break
            log.writerow([i, int(done), step, info["distance"] * 1000])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Evaluate a checkpoint without training")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with gym.make("DofbotReachEnv-v1") as env:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "ik.json").write_text(json.dumps(env.unwrapped.ik_validation, indent=2))
        if args.model:
            actor = Actor()
            actor.load_state_dict(
                torch.load(args.model, map_location="cpu", weights_only=True)["actor"]
            )
        else:
            actor = train(env, args.out, args.steps, args.seed)
        evaluate(env, actor.eval(), args.out, args.episodes, 2000)
