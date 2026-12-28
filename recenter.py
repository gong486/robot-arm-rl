"""Test a translational prior without changing the simulator or the network weights."""

import argparse
from pathlib import Path

import numpy as np

from dqn import Policy
from evaluate import evaluate
from pairs import pairs


def recenter(obs):
    # Translate the TCP and object together. The relative vector, heights, rotations
    # and joint angles stay intact. This is an input intervention, not a new IK solution.
    result = obs.copy()
    delta = obs[19:21] - np.array([0.615, 0.1], dtype=obs.dtype)
    result[9:11] -= delta
    result[19:21] -= delta
    return result


class CenteredPolicy(Policy):
    def act(self, observation):
        return super().act(recenter(observation))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/centered.csv"))
    cli.add_argument("--policies", type=Path, default=Path("policies"))
    args = cli.parse_args()
    models = [(name, args.policies / f"{name}.npz") for _, width, name in pairs() if width == 0]
    evaluate([(name, CenteredPolicy.load(path).eval()) for name, path in models], args.out)
