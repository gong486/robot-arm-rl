"""Geometric reference using only the relative position visible to DQN."""

import argparse
from pathlib import Path

import numpy as np

from evaluate import evaluate


class Greedy:
    def act(self, obs):
        delta = obs[16:19]
        axis = int(np.abs(delta).argmax())
        return 2 * axis + int(delta[axis] > 0)


class AlignFirst:
    """Correct the larger horizontal error before descending toward the cube."""

    def act(self, obs):
        delta = obs[16:19]
        axis = int(np.abs(delta[:2]).argmax())
        if np.abs(delta[axis]) < 0.004:
            axis = 2
        return 2 * axis + int(delta[axis] > 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("runs/greedy.csv"))
    evaluate([("greedy", Greedy()), ("align", AlignFirst())], ap.parse_args().out)
