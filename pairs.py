"""Matched continuations of the same checkpoint, varying only the target distribution."""

import argparse
from pathlib import Path

from dqn import train

SEEDS = (11, 22, 33)
WIDTHS = (0, 30)


def pairs():
    for seed in SEEDS:
        for width in WIDTHS:
            yield seed, width, f"seed-{seed}-train-{width}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/pairs"))
    args = parser.parse_args()
    for seed, width, name in pairs():
        train(args.out / name, seed=seed, jitter_mm=width, steps=40_000, init=args.init)
