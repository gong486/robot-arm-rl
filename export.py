"""Export inference-only Panda networks as arrays without optimizer state or Python objects."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dqn import Policy
from pairs import pairs


def export(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for _, _, name in pairs():
        policy = Policy.load(source / name / "final.pt")
        path = dest / f"{name}.npz"
        with path.open("xb") as out:
            np.savez_compressed(out, **{k: v.numpy() for k, v in policy.state_dict().items()})
        restored = Policy.load(path)
        for a, b in zip(policy.parameters(), restored.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("runs/pairs"))
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()
    export(args.source, args.dest)
