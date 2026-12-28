"""Replay a single simulated episode and show both distance traces."""

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dqn import Policy


def view(env):
    sim = env.unwrapped._p
    camera = sim.computeViewMatrixFromYawPitchRoll([0.62, 0.11, 0.095], 0.51, 53, -27, 0, 2)
    projection = sim.computeProjectionMatrixFOV(40, 1.22, 0.01, 4)
    rgb = sim.getCameraImage(610, 500, camera, projection, shadow=1, renderer=sim.ER_TINY_RENDERER)[
        2
    ]
    return np.asarray(rgb).reshape(500, 610, 4)[:, :, :3]


def draw(frames, step, camera, live, original, seed):
    ink, green, coral = "#152643", "#007769", "#c34c29"
    fig = plt.figure(figsize=(10.8, 4.55), dpi=100, facecolor="#f7f9fc")
    scene = fig.add_axes([0, 0, 0.51, 1])
    scene.imshow(camera)
    scene.set_axis_off()
    fig.text(0.55, 0.88, "Panda  /  Reaching", weight="bold", fontsize=19, color=ink)
    fig.text(
        0.55,
        0.805,
        f"DQN     /     Reset {seed}     /     Step {step:03}",
        color="#516681",
        fontsize=11,
    )
    ax = fig.add_axes([0.59, 0.155, 0.375, 0.41], facecolor="#f7f9fc")
    for series, color, x, name in [
        (live, green, 0.55, "Current cube"),
        (original, coral, 0.78, "Initial position"),
    ]:
        fig.text(x, 0.702, name, fontsize=11, color=color)
        fig.text(x, 0.614, f"{series[-1]:.2f} mm", color=color, weight="bold", fontsize=18)
        ax.plot(series, color=color, lw=2.6)
        ax.scatter([step], [series[-1]], s=25, color=color, zorder=5)
    ax.set(
        xlim=(0, max(75, step + 3)), ylim=(0, max(230, max(original) + 10)), xlabel="Control step"
    )
    ax.axhline(5, color="#6a7a90", lw=1.3, ls="--")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce4ec")
    ax.tick_params(length=0, pad=6, colors="#516681")
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)


def replay(path, seed, width, output):
    torch.set_num_threads(1)
    model = Policy.load(path).eval()
    frames, live, original = [], [], []
    with gym.make("PandaEnv-v1") as env:
        obs, info = env.reset(seed=seed, options={"target_jitter": width / 1000})
        start = obs[19:22].astype(float)
        for step in range(301):
            stop = info["success"] or step == 300
            live.append(1000 * info["distance"])
            original.append(1000 * np.linalg.norm(obs[9:12] - start))
            if step % 2 == 0 or stop:
                draw(frames, step, view(env), live, original, seed)
            if stop:
                break
            obs, _, _, _, info = env.step(model.act(obs))
    print(step, live[-1], original[-1])
    output.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[100] * (len(frames) - 1) + [2400],
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("policies/seed-11-train-0.npz"))
    parser.add_argument("--seed", type=int, default=5047)
    parser.add_argument("--width", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path("runs/replay.gif"))
    args = parser.parse_args()
    replay(args.policy, args.seed, args.width, args.out)
