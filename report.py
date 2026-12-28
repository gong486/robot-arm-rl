"""Audit the reset pairs and compute reach metrics using only the standard library."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

WIDTHS = (0, 10, 30, 60)
NAMES = ("base", "fixed", "randomized", "centered", "greedy", "align")


def read_data(folder, include_base=True):
    starts = {}
    result = defaultdict(list)
    seen = set()
    for file in ("paired", "centered", "controllers"):
        with (folder / f"{file}.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                name = r["policy"]
                width, seed = int(r["width_mm"]), int(r["seed"])
                key = (file, name, width, seed)
                if key in seen:
                    raise ValueError(f"Duplicate trial {key}")
                seen.add(key)
                start = tuple(
                    float(r[k])
                    for k in ("tcp_start_x", "tcp_start_y", "tcp_start_z", "dx_mm", "dy_mm")
                )
                if starts.setdefault((width, seed), start) != start:
                    raise ValueError(f"Unmatched reset {key}")
                distances = [
                    float(r[k])
                    for k in ("final_mm", "original_goal_mm", "block_drift_mm", "closest_mm")
                ]
                hit = int(r["success"])
                if (
                    not all(math.isfinite(x) and x >= 0 for x in distances)
                    or hit != int(distances[0] < 5)
                    or not 1 <= int(r["steps"]) <= 300
                    or (not hit and int(r["steps"]) != 300)
                ):
                    raise ValueError(f"Invalid episode {key}")
                if name.startswith("seed-"):
                    group = (
                        "centered"
                        if file == "centered"
                        else ("fixed" if name.endswith("-0") else "randomized")
                    )
                else:
                    group = name
                result[group, width].append(r)
    expected = set()
    for width in WIDTHS:
        for seed in range(5000, 5050):
            if include_base:
                expected.add(("paired", "base", width, seed))
            for ctrl in ("greedy", "align"):
                expected.add(("controllers", ctrl, width, seed))
            for train_seed in (11, 22, 33):
                for source, jitter in (("paired", 0), ("paired", 30), ("centered", 0)):
                    expected.add((source, f"seed-{train_seed}-train-{jitter}", width, seed))
    if seen != expected:
        raise ValueError(
            f"Missing {len(expected - seen)} trials, unexpected {len(seen - expected)}"
        )
    return result


def counts(rows):
    hits = [r for r in rows if int(r["success"])]
    return (
        len(rows),
        len(hits),
        sum(float(r["original_goal_mm"]) < 5 for r in hits),
        sum(float(r["block_drift_mm"]) < 5 for r in hits),
    )


def chart(data, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#51627a", "#14769b", "#cb522d", "#8055ab", "#9c701d", "#008272")
    legend = ("Base DQN", "Fixed", "Randomized", "Recentered", "Greedy", "Align first")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.064, right=0.976, top=0.74, bottom=0.18, wspace=0.22)
    for idx, (ax, title) in enumerate(
        zip(axes, ("Reached the moving cube", "Also within 5 mm of the start position")), 1
    ):
        for name, color, label in zip(NAMES, colors, legend):
            values = [counts(data[name, w]) for w in WIDTHS]
            if not values[0][0]:
                continue
            ax.plot(
                WIDTHS,
                [100 * v[idx] / v[0] for v in values],
                lw=2.2,
                marker="o",
                ms=6,
                color=color,
                label=label,
                ls="--" if name in ("centered", "greedy") else "-",
            )
        ax.set_title(title, loc="left", weight="bold", pad=13, color="#152643", size=13)
        ax.set(xticks=WIDTHS, ylim=(-4, 104), xlabel="Target range per axis (± mm)")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        ax.tick_params(length=0, pad=7, colors="#516681")
        ax.xaxis.labelpad = 10
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=6,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=11,
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--plot", type=Path)
    parser.add_argument(
        "--without-base",
        action="store_true",
        help="Check only the 2,200 episodes reproducible with bundled policies",
    )
    args = parser.parse_args()
    data = read_data(args.data, include_base=not args.without_base)
    print("policy      +/- mm    trials    reach    +origin    +low drift")
    for name in NAMES:
        if (name, 0) not in data:
            continue
        for width in WIDTHS:
            n, hit, origin, stable = counts(data[name, width])
            print(f"{name:12} {width:5} {n:9} {hit:8} {origin:10} {stable:12}")
    if args.plot:
        chart(data, args.plot)
