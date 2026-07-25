"""Plot learning curves from a washizu_rl.py training run.

Reads <run-dir>/metrics.jsonl and writes <run-dir>/learning_curve.png with:
- moving-average return and rank
- policy entropy (raw and, when present, normalized by log #legal actions)
- deal-in rate per round, split into all deal-ins and deal-ins into a
  fully visible (all-transparent) hand, plus win rate and tenpai-at-draw rate

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_rl_plot.py rl_runs/<run-name> [--window 100]
Or via make:
    make docker-rl-plot RUN=rl_runs/<run-name>
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling_mean(values, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return arr
    window = max(1, min(window, len(arr)))
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def rolling_rate(numer, denom, window: int) -> np.ndarray:
    """Windowed sum(numer) / sum(denom), avoiding division by zero."""
    n = np.asarray(numer, dtype=float)
    d = np.asarray(denom, dtype=float)
    window = max(1, min(window, len(n)))
    kernel = np.ones(window)
    n_sum = np.convolve(n, kernel, mode="valid")
    d_sum = np.convolve(d, kernel, mode="valid")
    return np.divide(n_sum, d_sum, out=np.zeros_like(n_sum), where=d_sum > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="training run directory (rl_runs/<name>)")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--out", default=None, help="default: <run-dir>/learning_curve.png")
    args = parser.parse_args()

    metrics_path = os.path.join(args.run_dir, "metrics.jsonl")
    with open(metrics_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        raise SystemExit(f"no records in {metrics_path}")

    games = [r["game"] for r in records]
    w = args.window
    offset = min(w, len(games)) - 1  # x-axis start of the valid rolling window

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"{os.path.basename(os.path.normpath(args.run_dir))} (window={w})")

    ax = axes[0][0]
    ax.plot(games[offset:], rolling_mean([r["return"] for r in records], w))
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title("return (moving avg)")
    ax.set_xlabel("game")

    ax = axes[0][1]
    ax.plot(games[offset:], rolling_mean([r["rank"] for r in records], w))
    ax.set_ylim(1, 4)
    ax.invert_yaxis()  # rank 1 on top
    ax.axhline(2.5, color="gray", lw=0.5)
    ax.set_title("rank (moving avg, 2.5 = neutral)")
    ax.set_xlabel("game")

    ax = axes[1][0]
    ax.plot(games[offset:], rolling_mean([r["entropy"] for r in records], w), label="entropy")
    if all("entropy_norm" in r for r in records):
        ax.plot(
            games[offset:],
            rolling_mean([r["entropy_norm"] for r in records], w),
            label="normalized (H / log #legal)",
        )
        ax.legend()
    ax.set_title("policy entropy (moving avg)")
    ax.set_xlabel("game")

    ax = axes[1][1]
    rounds = [r["rounds"] for r in records]
    ax.plot(
        games[offset:],
        rolling_rate([r["deal_ins"] for r in records], rounds, w),
        label="deal-ins / round",
    )
    ax.plot(
        games[offset:],
        rolling_rate([r["deal_ins_fully_visible"] for r in records], rounds, w),
        label="into fully visible hand",
    )
    ax.plot(
        games[offset:],
        rolling_rate([r["wins"] for r in records], rounds, w),
        label="wins / round",
        linestyle="--",
    )
    if all("draws" in r for r in records):
        ax.plot(
            games[offset:],
            rolling_rate(
                [r["tenpais_at_draw"] for r in records],
                [r["draws"] for r in records],
                w,
            ),
            label="tenpai at draw",
            linestyle=":",
        )
    ax.set_title("Washizu round rates (windowed)")
    ax.set_xlabel("game")
    ax.legend()

    fig.tight_layout()
    out_path = args.out or os.path.join(args.run_dir, "learning_curve.png")
    fig.savefig(out_path, dpi=120)
    print(f"saved {out_path} ({len(records)} games)")


if __name__ == "__main__":
    main()
