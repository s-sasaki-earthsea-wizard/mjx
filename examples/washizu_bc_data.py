"""Generate behavior-cloning teacher data from ShantenAgent self-play.

Runs Washizu games with four ShantenAgent players and records every
non-forced decision (states with two or more legal actions) of all four
seats as (feature, action-mask, teacher-action) triples. Forced moves
carry no decision information and would dominate the dataset, so they
are skipped but counted.

Output layout under --out-dir:
    meta.json          generation config and dataset statistics
    shard_0000.npz     features   uint8 (N, ceil(feature_bits / 8)), bit-packed
                       masks      uint8 (N, ceil(num_actions / 8)),  bit-packed
                       labels     int16 (N,)   teacher action index
                       game_ids   int32 (N,)   for game-level train/val splits

Features are washizu-v0 boolean planes packed with np.packbits; unpack at
training time with np.unpackbits(x, axis=1, count=feature_bits).

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_bc_data.py --games 5000 --seed 42
Or via make:
    make docker-rl-bc-data ARGS="--games 5000 --seed 42"
"""

import argparse
import json
import os
import random
import time
from typing import List

import numpy as np

import mjx
from mjx.agents import ShantenAgent

PLAYER_IDS = [f"player_{i}" for i in range(4)]


class ShardWriter:
    """Accumulates samples and writes them to numbered .npz shards."""

    def __init__(self, out_dir: str) -> None:
        self.out_dir = out_dir
        self.shard_idx = 0
        self.features: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.labels: List[int] = []
        self.game_ids: List[int] = []
        self.total_samples = 0

    def add(self, feature: np.ndarray, mask: np.ndarray, label: int, game_id: int) -> None:
        self.features.append(np.packbits(feature.ravel()))
        self.masks.append(np.packbits(mask))
        self.labels.append(label)
        self.game_ids.append(game_id)

    def flush(self) -> None:
        if not self.labels:
            return
        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:04d}.npz")
        np.savez_compressed(
            path,
            features=np.stack(self.features),
            masks=np.stack(self.masks),
            labels=np.asarray(self.labels, dtype=np.int16),
            game_ids=np.asarray(self.game_ids, dtype=np.int32),
        )
        self.total_samples += len(self.labels)
        self.shard_idx += 1
        self.features = []
        self.masks = []
        self.labels = []
        self.game_ids = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-type", default="washizu-v0")
    parser.add_argument(
        "--shard-games",
        type=int,
        default=500,
        help="write one .npz shard per this many games",
    )
    parser.add_argument("--out-dir", default=None, help="default: bc_data/<auto>")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(
        "bc_data", f"shanten-selfplay-{args.feature_type}-seed{args.seed}"
    )
    os.makedirs(out_dir, exist_ok=True)

    # ShantenAgent breaks ties among call actions with the global random module
    random.seed(args.seed)
    np.random.seed(args.seed)

    env = mjx.MjxEnv()
    agents = {pid: ShantenAgent() for pid in PLAYER_IDS}
    writer = ShardWriter(out_dir)

    feature_shape = None
    num_actions = None
    decisions_total = 0
    decisions_forced = 0
    rounds = 0
    start = time.time()

    for game in range(args.games):
        obs_dict = env.reset(seed=args.seed + game)
        while not env.done("game"):
            action_dict = {}
            for player_id, obs in obs_dict.items():
                legal_actions = obs.legal_actions()
                action = agents[player_id].act(obs)
                action_dict[player_id] = action
                decisions_total += 1
                if len(legal_actions) <= 1:
                    decisions_forced += 1
                    continue
                feature = obs.to_features(args.feature_type)
                mask = obs.action_mask(np.bool_)
                if feature_shape is None:
                    feature_shape = list(feature.shape)
                    num_actions = len(mask)
                writer.add(feature, mask, action.to_idx(), game)
            obs_dict = env.step(action_dict)
            if env.done("round"):
                rounds += 1

        if (game + 1) % args.shard_games == 0 or game + 1 == args.games:
            writer.flush()
        if game % args.log_every == 0:
            games_per_sec = (game + 1) / (time.time() - start)
            samples = writer.total_samples + len(writer.labels)
            print(
                f"game {game}: samples={samples}" f" games/s={games_per_sec:.2f}",
                flush=True,
            )

    samples = writer.total_samples
    meta = {
        "teacher": "shanten",
        "games": args.games,
        "seed": args.seed,
        "feature_type": args.feature_type,
        "feature_shape": feature_shape,
        "num_actions": num_actions,
        "samples": samples,
        "shards": writer.shard_idx,
        "rounds": rounds,
        "decisions_total": decisions_total,
        "decisions_forced": decisions_forced,
        "elapsed_sec": round(time.time() - start, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(
        f"done: {args.games} games, {samples} samples"
        f" ({decisions_forced}/{decisions_total} forced skipped) -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
