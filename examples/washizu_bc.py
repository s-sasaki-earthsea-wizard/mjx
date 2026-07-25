"""Behavior-cloning pretraining on ShantenAgent teacher data.

Trains the same MLP used by washizu_rl.py (so checkpoints are directly
usable via washizu_rl.py --init-from) with cross-entropy on masked logits
against the teacher's action index. Samples are split into train/val at
the game level (all decisions of a game land on the same side) to avoid
leakage between correlated in-game states.

Validation reports three accuracy buckets against their chance levels
(chance = mean over samples of 1 / #legal actions):
    all       every non-forced decision
    discard   teacher action is a discard or tsumogiri (idx 0-73)
    other     calls, riichi, win declarations, pass (idx 74+)
The issue #14 success gate is discard accuracy far above chance.

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_bc.py bc_data/<dataset> --epochs 10
Or via make:
    make docker-rl-bc-train ARGS="bc_data/<dataset> --epochs 10"
"""

import argparse
import glob
import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from washizu_rl import build_model

DISCARD_MAX_IDX = 73  # 0-36 discard, 37-73 tsumogiri; 74+ are calls etc.


def load_dataset(data_dir: str) -> Tuple[Dict[str, np.ndarray], dict]:
    meta_path = os.path.join(data_dir, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    assert shards, f"no shards found in {data_dir}"
    parts = [np.load(p) for p in shards]
    data = {
        key: np.concatenate([p[key] for p in parts])
        for key in ("features", "masks", "labels", "game_ids")
    }
    assert len(data["labels"]) == meta["samples"], (
        f"meta.json says {meta['samples']} samples but shards hold"
        f" {len(data['labels'])}; incomplete generation run?"
    )
    return data, meta


def split_by_game(
    game_ids: np.ndarray, val_frac: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    games = np.unique(game_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(games)
    num_val = max(1, int(len(games) * val_frac))
    val_games = np.isin(game_ids, games[:num_val])
    return np.flatnonzero(~val_games), np.flatnonzero(val_games)


class Batcher:
    """Unpacks bit-packed features/masks per batch to keep RAM flat."""

    def __init__(self, data: Dict[str, np.ndarray], feature_bits: int, num_actions: int):
        self.data = data
        self.feature_bits = feature_bits
        self.num_actions = num_actions

    def get(self, idx: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = np.unpackbits(self.data["features"][idx], axis=1, count=self.feature_bits)
        masks = np.unpackbits(self.data["masks"][idx], axis=1, count=self.num_actions)
        x = torch.from_numpy(feats).float()
        m = torch.from_numpy(masks).float()
        y = torch.from_numpy(self.data["labels"][idx].astype(np.int64))
        return x, m, y


def masked_logits(model: torch.nn.Module, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return model(x) - (1.0 - m) * 1e9


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, batcher: Batcher, idx: np.ndarray, batch_size: int
) -> Dict[str, float]:
    model.eval()
    losses = []
    correct = np.zeros(len(idx), dtype=bool)
    labels = batcher.data["labels"][idx]
    inv_legal = np.zeros(len(idx), dtype=np.float64)
    for start in range(0, len(idx), batch_size):
        chunk = idx[start : start + batch_size]
        x, m, y = batcher.get(chunk)
        logits = masked_logits(model, x, m)
        losses.append(F.cross_entropy(logits, y, reduction="sum").item())
        correct[start : start + len(chunk)] = (logits.argmax(dim=1) == y).numpy()
        inv_legal[start : start + len(chunk)] = 1.0 / m.sum(dim=1).numpy()
    model.train()

    buckets = {
        "all": np.ones(len(idx), dtype=bool),
        "discard": labels <= DISCARD_MAX_IDX,
        "other": labels > DISCARD_MAX_IDX,
    }
    result = {"val_loss": sum(losses) / len(idx)}
    for name, sel in buckets.items():
        result[f"acc_{name}"] = float(correct[sel].mean()) if sel.any() else float("nan")
        result[f"chance_{name}"] = float(inv_legal[sel].mean()) if sel.any() else float("nan")
    result["frac_discard"] = float(buckets["discard"].mean())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="dataset directory written by washizu_bc_data.py")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None, help="default: bc_runs/<auto>")
    parser.add_argument("--log-every", type=int, default=500, help="steps between train logs")
    args = parser.parse_args()

    data, meta = load_dataset(args.data_dir)
    feature_bits = int(np.prod(meta["feature_shape"]))
    num_actions = meta["num_actions"]

    out_dir = args.out_dir or os.path.join(
        "bc_runs",
        f"{time.strftime('%Y%m%d-%H%M%S')}-{os.path.basename(os.path.normpath(args.data_dir))}",
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"out_dir": out_dir, "dataset_meta": meta}, f, indent=2)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_idx, val_idx = split_by_game(data["game_ids"], args.val_frac, args.seed)
    batcher = Batcher(data, feature_bits, num_actions)
    model = build_model(feature_bits, args.hidden_dim, num_actions)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    print(
        f"model: {feature_bits} -> {args.hidden_dim} -> {num_actions}"
        f" | train: {len(train_idx)} val: {len(val_idx)} samples"
        f" ({meta['games']} games, teacher: {meta['teacher']})"
        f" | out: {out_dir}",
        flush=True,
    )

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    rng = np.random.default_rng(args.seed)
    start = time.time()
    with open(metrics_path, "a") as metrics_f:
        for epoch in range(args.epochs):
            order = rng.permutation(train_idx)
            running_loss = 0.0
            running_correct = 0
            running_n = 0
            for step, batch_start in enumerate(range(0, len(order), args.batch_size)):
                chunk = order[batch_start : batch_start + args.batch_size]
                x, m, y = batcher.get(chunk)
                logits = masked_logits(model, x, m)
                loss = F.cross_entropy(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                running_loss += float(loss.item()) * len(chunk)
                running_correct += int((logits.argmax(dim=1) == y).sum().item())
                running_n += len(chunk)
                if step % args.log_every == 0:
                    print(
                        f"epoch {epoch} step {step}:"
                        f" loss={running_loss / running_n:.4f}"
                        f" acc={running_correct / running_n:.4f}",
                        flush=True,
                    )

            val = evaluate(model, batcher, val_idx, args.batch_size)
            record = {
                "epoch": epoch,
                "train_loss": round(running_loss / running_n, 4),
                "train_acc": round(running_correct / running_n, 4),
                **{k: round(v, 4) for k, v in val.items()},
                "elapsed_sec": round(time.time() - start, 1),
            }
            metrics_f.write(json.dumps(record) + "\n")
            metrics_f.flush()
            print(
                f"epoch {epoch}: val_loss={record['val_loss']:.4f}"
                f" acc_all={record['acc_all']:.4f} (chance {record['chance_all']:.4f})"
                f" acc_discard={record['acc_discard']:.4f}"
                f" (chance {record['chance_discard']:.4f})"
                f" acc_other={record['acc_other']:.4f}",
                flush=True,
            )
            torch.save(model.state_dict(), os.path.join(out_dir, f"ckpt_epoch{epoch:03d}.pt"))
            torch.save(model.state_dict(), os.path.join(out_dir, "latest.pt"))

    print(f"done: {args.epochs} epochs, metrics -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
