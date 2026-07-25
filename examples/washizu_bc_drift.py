"""Forgetting odometer: policy drift of RL checkpoints from their BC init.

Evaluates every ckpt_*.pt of a fine-tune run on a fixed held-out state set
(sampled from the BC dataset's validation games, so the states were never
trained on by BC) and reports, per checkpoint:

    agreement_all      argmax agreement with the BC init policy
    agreement_discard  same, restricted to discard decisions (teacher idx 0-73)
    teacher_acc        argmax agreement with the ShantenAgent teacher action
    mean_kl            mean KL(pi_init || pi_t) over masked distributions

This is a leading indicator of forgetting: it moves before game-level
metrics like tenpai@draw do. Drift per se is not failure — RL is supposed
to move the policy — but a fast early collapse of agreement alongside
worsening game metrics is.

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib python examples/washizu_bc_drift.py \
        rl_runs/<run> --init bc_runs/<run>/latest.pt --bc-data bc_data/<dataset>
Or via make:
    make docker-rl-drift ARGS="rl_runs/<run> --init ... --bc-data ..."
"""

import argparse
import glob
import json
import os
import re
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from washizu_bc import DISCARD_MAX_IDX, load_dataset, split_by_game
from washizu_eval import load_policy


def masked_log_probs(
    model: torch.nn.Module, feats: torch.Tensor, masks: torch.Tensor, batch_size: int
) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for start in range(0, len(feats), batch_size):
            x = feats[start : start + batch_size]
            m = masks[start : start + batch_size]
            logits = model(x) - (1.0 - m) * 1e9
            outs.append(F.log_softmax(logits, dim=1))
    return torch.cat(outs)


def sample_states(
    data_dir: str, num_states: int, val_frac: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    data, meta = load_dataset(data_dir)
    _, val_idx = split_by_game(data["game_ids"], val_frac, seed)
    rng = np.random.default_rng(seed)
    picked = rng.choice(val_idx, size=min(num_states, len(val_idx)), replace=False)
    feature_bits = int(np.prod(meta["feature_shape"]))
    feats = np.unpackbits(data["features"][picked], axis=1, count=feature_bits)
    masks = np.unpackbits(data["masks"][picked], axis=1, count=meta["num_actions"])
    labels = data["labels"][picked].astype(np.int64)
    return (
        torch.from_numpy(feats).float(),
        torch.from_numpy(masks).float(),
        labels,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="fine-tune run directory containing ckpt_*.pt")
    parser.add_argument("--init", required=True, help="BC init checkpoint (.pt)")
    parser.add_argument("--bc-data", required=True, help="BC dataset dir (held-out states)")
    parser.add_argument("--num-states", type=int, default=10000)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="must match the BC training seed so the validation split is identical",
    )
    parser.add_argument("--val-frac", type=float, default=0.05, help="ditto")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--out", default=None, help="default: <run_dir>/drift.jsonl")
    args = parser.parse_args()

    feats, masks, labels = sample_states(args.bc_data, args.num_states, args.val_frac, args.seed)
    discard_sel = labels <= DISCARD_MAX_IDX
    print(f"states: {len(labels)} ({int(discard_sel.sum())} discard decisions)", flush=True)

    init_model = load_policy(args.init)
    init_logp = masked_log_probs(init_model, feats, masks, args.batch_size)
    init_p = init_logp.exp()
    init_argmax = init_logp.argmax(dim=1).numpy()

    ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))
    assert ckpts, f"no ckpt_*.pt found in {args.run_dir}"
    out_path = args.out or os.path.join(args.run_dir, "drift.jsonl")
    with open(out_path, "w") as f:
        for ckpt in ckpts:
            model = load_policy(ckpt)
            logp = masked_log_probs(model, feats, masks, args.batch_size)
            argmax = logp.argmax(dim=1).numpy()
            agree = argmax == init_argmax
            # KL(pi_init || pi_t); illegal actions have p_init = 0 exactly
            kl = (init_p * (init_logp - logp)).sum(dim=1).mean().item()
            match = re.search(r"ckpt_(\d+)", os.path.basename(ckpt))
            record = {
                "ckpt": os.path.basename(ckpt),
                "game": int(match.group(1)) if match else None,
                "agreement_all": round(float(agree.mean()), 4),
                "agreement_discard": round(float(agree[discard_sel].mean()), 4),
                "teacher_acc": round(float((argmax == labels).mean()), 4),
                "mean_kl": round(float(kl), 4),
            }
            f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    print(f"drift -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
