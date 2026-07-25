"""Frozen-policy evaluation for Washizu checkpoints.

Plays --games full games with the checkpoint driving player_0 (no
learning) and reports the Washizu metrics used by the issue #14 gates:
win/round, tenpai@draw, deal-ins (incl. into fully visible hands),
mean rank and the rank distribution, each with a game-level bootstrap
95% CI. Per-seat mean ranks are reported to expose seat bias.

Opponents are named rule agents or other checkpoints: any --opponents
entry ending in .pt is loaded as a frozen policy (so BC-vs-BC symmetry
checks are just --opponents path.pt,path.pt,path.pt). Policies sample
from their masked distribution by default; --greedy switches every
policy seat to argmax. Model dimensions are inferred from the
checkpoint, no --hidden-dim needed.

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib python examples/washizu_eval.py \
        bc_runs/<run>/latest.pt --opponents shanten --games 300
Or via make:
    make docker-rl-eval ARGS="bc_runs/<run>/latest.pt --opponents shanten"
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from washizu_rl import OPPONENTS, REWARD_TO_RANK, TrainEnv, build_model

import mjx


def load_policy(path: str) -> torch.nn.Module:
    """Rebuild the MLP from a state_dict, inferring its dimensions."""
    state = torch.load(path, map_location="cpu")
    weights = [v for k, v in state.items() if k.endswith(".weight")]
    input_dim = weights[0].shape[1]
    hidden_dim = weights[0].shape[0]
    num_actions = weights[-1].shape[0]
    model = build_model(input_dim, hidden_dim, num_actions)
    model.load_state_dict(state)
    model.eval()
    return model


def policy_action_idx(
    model: torch.nn.Module, feature: np.ndarray, action_mask: np.ndarray, greedy: bool
) -> int:
    feature_t = torch.from_numpy(feature).flatten().float()
    mask_t = torch.from_numpy(action_mask).float()
    with torch.no_grad():
        logits = model(feature_t) - (1.0 - mask_t) * 1e9
        if greedy:
            action = int(torch.argmax(logits).item())
        else:
            action = int(torch.distributions.Categorical(logits=logits).sample().item())
    assert action_mask[action] == 1
    return action


class PolicyAgent(mjx.Agent):
    """mjx.Agent wrapper around a frozen policy checkpoint."""

    def __init__(self, path: str, feature_type: str, greedy: bool) -> None:
        super().__init__()
        self.model = load_policy(path)
        self.feature_type = feature_type
        self.greedy = greedy

    def act(self, observation: mjx.Observation) -> mjx.Action:
        feature = observation.to_features(self.feature_type)
        mask = observation.action_mask()
        idx = policy_action_idx(self.model, feature, mask, self.greedy)
        return mjx.Action.select_from(idx, observation.legal_actions())


def bootstrap_ci(
    per_game: np.ndarray, iters: int, rng: np.random.Generator
) -> Tuple[float, float]:
    """95% CI of the mean via game-level bootstrap."""
    n = len(per_game)
    means = per_game[rng.integers(0, n, size=(iters, n))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ratio_bootstrap_ci(
    num: np.ndarray, den: np.ndarray, iters: int, rng: np.random.Generator
) -> Tuple[float, float]:
    """95% CI of sum(num)/sum(den) via game-level bootstrap."""
    n = len(num)
    idx = rng.integers(0, n, size=(iters, n))
    ratios = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="checkpoint (.pt state_dict) evaluated as player_0")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=100000, help="first game seed")
    parser.add_argument(
        "--opponents",
        default="shanten",
        help=(
            "single name/checkpoint (three copies) or three comma-separated;"
            f" names: {', '.join(sorted(OPPONENTS))}; entries ending in .pt"
            " are loaded as frozen policies"
        ),
    )
    parser.add_argument("--greedy", action="store_true", help="argmax for every policy seat")
    parser.add_argument("--feature-type", default="washizu-v0")
    parser.add_argument("--reward-type", default="game_tenhou_7dan")
    parser.add_argument("--bootstrap-iters", type=int, default=10000)
    parser.add_argument("--out", default=None, help="write the summary JSON here")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    opponent_names = args.opponents.split(",")
    if len(opponent_names) == 1:
        opponent_names = opponent_names * 3
    if len(opponent_names) != 3:
        parser.error(f"--opponents takes 1 or 3 names, got {len(opponent_names)}")

    def make_opponent(name: str) -> mjx.Agent:
        if name.endswith(".pt"):
            return PolicyAgent(name, args.feature_type, args.greedy)
        if name not in OPPONENTS:
            parser.error(f"unknown opponent: {name}")
        return OPPONENTS[name]()

    model = load_policy(args.model)
    env = TrainEnv(
        [make_opponent(name) for name in opponent_names],
        args.reward_type,
        args.feature_type,
    )

    stat_keys = [
        "rounds",
        "deal_ins",
        "deal_ins_fully_visible",
        "wins",
        "draws",
        "tenpais_at_draw",
    ]
    per_game: Dict[str, List[float]] = {k: [] for k in stat_keys}
    returns: List[float] = []
    seat_rewards: List[Dict[str, int]] = []
    start = time.time()
    for game in range(args.games):
        feature, mask = env.reset(seed=args.seed + game)
        done = False
        game_return = 0.0
        while not done:
            action = policy_action_idx(model, feature, mask, args.greedy)
            feature, mask, reward, done = env.step(action)
            game_return += reward
        returns.append(game_return)
        seat_rewards.append(env.mjx_env.rewards(args.reward_type))
        for k in stat_keys:
            per_game[k].append(env.round_stats[k])
        if game % args.log_every == 0:
            print(
                f"game {game}: games/s={(game + 1) / (time.time() - start):.2f}",
                flush=True,
            )

    rng = np.random.default_rng(0)
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in per_game.items()}
    ranks = np.asarray([REWARD_TO_RANK[int(r)] for r in returns], dtype=np.float64)

    summary = {
        "model": args.model,
        "opponents": opponent_names,
        "greedy": args.greedy,
        "games": args.games,
        "seed": args.seed,
        "avg_return": float(np.mean(returns)),
        "rank_dist": {str(r): int((ranks == r).sum()) for r in (1, 2, 3, 4)},
    }
    for name, (num, den) in {
        "win_per_round": (arr["wins"], arr["rounds"]),
        "deal_in_per_round": (arr["deal_ins"], arr["rounds"]),
        "deal_in_fully_visible_per_round": (arr["deal_ins_fully_visible"], arr["rounds"]),
        "tenpai_at_draw": (arr["tenpais_at_draw"], arr["draws"]),
        "draw_per_round": (arr["draws"], arr["rounds"]),
    }.items():
        lo, hi = ratio_bootstrap_ci(num, den, args.bootstrap_iters, rng)
        summary[name] = {"value": float(num.sum() / max(den.sum(), 1)), "ci95": [lo, hi]}
    lo, hi = bootstrap_ci(ranks, args.bootstrap_iters, rng)
    summary["mean_rank"] = {"value": float(ranks.mean()), "ci95": [lo, hi]}
    summary["seat_mean_rank"] = {
        pid: float(np.mean([REWARD_TO_RANK[rw[pid]] for rw in seat_rewards]))
        for pid in seat_rewards[0]
    }
    summary["elapsed_sec"] = round(time.time() - start, 1)

    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"summary -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
