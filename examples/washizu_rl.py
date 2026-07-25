"""Train a REINFORCE agent on Washizu mahjong with washizu-v0 features.

Trains player_0 against three fixed opponents (rule-based by default) using
plain REINFORCE (one gradient update per game, no batching). The update uses
the advantage (return - moving-average baseline) so that games ending in the
usual rank produce small updates while relative successes are reinforced
strongly; disable with --no-baseline to recover raw-return REINFORCE.
Writes one JSONL metrics line per game and periodic model checkpoints
under --out-dir.

Besides the return and final rank, Washizu-specific defensive metrics are
tracked per round terminal: deal-ins by the learner and, among them, deal-ins
into a winner whose closed hand was fully transparent (i.e. the wait was in
principle visible to the discarder).

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_rl.py --games 1000 --seed 42
Or via make:
    make docker-rl-train ARGS="--games 1000 --seed 42"
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

import mjx
from mjx.agents import RandomAgent, RuleBasedAgent, ShantenAgent, WashizuDefensiveAgent

OPPONENTS = {
    "random": RandomAgent,
    "shanten": ShantenAgent,
    "rule-based": RuleBasedAgent,
    "washizu-defensive": WashizuDefensiveAgent,
}

TRANSPARENT_COPIES = 3  # copies 0-2 of each tile type are transparent

# game_tenhou_7dan terminal rewards keyed by final rank
REWARD_TO_RANK = {90: 1, 45: 2, 0: 3, -135: 4}


def is_transparent(tile_id: int) -> bool:
    """Mirror of C++ Tile::IsTransparent(): the offset-3 copy is opaque."""
    return tile_id % 4 != TRANSPARENT_COPIES


class TrainEnv:
    """Single-learner wrapper around MjxEnv with per-round Washizu stats.

    The learner plays as player_0; the three opponents act inside step().
    Round terminals are observed after every internal env step so that
    deal-in statistics are collected exactly once per round.
    """

    def __init__(
        self,
        opponent_agents: List[mjx.Agent],
        reward_type: str,
        feature_type: str,
    ) -> None:
        assert len(opponent_agents) == 3
        self.target_player = "player_0"
        self.opponent_agents = {
            f"player_{i + 1}": agent for i, agent in enumerate(opponent_agents)
        }
        self.reward_type = reward_type
        self.feature_type = feature_type
        self.mjx_env = mjx.MjxEnv()
        self.curr_obs_dict: Dict[str, mjx.Observation] = {}
        self.round_stats: Dict[str, int] = {}

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        self.round_stats = {
            "rounds": 0,
            "deal_ins": 0,
            "deal_ins_fully_visible": 0,
            "wins": 0,
        }
        self.curr_obs_dict = self.mjx_env.reset(seed=seed)
        self._advance_opponents()
        assert self.target_player in self.curr_obs_dict
        obs = self.curr_obs_dict[self.target_player]
        return obs.to_features(self.feature_type), obs.action_mask()

    def step(self, action_idx: int) -> Tuple[np.ndarray, np.ndarray, int, bool]:
        legal_actions = self.curr_obs_dict[self.target_player].legal_actions()
        action_dict = {self.target_player: mjx.Action.select_from(action_idx, legal_actions)}
        for player_id, obs in self.curr_obs_dict.items():
            if player_id == self.target_player:
                continue
            action_dict[player_id] = self.opponent_agents[player_id].act(obs)
        self._step_internal(action_dict)
        self._advance_opponents()

        assert self.target_player in self.curr_obs_dict
        obs = self.curr_obs_dict[self.target_player]
        done = self.mjx_env.done("game")
        reward = self.mjx_env.rewards(self.reward_type)[self.target_player]
        return obs.to_features(self.feature_type), obs.action_mask(), reward, done

    def _advance_opponents(self) -> None:
        while self.target_player not in self.curr_obs_dict:
            action_dict = {
                player_id: self.opponent_agents[player_id].act(obs)
                for player_id, obs in self.curr_obs_dict.items()
            }
            self._step_internal(action_dict)

    def _step_internal(self, action_dict: Dict[str, mjx.Action]) -> None:
        self.curr_obs_dict = self.mjx_env.step(action_dict)
        if self.mjx_env.done("round"):
            self._collect_round_stats()

    def _collect_round_stats(self) -> None:
        state = self.mjx_env.state().to_proto()
        players = list(state.public_observation.player_ids)
        target_seat = players.index(self.target_player)
        self.round_stats["rounds"] += 1
        for win in state.round_terminal.wins:
            if win.who == target_seat:
                self.round_stats["wins"] += 1
            if win.who == win.from_who:
                continue  # tsumo
            if win.from_who != target_seat:
                continue
            self.round_stats["deal_ins"] += 1
            closed = list(win.hand.closed_tiles)
            if win.win_tile in closed:
                closed.remove(win.win_tile)  # hand before the winning claim
            if closed and all(is_transparent(t) for t in closed):
                self.round_stats["deal_ins_fully_visible"] += 1


class REINFORCEAgent:
    """Plain REINFORCE: one update per game from the terminal return."""

    def __init__(self, model: nn.Module, opt: optim.Optimizer) -> None:
        self.model = model
        self.opt = opt
        self.log_probs: List[torch.Tensor] = []
        self.entropies: List[float] = []

    def act(self, feature: np.ndarray, action_mask: np.ndarray) -> int:
        feature_t = torch.from_numpy(feature).flatten().float()
        mask_t = torch.from_numpy(action_mask).float()
        logits = self.model(feature_t)
        logits = logits - (1.0 - mask_t) * 1e9
        dist = Categorical(logits=logits)
        action = dist.sample()
        self.log_probs.append(dist.log_prob(action))
        self.entropies.append(float(dist.entropy().item()))
        assert action_mask[action.item()] == 1
        return int(action.item())

    def update(self, advantage: float) -> Tuple[float, float]:
        """Run one gradient step; returns (loss, mean entropy) of the game."""
        self.opt.zero_grad()
        loss = -advantage * torch.stack(self.log_probs).sum()
        loss.backward()
        self.opt.step()
        mean_entropy = float(np.mean(self.entropies)) if self.entropies else 0.0
        self.log_probs = []
        self.entropies = []
        return float(loss.item()), mean_entropy


def build_model(input_dim: int, hidden_dim: int, num_actions: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_actions),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--opponent", choices=sorted(OPPONENTS), default="rule-based")
    parser.add_argument("--feature-type", default="washizu-v0")
    parser.add_argument("--reward-type", default="game_tenhou_7dan")
    parser.add_argument(
        "--baseline-decay",
        type=float,
        default=0.99,
        help="EMA decay of the return baseline (advantage = return - baseline)",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="update with the raw return instead of the advantage",
    )
    parser.add_argument("--out-dir", default=None, help="default: rl_runs/<auto>")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(
        "rl_runs",
        f"{time.strftime('%Y%m%d-%H%M%S')}"
        f"-{args.feature_type}-vs-{args.opponent}-seed{args.seed}",
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"out_dir": out_dir}, f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    opponents = [OPPONENTS[args.opponent]() for _ in range(3)]
    env = TrainEnv(opponents, args.reward_type, args.feature_type)

    # Infer dimensions from the first observation
    feature, mask = env.reset(seed=args.seed)
    model = build_model(feature.size, args.hidden_dim, len(mask))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    agent = REINFORCEAgent(model, opt)
    print(
        f"model: {feature.size} -> {args.hidden_dim} -> {len(mask)}"
        f" | opponent: {args.opponent} | out: {out_dir}",
        flush=True,
    )

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    avg_return: Optional[float] = None
    baseline: Optional[float] = None
    start = time.time()
    with open(metrics_path, "a") as metrics_f:
        for game in range(args.games):
            game_seed = args.seed + game
            feature, mask = env.reset(seed=game_seed)
            done = False
            game_return = 0.0
            while not done:
                action = agent.act(feature, mask)
                feature, mask, reward, done = env.step(action)
                game_return += reward

            # The baseline lags one game so the current return never
            # cancels itself out of its own advantage
            if args.no_baseline:
                advantage = game_return
            else:
                advantage = game_return - (baseline if baseline is not None else game_return)
            loss, entropy = agent.update(advantage)
            baseline = (
                game_return
                if baseline is None
                else baseline * args.baseline_decay + game_return * (1 - args.baseline_decay)
            )

            avg_return = (
                game_return if avg_return is None else avg_return * 0.99 + game_return * 0.01
            )
            record = {
                "game": game,
                "seed": game_seed,
                "return": game_return,
                "rank": REWARD_TO_RANK.get(int(game_return)),
                "avg_return": round(avg_return, 3),
                "baseline": round(baseline, 3),
                "advantage": round(advantage, 3),
                "loss": round(loss, 3),
                "entropy": round(entropy, 4),
                "elapsed_sec": round(time.time() - start, 1),
                **env.round_stats,
            }
            metrics_f.write(json.dumps(record) + "\n")
            metrics_f.flush()

            if game % args.log_every == 0:
                games_per_sec = (game + 1) / (time.time() - start)
                print(
                    f"game {game}: avg_return={avg_return:.1f}"
                    f" entropy={entropy:.3f} games/s={games_per_sec:.2f}",
                    flush=True,
                )
            if (game + 1) % args.checkpoint_every == 0 or game + 1 == args.games:
                torch.save(
                    model.state_dict(),
                    os.path.join(out_dir, f"ckpt_{game + 1:06d}.pt"),
                )
                torch.save(model.state_dict(), os.path.join(out_dir, "latest.pt"))

    print(f"done: {args.games} games, metrics -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
