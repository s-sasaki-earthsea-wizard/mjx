"""Train a REINFORCE agent on Washizu mahjong with washizu-v0 features.

Trains player_0 against three fixed opponents (rule-based by default) using
plain REINFORCE (one gradient update per game, no batching). The update uses
the advantage (return - moving-average baseline) so that games ending in the
usual rank produce small updates while relative successes are reinforced
strongly; disable with --no-baseline to recover raw-return REINFORCE.
--entropy-beta adds an entropy bonus to the loss (beta * sum of step
entropies) against premature determinism; for the first --grad-norm-games
games the policy/entropy gradient norms are logged separately so the
bonus scale can be sanity-checked. Writes one JSONL metrics line per game
and periodic model checkpoints under --out-dir. Optional W&B logging mirrors
numeric metrics and checkpoints while keeping JSONL as the durable fallback
if W&B is unavailable.

Besides the return and final rank, Washizu-specific defensive metrics are
tracked per round terminal: deal-ins by the learner and, among them, deal-ins
into a winner whose closed hand was fully transparent (i.e. the wait was in
principle visible to the discarder), plus the learner's tenpai state at
exhaustive draws (distinguishes "cannot win" from "cannot even reach tenpai").

Curriculum support: --opponents takes either a single agent name (three
copies) or three comma-separated names (e.g. random,random,shanten). Mixed
opponents are shuffled across seats every game unless --no-seat-shuffle.
--init-from warm-starts the policy from a checkpoint; the optimizer and the
return baseline always start fresh (the baseline is stage-specific, carrying
it across a curriculum change would bias early advantages).

Usage (inside the mjx-rl container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_rl.py --games 1000 --seed 42
Or via make:
    make docker-rl-train ARGS="--games 1000 --seed 42"
With online W&B and a runtime-only credential mount:
    make docker-rl-train WANDB_NETRC=~/.config/wandb/mjx.netrc \
        ARGS="--games 1000 --wandb-mode online"
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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


class WandbLogger:
    """Best-effort W&B mirror that never interrupts local training."""

    def __init__(
        self,
        mode: str,
        project: str,
        entity: Optional[str],
        name: Optional[str],
        group: Optional[str],
        tags: List[str],
        config: Dict[str, Any],
        out_dir: str,
        log_artifacts: bool,
    ) -> None:
        self._wandb: Optional[Any] = None
        self._run: Optional[Any] = None
        self._log_artifacts = log_artifacts
        if mode == "disabled":
            return

        try:
            import wandb

            self._wandb = wandb
            self._run = wandb.init(
                project=project,
                entity=entity,
                name=name,
                group=group,
                tags=tags or None,
                config=config,
                mode=mode,
                dir=os.path.abspath(out_dir),
                settings=wandb.Settings(disable_code=True),
            )
            self._run.define_metric("game")
            self._run.define_metric("*", step_metric="game")
        except Exception as exc:
            self._disable("initialization", exc)

    def _disable(self, operation: str, exc: Exception) -> None:
        print(
            f"warning: W&B {operation} failed ({type(exc).__name__}); " "JSONL logging continues",
            file=sys.stderr,
            flush=True,
        )
        if self._run is not None:
            try:
                self._run.finish(exit_code=1)
            except Exception:
                pass
        self._run = None

    def log_metrics(self, record: Dict[str, Any]) -> None:
        if self._run is None:
            return
        payload = {
            key: value
            for key, value in record.items()
            if value is not None and isinstance(value, (int, float))
        }
        try:
            self._run.log(payload)
        except Exception as exc:
            self._disable("metric logging", exc)

    def log_checkpoint(self, checkpoint_path: str, game: int, final: bool) -> None:
        if self._run is None or self._wandb is None or not self._log_artifacts:
            return
        try:
            artifact = self._wandb.Artifact(
                name=f"{self._run.id}-policy",
                type="model",
                metadata={"game": game, "final": final},
            )
            artifact.add_file(checkpoint_path, name=os.path.basename(checkpoint_path))
            aliases = ["latest", f"game-{game}"]
            if final:
                aliases.append("final")
            self._run.log_artifact(artifact, aliases=aliases)
        except Exception as exc:
            self._disable("artifact logging", exc)

    def finish(self) -> None:
        if self._run is None:
            return
        try:
            self._run.finish()
        except Exception as exc:
            print(
                f"warning: W&B shutdown failed ({type(exc).__name__}); "
                "local outputs are complete",
                file=sys.stderr,
                flush=True,
            )
        finally:
            self._run = None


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
        self.set_opponents(opponent_agents)
        self.reward_type = reward_type
        self.feature_type = feature_type
        self.mjx_env = mjx.MjxEnv()
        self.curr_obs_dict: Dict[str, mjx.Observation] = {}
        self.round_stats: Dict[str, int] = {}

    def set_opponents(self, opponent_agents: List[mjx.Agent]) -> None:
        """Assign the three opponents to seats player_1..player_3."""
        assert len(opponent_agents) == 3
        self.opponent_agents = {
            f"player_{i + 1}": agent for i, agent in enumerate(opponent_agents)
        }

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        self.round_stats = {
            "rounds": 0,
            "deal_ins": 0,
            "deal_ins_fully_visible": 0,
            "wins": 0,
            "draws": 0,
            "tenpais_at_draw": 0,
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
        if not state.round_terminal.wins:
            self.round_stats["draws"] += 1
            tenpais = state.round_terminal.no_winner.tenpais
            if any(t.who == target_seat for t in tenpais):
                self.round_stats["tenpais_at_draw"] += 1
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
    """Plain REINFORCE: one update per game from the terminal return.

    With entropy_beta > 0 the loss gains an entropy bonus
    -beta * sum(H) over the game's steps, discouraging premature
    determinism of the policy.
    """

    def __init__(self, model: nn.Module, opt: optim.Optimizer, entropy_beta: float = 0.0) -> None:
        self.model = model
        self.opt = opt
        self.entropy_beta = entropy_beta
        self.log_probs: List[torch.Tensor] = []
        self.entropy_tensors: List[torch.Tensor] = []
        self.entropies: List[float] = []
        self.norm_entropies: List[float] = []

    def act(self, feature: np.ndarray, action_mask: np.ndarray) -> int:
        feature_t = torch.from_numpy(feature).flatten().float()
        mask_t = torch.from_numpy(action_mask).float()
        logits = self.model(feature_t)
        logits = logits - (1.0 - mask_t) * 1e9
        dist = Categorical(logits=logits)
        action = dist.sample()
        self.log_probs.append(dist.log_prob(action))
        entropy_t = dist.entropy()
        self.entropy_tensors.append(entropy_t)
        entropy = float(entropy_t.item())
        self.entropies.append(entropy)
        # Entropy normalized by its maximum log(#legal actions), so values are
        # comparable across steps with different legal action counts. Steps
        # with a single legal action carry no decision and are skipped.
        num_legal = int(action_mask.sum())
        if num_legal > 1:
            self.norm_entropies.append(entropy / float(np.log(num_legal)))
        assert action_mask[action.item()] == 1
        return int(action.item())

    def update(self, advantage: float, log_grad_norms: bool = False) -> Dict[str, float]:
        """Run one gradient step; returns per-game loss/entropy metrics.

        With log_grad_norms (and entropy_beta > 0) the gradient norms of the
        policy and entropy terms are computed separately so that the relative
        scale of the entropy bonus can be verified against the ~1-2% rule.
        """
        policy_loss = -advantage * torch.stack(self.log_probs).sum()
        loss = policy_loss
        entropy_loss = None
        if self.entropy_beta > 0.0:
            entropy_loss = -self.entropy_beta * torch.stack(self.entropy_tensors).sum()
            loss = policy_loss + entropy_loss

        result: Dict[str, float] = {}
        if log_grad_norms and entropy_loss is not None:
            params = [p for p in self.model.parameters() if p.requires_grad]
            g_policy = torch.autograd.grad(policy_loss, params, retain_graph=True)
            g_entropy = torch.autograd.grad(entropy_loss, params, retain_graph=True)
            result["grad_norm_policy"] = float(
                torch.linalg.vector_norm(torch.cat([g.flatten() for g in g_policy])).item()
            )
            result["grad_norm_entropy"] = float(
                torch.linalg.vector_norm(torch.cat([g.flatten() for g in g_entropy])).item()
            )

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        result["loss"] = float(loss.item())
        result["entropy"] = float(np.mean(self.entropies)) if self.entropies else 0.0
        result["entropy_norm"] = (
            float(np.mean(self.norm_entropies)) if self.norm_entropies else 0.0
        )
        self.log_probs = []
        self.entropy_tensors = []
        self.entropies = []
        self.norm_entropies = []
        return result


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
    parser.add_argument(
        "--opponents",
        default="rule-based",
        help=(
            "single agent name (three copies) or three comma-separated names,"
            f" e.g. random,random,shanten; choices: {', '.join(sorted(OPPONENTS))}"
        ),
    )
    parser.add_argument(
        "--no-seat-shuffle",
        action="store_true",
        help="keep the opponent seat assignment fixed instead of shuffling per game",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help=(
            "warm-start the policy from a checkpoint (.pt state_dict);"
            " the optimizer and return baseline still start fresh"
        ),
    )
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
    parser.add_argument(
        "--entropy-beta",
        type=float,
        default=0.0,
        help="entropy bonus coefficient (loss -= beta * sum of step entropies)",
    )
    parser.add_argument(
        "--grad-norm-games",
        type=int,
        default=100,
        help=(
            "log separate policy/entropy gradient norms for the first N games"
            " (only when --entropy-beta > 0)"
        ),
    )
    parser.add_argument("--out-dir", default=None, help="default: rl_runs/<auto>")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--wandb-mode",
        choices=("disabled", "online", "offline"),
        default="disabled",
        help="W&B mode; disabled keeps the current JSONL-only behavior",
    )
    parser.add_argument("--wandb-project", default="mjx-washizu")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--wandb-tags",
        default="",
        help="comma-separated W&B run tags",
    )
    parser.add_argument(
        "--wandb-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="upload periodic checkpoints as W&B artifacts when W&B is enabled",
    )
    args = parser.parse_args()

    opponent_names = args.opponents.split(",")
    if len(opponent_names) == 1:
        opponent_names = opponent_names * 3
    if len(opponent_names) != 3:
        parser.error(f"--opponents takes 1 or 3 names, got {len(opponent_names)}")
    unknown = [name for name in opponent_names if name not in OPPONENTS]
    if unknown:
        parser.error(f"unknown opponents: {', '.join(unknown)}")

    opponents_tag = (
        opponent_names[0] if len(set(opponent_names)) == 1 else "+".join(opponent_names)
    )
    warmstart_tag = "-warmstart" if args.init_from else ""
    out_dir = args.out_dir or os.path.join(
        "rl_runs",
        f"{time.strftime('%Y%m%d-%H%M%S')}"
        f"-{args.feature_type}-vs-{opponents_tag}-seed{args.seed}{warmstart_tag}",
    )
    os.makedirs(out_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    opponents = [(name, OPPONENTS[name]()) for name in opponent_names]
    shuffle_seats = not args.no_seat_shuffle and len(set(opponent_names)) > 1
    env = TrainEnv([agent for _, agent in opponents], args.reward_type, args.feature_type)

    # Infer dimensions from the first observation
    feature, mask = env.reset(seed=args.seed)
    model = build_model(feature.size, args.hidden_dim, len(mask))
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cpu"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    agent = REINFORCEAgent(model, opt, entropy_beta=args.entropy_beta)
    wandb_tags = [tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()]
    run_config = vars(args) | {
        "out_dir": out_dir,
        "opponent_names": opponent_names,
        "shuffle_seats": shuffle_seats,
        "model_input_dim": feature.size,
        "num_actions": len(mask),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    wandb_logger = WandbLogger(
        mode=args.wandb_mode,
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name,
        group=args.wandb_group,
        tags=wandb_tags,
        config=run_config,
        out_dir=out_dir,
        log_artifacts=args.wandb_artifacts,
    )
    print(
        f"model: {feature.size} -> {args.hidden_dim} -> {len(mask)}"
        f" | opponents: {','.join(opponent_names)}"
        f"{' (seat shuffle)' if shuffle_seats else ''}"
        f"{f' | init: {args.init_from}' if args.init_from else ''}"
        f" | out: {out_dir}",
        flush=True,
    )

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    avg_return: Optional[float] = None
    baseline: Optional[float] = None
    start = time.time()
    with open(metrics_path, "a") as metrics_f:
        for game in range(args.games):
            game_seed = args.seed + game
            game_opponents = opponents
            if shuffle_seats:
                game_opponents = random.sample(opponents, len(opponents))
                env.set_opponents([agent_ for _, agent_ in game_opponents])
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
            update_info = agent.update(advantage, log_grad_norms=game < args.grad_norm_games)
            loss = update_info["loss"]
            entropy = update_info["entropy"]
            entropy_norm = update_info["entropy_norm"]
            baseline = (
                game_return
                if baseline is None
                else baseline * args.baseline_decay + game_return * (1 - args.baseline_decay)
            )

            avg_return = (
                game_return if avg_return is None else avg_return * 0.99 + game_return * 0.01
            )
            elapsed_sec = time.time() - start
            games_per_sec = (game + 1) / max(elapsed_sec, 1e-9)
            rounds = env.round_stats["rounds"]
            draws = env.round_stats["draws"]
            deal_in_rate = env.round_stats["deal_ins"] / rounds if rounds else 0.0
            deal_in_fully_visible_rate = (
                env.round_stats["deal_ins_fully_visible"] / rounds if rounds else 0.0
            )
            win_rate = env.round_stats["wins"] / rounds if rounds else 0.0
            tenpai_at_draw_rate = env.round_stats["tenpais_at_draw"] / draws if draws else 0.0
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
                "entropy_norm": round(entropy_norm, 4),
                **{
                    k: round(update_info[k], 4)
                    for k in ("grad_norm_policy", "grad_norm_entropy")
                    if k in update_info
                },
                "seats": [name for name, _ in game_opponents],
                "elapsed_sec": round(elapsed_sec, 1),
                "games_per_sec": round(games_per_sec, 4),
                "deal_in_rate": round(deal_in_rate, 4),
                "deal_in_fully_visible_rate": round(deal_in_fully_visible_rate, 4),
                "win_rate": round(win_rate, 4),
                "tenpai_at_draw_rate": round(tenpai_at_draw_rate, 4),
                **env.round_stats,
            }
            metrics_f.write(json.dumps(record) + "\n")
            metrics_f.flush()
            wandb_logger.log_metrics(record)

            if game % args.log_every == 0:
                print(
                    f"game {game}: avg_return={avg_return:.1f}"
                    f" entropy={entropy:.3f} games/s={games_per_sec:.2f}",
                    flush=True,
                )
            if (game + 1) % args.checkpoint_every == 0 or game + 1 == args.games:
                checkpoint_path = os.path.join(out_dir, f"ckpt_{game + 1:06d}.pt")
                torch.save(model.state_dict(), checkpoint_path)
                torch.save(model.state_dict(), os.path.join(out_dir, "latest.pt"))
                wandb_logger.log_checkpoint(
                    checkpoint_path, game + 1, final=game + 1 == args.games
                )

    wandb_logger.finish()
    print(f"done: {args.games} games, metrics -> {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
