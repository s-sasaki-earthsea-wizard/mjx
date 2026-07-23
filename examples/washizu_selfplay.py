"""Run Washizu mahjong self-play, save round records and analyze them.

- Plays full games with a selectable agent (--agent):
  rule-based (default, ignores transparent tiles), shanten, or
  washizu-defensive (avoids discarding into visible waits).
- Saves one State json per round (the full game record) under --save-dir.
- Renders the final board of each round as SVG for quick replay viewing.
- Detects deal-ins (ron) against a winner whose closed hand was fully
  transparent, i.e. the wait was in principle visible to the discarder.

Usage (inside the mjx-py container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_selfplay.py --games 20 --save-dir washizu_logs
"""

import argparse
import json
import os

from google.protobuf import json_format

import mjx
import mjxproto
from mjx.agents import RuleBasedAgent, ShantenAgent, WashizuDefensiveAgent

AGENTS = {
    "rule-based": RuleBasedAgent,
    "shanten": ShantenAgent,
    "washizu-defensive": WashizuDefensiveAgent,
}

TRANSPARENT_COPIES = 3  # copies 0-2 of each tile type are transparent


def is_transparent(tile_id: int) -> bool:
    """Mirror of C++ Tile::IsTransparent(): the offset-3 copy is opaque."""
    return tile_id % 4 != TRANSPARENT_COPIES


def run_games(num_games: int, save_dir: str, seed: int, render_svg: bool, agent_name: str):
    os.makedirs(save_dir, exist_ok=True)
    agent = AGENTS[agent_name]()
    env = mjx.MjxEnv()
    record_paths = []
    for game in range(num_games):
        obs_dict = env.reset(seed=seed + game)
        round_idx = 0
        while not env.done():
            actions = {pid: agent.act(obs) for pid, obs in obs_dict.items()}
            obs_dict = env.step(actions)
            if env.done("round"):
                state_json = env.state().to_json()
                path = os.path.join(
                    save_dir, f"game{game:03d}_round{round_idx:02d}.json"
                )
                with open(path, "w") as f:
                    f.write(state_json)
                record_paths.append(path)
                if render_svg:
                    env.state().save_svg(path.replace(".json", ".svg"))
                round_idx += 1
    return record_paths


def analyze_deal_ins(record_paths):
    """Count rons and how visible the winner's closed hand was."""
    total_rons = 0
    fully_visible_rons = 0
    visible_fraction_sum = 0.0
    details = []
    for path in record_paths:
        with open(path) as f:
            state = json_format.Parse(f.read(), mjxproto.State())
        for win in state.round_terminal.wins:
            if win.who == win.from_who:
                continue  # tsumo
            closed = list(win.hand.closed_tiles)
            if win.win_tile in closed:
                closed.remove(win.win_tile)  # hand before the winning claim
            n_visible = sum(is_transparent(t) for t in closed)
            fraction = n_visible / len(closed) if closed else 0.0
            total_rons += 1
            visible_fraction_sum += fraction
            if n_visible == len(closed):
                fully_visible_rons += 1
                details.append(
                    f"  {os.path.basename(path)}: seat {win.from_who} dealt "
                    f"into seat {win.who} whose {len(closed)} closed tiles "
                    f"were ALL transparent"
                )
    print(f"rounds analyzed:      {len(record_paths)}")
    print(f"ron events:           {total_rons}")
    print(f"deal-ins into a fully visible hand: {fully_visible_rons}")
    if total_rons:
        print(
            "avg visible fraction of winner's closed hand at ron: "
            f"{visible_fraction_sum / total_rons:.1%}"
        )
    for line in details:
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--save-dir", default="washizu_logs")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-svg", action="store_true")
    parser.add_argument("--agent", choices=sorted(AGENTS), default="rule-based")
    args = parser.parse_args()

    record_paths = run_games(
        args.games, args.save_dir, args.seed, render_svg=not args.no_svg,
        agent_name=args.agent,
    )
    analyze_deal_ins(record_paths)


if __name__ == "__main__":
    main()
