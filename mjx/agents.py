import functools
import itertools
import json
import random
from typing import Dict, FrozenSet, List, Optional, Set

import _mjx  # type: ignore

from mjx.action import Action
from mjx.const import ActionType, EventType
from mjx.env import MjxEnv
from mjx.hand import Hand
from mjx.observation import Observation
from mjx.visualizer.selector import Selector


class Agent(_mjx.Agent):  # type: ignore
    def __init__(self) -> None:
        _mjx.Agent.__init__(self)  # type: ignore

    def act(self, observation: Observation) -> Action:
        raise NotImplementedError

    def act_batch(self, observations: List[Observation]) -> List[Action]:
        return [self.act(obs) for obs in observations]

    def serve(
        self,
        socket_address: str,
        batch_size: int = 64,
        wait_limit_ms: int = 0,
        sleep_ms: int = 0,
    ):
        _mjx.AgentServer(self, socket_address, batch_size, wait_limit_ms, sleep_ms)  # type: ignore

    def _act(self, observation: _mjx.Observation) -> _mjx.Action:  # type: ignore
        return self.act(Observation._from_cpp_obj(observation))._cpp_obj

    def _act_batch(self, observations: List[_mjx.Observation]) -> List[_mjx.Action]:  # type: ignore
        actions: List[Action] = self.act_batch(
            [Observation._from_cpp_obj(obs) for obs in observations]
        )
        return [action._cpp_obj for action in actions]


class RandomAgent(Agent):
    def __init__(self) -> None:
        super().__init__()

    def act(self, observation: Observation) -> Action:
        return random.choice(observation.legal_actions())


class TsumogiriAgent(Agent):
    def __init__(self) -> None:
        super().__init__()

    def act(self, observation: Observation) -> Action:
        legal_actions = observation.legal_actions()
        if len(legal_actions) == 1:
            return legal_actions[0]
        for action in legal_actions:
            if action.type() in [ActionType.TSUMOGIRI, ActionType.PASS]:
                return action
        assert False


class ShantenAgent(Agent):
    """A rule-based agent, which plays just to reduce the shanten-number.
    The logic is basically intended to reproduce Mjai's ShantenPlayer.

    - Mjai https://github.com/gimite/mjai
    """

    def __init__(self) -> None:
        super().__init__()

    def act(self, observation: Observation) -> Action:
        legal_actions = observation.legal_actions()
        if len(legal_actions) == 1:
            return legal_actions[0]

        # if it can win, just win
        win_actions = [a for a in legal_actions if a.type() in [ActionType.TSUMO, ActionType.RON]]
        if len(win_actions) >= 1:
            assert len(win_actions) == 1
            return win_actions[0]

        # if it can declare riichi, just declar riichi
        riichi_actions = [a for a in legal_actions if a.type() == ActionType.RIICHI]
        if len(riichi_actions) >= 1:
            assert len(riichi_actions) == 1
            return riichi_actions[0]

        # if it can apply chi/pon/open-kan, choose randomly
        steal_actions = [
            a
            for a in legal_actions
            if a.type() in [ActionType.CHI, ActionType.PON, ActionType.OPEN_KAN]
        ]
        if len(steal_actions) >= 1:
            return random.choice(steal_actions)

        # if it can apply closed-kan/added-kan, choose randomly
        kan_actions = [
            a for a in legal_actions if a.type() in [ActionType.CLOSED_KAN, ActionType.ADDED_KAN]
        ]
        if len(kan_actions) >= 1:
            return random.choice(kan_actions)

        # discard an effective tile randomly
        legal_discards = [
            a for a in legal_actions if a.type() in [ActionType.DISCARD, ActionType.TSUMOGIRI]
        ]
        effective_discard_types = observation.curr_hand().effective_discard_types()
        effective_discards = [
            a for a in legal_discards if a.tile().type() in effective_discard_types
        ]
        if len(effective_discards) > 0:
            return random.choice(effective_discards)

        # if no effective tile exists, discard randomly
        return random.choice(legal_discards)


class WashizuDefensiveAgent(ShantenAgent):
    """A rule-based agent for Washizu mahjong that exploits transparent tiles.

    Extends ShantenAgent with a defensive layer for discard decisions.
    For each opponent it derives the set of tiles they could ron from
    their transparent closed tiles, melds, and discards:

    - If at most ``MAX_HIDDEN_TILES`` closed tiles are opaque, all
      possible waits are enumerated exactly by treating the opaque tiles
      as wildcards. Assignments whose waits hit the opponent's own
      discards are dropped (furiten). An opponent proven to be noten is
      ignored entirely.
    - Otherwise the opponent is treated as dangerous only after riichi,
      in which case every tile except their discards is avoided.

    Discard preference: safe & effective > safe > least dangerous
    (effective first when the own hand is close to tenpai).
    """

    MAX_HIDDEN_TILES = 2

    def act(self, observation: Observation) -> Action:
        legal_actions = observation.legal_actions()
        if len(legal_actions) == 1:
            return legal_actions[0]

        # Delegate win/riichi/steal/kan decisions to ShantenAgent
        discards = [
            a for a in legal_actions if a.type() in [ActionType.DISCARD, ActionType.TSUMOGIRI]
        ]
        if len(discards) < len(legal_actions):
            return super().act(observation)

        danger_sets = self._danger_tile_types(observation)
        if not danger_sets:
            return super().act(observation)

        def danger_count(action: Action) -> int:
            tile_type = action.tile().type()
            return sum(1 for danger in danger_sets if tile_type in danger)

        effective_types = set(observation.curr_hand().effective_discard_types())
        safe = [a for a in discards if danger_count(a) == 0]
        safe_effective = [a for a in safe if a.tile().type() in effective_types]
        if safe_effective:
            return random.choice(safe_effective)
        if safe:
            return random.choice(safe)

        # Every discard is dangerous; push with the least dangerous one,
        # preferring effective tiles when the hand is close to tenpai.
        candidates = discards
        if observation.curr_hand().shanten_number() <= 1:
            effective = [a for a in discards if a.tile().type() in effective_types]
            if effective:
                candidates = effective
        min_danger = min(danger_count(a) for a in candidates)
        return random.choice([a for a in candidates if danger_count(a) == min_danger])

    def _danger_tile_types(self, observation: Observation) -> List[Set[int]]:
        """Return, per threatening opponent, the set of tile types they could ron."""
        visible_hands = observation.visible_hands()
        if not visible_hands:
            return []

        who = observation.who()
        discarded: List[Set[int]] = [set() for _ in range(4)]
        num_melds = [0] * 4
        riichi: Set[int] = set()
        for e in observation.events():
            event_type = e.type()
            if event_type in [EventType.DISCARD, EventType.TSUMOGIRI]:
                discarded[e.who()].add(int(e.tile().type()))
            elif event_type in [
                EventType.CHI,
                EventType.PON,
                EventType.OPEN_KAN,
                EventType.CLOSED_KAN,
            ]:
                num_melds[e.who()] += 1
            elif event_type == EventType.RIICHI:
                riichi.add(e.who())

        danger_sets = []
        for seat in range(4):
            if seat == who or seat >= len(visible_hands):
                continue
            visible_types = [int(t.type()) for t in visible_hands[seat]]
            num_hidden = 13 - 3 * num_melds[seat] - len(visible_types)
            waits = None
            if 0 <= num_hidden <= self.MAX_HIDDEN_TILES:
                waits = self._possible_waits(
                    visible_types, num_melds[seat], num_hidden, discarded[seat]
                )
            if waits is None:
                # Hand not reconstructible; assume the worst only after riichi
                if seat in riichi:
                    danger_sets.append(set(range(34)) - discarded[seat])
            elif waits:
                danger_sets.append(waits)
        return danger_sets

    def _possible_waits(
        self,
        visible_types: List[int],
        num_melds: int,
        num_hidden: int,
        own_discards: Set[int],
    ) -> Optional[Set[int]]:
        """Enumerate every tile type the opponent could ron.

        The opaque (hidden) tiles are treated as wildcards. Assignments
        whose waits intersect the opponent's own discards cannot ron any
        tile (furiten) and are skipped. Returns None if the visible hand
        is inconsistent with the expected hand size.
        """
        base_counts = [0] * 34
        for tile_type in visible_types:
            base_counts[tile_type] += 1
        if any(c > 4 for c in base_counts):
            return None

        waits: Set[int] = set()
        for extra in itertools.combinations_with_replacement(range(34), num_hidden):
            counts = base_counts.copy()
            for tile_type in extra:
                counts[tile_type] += 1
            if any(c > 4 for c in counts):
                continue
            hand_waits = self._tenpai_waits(tuple(counts), num_melds)
            if hand_waits is None:
                continue
            if hand_waits & own_discards:
                continue  # furiten
            waits |= hand_waits
        return waits

    @staticmethod
    @functools.lru_cache(maxsize=1 << 16)
    def _tenpai_waits(counts: tuple, num_melds: int) -> Optional[FrozenSet[int]]:
        """Return the waits of the hand, or None if it is not tenpai."""
        # Only the number of opens matters for shanten computation, so
        # dummy open codes are used here.
        closed_tiles = [4 * t + i for t in range(34) for i in range(counts[t])]
        hand = Hand(json.dumps({"closedTiles": closed_tiles, "opens": [0] * num_melds}))
        if hand.shanten_number() > 0:
            return None
        return frozenset(int(t) for t in hand.effective_draw_types())


class RandomDebugAgent(Agent):
    def __init__(self) -> None:
        super().__init__()
        self._agent = _mjx.RandomDebugAgent()  # type: ignore

    def act(self, observation: Observation) -> Action:
        return Action._from_cpp_obj(self._act(observation._cpp_obj))

    def _act(self, observation: _mjx.Observation) -> _mjx.Action:  # type: ignore
        return self._agent._act(observation)


class RuleBasedAgent(Agent):
    def __init__(self) -> None:
        super().__init__()
        self._agent = _mjx.RuleBasedAgent()  # type: ignore

    def act(self, observation: Observation) -> Action:
        return Action._from_cpp_obj(self._act(observation._cpp_obj))

    def _act(self, observation: _mjx.Observation) -> _mjx.Action:  # type: ignore
        return self._agent._act(observation)


class HumanControlAgent(Agent):  # type: ignore
    def __init__(self, unicode: bool = False, rich: bool = False, ja: bool = False) -> None:
        super().__init__()
        self.unicode: bool = unicode
        self.ja: bool = ja
        self.rich: bool = rich

    def act(self, observation: Observation) -> Action:  # type: ignore
        return Selector.select_from_proto(
            observation.to_proto(), unicode=self.unicode, rich=self.rich, ja=self.ja
        )


def validate_agent(agent: Agent, n_games=1, use_batch=False):
    env = MjxEnv()
    for i in range(n_games):
        obs_dict: Dict[str, Observation] = env.reset()
        while not env.done():
            action_dict: Dict[str, Action] = {}
            for player_id, obs in obs_dict.items():
                action = agent.act_batch([obs])[0] if use_batch else agent.act(obs)
                assert action in obs.legal_actions()
                action_dict[player_id] = action
            obs_dict = env.step(action_dict)
