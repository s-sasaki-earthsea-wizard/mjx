import json

import mjx
from mjx.agents import (
    RandomAgent,
    RandomDebugAgent,
    RuleBasedAgent,
    ShantenAgent,
    TsumogiriAgent,
    WashizuDefensiveAgent,
    validate_agent,
)


def test_RandomAgent():
    agent = RandomAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_RandomDebugAgent():
    agent = RandomDebugAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_ShantenAgent():
    agent = ShantenAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_RuleBasedAgent():
    agent = RuleBasedAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_TsumogiriAgent():
    agent = TsumogiriAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_WashizuDefensiveAgent():
    agent = WashizuDefensiveAgent()
    validate_agent(agent, n_games=1, use_batch=True)
    validate_agent(agent, n_games=1, use_batch=False)


def test_WashizuDefensiveAgent_possible_waits():
    agent = WashizuDefensiveAgent()
    # P3's hand in washizu_logs/game017_round01.json right before winning:
    # 5p6p7p 8p8p 4s5s5s6s7s + one meld, waiting on 3s/6s
    visible = [13, 14, 15, 16, 16, 21, 22, 22, 23, 24]
    assert agent._possible_waits(visible, 1, 0, set()) == {20, 23}

    # Furiten: the opponent cannot ron any of its waits
    assert agent._possible_waits(visible, 1, 0, {23}) == set()

    # A noten hand yields no waits
    noten = [0, 4, 8, 13, 17, 21, 26, 27, 28, 29]
    assert agent._possible_waits(noten, 1, 0, set()) == set()


def test_WashizuDefensiveAgent_avoids_visible_wait():
    # Reproduces the game017_round01 deal-in: P3's fully transparent hand
    # waits on 3s/6s, and P2 has just drawn a 6s (tile id 92).
    obs_json = json.dumps(
        {
            "who": 2,
            "publicObservation": {
                "playerIds": ["p0", "p1", "p2", "p3"],
                "initScore": {"tens": [25000, 25000, 25000, 25000]},
                "doraIndicators": [101],
                "events": [
                    {"type": "EVENT_TYPE_CHI", "who": 3, "open": 51307},
                    {"type": "EVENT_TYPE_DRAW", "who": 2},
                ],
                "visibleHands": [
                    {"closedTiles": []},
                    {"closedTiles": []},
                    {"closedTiles": [0, 1, 2, 4, 8, 12, 17, 20, 24, 68, 69, 108, 109]},
                    {"closedTiles": [52, 58, 60, 64, 65, 86, 88, 89, 93, 97]},
                ],
            },
            "privateObservation": {
                "initHand": {"closedTiles": [0, 1, 2, 4, 8, 12, 17, 20, 24, 68, 69, 108, 109]},
                "drawHistory": [92],
                "currHand": {
                    "closedTiles": [0, 1, 2, 4, 8, 12, 17, 20, 24, 68, 69, 92, 108, 109]
                },
            },
            "legalActions": [
                {"who": 2, "tile": 0},
                {"who": 2, "tile": 4},
                {"who": 2, "tile": 8},
                {"who": 2, "tile": 12},
                {"who": 2, "tile": 17},
                {"who": 2, "tile": 20},
                {"who": 2, "tile": 24},
                {"who": 2, "tile": 68},
                {"who": 2, "tile": 108},
                {"who": 2, "type": "ACTION_TYPE_TSUMOGIRI", "tile": 92},
            ],
        }
    )
    danger_types = {mjx.TileType.S3, mjx.TileType.S6}

    # ShantenAgent deals in: discarding 6s is its only effective discard
    obs = mjx.Observation(obs_json)
    assert ShantenAgent().act(obs).tile().type() == mjx.TileType.S6

    # WashizuDefensiveAgent avoids the visible waits
    agent = WashizuDefensiveAgent()
    for _ in range(10):
        obs = mjx.Observation(obs_json)
        assert agent.act(obs).tile().type() not in danger_types
