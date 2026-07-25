import glob
import os

import mjxproto
from mjx.const import EventType
from mjx.visualizer.visualizer import GameBoardVisualizer, GameVisualConfig, MahjongTable


def test_visualizer():
    mode = "obs"
    show = True
    obs_files = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources/observation/*.json"
    )
    files = glob.glob(obs_files)
    board_visualizer = GameBoardVisualizer(GameVisualConfig())
    for file in files:
        proto_data_list = MahjongTable.load_proto_data(file)
        for proto_data in proto_data_list:
            mahjong_table = MahjongTable.from_proto(proto_data)
            assert isinstance(mahjong_table, MahjongTable)
            assert 4 == len(mahjong_table.players)
            if show:
                board_visualizer.print(mahjong_table)

    # board_visualizer = GameBoardVisualizer(GameVisualConfig(rich=True))
    # for file in files:
    #     proto_data_list = MahjongTable.load_proto_data(file)
    #     for proto_data in proto_data_list:
    #         mahjong_table = MahjongTable.from_proto(proto_data)
    #         assert isinstance(mahjong_table, MahjongTable)
    #         assert 4 == len(mahjong_table.players)
    #         if show:
    #             board_visualizer.print(mahjong_table)


def test_washizu_visible_hands():
    """Transparent tiles in visible_hands are revealed face-up for opponents."""
    obs_files = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources/observation/*.json"
    )
    proto_data = MahjongTable.load_proto_data(glob.glob(obs_files)[0])[0]
    assert isinstance(proto_data, mjxproto.Observation)

    plain_proto = mjxproto.Observation()
    plain_proto.CopyFrom(proto_data)

    # Inject 3 transparent tiles (copies 0, 1, 0) per seat as visible hands
    for seat in range(4):
        hand = proto_data.public_observation.visible_hands.add()
        hand.closed_tiles.extend([seat * 16 + 1, seat * 16, seat * 16 + 4])

    table = MahjongTable.decode_observation(proto_data)
    for p in table.players:
        draw_units = [t_u for t_u in p.tile_units if t_u.tile_unit_type == EventType.DRAW]
        assert len(draw_units) == 1
        tiles = draw_units[0].tiles
        if p.player_idx == table.my_idx:
            # Own hand: fully open, transparency follows tile id
            for t in tiles:
                assert t.is_open
                assert t.is_transparent == (t.id() % 4 != 3)
        else:
            revealed = [t for t in tiles if t.is_open]
            hidden = [t for t in tiles if not t.is_open]
            expected = sorted([p.player_idx * 16 + 1, p.player_idx * 16, p.player_idx * 16 + 4])
            assert [t.id() for t in revealed] == expected
            assert all(t.is_transparent for t in revealed)
            assert len(revealed) + len(hidden) == 13

    # Revealing tiles must not change the wall count
    plain_table = MahjongTable.decode_observation(plain_proto)
    assert table.wall_num == plain_table.wall_num


def test_washizu_svg_tint():
    """SVG output tints see-through tiles with the dedicated background color."""
    from mjx.visualizer.svg import to_svg

    obs_files = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources/observation/*.json"
    )
    proto_data = MahjongTable.load_proto_data(glob.glob(obs_files)[0])[0]

    for seat in range(4):
        hand = proto_data.public_observation.visible_hands.add()
        hand.closed_tiles.extend([seat * 16, seat * 16 + 1])

    svg_str = to_svg(proto_data)
    assert "rgb(170,215,255)" in svg_str


def test_washizu_svg_tint_public_tiles():
    """Discards, melds, and dora indicators tint every see-through tile,
    even without visible_hands (their ids are public information)."""
    from mjx.visualizer.svg import to_svg

    obs_files = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources/observation/*.json"
    )
    for file in glob.glob(obs_files):
        for proto_data in MahjongTable.load_proto_data(file):
            table = MahjongTable.decode_observation(proto_data)

            expected = sum(1 for d in proto_data.public_observation.dora_indicators if d % 4 != 3)
            for p in table.players:
                for t_u in p.tile_units:
                    if t_u.tile_unit_type == EventType.DRAW:
                        expected += sum(1 for t in t_u.tiles if t.is_open and t.is_transparent)
                    elif t_u.tile_unit_type == EventType.DISCARD:
                        expected += sum(1 for t in t_u.tiles if t.is_transparent)
                    elif t_u.tile_unit_type == EventType.CLOSED_KAN:
                        # Tiles 0 and 3 are drawn face-down without tint
                        expected += sum(1 for t in t_u.tiles[1:3] if t.is_transparent)
                    else:  # CHI, PON, OPEN_KAN, ADDED_KAN
                        expected += sum(1 for t in t_u.tiles if t.is_transparent)

            svg_str = to_svg(proto_data)
            assert svg_str.count("rgb(170,215,255)") == expected
            assert expected > 0  # 3/4 of all tiles are transparent; discards must hit some
