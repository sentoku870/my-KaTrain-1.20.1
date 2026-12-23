import time
from types import SimpleNamespace

import pytest
from pysgf import Move

from katrain.core.ai import SettleStonesStrategy
from katrain.core.base_katrain import KaTrainBase
from katrain.core.constants import ADDITIONAL_MOVE_ORDER
from katrain.core.game import Game
from katrain.core.game_node import GameNode

BOARD_SIZE = 9
SQUARES = BOARD_SIZE * BOARD_SIZE


class MockKaTrain(KaTrainBase):
    pass


class MockEngine:
    def __init__(self):
        self.requested = []

    def request_analysis(self, analysis_node, *args, **kwargs):
        self.requested.append(analysis_node)


class MockControls:
    def __init__(self):
        self.move_tree = SimpleNamespace(insert_node=None, redraw=lambda *args, **kwargs: None)

    def set_status(self, *args, **kwargs):
        pass


@pytest.fixture
def katrain():
    kt = MockKaTrain(force_package_config=True, debug_level=0)
    kt.controls = MockControls()
    kt.update_state = lambda **kwargs: None
    return kt


def analysis_json(score_lead=1.0, ownership_val=0.1, visits=100, move_infos=None):
    return {
        "rootInfo": {"visits": visits, "scoreLead": score_lead, "winrate": 0.5},
        "moveInfos": move_infos or [],
        "ownership": [ownership_val] * SQUARES,
        "policy": [ownership_val] * (SQUARES + 1),
    }


def move_info(gtp, order, score_lead, visits=50):
    return {
        "move": gtp,
        "order": order,
        "visits": visits,
        "scoreLead": score_lead,
        "winrate": 0.5,
        "pv": [gtp],
        "prior": 0.1,
    }


def make_game(katrain, engine):
    game = Game(katrain, engine, move_tree=GameNode(properties={"SZ": BOARD_SIZE}))
    deadline = time.time() + 5
    while time.time() < deadline and not engine.requested:
        time.sleep(0.01)
    time.sleep(0.1)
    return game


def played_line(katrain, engine, gtps):
    game = make_game(katrain, engine)
    nodes = [game.play(Move.from_gtp(gtp, player="B" if i % 2 == 0 else "W")) for i, gtp in enumerate(gtps)]
    return game, nodes


def mark_complete(node, score_lead):
    node.analysis["root"] = {"visits": 100, "scoreLead": score_lead, "winrate": 0.5}
    node.analysis["completed"] = True


class TestSetAnalysisGuards:
    def _analyzed_node(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="B"))
        node.set_analysis(
            analysis_json(
                score_lead=2.0, ownership_val=0.3, move_infos=[move_info("D4", 0, 2.5), move_info("Q4", 1, 1.5)]
            )
        )
        return root, node

    def test_primary_query_updates_ownership(self):
        _, node = self._analyzed_node()
        node.set_analysis(analysis_json(score_lead=1.5, ownership_val=0.4, visits=200))
        assert node.ownership == [0.4] * SQUARES
        assert node.policy == [0.4] * (SQUARES + 1)
        assert node.analysis["root"]["scoreLead"] == 1.5
        assert node.analysis_complete

    def test_roi_query_does_not_pollute(self):
        _, node = self._analyzed_node()
        node.set_analysis(
            analysis_json(score_lead=9.9, ownership_val=0.9, visits=500, move_infos=[move_info("C3", 0, 8.0)]),
            region_of_interest=[0, 3, 0, 3],
        )
        assert node.ownership == [0.3] * SQUARES
        assert node.policy == [0.3] * (SQUARES + 1)
        assert node.analysis["root"]["scoreLead"] == 2.0
        assert node.analysis_complete
        assert node.analysis["moves"]["C3"]["order"] == 0

    def test_alternatives_query_does_not_pollute(self):
        _, node = self._analyzed_node()
        node.set_analysis(
            analysis_json(score_lead=9.9, ownership_val=0.9, visits=500, move_infos=[move_info("C3", 0, 8.0)]),
            additional_moves=True,
        )
        assert node.ownership == [0.3] * SQUARES
        assert node.policy == [0.3] * (SQUARES + 1)
        assert node.analysis["root"]["scoreLead"] == 2.0
        assert node.analysis["moves"]["D4"]["order"] == 0
        assert node.analysis["moves"]["C3"]["order"] == ADDITIONAL_MOVE_ORDER

    def test_roi_query_does_not_complete_or_touch_parent(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="B"))
        node.set_analysis(analysis_json(ownership_val=0.9), region_of_interest=[0, 3, 0, 3])
        assert not node.analysis_complete
        assert node.analysis["root"] is None
        assert root.analysis["moves"] == {}

    def test_partial_result_does_not_complete(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="B"))
        node.set_analysis(analysis_json(score_lead=3.0, ownership_val=0.6), partial_result=True)
        assert not node.analysis_complete
        assert node.ownership == [0.6] * SQUARES
        node.set_analysis(analysis_json(score_lead=3.0, ownership_val=0.6))
        assert node.analysis_complete


class TestCandidateLossBaseline:
    def test_points_lost_relative_to_best_move(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="W"))
        node.analysis["root"] = {"scoreLead": 1.5, "winrate": 0.6}
        node.analysis["moves"] = {
            "D4": {
                "move": "D4",
                "order": 0,
                "visits": 50,
                "scoreLead": 2.0,
                "winrate": 0.65,
                "pv": ["D4"],
                "prior": 0.3,
            },
            "Q4": {
                "move": "Q4",
                "order": 1,
                "visits": 20,
                "scoreLead": -0.5,
                "winrate": 0.45,
                "pv": ["Q4"],
                "prior": 0.1,
            },
            "E6": {
                "move": "E6",
                "order": 2,
                "visits": 10,
                "scoreLead": 1.8,
                "winrate": 0.62,
                "pv": ["E6"],
                "prior": 0.05,
            },
        }
        cands = node.candidate_moves
        assert [c["move"] for c in cands] == ["D4", "Q4", "E6"]
        by_move = {c["move"]: c for c in cands}
        assert by_move["D4"]["pointsLost"] == pytest.approx(0.0)
        assert by_move["E6"]["pointsLost"] == pytest.approx(0.2)
        assert by_move["Q4"]["pointsLost"] == pytest.approx(2.5)
        assert all(c["pointsLost"] >= 0 for c in cands)
        assert all("relativePointsLost" not in c for c in cands)

    def test_single_move_fallback_has_zero_loss(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="W"))
        node.analysis["root"] = {"scoreLead": 1.5, "winrate": 0.6, "visits": 1}
        cands = node.candidate_moves
        assert len(cands) == 1
        assert cands[0]["pointsLost"] == 0


class TestFormatScoreDraw:
    def test_format_score_zero_is_not_falsy(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="B"))
        node.analysis["root"] = {"scoreLead": 3.0, "winrate": 0.6}
        assert node.format_score(0.0).endswith("+0.0")
        assert node.format_score().endswith("+3.0")

    def test_format_winrate_zero_is_not_falsy(self):
        root = GameNode(properties={"SZ": BOARD_SIZE})
        node = GameNode(parent=root, move=Move.from_gtp("E5", player="B"))
        node.analysis["root"] = {"scoreLead": 3.0, "winrate": 0.6}
        assert "100.0" in node.format_winrate(0.0)
        assert "60.0" in node.format_winrate()


class TestFindMistake:
    def _game_with_mistakes(self, katrain):
        game, nodes = played_line(katrain, MockEngine(), ["C3", "G7", "E5"])
        mark_complete(game.root, 5.0)
        for node, score in zip(nodes, [0.0, 1.0, 0.5]):
            mark_complete(node, score)
        return game, nodes

    def test_redo_finds_first_move_mistake(self, katrain):
        game, (n1, n2, n3) = self._game_with_mistakes(katrain)
        assert n1.points_lost == pytest.approx(5.0)
        assert n2.points_lost == pytest.approx(1.0)
        assert n3.points_lost == pytest.approx(0.5)
        game.set_current_node(game.root)
        game.redo(9999, stop_on_mistake=1.0)
        assert game.current_node is game.root
        assert game.last_mistake_node is n1

    def test_redo_skips_last_found_mistake(self, katrain):
        game, (n1, n2, n3) = self._game_with_mistakes(katrain)
        game.set_current_node(game.root)
        game.redo(9999, stop_on_mistake=1.0)
        game.redo(9999, stop_on_mistake=1.0)
        assert game.current_node is n1
        assert game.last_mistake_node is n2

    def test_undo_records_last_mistake(self, katrain):
        game, (n1, n2, n3) = self._game_with_mistakes(katrain)
        game.set_current_node(n3)
        game.undo(9999, stop_on_mistake=1.0)
        assert game.current_node is n1
        assert game.last_mistake_node is n2


class TestStrategyGeometry:
    def _strategy(self, katrain, stones):
        strategy = object.__new__(SettleStonesStrategy)
        strategy.game = SimpleNamespace(stones=stones, board_size=(BOARD_SIZE, BOARD_SIZE), katrain=katrain)
        strategy.cn = SimpleNamespace(player="B", next_player="W")
        strategy.strategy_name = "test"
        return strategy

    def test_is_attachment_is_symmetric(self, katrain):
        opponent_stone = Move.from_gtp("E5", player="B")
        move = Move.from_gtp("E6", player="W")
        for own_gtp in ["D6", "F6", "D5", "F5", "E7", "E4"]:
            strategy = self._strategy(katrain, [opponent_stone, Move.from_gtp(own_gtp, player="W")])
            assert not strategy.is_attachment(move), f"own stone at {own_gtp} should prevent attachment"
        strategy = self._strategy(katrain, [opponent_stone])
        assert strategy.is_attachment(move)

    def test_settle_stones_ownership_index(self, katrain):
        ownership = [0.1] * SQUARES
        ownership[58] = 0.7  # var_to_grid maps array[58] to grid[y=2][x=4], i.e. stone at E3 -> coords (4, 2)
        strategy = self._strategy(katrain, [Move.from_gtp("E3", player="B")])
        assert strategy.settledness({"ownership": ownership}, 1, "B") == pytest.approx(0.7)


class TestReanalysisScope:
    def test_reanalyze_incomplete_nodes_preserves_completed(self, katrain):
        engine = MockEngine()
        game, (n1, n2) = played_line(katrain, engine, ["C3", "G7"])
        mark_complete(n1, 2.0)
        n2.analysis["root"] = {"scoreLead": 0.5}
        n2.set_analysis_error({"error": "engine died"})
        engine.requested.clear()
        game.reanalyze_incomplete_nodes(analyze_fast=True)
        assert set(engine.requested) == {game.root, n2}
        assert n1.analysis_complete
        assert n1.analysis["root"]["scoreLead"] == 2.0
        assert n2.analysis["root"] is None
        assert not n2.analysis_failed

    def test_end_insert_mode_only_analyzes_copied_nodes(self, katrain):
        engine = MockEngine()
        game, (n1, n2, n3) = played_line(katrain, engine, ["C3", "G7", "E5"])
        for node, score in zip((n1, n2, n3), (2.0, 1.5, 1.0)):
            mark_complete(node, score)
        mark_complete(game.root, 3.0)
        game.set_current_node(game.root)
        game.set_insert_mode(True)
        inserted1 = game.play(Move.from_gtp("A1", player="B"))
        inserted2 = game.play(Move.from_gtp("G1", player="W"))
        mark_complete(inserted1, 3.5)
        mark_complete(inserted2, 3.0)
        engine.requested.clear()
        game.set_insert_mode(False)
        assert n1.analysis_complete and n1.analysis["root"]["scoreLead"] == 2.0
        assert n2.analysis_complete and n3.analysis_complete
        assert inserted1.analysis_complete and inserted2.analysis_complete
        assert game.root.analysis_complete
        copied = [n for n in engine.requested if n not in (game.root, n1, n2, n3, inserted1, inserted2)]
        assert len(copied) == 3
        assert all(n.depth in (3, 4, 5) for n in copied)
        assert n1 not in engine.requested
        assert n2 not in engine.requested
        assert n3 not in engine.requested


class TestMoveRangeAnalysis:
    def test_analyze_game_reversed_move_range(self, katrain):
        engine = MockEngine()
        game, nodes = played_line(katrain, engine, ["A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8"])
        engine.requested.clear()
        game.analyze_extra("game", visits=25, move_range=(8, 3))
        assert set(engine.requested) == set(nodes[3:8])
        for node in engine.requested:
            assert 3 <= node.depth - 1 <= 8
