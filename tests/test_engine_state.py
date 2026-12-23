"""Regression tests for engine error handling and shared-state locking."""

import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from katrain.core.ai import (
    STRATEGY_REGISTRY,
    AIStrategy,
    AnalysisDiscardedException,
    AnalysisTimeoutException,
    EngineDiedException,
    generate_ai_move,
)
from katrain.core.base_katrain import KaTrainBase
from katrain.core.constants import PRIORITY_GAME_ANALYSIS
from katrain.core.engine import BaseEngine, KataGoEngine, _QueryRegistration
from katrain.core.game import BaseGame, Game, IllegalMoveException, Move
from katrain.core.game_node import GameNode


class MockKaTrain(KaTrainBase):
    pass


def single_registration(callback=None, error_callback=None, node=None, turn=0):
    """The registry entry a plain single-position query gets."""
    return _QueryRegistration.for_query(callback, error_callback, 0.0, None, node, [turn])


class MockEngine:
    def request_analysis(self, *args, **kwargs):
        pass


def wait_until(pred, timeout=5.0, interval=0.02):
    end = time.time() + timeout
    while time.time() < end and not pred():
        time.sleep(interval)
    return pred()


class FakeStdout:
    def __init__(self, lines=()):
        self.lines = list(lines)

    def readline(self):
        return self.lines.pop(0) if self.lines else b""


class FakeProcess:
    """A katago process stand-in: poll() returns exit_code (None = alive)."""

    def __init__(self, lines=(), exit_code=None):
        self.stdout = FakeStdout(lines)
        self.exit_code = exit_code

    def poll(self):
        return self.exit_code

    def terminate(self):
        pass


class StubEngine(KataGoEngine):
    """A KataGoEngine with the bookkeeping set up but no subprocess."""

    def __init__(self, katrain):
        BaseEngine.__init__(self, katrain, {})
        self.allow_recovery = False
        self.queries = {}
        self.ponder_query = None
        self.query_counter = 0
        self.katago_process = FakeProcess()
        self.base_priority = 0
        self.query_generation = 0
        self.override_settings = {}
        self.write_queue = queue.Queue()
        self.thread_lock = threading.RLock()
        self.result_signal = threading.Condition()
        self.analysis_thread = self.stderr_thread = self.write_stdin_thread = None


@pytest.fixture
def katrain():
    return MockKaTrain(force_package_config=True, debug_level=0)


class TestEngineErrors:
    def test_base_on_error_accepts_shared_call_signature(self, katrain):
        engine = BaseEngine(katrain, {})
        engine.on_error("some message", "SOME-CODE")

    def test_missing_exe_reports_error_and_returns_none(self, katrain):
        engine = BaseEngine(katrain, {})
        errors = []
        engine.on_error = lambda message, code=None, allow_popup=True: errors.append((message, code))
        assert engine.get_engine_path("/nonexistent/dir/katago-does-not-exist") is None
        assert errors and errors[0][1] == "KATAGO-EXE"

    def test_bundled_macos_exe_used_on_apple_silicon(self, katrain, monkeypatch, tmp_path):
        bundled = tmp_path / "katago-osx"
        bundled.write_bytes(b"")

        import katrain.core.engine as engine_module

        monkeypatch.setattr(engine_module, "kivy_platform", "macosx")
        monkeypatch.setattr(engine_module, "find_package_resource", lambda path: str(bundled))

        engine = BaseEngine(katrain, {})
        assert engine.get_engine_path("") == str(bundled)


class TestEngineSharedState:
    def test_on_new_game_clears_queries_in_place(self, katrain):
        engine = StubEngine(katrain)
        engine.queries["QUERY:1"] = single_registration()
        queries, write_queue = engine.queries, engine.write_queue
        engine.write_queue.put(({"id": "PENDING"}, None, None, None, None, engine.query_generation))

        engine.on_new_game()

        assert engine.queries is queries
        assert engine.write_queue is write_queue
        assert not engine.queries
        queued = []
        while not engine.write_queue.empty():
            queued.append(engine.write_queue.get_nowait()[0])
        assert [{"action": "terminate", "terminateId": "QUERY:1"}] == queued

    def test_restart_clears_queries_in_place(self, katrain):
        engine = StubEngine(katrain)
        engine.queries["QUERY:1"] = single_registration()
        queries = engine.queries
        engine.start = lambda: None
        engine.restart()
        assert engine.queries is queries and not engine.queries

    def test_terminate_queries_is_reentrant(self, katrain):
        engine = StubEngine(katrain)
        node = object()
        engine.queries["QUERY:1"] = single_registration(None, None, node)

        done = threading.Event()
        threading.Thread(target=lambda: (engine.terminate_queries(), done.set()), daemon=True).start()
        assert done.wait(timeout=5), "terminate_queries deadlocked"
        assert "QUERY:1" not in engine.queries

    def test_stop_pondering_is_reentrant_under_lock(self, katrain):
        engine = StubEngine(katrain)
        engine.ponder_query = {"id": "QUERY:7"}

        done = threading.Event()

        def call_under_lock():
            with engine.thread_lock:
                engine.stop_pondering()
            done.set()

        threading.Thread(target=call_under_lock, daemon=True).start()
        assert done.wait(timeout=5), "stop_pondering deadlocked"
        assert engine.ponder_query is None

    def test_is_idle_and_queries_remaining(self, katrain):
        engine = StubEngine(katrain)
        assert engine.is_idle() and engine.queries_remaining() == 0
        engine.queries["QUERY:1"] = single_registration()
        assert not engine.is_idle() and engine.queries_remaining() == 1


class TestGameLocking:
    def test_play_is_reentrant_on_illegal_move(self, katrain):
        game = Game(katrain, MockEngine(), move_tree=GameNode(properties={"SZ": 19}))
        game.play(Move.from_gtp("D4", player="B"))
        with pytest.raises(IllegalMoveException):
            game.play(Move.from_gtp("D4", player="W"))
        assert 1 == len(game.stones)
        assert 1 == game.current_node.depth

    def test_concurrent_play_and_navigation_keeps_board_consistent(self, katrain):
        game = Game(katrain, MockEngine(), move_tree=GameNode(properties={"SZ": 19}))
        coords = [f"{c}{r}" for c in "ABCDEFGH" for r in range(1, 9)]
        errors = []

        def play_moves():
            try:
                for i, gtp in enumerate(coords):
                    game.play(Move.from_gtp(gtp, player="BW"[i % 2]))
            except Exception as e:
                errors.append(e)

        def navigate():
            try:
                for _ in range(200):
                    game.set_current_node(game.current_node)
                    len(game.stones)
                    game.prisoner_count
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=play_moves), threading.Thread(target=navigate)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads), "board operations deadlocked"
        assert not errors, errors
        expected = BaseGame(katrain, move_tree=game.root)
        expected.set_current_node(game.current_node)
        assert set(expected.stones) == set(game.stones)


class FakeNode:
    """Just the bits of GameNode that the AI wait loops read."""

    def __init__(self):
        self.analysis_complete = False
        self.analysis_failed = False
        self.player = "B"
        self.next_player = "W"


class FakeGame:
    def __init__(self, katrain, engine, node):
        self.katrain = katrain
        self.engines = {"B": engine, "W": engine}
        self.current_node = node


class WaitingStrategy(AIStrategy):
    def generate_move(self):
        self.wait_for_analysis()
        return Move.from_gtp("D4", player="B"), "analysis arrived"


class TestDiscardedAnalysis:
    """A discarded query never calls back, so waiting on one has to end by itself."""

    def strategy(self, katrain):
        engine = StubEngine(katrain)
        return engine, WaitingStrategy(FakeGame(katrain, engine, FakeNode()), {})

    def test_wait_for_analysis_aborts_after_new_game(self, katrain):
        engine, strategy = self.strategy(katrain)
        engine.on_new_game()  # bumps query_generation, discarding outstanding work
        with pytest.raises(AnalysisDiscardedException):
            strategy.wait_for_analysis()

    def test_wait_for_analysis_aborts_after_restart(self, katrain):
        engine, strategy = self.strategy(katrain)
        engine.start = lambda: None
        engine.restart()
        with pytest.raises(AnalysisDiscardedException):
            strategy.wait_for_analysis()

    def test_wait_for_analysis_does_not_abort_while_the_query_still_stands(self, katrain):
        _engine, strategy = self.strategy(katrain)
        node = strategy.cn

        def complete_analysis():
            time.sleep(0.05)
            node.analysis_complete = True

        threading.Thread(target=complete_analysis, daemon=True).start()
        done = threading.Event()
        threading.Thread(target=lambda: (strategy.wait_for_analysis(), done.set()), daemon=True).start()
        assert done.wait(timeout=5), "wait_for_analysis did not return once the analysis completed"

    def test_generate_ai_move_gives_up_instead_of_raising(self, katrain, monkeypatch):
        """The discard lands while the move is being generated -- the interleaving that used to wedge."""
        engine, strategy = self.strategy(katrain)
        monkeypatch.setitem(STRATEGY_REGISTRY, "test:waiting", WaitingStrategy)

        result = []
        done = threading.Event()
        threading.Thread(
            target=lambda: (result.append(generate_ai_move(strategy.game, "test:waiting", {})), done.set()),
            daemon=True,
        ).start()
        time.sleep(0.05)  # let it reach the wait loop
        engine.on_new_game()

        assert done.wait(timeout=5), "generate_ai_move kept waiting for analysis that was discarded"
        assert [(None, None)] == result


class TestAnalysisErrorCallbacks:
    """Every way a query can end without results must inform its waiter, or they wait forever."""

    def test_no_results_informs_error_callback(self, katrain):
        engine = StubEngine(katrain)
        errors, results = [], []
        engine.queries["QUERY:1"] = single_registration(lambda *a: results.append(a), errors.append)
        engine.katago_process = FakeProcess(
            [json.dumps({"id": "QUERY:1", "noResults": True, "isDuringSearch": False}).encode()]
        )
        read_thread = threading.Thread(target=engine._analysis_read_thread, daemon=True)
        read_thread.start()
        try:
            assert wait_until(lambda: errors and "QUERY:1" not in engine.queries), (
                "a final noResults response never reached the error callback"
            )
            assert errors[0]["error"] == "noResults"
            assert not results
        finally:
            engine.katago_process = None  # let the read thread exit
            read_thread.join(timeout=5)

    def test_error_response_informs_error_callback(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = single_registration(None, errors.append)
        engine.katago_process = FakeProcess([json.dumps({"id": "QUERY:1", "error": "Illegal move"}).encode()])
        read_thread = threading.Thread(target=engine._analysis_read_thread, daemon=True)
        read_thread.start()
        try:
            assert wait_until(lambda: errors and "QUERY:1" not in engine.queries)
            assert errors[0]["error"] == "Illegal move"
        finally:
            engine.katago_process = None
            read_thread.join(timeout=5)

    def test_terminate_query_with_notify_calls_error_callback(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = single_registration(None, errors.append)
        engine.terminate_query("QUERY:1", notify_error=True)
        assert errors == [{"error": "terminated"}]
        assert "QUERY:1" not in engine.queries

    def test_terminate_queries_notify_respects_node_filter(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        node_a, node_b = object(), object()
        engine.queries["QUERY:1"] = single_registration(None, errors.append, node_a)
        engine.queries["QUERY:2"] = single_registration(None, errors.append, node_b)
        engine.terminate_queries(only_for_node=node_a, notify_error=True)
        assert len(errors) == 1 and "QUERY:2" in engine.queries

    def test_terminate_queries_without_notify_stays_silent(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = single_registration(None, errors.append)
        engine.terminate_queries()  # e.g. on_new_game: generation bumps handle the waiters
        assert errors == []
        assert not engine.queries

    def test_dead_engine_fails_outstanding_queries_once(self, katrain):
        engine = StubEngine(katrain)
        errors_a, errors_b = [], []
        engine.queries["QUERY:1"] = single_registration(None, errors_a.append)
        engine.queries["QUERY:2"] = single_registration(None, errors_b.append)
        engine.katago_process = FakeProcess(exit_code=1)  # deliberate exit, no popup path
        assert engine.check_alive(exception_if_dead=True) is False
        assert len(errors_a) == 1 and len(errors_b) == 1
        assert "error" in errors_a[0] and "error" in errors_b[0]
        assert not engine.queries
        engine.check_alive(exception_if_dead=True)  # idempotent: nothing left to fail
        assert len(errors_a) == 1 and len(errors_b) == 1

    def test_ae_position_informs_error_callback(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        ae_node = SimpleNamespace(nodes_from_root=[SimpleNamespace(moves=[], placements=[], clear_placements=["AE"])])
        engine.request_analysis(ae_node, callback=lambda *a: None, error_callback=errors.append)
        assert errors and "AE commands" in errors[0]["error"]

    def test_ae_position_without_error_callback_does_not_raise(self, katrain):
        engine = StubEngine(katrain)
        ae_node = SimpleNamespace(nodes_from_root=[SimpleNamespace(moves=[], placements=[], clear_placements=["AE"])])
        engine.request_analysis(ae_node, callback=lambda *a: None, error_callback=None)


class TestFailedAnalysisState:
    def test_set_analysis_error_marks_node_failed(self, katrain):
        node = GameNode(properties={"SZ": 19})
        assert not node.analysis_failed
        node.set_analysis_error({"error": "boom"})
        assert node.analysis_failed
        assert node.analysis["error"] == "boom"
        assert not node.analysis_complete
        node.clear_analysis()
        assert not node.analysis_failed

    def test_set_analysis_error_accepts_plain_strings(self, katrain):
        node = GameNode(properties={"SZ": 19})
        node.set_analysis_error("terminated")
        assert node.analysis_failed and node.analysis["error"] == "terminated"

    def test_analyze_resets_failed_state(self, katrain):
        root = GameNode(properties={"SZ": 19})
        node = GameNode(parent=root, move=Move.from_gtp("D4", player="B"))
        node.set_analysis_error({"error": "engine died"})
        assert node.analysis_failed
        node.analyze(MockEngine())
        assert not node.analysis_failed

    def test_analyze_registers_error_callback_for_normal_queries_only(self, katrain):
        root = GameNode(properties={"SZ": 19})
        node = GameNode(parent=root, move=Move.from_gtp("D4", player="B"))
        engine = MockEngine()
        engine.request_analysis = lambda n, **kw: setattr(n, "_last_error_cb", kw.get("error_callback"))
        node.analyze(engine)
        assert node._last_error_cb is not None
        # auxiliary queries (sweep probes, alternatives, ROI) must keep the legacy silent behavior
        node.analyze(engine, refine_move=Move.from_gtp("E5", player="W"))
        assert node._last_error_cb is None
        node.analyze(engine, find_alternatives="alternative")
        assert node._last_error_cb is None
        node.analyze(engine, region_of_interest=[0, 5, 0, 5])
        assert node._last_error_cb is None


class TestWaitLoopHardening:
    """The AI wait loops must end on failure, engine death, and timeout -- not only on success."""

    def test_wait_for_analysis_returns_when_node_analysis_failed(self, katrain):
        _engine, strategy = TestDiscardedAnalysis.strategy(self, katrain)
        strategy.cn.analysis_failed = True
        done = threading.Event()
        threading.Thread(target=lambda: (strategy.wait_for_analysis(), done.set()), daemon=True).start()
        assert done.wait(timeout=5), "wait_for_analysis did not return on a terminally failed analysis"

    def test_wait_for_analysis_raises_engine_died_exception(self, katrain):
        engine, strategy = TestDiscardedAnalysis.strategy(self, katrain)
        engine.katago_process = FakeProcess(exit_code=1)
        with pytest.raises(EngineDiedException):
            strategy.wait_for_analysis()
        # and the exception is handled like a discard by the move generator
        assert issubclass(EngineDiedException, AnalysisDiscardedException)

    def test_spin_until_times_out(self, katrain):
        engine, strategy = TestDiscardedAnalysis.strategy(self, katrain)
        with pytest.raises(AnalysisTimeoutException):
            strategy._spin_until(engine, "B", lambda: False, timeout=0.05)

    def test_generate_ai_move_reports_engine_death(self, katrain, monkeypatch):
        class DyingStrategy(AIStrategy):
            def generate_move(self):
                raise EngineDiedException("engine died mid-move")

        engine = StubEngine(katrain)
        strategy = DyingStrategy(FakeGame(katrain, engine, FakeNode()), {})
        monkeypatch.setitem(STRATEGY_REGISTRY, "test:dying", DyingStrategy)
        assert (None, None) == generate_ai_move(strategy.game, "test:dying", {})


def make_line(move_gtps):
    """root -> one node per move, alternating players like a real game."""
    root = GameNode(properties={"SZ": 19})
    nodes = []
    parent = root
    for i, gtp in enumerate(move_gtps):
        node = GameNode(parent=parent, move=Move.from_gtp(gtp, player="BW"[i % 2]))
        parent = node
        nodes.append(node)
    return root, nodes


class TestBatchQueries:
    """Multi-turn (analyzeTurns) queries: routing, cancellation and construction."""

    def read_responses(self, engine, lines):
        engine.katago_process = FakeProcess([line.encode() for line in lines])
        read_thread = threading.Thread(target=engine._analysis_read_thread, daemon=True)
        read_thread.start()
        return read_thread

    def test_batch_finals_pop_turn_by_turn(self, katrain):
        engine = StubEngine(katrain)
        results = []
        node_a, node_b = object(), object()

        def collect(*a):
            results.append(a)

        engine.queries["QUERY:1"] = _QueryRegistration.for_turns(
            {
                1: [(collect, None, 0.0, None, node_a)],
                2: [(collect, None, 0.0, None, node_b)],
            }
        )
        final1 = json.dumps({"id": "QUERY:1", "turnNumber": 1, "isDuringSearch": False, "rootInfo": {"visits": 1}})
        partial2 = json.dumps({"id": "QUERY:1", "turnNumber": 2, "isDuringSearch": True, "rootInfo": {"visits": 1}})
        final2 = json.dumps({"id": "QUERY:1", "turnNumber": 2, "isDuringSearch": False, "rootInfo": {"visits": 5}})
        read_thread = self.read_responses(engine, [final1, partial2, final2])
        try:
            assert wait_until(lambda: "QUERY:1" not in engine.queries), "query not finished after all turns"
            assert len(results) == 3  # turn 1 final, turn 2 partial, turn 2 final
            assert registration_turns(engine, "QUERY:1") == set()  # popped entirely
        finally:
            engine.katago_process = None
            read_thread.join(timeout=5)

    def test_batch_turn_stays_until_final(self, katrain):
        engine = StubEngine(katrain)
        results = []

        def collect(*a):
            results.append(a)

        engine.queries["QUERY:1"] = _QueryRegistration.for_turns(
            {1: [(collect, None, 0.0, None, None)], 2: [(collect, None, 0.0, None, None)]}
        )
        partial1 = json.dumps({"id": "QUERY:1", "turnNumber": 1, "isDuringSearch": True, "rootInfo": {"visits": 1}})
        read_thread = self.read_responses(engine, [partial1])
        try:
            assert wait_until(lambda: len(results) == 1)
            assert "QUERY:1" in engine.queries, "partial result must not end the query"
            assert registration_turns(engine, "QUERY:1") == {1, 2}
        finally:
            engine.katago_process = None
            read_thread.join(timeout=5)

    def test_batch_unknown_turn_discarded_without_callback(self, katrain):
        engine = StubEngine(katrain)
        results = []

        def collect(*a):
            results.append(a)

        engine.queries["QUERY:1"] = _QueryRegistration.for_turns({1: [(collect, None, 0.0, None, None)]})
        late = json.dumps({"id": "QUERY:1", "turnNumber": 7, "isDuringSearch": False, "rootInfo": {"visits": 1}})
        read_thread = self.read_responses(engine, [late])
        try:
            time.sleep(0.3)
            assert results == [], "a response for an unknown turn must be dropped"
            assert registration_turns(engine, "QUERY:1") == {1}
        finally:
            engine.katago_process = None
            read_thread.join(timeout=5)

    def test_batch_query_error_fails_all_turns(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = _QueryRegistration.for_turns(
            {1: [(None, errors.append, 0.0, None, None)], 2: [(None, errors.append, 0.0, None, None)]}
        )
        read_thread = self.read_responses(engine, [json.dumps({"id": "QUERY:1", "error": "Bad komi"})])
        try:
            assert wait_until(lambda: "QUERY:1" not in engine.queries)
            assert [e["error"] for e in errors] == ["Bad komi", "Bad komi"]
        finally:
            engine.katago_process = None
            read_thread.join(timeout=5)

    def test_terminate_query_with_turn_numbers(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = _QueryRegistration.for_turns(
            {1: [(None, errors.append, 0.0, None, None)], 2: [(None, errors.append, 0.0, None, None)]}
        )
        engine.terminate_query("QUERY:1", turn_numbers=[1], notify_error=True)
        assert len(errors) == 1, "only the cancelled turn's callback must fire"
        assert "QUERY:1" in engine.queries, "query must survive while another turn is outstanding"
        assert registration_turns(engine, "QUERY:1") == {2}
        action = engine.write_queue.get_nowait()[0]
        assert action["action"] == "terminate" and action["terminateId"] == "QUERY:1"
        assert action["turnNumbers"] == [1]

    def test_terminate_queries_node_filter_cancels_batch_turns(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        node_a, node_b = object(), object()
        engine.queries["QUERY:1"] = _QueryRegistration.for_turns(
            {1: [(None, errors.append, 0.0, None, node_a)], 2: [(None, errors.append, 0.0, None, node_b)]}
        )
        engine.terminate_queries(only_for_node=node_a, notify_error=True)
        assert len(errors) == 1
        assert registration_turns(engine, "QUERY:1") == {2}, "node b's turn must keep running"
        # and when every remaining turn belongs to the node, the whole query goes
        engine.terminate_queries(only_for_node=node_b, notify_error=True)
        assert len(errors) == 2 and "QUERY:1" not in engine.queries

    def test_request_batch_analysis_builds_query(self, katrain):
        engine = StubEngine(katrain)
        engine.config.update({"max_visits": 50, "fast_visits": 10, "wide_root_noise": 0.0, "max_time": 5})
        engine.config["_enable_ownership"] = True
        root, nodes = make_line(["D4", "Q16", "D16"])
        callbacks = {n: (lambda *a: None, lambda *a: None) for n in nodes}
        engine.request_batch_analysis(nodes[-1].nodes_from_root, nodes, callbacks, priority=-100)
        query, cb, ecb, next_move, node, generation, turn_regs = engine.write_queue.get_nowait()
        assert query["analyzeTurns"] == [1, 2, 3]
        assert query["priorities"] == [-100] * 3
        assert len(query["moves"]) == 3 and len(query["initialStones"]) == 0
        assert query["includeOwnership"] is True
        assert query["includeMovesOwnership"] is False, "batch analysis must not ask for per-move ownership"
        assert set(turn_regs) == {1, 2, 3}
        assert all(n.analysis_visits_requested == 50 for n in nodes)

    def test_request_batch_analysis_falls_back_for_ae(self, katrain):
        engine = StubEngine(katrain)
        engine.config.update(
            {"max_visits": 50, "wide_root_noise": 0.0, "max_time": 5, "_enable_ownership": False}
        )
        root, nodes = make_line(["D4", "Q16", "D16"])
        nodes[1].add_list_property("AE", ["cc"])  # mid-tree stone removal
        callbacks = {n: (lambda *a: None, None) for n in nodes}
        engine.request_batch_analysis(nodes[-1].nodes_from_root, nodes, callbacks)
        # per-node fallback: only the node whose path is clean sends a query;
        # the nodes with AE in their path error out without one.
        assert engine.write_queue.qsize() == 1
        query = engine.write_queue.get_nowait()[0]
        assert len(query["analyzeTurns"]) == 1 and len(query["moves"]) == 1

    def test_request_batch_analysis_fanout_shares_turn(self, katrain):
        """A node without moves on the line sits on the same position as its parent: same turn."""
        engine = StubEngine(katrain)
        engine.config.update(
            {"max_visits": 50, "wide_root_noise": 0.0, "max_time": 5, "_enable_ownership": False}
        )
        root, nodes = make_line(["D4"])
        comment_node = GameNode(parent=nodes[0])  # no move: same position as nodes[0]
        nodes.append(GameNode(parent=comment_node, move=Move.from_gtp("Q16", player="W")))
        analysis_nodes = [nodes[0], comment_node, nodes[1]]
        callbacks = {n: (lambda *a: None, lambda *a: None) for n in analysis_nodes}
        engine.request_batch_analysis(nodes[1].nodes_from_root, analysis_nodes, callbacks)
        _query, _cb, _ecb, _nm, _node, _gen, turn_regs = engine.write_queue.get_nowait()
        assert sorted(turn_regs) == [1, 2]
        assert [r[4] for r in turn_regs[1]] == [nodes[0], comment_node]


def registration_turns(engine, query_id):
    registration = engine.queries.get(query_id)
    return set(registration.turns) if registration else set()


class TestGameBatching:
    """Game-side grouping of nodes into multi-turn lines."""

    def test_cover_lines_single_line(self):
        _root, nodes = make_line(["D4", "Q16", "D16", "R4"])
        lines = Game._cover_lines(nodes)
        assert len(lines) == 1
        path, covered = lines[0]
        assert covered == nodes
        assert path[-1] is nodes[-1] and path[0] is _root

    def test_cover_lines_split_on_branch(self):
        root, nodes = make_line(["D4", "Q16"])
        branch = GameNode(parent=nodes[0], move=Move.from_gtp("D16", player="W"))
        branch_leaf = GameNode(parent=branch, move=Move.from_gtp("R4", player="B"))
        lines = Game._cover_lines(nodes + [branch, branch_leaf])
        assert len(lines) == 2
        all_covered = [n for _path, covered in lines for n in covered]
        assert set(map(id, all_covered)) == set(map(id, nodes + [branch, branch_leaf]))
        for path, covered in lines:
            path_ids = {id(n) for n in path}
            assert all(id(n) in path_ids for n in covered)

    def test_analyze_all_nodes_batches_into_one_query(self, katrain):
        class RecordingEngine:
            config = {"disable_batch_analysis": False}

            def __init__(self):
                self.batch_calls = []
                self.single_calls = []

            def request_batch_analysis(self, path, covered, callbacks, **kwargs):
                self.batch_calls.append((path, covered, callbacks, kwargs))

            def request_analysis(self, node, **kwargs):
                self.single_calls.append((node, kwargs))

        engine = RecordingEngine()
        game = Game(katrain, engine)
        assert wait_until(lambda: len(engine.single_calls) == 1), "initial analysis of the root"
        for gtp in ["D4", "Q16", "D16", "R4", "C3"]:
            game.play(Move.from_gtp(gtp, player="BW"[game.current_node.depth % 2]), analyze=False)
        game.analyze_all_nodes(even_if_present=True)
        assert len(engine.batch_calls) == 1, "a single main line should be a single query"
        path, covered, _callbacks, kwargs = engine.batch_calls[0]
        assert covered == game.root.nodes_in_tree
        assert path[-1] is game.current_node
        assert kwargs["priority"] == PRIORITY_GAME_ANALYSIS
        assert len(engine.single_calls) == 1  # only the initial root analysis

    def test_batch_disabled_falls_back_to_single_queries(self, katrain):
        class SingleOnlyEngine:
            config = {"disable_batch_analysis": True}

            def __init__(self):
                self.single_calls = []
                self.batch_calls = []

            def request_batch_analysis(self, path, covered, callbacks, **kwargs):
                self.batch_calls.append(covered)

            def request_analysis(self, node, **kwargs):
                self.single_calls.append(node)

        engine = SingleOnlyEngine()
        game = Game(katrain, engine)
        assert wait_until(lambda: len(engine.single_calls) == 1), "initial analysis of the root"
        for gtp in ["D4", "Q16", "D16", "R4", "C3"]:
            game.play(Move.from_gtp(gtp, player="BW"[game.current_node.depth % 2]), analyze=False)
        game.analyze_all_nodes(even_if_present=True)
        assert engine.batch_calls == []
        assert len(engine.single_calls) == 7, "root init + one query per node"

    def test_short_line_uses_per_node_queries(self, katrain):
        class RecordingEngine:
            config = {"disable_batch_analysis": False}

            def __init__(self):
                self.batch_calls = []
                self.single_calls = []

            def request_batch_analysis(self, path, covered, callbacks, **kwargs):
                self.batch_calls.append(covered)

            def request_analysis(self, node, **kwargs):
                self.single_calls.append(node)

        engine = RecordingEngine()
        game = Game(katrain, engine)
        assert wait_until(lambda: len(engine.single_calls) == 1), "initial analysis of the root"
        game.play(Move.from_gtp("D4", player="B"), analyze=False)
        game.analyze_all_nodes(even_if_present=True)
        assert engine.batch_calls == []
        assert len(engine.single_calls) == 3, "root init + root and one move below the batch threshold"


class TestOwnershipGating:
    def test_needs_move_ownership_for_ownership_strategies(self, katrain):
        from katrain.core.ai import STRATEGY_REGISTRY
        from katrain.core.constants import AI_POLICY, AI_SIMPLE_OWNERSHIP, PLAYER_AI

        katrain.players_info["W"].update(PLAYER_AI, AI_SIMPLE_OWNERSHIP)
        game = Game(katrain, MockEngine())
        assert game._needs_move_ownership("W") is True
        assert game._needs_move_ownership("B") is False
        katrain.players_info["W"].update(PLAYER_AI, AI_POLICY)
        assert game._needs_move_ownership("W") is False
        assert STRATEGY_REGISTRY[AI_SIMPLE_OWNERSHIP].NEEDS_MOVE_OWNERSHIP is True
        assert not getattr(STRATEGY_REGISTRY[AI_POLICY], "NEEDS_MOVE_OWNERSHIP", False)
