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
from katrain.core.engine import BaseEngine, KataGoEngine
from katrain.core.game import BaseGame, Game, IllegalMoveException, Move
from katrain.core.game_node import GameNode


class MockKaTrain(KaTrainBase):
    pass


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
        self.write_queue = queue.Queue()
        self.thread_lock = threading.RLock()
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
        engine.queries["QUERY:1"] = (None, None, 0.0, None, None)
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
        engine.queries["QUERY:1"] = (None, None, 0.0, None, None)
        queries = engine.queries
        engine.start = lambda: None
        engine.restart()
        assert engine.queries is queries and not engine.queries

    def test_terminate_queries_is_reentrant(self, katrain):
        engine = StubEngine(katrain)
        node = object()
        engine.queries["QUERY:1"] = (None, None, 0.0, None, node)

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
        engine.queries["QUERY:1"] = (None, None, 0.0, None, None)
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
        engine.queries["QUERY:1"] = (lambda *a: results.append(a), errors.append, 0.0, None, None)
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
        engine.queries["QUERY:1"] = (None, errors.append, 0.0, None, None)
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
        engine.queries["QUERY:1"] = (None, errors.append, 0.0, None, None)
        engine.terminate_query("QUERY:1", notify_error=True)
        assert errors == [{"error": "terminated"}]
        assert "QUERY:1" not in engine.queries

    def test_terminate_queries_notify_respects_node_filter(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        node_a, node_b = object(), object()
        engine.queries["QUERY:1"] = (None, errors.append, 0.0, None, node_a)
        engine.queries["QUERY:2"] = (None, errors.append, 0.0, None, node_b)
        engine.terminate_queries(only_for_node=node_a, notify_error=True)
        assert len(errors) == 1 and "QUERY:2" in engine.queries

    def test_terminate_queries_without_notify_stays_silent(self, katrain):
        engine = StubEngine(katrain)
        errors = []
        engine.queries["QUERY:1"] = (None, errors.append, 0.0, None, None)
        engine.terminate_queries()  # e.g. on_new_game: generation bumps handle the waiters
        assert errors == []
        assert not engine.queries

    def test_dead_engine_fails_outstanding_queries_once(self, katrain):
        engine = StubEngine(katrain)
        errors_a, errors_b = [], []
        engine.queries["QUERY:1"] = (None, errors_a.append, 0.0, None, None)
        engine.queries["QUERY:2"] = (None, errors_b.append, 0.0, None, None)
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
