import copy
import json
import os
import queue
import subprocess
import threading
import time
import traceback
from typing import Callable, Dict, List, Optional

from kivy.utils import platform as kivy_platform
from pysgf import Move

from katrain.core.constants import (
    BATCH_REPORT_DT,
    DATA_FOLDER,
    KATAGO_EXCEPTION,
    OUTPUT_DEBUG,
    OUTPUT_ERROR,
    OUTPUT_EXTRA_DEBUG,
    OUTPUT_KATAGO_STDERR,
    PONDERING_MAX_VISITS,
    PONDERING_REPORT_DT,
)
from katrain.core.game_node import GameNode
from katrain.core.lang import i18n
from katrain.core.utils import find_package_resource, json_truncate_arrays

ENGINE_BACKENDS = ("local", "remote", "custom")


def resolve_engine_backend(config) -> str:
    """Which engine backend to use: 'local', 'remote' or 'custom'.

    Uses the explicit `engine/backend` setting when present (set by the engine
    settings tabs). Falls back to deriving it from the legacy fields so older
    configs keep working: a remote_url means remote, an altcommand means custom.
    """
    backend = (config.get("backend") or "").strip().lower()
    if backend in ENGINE_BACKENDS:
        return backend
    if (config.get("remote_url") or "").strip():
        return "remote"
    if (config.get("altcommand") or "").strip():
        return "custom"
    return "local"


class BaseEngine:  # some common elements between analysis and contribute engine
    RULESETS_ABBR = [
        ("jp", "japanese"),
        ("cn", "chinese"),
        ("ko", "korean"),
        ("aga", "aga"),
        ("tt", "tromp-taylor"),
        ("nz", "new zealand"),
        ("stone_scoring", "stone_scoring"),
    ]
    RULESETS = {fromkey: name for abbr, name in RULESETS_ABBR for fromkey in [abbr, name]}

    def __init__(self, katrain, config):
        self.katrain = katrain
        self.config = config

    @staticmethod
    def get_rules(ruleset):
        if ruleset.strip().startswith("{"):
            try:
                ruleset = json.loads(ruleset)
            except json.JSONDecodeError:
                pass
        if isinstance(ruleset, dict):
            return ruleset
        return KataGoEngine.RULESETS.get(str(ruleset).lower(), "japanese")

    def advance_showing_game(self):
        pass  # avoid transitional error

    def status(self):
        return ""  # avoid transitional error

    def get_engine_path(self, exe):
        if not exe:
            if kivy_platform == "win":
                exe = "katrain/KataGo/katago.exe"
            elif kivy_platform == "linux":
                exe = "katrain/KataGo/katago"
            else:
                exe = find_package_resource("katrain/KataGo/katago-osx")  # github actions built
                if not os.path.isfile(exe):
                    exe = "katago"  # e.g. MacOS after brewing
        if exe.startswith("katrain"):
            exe = find_package_resource(exe)
        exepath, exename = os.path.split(exe)

        if exepath and not os.path.isfile(exe):
            self.on_error(i18n._("Kata exe not found").format(exe=exe), "KATAGO-EXE")
            return None
        elif not exepath:
            paths = os.getenv("PATH", ".").split(os.pathsep) + ["/opt/homebrew/bin/"]
            exe_with_paths = [os.path.join(path, exe) for path in paths if os.path.isfile(os.path.join(path, exe))]
            if not exe_with_paths:
                self.on_error(i18n._("Kata exe not found in path").format(exe=exe), "KATAGO-EXE")
                return None
            exe = exe_with_paths[0]
        return exe

    def on_error(self, message, code=None, allow_popup=True):
        self.katrain.log(message, OUTPUT_ERROR)


class _QueryRegistration:
    """Bookkeeping for one outstanding query, which may cover several analysis turns.

    Each turn maps to a list of registrations so multiple nodes can share a turn
    (e.g. a node without moves sits on the same position as its parent). Every
    registration is the classic ``(callback, error_callback, start_time,
    next_move, node)`` tuple.
    """

    __slots__ = ("turns", "single")

    def __init__(self, turns, single_turn=None):
        # turns: {turn_number: [(callback, error_callback, start_time, next_move, node), ...]}
        self.turns = turns
        self.single = single_turn  # turn to use when a response carries no turnNumber

    @classmethod
    def for_query(cls, callback, error_callback, start_time, next_move, node, analyze_turns):
        """Build a registration for a plain single-position query."""
        turns = {t: [(callback, error_callback, start_time, next_move, node)] for t in analyze_turns}
        return cls(turns, single_turn=analyze_turns[0] if len(analyze_turns) == 1 else None)

    @classmethod
    def for_turns(cls, turn_registrations):
        """Build a registration from {turn: [(callback, error_callback, start_time, next_move, node), ...]}."""
        return cls({turn: list(regs) for turn, regs in turn_registrations.items()})

    def resolve_turn(self, turn_number):
        return turn_number if turn_number is not None else self.single

    def pop_turn(self, turn):
        return self.turns.pop(turn, [])

    def all_registrations(self):
        for regs in self.turns.values():
            yield from regs

    @property
    def done(self):
        return not self.turns

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"_QueryRegistration(turns={sorted(self.turns)})"


class KataGoEngine(BaseEngine):
    """Starts and communicates with the KataGO analysis engine"""

    PONDER_KEY = "_kt_continuous"
    ENGINE_TYPE = "local"  # passed to the recovery popup so it can tailor its advice

    def __init__(self, katrain, config):
        super().__init__(katrain, config)

        self.allow_recovery = self.config.get("allow_recovery", True)  # if false, don't give popups
        self.queries = {}  # outstanding query id -> _QueryRegistration (possibly several turns)
        self.ponder_query = None
        self.query_counter = 0
        self.katago_process = None
        self.base_priority = 0
        self.query_generation = 0
        self.override_settings = {"reportAnalysisWinratesAs": "BLACK"}  # force these settings
        self.analysis_thread = None
        self.stderr_thread = None
        self.write_stdin_thread = None
        self.shell = False
        self.write_queue = queue.Queue()
        # Signalled whenever a result/error/termination arrives or the query state is reset,
        # so waiters (AI strategies, wait_to_finish) do not need to poll.
        self.result_signal = threading.Condition()
        # Reentrant because cancellation and pondering helpers reacquire it.
        self.thread_lock = threading.RLock()
        if resolve_engine_backend(config) == "custom":
            self.command = config["altcommand"]
            self.shell = True
        else:
            model = find_package_resource(config["model"])
            cfg = find_package_resource(config["config"])
            exe = self.get_engine_path(config.get("katago", "").strip())

            if not exe:
                return

            # Pass argv directly so paths are not quoted and parsed twice.
            self.command = [exe, "analysis", "-model", model]
            humanlike_model = config.get("humanlike_model", "")
            if humanlike_model:
                human_model_path = find_package_resource(humanlike_model)
                if os.path.isfile(human_model_path):
                    self.command += ["-human-model", human_model_path]
                else:
                    self.katrain.log(f"Human model not found at {human_model_path}", OUTPUT_ERROR)
            self.command += [
                "-config",
                cfg,
                "-override-config",
                f"homeDataDir={os.path.expanduser(DATA_FOLDER)}",
            ]
        self.start()

    def on_error(self, message, code=None, allow_popup=True):
        self.katrain.log(message, OUTPUT_ERROR)
        if self.allow_recovery and allow_popup:
            self.katrain("engine_recovery_popup", message, code, self.ENGINE_TYPE)

    def start(self):
        with self.thread_lock:
            self._drain_write_queue()
            try:
                self.katrain.log(f"Starting KataGo with {self.command}", OUTPUT_DEBUG)
                startupinfo = None
                if hasattr(subprocess, "STARTUPINFO"):
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # stop command box popups on win/pyinstaller
                self.katago_process = subprocess.Popen(
                    self.command,
                    startupinfo=startupinfo,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=self.shell,
                )
            except (FileNotFoundError, PermissionError, OSError) as e:
                self.on_error(i18n._("Starting Kata failed").format(command=self.command, error=e), code="c")
                return  # don't start
            self.analysis_thread = threading.Thread(target=self._analysis_read_thread, daemon=True)
            self.stderr_thread = threading.Thread(target=self._read_stderr_thread, daemon=True)
            self.write_stdin_thread = threading.Thread(target=self._write_stdin_thread, daemon=True)
            self.analysis_thread.start()
            self.stderr_thread.start()
            self.write_stdin_thread.start()

    def _drain_write_queue(self):
        """Discard queries that the writer has not dequeued."""
        while True:
            try:
                self.write_queue.get_nowait()
            except queue.Empty:
                return

    def on_new_game(self):
        with self.thread_lock:
            self.base_priority += 1
            self.query_generation += 1
            self._drain_write_queue()
            self.terminate_queries(only_for_node=None)
            self.ponder_query = None
            self.queries.clear()
        self._signal_results()

    def terminate_queries(self, only_for_node=None, notify_error=False):
        with self.thread_lock:
            query_ids = []
            partial = {}  # query id -> turns to cancel (batched query, node owns some turns)
            if only_for_node is None:
                query_ids = list(self.queries.keys())
            else:
                # Batched queries may hold several nodes: cancel only the turns of this node
                # and whole queries that belong to it exclusively.
                for query_id, registration in self.queries.items():
                    matching = [turn for turn, regs in registration.turns.items() if any(r[4] is only_for_node for r in regs)]
                    if not matching:
                        continue
                    if registration.done or len(matching) == len(registration.turns):
                        query_ids.append(query_id)  # everything in this query is for this node
                    else:
                        partial[query_id] = matching
        for query_id in query_ids:
            self.terminate_query(query_id, notify_error=notify_error)
        for query_id, turns in partial.items():
            self.terminate_query(query_id, turn_numbers=turns, notify_error=notify_error)

    def stop_pondering(self):
        with self.thread_lock:
            pq = self.ponder_query
            self.ponder_query = None
        if pq:
            self.terminate_query(pq["id"], ignore_further_results=False)

    def terminate_query(
        self, query_id, ignore_further_results=True, notify_error=False, turn_numbers=None
    ):
        self.katrain.log(f"Terminating query {query_id} turns={turn_numbers}", OUTPUT_DEBUG)

        if query_id is not None:
            action = {"action": "terminate", "terminateId": query_id}
            if turn_numbers:
                action["turnNumbers"] = sorted(turn_numbers)
            self.send_query(action, None, None)
            if ignore_further_results:
                with self.thread_lock:
                    registration = self.queries.get(query_id)
                    if turn_numbers and registration is not None:
                        removed = [reg for turn in turn_numbers for reg in registration.pop_turn(turn)]
                        if registration.done:
                            self.queries.pop(query_id, None)
                    else:
                        registration = self.queries.pop(query_id, None)
                        removed = list(registration.all_registrations()) if registration else []
                # Notify waiters outside the lock, as the read thread does, so they do not wait forever.
                if notify_error:
                    for error_callback in {id(r[1]): r[1] for r in removed if r[1]}.values():
                        try:
                            error_callback({"error": "terminated"})
                        except Exception as e:
                            self.katrain.log(f"Error in engine callback for query {query_id}: {e}", OUTPUT_ERROR)
                            traceback.print_exc()
                self._signal_results()

    def _fail_outstanding_queries(self, reason):
        """Notify all outstanding queries that no results will ever arrive (e.g. engine death)."""
        with self.thread_lock:
            entries = list(self.queries.items())
            self.queries.clear()
        for query_id, registration in entries:
            error_callbacks = {id(r[1]): r[1] for r in registration.all_registrations() if r[1]}
            if error_callbacks:
                for error_callback in error_callbacks.values():
                    try:
                        error_callback({"error": reason})
                    except Exception as e:
                        self.katrain.log(f"Error in engine callback for query {query_id}: {e}", OUTPUT_ERROR)
                        traceback.print_exc()
            else:
                self.katrain.log(f"Query {query_id} abandoned: {reason}", OUTPUT_DEBUG)
        self._signal_results()

    def _signal_results(self):
        """Wake everything waiting for engine results (AI strategies, wait_to_finish)."""
        with self.result_signal:
            self.result_signal.notify_all()

    def restart(self):
        with self.thread_lock:
            self.query_generation += 1
            self._drain_write_queue()
            self.queries.clear()
        self._signal_results()
        self.shutdown(finish=False)
        self.start()

    def check_alive(self, os_error="", exception_if_dead=False, maybe_open_recovery=False):
        process = self.katago_process  # snapshot: another thread may clear it
        ok = process is not None and process.poll() is None
        if not ok:
            # No further results will arrive -- make sure all waiters hear about it.
            self._fail_outstanding_queries(f"engine died {os_error}".strip())
        if not ok and exception_if_dead:
            if process:
                code = process.poll()
                if code == 3221225781:
                    died_msg = i18n._("Engine missing DLL")
                else:
                    died_msg = i18n._("Engine died unexpectedly").format(error=f"{os_error} status {code}")
                if code != 1:  # deliberate exit
                    self.on_error(died_msg, code, allow_popup=maybe_open_recovery)
                with self.thread_lock:
                    if self.katago_process is process:
                        self.katago_process = None  # return from threads
            else:
                self.katrain.log(i18n._("Engine died unexpectedly").format(error=os_error), OUTPUT_DEBUG)
        return ok

    def wait_to_finish(self):
        while True:
            with self.thread_lock:
                process = self.katago_process
                if not self.queries:
                    return
            if process is None or process.poll() is not None:
                return
            with self.result_signal:
                self.result_signal.wait(timeout=0.5)

    def shutdown(self, finish=False):
        process = self.katago_process
        if finish and process:
            self.wait_to_finish()
        if process:
            with self.thread_lock:
                if self.katago_process is process:
                    self.katago_process = None
            self.katrain.log("Terminating KataGo process", OUTPUT_DEBUG)
            process.terminate()
            self.katrain.log("Terminated KataGo process", OUTPUT_DEBUG)
        if finish is not None:  # don't care if exiting app
            for t in [self.write_stdin_thread, self.analysis_thread, self.stderr_thread]:
                if t:
                    t.join()

    def is_idle(self):
        with self.thread_lock:
            return not self.queries and self.write_queue.empty()

    def queries_remaining(self):
        """Number of outstanding positions (turns), not queries: a batched query counts once per turn."""
        with self.thread_lock:
            return sum(len(registration.turns) for registration in self.queries.values()) + int(
                not self.write_queue.empty()
            )

    def _read_stderr_thread(self):
        while True:
            process = self.katago_process  # snapshot: check_alive may clear it from another thread
            if process is None:
                return
            try:
                line = process.stderr.readline()
                if line:
                    if b"Uncaught exception" in line or b"what()" in line:  # linux=what
                        msg = f"KataGo Engine Failed: {line.decode(errors='ignore')[9:].strip()}"
                        self.on_error(msg, KATAGO_EXCEPTION)
                        return
                    try:
                        self.katrain.log(line.decode(errors="ignore").strip(), OUTPUT_KATAGO_STDERR)
                    except Exception as e:
                        print("ERROR in processing KataGo stderr:", line, "Exception", e)
                elif not self.check_alive(exception_if_dead=True):
                    return
            except Exception as e:
                self.katrain.log(f"Exception in reading stderr: {e}", OUTPUT_DEBUG)
                return

    def _analysis_read_thread(self):
        while True:
            process = self.katago_process  # snapshot: check_alive may clear it from another thread
            if process is None:
                return
            try:
                line = process.stdout.readline().strip()
                if not line:
                    if not self.check_alive(exception_if_dead=True, maybe_open_recovery=True):
                        return
            except OSError as e:
                self.check_alive(os_error=str(e), exception_if_dead=True, maybe_open_recovery=True)
                return

            if b"Uncaught exception" in line:
                msg = f"KataGo Engine Failed: {line.decode(errors='ignore')}"
                self.on_error(msg, KATAGO_EXCEPTION)
                return
            if not line:
                continue
            try:
                analysis = json.loads(line)
                if "id" not in analysis:
                    self.katrain.log(f"Error without ID {analysis} received from KataGo", OUTPUT_ERROR)
                    continue
                query_id = analysis["id"]
                with self.thread_lock:
                    registration = self.queries.get(query_id)
                if registration is None:
                    if analysis.get("action") != "terminate":
                        self.katrain.log(
                            f"Query result {query_id} discarded -- recent new game or node reset?", OUTPUT_DEBUG
                        )
                    continue
                if "error" in analysis:
                    # Query-level error: no results will arrive for any turn of this query.
                    with self.thread_lock:
                        self.queries.pop(query_id, None)
                    regs = list(registration.all_registrations())
                    if any(r[1] for r in regs):
                        for callback, error_callback, start_time, next_move, node in regs:
                            if error_callback:
                                error_callback(analysis)
                    elif not (regs and any(r[3] for r in regs) and "Illegal move" in analysis["error"]):  # sweep
                        self.katrain.log(f"{analysis} received from KataGo", OUTPUT_ERROR)
                elif "warning" in analysis:
                    self.katrain.log(f"{analysis} received from KataGo", OUTPUT_DEBUG)
                elif "terminateId" in analysis:
                    self.katrain.log(f"{analysis} received from KataGo", OUTPUT_DEBUG)
                else:
                    partial_result = analysis.get("isDuringSearch", False)
                    turn = registration.resolve_turn(analysis.get("turnNumber"))
                    with self.thread_lock:
                        if turn is None or turn not in registration.turns:
                            regs = None
                        elif partial_result:
                            regs = registration.turns.get(turn)
                        else:
                            regs = registration.pop_turn(turn)
                            if registration.done:
                                self.queries.pop(query_id, None)
                    if regs is None:
                        self.katrain.log(
                            f"Query result {query_id} turn {turn} discarded -- already terminated or finished?",
                            OUTPUT_DEBUG,
                        )
                    else:
                        time_taken = time.time() - (regs[0][2] if regs else time.time())
                        results_exist = not analysis.get("noResults", False)
                        self.katrain.log(
                            f"[{time_taken:.1f}][{query_id}:{turn}][{'....' if partial_result else 'done'}] KataGo analysis received: {len(analysis.get('moveInfos', []))} candidate moves, {analysis['rootInfo']['visits'] if results_exist else 'n/a'} visits",
                            OUTPUT_DEBUG,
                        )
                        self.katrain.log(json_truncate_arrays(analysis), OUTPUT_EXTRA_DEBUG)
                        for callback, error_callback, start_time, next_move, node in regs:
                            try:
                                if results_exist:
                                    if callback:
                                        callback(analysis, partial_result)
                                elif not partial_result:
                                    # Final response without results: nothing else will arrive for this turn.
                                    if error_callback:
                                        error_callback({**analysis, "error": "noResults"})
                                    else:
                                        self.katrain.log(f"Query {query_id} turn {turn} finished with noResults", OUTPUT_ERROR)
                            except Exception as e:
                                self.katrain.log(f"Error in engine callback for query {query_id}: {e}", OUTPUT_ERROR)
                                traceback.print_exc()
                self._signal_results()
                if getattr(self.katrain, "update_state", None):  # easier mocking etc
                    self.katrain.update_state()
            except Exception as e:
                self.katrain.log(f"Unexpected exception {e} while processing KataGo output {line}", OUTPUT_ERROR)
                traceback.print_exc()

    def _write_stdin_thread(self):  # flush only in a thread since it returns only when the other program reads
        while True:
            process = self.katago_process  # snapshot: check_alive may clear it from another thread
            if process is None:
                return
            try:
                query, callback, error_callback, next_move, node, generation, turn_registrations = (
                    self.write_queue.get(block=True, timeout=0.1)
                )
            except queue.Empty:
                continue
            with self.thread_lock:  # bookkeeping only -- the blocking write happens outside the lock
                if generation != self.query_generation:
                    continue
                if "id" not in query:
                    self.query_counter += 1
                    query["id"] = f"QUERY:{str(self.query_counter)}"

                ponder = query.pop(self.PONDER_KEY, False)
                if ponder:
                    pq = self.ponder_query or {}
                    # Replace the active pondering query only when its position or settings change.
                    differences = {
                        k: (pq.get(k), query.get(k))
                        for k in (query.keys() | pq.keys()) - {"id", "maxVisits", "reportDuringSearchEvery"}
                        if pq.get(k) != query.get(k)
                    }
                    if differences:
                        self.stop_pondering()
                        query["maxVisits"] = PONDERING_MAX_VISITS
                        query["reportDuringSearchEvery"] = PONDERING_REPORT_DT
                        self.ponder_query = query
                    else:
                        continue

                terminate = query.get("action") == "terminate"
                if not terminate:
                    analyze_turns = query.get("analyzeTurns") or [len(query.get("moves", []))]
                    if turn_registrations is not None:
                        self.queries[query["id"]] = _QueryRegistration.for_turns(turn_registrations)
                    else:
                        self.queries[query["id"]] = _QueryRegistration.for_query(
                            callback, error_callback, time.time(), next_move, node, analyze_turns
                        )
                tag = "ponder " if ponder else ("terminate " if terminate else "")
                payload = (json.dumps(query) + "\n").encode()
            # Holding the lock during flush can deadlock against a full stdout pipe.
            self.katrain.log(f"Sending {tag}query {query['id']}: {json.dumps(query)}", OUTPUT_DEBUG)
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except OSError as e:
                self.katrain.log(f"Exception in writing to katago: {e}", OUTPUT_DEBUG)
                return

    def send_query(
        self, query, callback, error_callback, next_move=None, node=None, turn_registrations=None
    ):
        with self.thread_lock:
            generation = self.query_generation
            self.write_queue.put(
                (query, callback, error_callback, next_move, node, generation, turn_registrations)
            )

    def _resolve_visits(self, visits, analyze_fast):
        if visits is None:
            visits = self.config["max_visits"]
            if analyze_fast and self.config.get("fast_visits"):
                visits = self.config["fast_visits"]
        return visits

    def _base_override_settings(self, time_limit, extra_settings=None):
        settings = copy.copy(self.override_settings)
        settings["wideRootNoise"] = self.config["wide_root_noise"]
        if time_limit:
            settings["maxTime"] = self.config["max_time"]
        return {**settings, **(extra_settings or {})}

    def _path_moves(self, path_nodes):
        """Serialize one game line: (moves, initial_stones, clear_placements) from the root."""
        moves = [m for node in path_nodes for m in node.moves]
        initial_stones = [m for node in path_nodes for m in node.placements]
        clear_placements = [m for node in path_nodes for m in node.clear_placements]
        return moves, initial_stones, clear_placements

    def request_analysis(
        self,
        analysis_node: GameNode,
        callback: Callable,
        error_callback: Optional[Callable] = None,
        visits: int = None,
        analyze_fast: bool = False,
        time_limit=True,
        find_alternatives: bool = False,
        region_of_interest: Optional[List] = None,
        priority: int = 0,
        ponder=False,  # infinite visits, cancellable
        ownership: Optional[bool] = None,
        next_move: Optional[GameNode] = None,
        extra_settings: Optional[Dict] = None,
        include_policy=True,
        report_every: Optional[float] = None,
        include_moves_ownership: bool = False,
    ):
        nodes = analysis_node.nodes_from_root
        moves, initial_stones, clear_placements = self._path_moves(nodes)
        if clear_placements:  # TODO: support these (reconstruct the position as initialStones)
            error_msg = f"Not analyzing node {analysis_node} as there are AE commands in the path"
            if error_callback:
                error_callback({"error": error_msg})
            else:
                self.katrain.log(error_msg, OUTPUT_ERROR)
            return

        if next_move:
            moves.append(next_move)
        if ownership is None:
            ownership = self.config["_enable_ownership"] and not next_move

        visits = self._resolve_visits(visits, analyze_fast)
        size_x, size_y = analysis_node.board_size

        if find_alternatives:
            avoid = [
                {
                    "moves": list(analysis_node.analysis["moves"].keys()),
                    "player": analysis_node.next_player,
                    "untilDepth": 1,
                }
            ]
        elif region_of_interest:
            xmin, xmax, ymin, ymax = region_of_interest
            avoid = [
                {
                    "moves": [
                        Move((x, y)).gtp()
                        for x in range(0, size_x)
                        for y in range(0, size_y)
                        if x < xmin or x > xmax or y < ymin or y > ymax
                    ],
                    "player": player,
                    "untilDepth": 1,  # tried a large number here, or 2, but this seems more natural
                }
                for player in "BW"
            ]
        else:
            avoid = []

        query = {
            "rules": self.get_rules(analysis_node.ruleset),
            "priority": self.base_priority + priority,
            "analyzeTurns": [len(moves)],
            "maxVisits": visits,
            "komi": analysis_node.komi,
            "boardXSize": size_x,
            "boardYSize": size_y,
            "includeOwnership": ownership and not next_move,
            "includeMovesOwnership": include_moves_ownership and not next_move,
            "includePolicy": include_policy,
            "initialStones": [[m.player, m.gtp()] for m in initial_stones],
            "initialPlayer": analysis_node.initial_player,
            "moves": [[m.player, m.gtp()] for m in moves],
            "overrideSettings": self._base_override_settings(time_limit, extra_settings),
            self.PONDER_KEY: ponder,
        }
        if report_every is not None:
            query["reportDuringSearchEvery"] = report_every
        if avoid:
            query["avoidMoves"] = avoid
        self.send_query(query, callback, error_callback, next_move, analysis_node)
        analysis_node.analysis_visits_requested = max(analysis_node.analysis_visits_requested, visits)

    def request_batch_analysis(
        self,
        path_nodes: List[GameNode],
        analysis_nodes: List[GameNode],
        callbacks: Dict[GameNode, tuple],
        visits: Optional[int] = None,
        analyze_fast: bool = False,
        time_limit: bool = True,
        priority: int = 0,
        ownership: Optional[bool] = None,
        include_policy: bool = True,
        include_moves_ownership: bool = False,
        report_every: Optional[float] = BATCH_REPORT_DT,
    ):
        """Analyze several positions of one game line in a single multi-turn query.

        ``path_nodes`` is the full line from the root to the line's end node;
        ``analysis_nodes`` are the positions to analyze and must all lie on that
        path. ``callbacks`` maps each analysis node to a ``(callback,
        error_callback)`` pair with the usual ``request_analysis`` signature. The
        caller groups nodes into lines with uniform rules/komi/visits; positions
        on the same line share one query and one search-tree-adjacent workload.

        Nodes without moves (e.g. comment-only nodes) share the turn of the
        previous node on the line and all receive the same result.
        """
        moves, initial_stones, clear_placements = self._path_moves(path_nodes)
        path_ids = {id(n) for n in path_nodes}
        fallback = bool(clear_placements) or not all(id(node) in path_ids for node in analysis_nodes)
        if fallback:
            # AE placements or inconsistent grouping: analyze the nodes one by one.
            for node in analysis_nodes:
                callback, error_callback = callbacks[node]
                self.request_analysis(
                    node,
                    callback,
                    error_callback,
                    visits=visits,
                    analyze_fast=analyze_fast,
                    time_limit=time_limit,
                    priority=priority,
                    ownership=ownership,
                    include_policy=include_policy,
                    include_moves_ownership=include_moves_ownership,
                    report_every=report_every,
                )
            return

        if ownership is None:
            ownership = self.config["_enable_ownership"]
        visits = self._resolve_visits(visits, analyze_fast)

        # Cumulative move counts give each analysis node's turn on this line.
        turn_map = {}
        on_path = {id(n) for n in analysis_nodes}
        cumulative = 0
        for node in path_nodes:
            cumulative += len(node.moves)
            if id(node) in on_path:
                turn_map.setdefault(cumulative, []).append(node)
        if not turn_map:
            return

        turns = sorted(turn_map)
        start_time = time.time()
        turn_registrations = {
            turn: [
                (
                    callbacks[node][0],
                    callbacks[node][1],
                    start_time,
                    None,
                    node,
                )
                for node in turn_map[turn]
            ]
            for turn in turns
        }

        first_node = turn_map[turns[0]][0]
        size_x, size_y = first_node.board_size
        query = {
            "rules": self.get_rules(first_node.ruleset),
            # KataGo forbids combining priority with priorities; per-turn priorities keep
            # ordering granular. Servers that do not know priorities fall back to priority 0.
            "priorities": [self.base_priority + priority for _ in turns],
            "analyzeTurns": turns,
            "maxVisits": visits,
            "komi": first_node.komi,
            "boardXSize": size_x,
            "boardYSize": size_y,
            "includeOwnership": ownership,
            "includeMovesOwnership": include_moves_ownership,
            "includePolicy": include_policy,
            "initialStones": [[m.player, m.gtp()] for m in initial_stones],
            "initialPlayer": first_node.initial_player,
            "moves": [[m.player, m.gtp()] for m in moves],
            "overrideSettings": self._base_override_settings(time_limit),
        }
        if report_every is not None:
            query["reportDuringSearchEvery"] = report_every
        self.send_query(query, None, None, turn_registrations=turn_registrations)
        for node in analysis_nodes:
            node.analysis_visits_requested = max(node.analysis_visits_requested, visits)
