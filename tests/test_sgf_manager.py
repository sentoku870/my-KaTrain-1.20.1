import os

from katrain.gui.sgf_manager import SGFManager, display_sgf_name, recent_sgf_files


class FakeKatrain:
    def __init__(self, settings, board_controls=None):
        self.settings = settings
        self.board_controls = board_controls
        self.logs = []
        self.picker_calls = 0
        self.loaded = []

    def config(self, key, default=None):
        return self.settings.get(key, default)

    def log(self, message, level=0):
        self.logs.append((message, level))

    def _do_analyze_sgf_popup(self):
        self.picker_calls += 1

    def load_sgf_file(self, path, fast=False, rewind=True):
        self.loaded.append((path, fast, rewind))


def write_with_mtime(path, timestamp):
    path.write_text("(;GM[1]FF[4]SZ[19])", encoding="utf-8")
    os.utime(path, (timestamp, timestamp))


def test_recent_sgf_files_filters_and_sorts(tmp_path):
    write_with_mtime(tmp_path / "old.sgf", 1000)
    write_with_mtime(tmp_path / "new.SGF", 3000)
    write_with_mtime(tmp_path / "other.gib", 4000)
    (tmp_path / "folder.sgf").mkdir()
    write_with_mtime(tmp_path / "middle.sgf", 2000)

    assert [os.path.basename(path) for path in recent_sgf_files(str(tmp_path))] == [
        "new.SGF",
        "middle.sgf",
        "old.sgf",
    ]


def test_recent_sgf_files_limits_to_20(tmp_path):
    for index in range(25):
        write_with_mtime(tmp_path / f"{index:02d}.sgf", 1000 + index)

    files = recent_sgf_files(str(tmp_path))

    assert len(files) == 20
    assert os.path.basename(files[0]) == "24.sgf"
    assert os.path.basename(files[-1]) == "05.sgf"


def test_recent_sgf_files_missing_directory_returns_empty(tmp_path):
    assert recent_sgf_files(str(tmp_path / "missing")) == []


def test_display_sgf_name_marks_and_truncates():
    long_name = "a" * 40 + ".sgf"

    assert display_sgf_name("x/abc.sgf", 0) == "[NEW] abc.sgf"
    assert display_sgf_name("x/abc.sgf", 2) == "[NEW] abc.sgf"
    assert display_sgf_name("x/abc.sgf", 3) == "abc.sgf"
    label = display_sgf_name(long_name, 0)
    assert len(label) <= 35
    assert label.endswith("...")


def test_open_recent_sgf_single_file_loads_with_settings(tmp_path):
    sgf = tmp_path / "game.sgf"
    write_with_mtime(sgf, 1000)
    katrain = FakeKatrain(
        {
            "general/sgf_load": str(tmp_path),
            "general/load_fast_analysis": True,
            "general/load_sgf_rewind": False,
        }
    )

    SGFManager(katrain).open_recent_sgf()

    assert katrain.loaded == [(os.path.abspath(sgf), True, False)]
    assert katrain.picker_calls == 0


def test_open_recent_sgf_single_file_uses_default_settings(tmp_path):
    sgf = tmp_path / "game.sgf"
    write_with_mtime(sgf, 1000)
    katrain = FakeKatrain({"general/sgf_load": str(tmp_path)})

    SGFManager(katrain).open_recent_sgf()

    assert katrain.loaded == [(os.path.abspath(sgf), False, True)]


def test_open_recent_sgf_falls_back_to_picker_when_empty_or_missing(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    for load_dir in [str(empty_dir), str(tmp_path / "missing"), "", None]:
        katrain = FakeKatrain({"general/sgf_load": load_dir})
        SGFManager(katrain).open_recent_sgf()
        assert katrain.picker_calls == 1
        assert katrain.loaded == []


def test_open_recent_sgf_falls_back_when_button_missing(tmp_path):
    write_with_mtime(tmp_path / "a.sgf", 1000)
    write_with_mtime(tmp_path / "b.sgf", 2000)
    katrain = FakeKatrain({"general/sgf_load": str(tmp_path)}, board_controls=None)

    SGFManager(katrain).open_recent_sgf()

    assert katrain.picker_calls == 1
    assert katrain.loaded == []
