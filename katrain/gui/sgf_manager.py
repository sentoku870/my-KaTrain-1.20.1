import os
from typing import List

from katrain.core.constants import OUTPUT_DEBUG, OUTPUT_ERROR

RECENT_SGF_LIMIT = 20
NEW_SGF_COUNT = 3
SGF_LABEL_MAX_LENGTH = 35


def recent_sgf_files(directory: str, limit: int = RECENT_SGF_LIMIT) -> List[str]:
    try:
        with os.scandir(directory) as entries:
            matches = []
            for entry in entries:
                if not entry.name.lower().endswith(".sgf"):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    mtime = entry.stat().st_mtime
                except OSError:
                    continue
                matches.append((mtime, entry.path))
    except OSError:
        return []
    matches.sort(key=lambda item: (-item[0], item[1].lower()))
    return [path for _, path in matches[:limit]]


def display_sgf_name(path: str, index: int) -> str:
    name = os.path.basename(path)
    if index < NEW_SGF_COUNT:
        name = "[NEW] " + name
    if len(name) > SGF_LABEL_MAX_LENGTH:
        name = name[: SGF_LABEL_MAX_LENGTH - 3] + "..."
    return name


class SGFManager:
    def __init__(self, katrain):
        self.katrain = katrain
        self._dropdown = None

    def open_recent_sgf(self):
        try:
            load_dir = self.katrain.config("general/sgf_load", "~/Downloads")
        except Exception as exc:
            self.katrain.log(f"Failed to read sgf_load setting: {exc}", OUTPUT_DEBUG)
            self.katrain._do_analyze_sgf_popup()
            return

        if not isinstance(load_dir, str) or not load_dir.strip():
            self.katrain.log("Missing sgf_load setting; opening file picker.", OUTPUT_DEBUG)
            self.katrain._do_analyze_sgf_popup()
            return

        directory = os.path.abspath(os.path.expanduser(load_dir.strip()))
        files = recent_sgf_files(directory)
        if not files:
            self.katrain.log(f"No recent SGF files found in {directory}", OUTPUT_DEBUG)
            self.katrain._do_analyze_sgf_popup()
            return

        fast = bool(self.katrain.config("general/load_fast_analysis", False))
        rewind = bool(self.katrain.config("general/load_sgf_rewind", True))
        if len(files) == 1:
            self.katrain.load_sgf_file(files[0], fast=fast, rewind=rewind)
            return

        self._show_recent_sgf_dropdown(files, fast, rewind)

    def _show_recent_sgf_dropdown(self, files, fast, rewind):
        anchor = getattr(getattr(self.katrain, "board_controls", None), "sgf_button", None)
        if anchor is None:
            self.katrain.log("SGF button not available; opening file picker.", OUTPUT_DEBUG)
            self.katrain._do_analyze_sgf_popup()
            return

        from kivy.metrics import dp, sp
        from kivy.uix.dropdown import DropDown

        from katrain.gui.widgets.panels import RecentSGFMenuItem

        self._dismiss_dropdown()
        labels = [display_sgf_name(path, index) for index, path in enumerate(files)]
        width = max(dp(240), max(len(label) for label in labels) * dp(7))
        dropdown = DropDown(auto_width=False)
        dropdown.width = width
        dropdown.bind(on_dismiss=self._on_dropdown_dismissed)
        for path, label in zip(files, labels):
            item = RecentSGFMenuItem(text=label, icon="", shortcut="")
            item.height = dp(34)
            item.font_size = sp(13)
            item.bind(on_action=lambda *_args, p=path: self._load_sgf_from_dropdown(p, fast, rewind))
            dropdown.add_widget(item)
        self._dropdown = dropdown
        try:
            dropdown.open(anchor)
        except Exception as exc:
            self._dropdown = None
            self.katrain.log(f"Failed to open recent SGF dropdown: {exc}", OUTPUT_ERROR)
            try:
                dropdown.dismiss()
            except Exception:
                pass
            self.katrain._do_analyze_sgf_popup()

    def _load_sgf_from_dropdown(self, path, fast, rewind):
        self._dismiss_dropdown()
        self.katrain.load_sgf_file(path, fast=fast, rewind=rewind)

    def _dismiss_dropdown(self):
        if self._dropdown is not None:
            dropdown = self._dropdown
            self._dropdown = None
            if getattr(dropdown, "attach_to", None) is not None:
                dropdown.dismiss()

    def _on_dropdown_dismissed(self, *_args):
        self._dropdown = None
