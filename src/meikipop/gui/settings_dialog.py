# meikipop/gui/settings_dialog.py
import os
import re
import shutil
import uuid
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QFontDatabase, QKeySequence
from PyQt6.QtWidgets import (QWidget, QDialog, QFormLayout, QComboBox,
                             QSpinBox, QCheckBox, QPushButton, QColorDialog, QVBoxLayout, QHBoxLayout,
                             QGroupBox, QDialogButtonBox, QLabel, QSlider, QDoubleSpinBox,
                             QTabWidget, QSizePolicy, QFontComboBox, QListWidget, QListWidgetItem,
                             QFileDialog, QMessageBox, QProgressBar)

from meikipop.dictionary.lookup import Lookup, resolve_hoshi_dict_path
from meikipop.dictionary.hoshidicts_backend import HoshiDictsBackend
from meikipop.config.config import config, APP_NAME, IS_WINDOWS, IS_MACOS, HOSHIDICTS_DIR, MAIN_DICT_ID
from meikipop.gui.input import InputLoop
from meikipop.gui.popup import Popup
from meikipop.ocr.ocr import OcrProcessor


def _slugify_dict_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-_").lower()
    return slug or "dict"


def _unique_dict_dir(base_dir: str, raw_name: str) -> str:
    os.makedirs(base_dir, exist_ok=True)
    slug = _slugify_dict_name(raw_name)
    candidate = os.path.join(base_dir, slug)
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(base_dir, f"{slug}-{counter}")
        counter += 1
    return candidate


def _detect_dict_kind(resp: dict) -> str:
    counts = resp.get("counts") or {}
    terms = int(counts.get("terms", 0) or 0)
    has_freq = bool(counts.get("has_freq", False))
    has_pitch = bool(counts.get("has_pitch", False))
    if terms > 0:
        return "term"
    if has_freq:
        return "freq"
    if has_pitch:
        return "pitch"
    return "kanji"


class DictImportWorker(QThread):
    finished_ok = pyqtSignal(dict, str, str)
    failed = pyqtSignal(str)

    def __init__(self, zip_path: str, output_dir: str):
        super().__init__()
        self.zip_path = zip_path
        self.output_dir = output_dir

    def run(self):
        backend = HoshiDictsBackend()
        try:
            resp = backend.import_zip(self.zip_path, self.output_dir, low_ram=True)
            if not resp.get("ok"):
                self.failed.emit(str(resp.get("error") or "Import failed."))
                return
            self.finished_ok.emit(resp, self.zip_path, self.output_dir)
        except Exception as e:
            self.failed.emit(str(e))
        finally:
            try:
                backend.close()
            except Exception:
                pass

THEMES = {
    "Nazeka": {
        "color_background": "#2E2E2E", "color_foreground": "#F0F0F0",
        "color_highlight_word": "#88D8FF", "color_highlight_reading": "#90EE90",
        "background_opacity": 255,
    },
    "Celestial Indigo": {
        "color_background": "#281E50", "color_foreground": "#EAEFF5",
        "color_highlight_word": "#D4C58A", "color_highlight_reading": "#B5A2D4",
        "background_opacity": 255,
    },
    "Neutral Slate": {
        "color_background": "#5D5C5B", "color_foreground": "#EFEBE8",
        "color_highlight_word": "#A3B8A3", "color_highlight_reading": "#A3B8A3",
        "background_opacity": 255,
    },
    "Academic": {
        "color_background": "#FDFBF7", "color_foreground": "#212121",
        "color_highlight_word": "#8C2121", "color_highlight_reading": "#005A9C",
        "background_opacity": 255,
    },
    "Washi Paper": {
        "color_background": "#F7F3EB", "color_foreground": "#2A241E",
        "color_highlight_word": "#824E1E", "color_highlight_reading": "#6B5E52",
        "background_opacity": 255,
    },
    "Custom": {}
}


class ScrollHotkeyRecorder(QPushButton):
    """Button widget that records modifier + mouse wheel combos like 'ctrl+wheel'."""

    def __init__(self, initial_hotkey: str = "", parent=None):
        super().__init__(parent)
        self._recording = False
        self._hotkey = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clicked.connect(self._toggle_recording)
        self.set_hotkey(initial_hotkey)

    def get_hotkey(self) -> str:
        return self._hotkey

    def set_hotkey(self, hotkey: str):
        self._hotkey = (hotkey or "").strip().lower()
        self._recording = False
        self._update_text()

    def _toggle_recording(self):
        self._recording = not self._recording
        if self._recording:
            self.setFocus()
        self._update_text()

    def _update_text(self):
        if self._recording:
            self.setText("Scroll with modifiers... (Esc to cancel)")
        else:
            self.setText(self._hotkey if self._hotkey else "None")

    def wheelEvent(self, event):
        if not self._recording:
            super().wheelEvent(event)
            return

        mods = event.modifiers()
        parts = []
        if mods & Qt.KeyboardModifier.ControlModifier:
            parts.append("ctrl")
        if mods & Qt.KeyboardModifier.ShiftModifier:
            parts.append("shift")
        if mods & Qt.KeyboardModifier.AltModifier:
            parts.append("alt")
        if IS_MACOS and (mods & Qt.KeyboardModifier.MetaModifier):
            parts.append("cmd")
        parts.append("wheel")

        self._hotkey = "+".join(parts)
        self._recording = False
        self._update_text()
        event.accept()

    def keyPressEvent(self, event):
        if self._recording:
            if event.key() == Qt.Key.Key_Escape:
                self._recording = False
                self._update_text()
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
                self._hotkey = ""
                self._recording = False
                self._update_text()
                event.accept()
                return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        if self._recording:
            self._recording = False
            self._update_text()
        super().focusOutEvent(event)


class HotkeyRecorder(QPushButton):
    """Button widget that records key combinations like 'alt+x' or 'ctrl+shift+p'."""

    _KEY_NAME_MAP = {
        "return": "enter",
        "pgup": "page up",
        "pgdown": "page down",
        "ins": "insert",
    }

    def __init__(self, initial_hotkey: str = "", parent=None):
        super().__init__(parent)
        self._recording = False
        self._hotkey = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clicked.connect(self._toggle_recording)
        self.set_hotkey(initial_hotkey)

    def get_hotkey(self) -> str:
        return self._hotkey

    def set_hotkey(self, hotkey: str):
        self._hotkey = (hotkey or "").strip().lower()
        self._recording = False
        self._update_text()

    def _toggle_recording(self):
        self._recording = not self._recording
        if self._recording:
            self.setFocus()
        self._update_text()

    def _update_text(self):
        if self._recording:
            self.setText("Press hotkey... (Esc to cancel)")
        else:
            self.setText(self._hotkey if self._hotkey else "None")

    def keyPressEvent(self, event):
        if self._recording:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                self._recording = False
                self._update_text()
                event.accept()
                return
            if key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
                self._hotkey = ""
                self._recording = False
                self._update_text()
                event.accept()
                return
            if key in (
                Qt.Key.Key_Control,
                Qt.Key.Key_Shift,
                Qt.Key.Key_Alt,
                Qt.Key.Key_AltGr,
                Qt.Key.Key_Meta,
            ):
                event.accept()
                return

            mods = event.modifiers()
            parts = []
            if mods & Qt.KeyboardModifier.ControlModifier:
                parts.append("ctrl")
            if mods & Qt.KeyboardModifier.ShiftModifier:
                parts.append("shift")
            if mods & Qt.KeyboardModifier.AltModifier:
                parts.append("alt")
            if IS_MACOS and (mods & Qt.KeyboardModifier.MetaModifier):
                parts.append("cmd")

            key_name = QKeySequence(key).toString().strip().lower()
            key_name = self._KEY_NAME_MAP.get(key_name, key_name)
            if key_name:
                parts.append(key_name)
                self._hotkey = "+".join(parts)
                self._recording = False
                self._update_text()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        if self._recording:
            self._recording = False
            self._update_text()
        super().focusOutEvent(event)


class SettingsDialog(QDialog):
    def __init__(self, ocr_processor: OcrProcessor, popup_window: Popup, input_loop: InputLoop, lookup: Lookup,
                 tray_icon, parent=None):
        super().__init__(parent)
        self.ocr_processor = ocr_processor
        self.popup_window = popup_window
        self.input_loop = input_loop
        self.tray_icon = tray_icon
        self.lookup = lookup

        self.setWindowTitle(f"{APP_NAME} Settings")
        self.setWindowIcon(QIcon("icon.ico"))
        self.setMinimumWidth(400)

        # Keep track of all form layouts to unify their spacing later
        self.form_layouts = []

        # Main vertical layout for the Dialog
        main_layout = QVBoxLayout(self)

        # Create the Tab Widget
        self.tabs = QTabWidget()

        # ==========================================
        # TAB 1: General
        # ==========================================
        self.tab_general = QWidget()
        self.tab_general_layout = QVBoxLayout(self.tab_general)

        # --- Group 1: Core Settings ---
        core_group = QGroupBox("Core Settings")
        core_layout = QFormLayout()
        self.form_layouts.append(core_layout)

        self.hotkey_combo = QComboBox()
        self.hotkey_combo.addItems(['ctrl', 'shift', 'alt', 'ctrl+shift', 'ctrl+alt', 'shift+alt', 'ctrl+shift+alt'])
        self.hotkey_combo.setCurrentText(config.hotkey)
        self._set_expanding(self.hotkey_combo)
        core_layout.addRow("Hotkey:", self.hotkey_combo)

        self.scroll_hotkey_recorder = ScrollHotkeyRecorder(config.scroll_hotkey)
        self.scroll_hotkey_recorder.setToolTip(
            "Click and scroll mouse wheel while holding modifiers (e.g. Ctrl+Wheel, Alt+Wheel).\nPress Backspace to clear."
        )
        self._set_expanding(self.scroll_hotkey_recorder)
        core_layout.addRow("Scroll Hotkey:", self.scroll_hotkey_recorder)

        self.pause_hotkey_recorder = HotkeyRecorder(config.pause_hotkey)
        self.pause_hotkey_recorder.setToolTip(
            "Click and press a key combination (e.g. Alt+X, Ctrl+Shift+P, F9) to pause/resume Meikipop.\nPress Backspace or Delete to clear."
        )
        self._set_expanding(self.pause_hotkey_recorder)
        core_layout.addRow("Pause/Resume Hotkey:", self.pause_hotkey_recorder)

        self.ocr_provider_combo = QComboBox()
        self.ocr_provider_combo.addItems(self.ocr_processor.available_providers.keys())
        self.ocr_provider_combo.setCurrentText(config.ocr_provider)
        self.ocr_provider_combo.currentTextChanged.connect(self._update_glens_state)
        self._set_expanding(self.ocr_provider_combo)
        core_layout.addRow("OCR Provider:", self.ocr_provider_combo)

        # Google Lens specific option
        self.glens_compression_check_label = QLabel("Google Lens Compression:")
        self.glens_compression_check = QCheckBox()
        self.glens_compression_check.setChecked(config.glens_low_bandwidth)
        self.glens_compression_check.setToolTip(
            "Compresses screenshots before sending them to Google Lens\nSignificantly improves ocr latency on slow internet connections, but slightly worsens ocr accuracy and system load"
        )
        core_layout.addRow(self.glens_compression_check_label, self.glens_compression_check)

        self.max_lookup_spin = QSpinBox()
        self.max_lookup_spin.setRange(5, 100)
        self.max_lookup_spin.setValue(config.max_lookup_length)
        core_layout.addRow("Max Lookup Length:", self.max_lookup_spin)

        self.cursor_scan_width_spin = QSpinBox()
        self.cursor_scan_width_spin.setRange(100, 2000)
        self.cursor_scan_width_spin.setSingleStep(25)
        self.cursor_scan_width_spin.setValue(config.cursor_scan_width)
        core_layout.addRow("Cursor Scan Box Width (px):", self.cursor_scan_width_spin)

        self.cursor_scan_height_spin = QSpinBox()
        self.cursor_scan_height_spin.setRange(100, 2000)
        self.cursor_scan_height_spin.setSingleStep(25)
        self.cursor_scan_height_spin.setValue(config.cursor_scan_height)
        core_layout.addRow("Cursor Scan Box Height (px):", self.cursor_scan_height_spin)

        self.cursor_scan_anchor_combo = QComboBox()
        self.cursor_anchor_map = {
            "Center": "center",
            "Top-Right (Vertical / Manga)": "top_right",
            "Top-Left (Horizontal)": "top_left",
        }
        self.cursor_scan_anchor_combo.addItems(list(self.cursor_anchor_map.keys()))
        current_anchor = str(getattr(config, "cursor_scan_anchor", "center")).strip().lower()
        current_anchor_name = next(
            (k for k, v in self.cursor_anchor_map.items() if v == current_anchor), "Center"
        )
        self.cursor_scan_anchor_combo.setCurrentText(current_anchor_name)
        self.cursor_scan_anchor_combo.currentTextChanged.connect(self._update_cursor_anchor_state)
        self._set_expanding(self.cursor_scan_anchor_combo)
        core_layout.addRow("Cursor Scan Anchor:", self.cursor_scan_anchor_combo)

        self.cursor_scan_margin_label = QLabel("Cursor Anchor Margin:")
        self.cursor_scan_margin_spin = QSpinBox()
        self.cursor_scan_margin_spin.setRange(0, 200)
        self.cursor_scan_margin_spin.setSingleStep(5)
        self.cursor_scan_margin_spin.setValue(max(0, int(getattr(config, "cursor_scan_margin", 40))))
        self.cursor_scan_margin_spin.setSuffix(" px")
        self.cursor_scan_margin_spin.setToolTip(
            "Keeps the character under the cursor and a small buffer inside the crop boundary.\n"
            "Used by Top-Right and Top-Left anchors."
        )
        core_layout.addRow(self.cursor_scan_margin_label, self.cursor_scan_margin_spin)

        self.japanese_only_check = QCheckBox()
        self.japanese_only_check.setChecked(config.japanese_only)
        core_layout.addRow("Only Scan Japanese Text:", self.japanese_only_check)

        if IS_WINDOWS:
            self.magpie_check = QCheckBox()
            self.magpie_check.setChecked(config.magpie_compatibility)
            self.magpie_check.setToolTip("Enable transformations for compatibility with Magpie game scaler.")
            core_layout.addRow("Magpie Compatibility:", self.magpie_check)

        core_group.setLayout(core_layout)
        self.tab_general_layout.addWidget(core_group)

        # --- Group 2: Auto Scan Mode ---
        auto_group = QGroupBox("Auto Scan Mode")
        auto_layout = QFormLayout()
        self.form_layouts.append(auto_layout)

        self.auto_scan_check = QCheckBox()
        self.auto_scan_check.setChecked(config.auto_scan_mode)
        self.auto_scan_check.setToolTip(
            "Permanently ocr screen region\nImproves perceived latency, but worsens system load")
        self.auto_scan_check.toggled.connect(self._update_auto_scan_state)
        auto_layout.addRow("Enable Auto Scan:", self.auto_scan_check)

        self.auto_scan_mouse_move_check_label = QLabel("Only Scan on Mouse Move:")
        self.auto_scan_mouse_move_check = QCheckBox()
        self.auto_scan_mouse_move_check.setChecked(config.auto_scan_on_mouse_move)
        self.auto_scan_mouse_move_check.setToolTip(
            "Prevents auto ocr to occur, if mouse is not moved\nCan reduce system load, but worsen perceived latency")
        auto_layout.addRow(self.auto_scan_mouse_move_check_label, self.auto_scan_mouse_move_check)

        self.auto_scan_interval_spin_label = QLabel("Scan Interval (Cooldown):")
        self.auto_scan_interval_spin = QDoubleSpinBox()
        self.auto_scan_interval_spin.setRange(0.0, 60.0)
        self.auto_scan_interval_spin.setDecimals(1)
        self.auto_scan_interval_spin.setSingleStep(0.1)
        self.auto_scan_interval_spin.setValue(config.auto_scan_interval_seconds)
        self.auto_scan_interval_spin.setSuffix(" s")
        self.auto_scan_interval_spin.setToolTip(
            "Prevents auto ocr to occur with a high frequency\nCan reduce system load, but worsens perceived latency")
        auto_layout.addRow(self.auto_scan_interval_spin_label, self.auto_scan_interval_spin)

        self.auto_scan_no_hotkey_check_label = QLabel("Show Popup without Hotkey:")
        self.auto_scan_no_hotkey_check = QCheckBox()
        self.auto_scan_no_hotkey_check.setChecked(config.auto_scan_mode_lookups_without_hotkey)
        auto_layout.addRow(self.auto_scan_no_hotkey_check_label, self.auto_scan_no_hotkey_check)

        auto_group.setLayout(auto_layout)
        self.tab_general_layout.addWidget(auto_group)

        # --- Group 3: Popup Behavior ---
        behavior_group = QGroupBox("Popup Behavior")
        behavior_layout = QFormLayout()
        self.form_layouts.append(behavior_layout)

        self.popup_position_combo = QComboBox()
        self.popup_position_combo.addItems(["Flip Both", "Flip Vertically", "Flip Horizontally", "Visual Novel Mode"])
        self.popup_mode_map = {
            "Flip Both": "flip_both",
            "Flip Vertically": "flip_vertically",
            "Flip Horizontally": "flip_horizontally",
            "Visual Novel Mode": "visual_novel_mode"
        }
        current_friendly_name = next(
            (k for k, v in self.popup_mode_map.items() if v == config.popup_position_mode), "Flip Vertically"
        )
        self.popup_position_combo.setCurrentText(current_friendly_name)
        self._set_expanding(self.popup_position_combo)
        behavior_layout.addRow("Position Mode:", self.popup_position_combo)

        self.compact_check = QCheckBox()
        self.compact_check.setChecked(config.compact_mode)
        behavior_layout.addRow("Compact Mode:", self.compact_check)

        self.max_popup_width_spin = QSpinBox()
        self.max_popup_width_spin.setRange(200, 1200)
        self.max_popup_width_spin.setSingleStep(20)
        self.max_popup_width_spin.setValue(config.max_popup_width)
        self.max_popup_width_spin.setSuffix(" px")
        behavior_layout.addRow("Max Popup Width:", self.max_popup_width_spin)

        self.max_popup_height_spin = QSpinBox()
        self.max_popup_height_spin.setRange(100, 2000)
        self.max_popup_height_spin.setSingleStep(20)
        self.max_popup_height_spin.setValue(config.max_popup_height)
        self.max_popup_height_spin.setSuffix(" px")
        behavior_layout.addRow("Max Popup Height:", self.max_popup_height_spin)

        self.max_popup_entries_spin = QSpinBox()
        self.max_popup_entries_spin.setRange(1, 20)
        self.max_popup_entries_spin.setValue(max(1, int(config.max_popup_entries)))
        behavior_layout.addRow("Max Popup Entries:", self.max_popup_entries_spin)

        behavior_group.setLayout(behavior_layout)
        self.tab_general_layout.addWidget(behavior_group)
        self.tab_general_layout.addStretch()

        # ==========================================
        # TAB 2: Popup Content
        # ==========================================
        self.tab_content = QWidget()
        self.tab_content_layout = QVBoxLayout(self.tab_content)

        # --- Group 1: Vocab Entry Content ---
        vocab_group = QGroupBox("Vocab Entry Content")
        vocab_layout = QFormLayout()
        self.form_layouts.append(vocab_layout)

        self.show_glosses_check = QCheckBox()
        self.show_glosses_check.setChecked(config.show_all_glosses)
        vocab_layout.addRow("Show All Glosses:", self.show_glosses_check)

        self.show_deconj_check = QCheckBox()
        self.show_deconj_check.setChecked(config.show_deconjugation)
        vocab_layout.addRow("Show Deconjugation:", self.show_deconj_check)

        self.show_pos_check = QCheckBox()
        self.show_pos_check.setChecked(config.show_pos)
        vocab_layout.addRow("Show Part of Speech:", self.show_pos_check)

        self.show_tags_check = QCheckBox()
        self.show_tags_check.setChecked(config.show_tags)
        vocab_layout.addRow("Show Tags:", self.show_tags_check)

        self.show_frequency_check = QCheckBox()
        self.show_frequency_check.setChecked(config.show_frequency)
        vocab_layout.addRow("Show Frequency:", self.show_frequency_check)

        vocab_group.setLayout(vocab_layout)
        self.tab_content_layout.addWidget(vocab_group)

        # --- Group 2: Kanji Entry Content ---
        kanji_group = QGroupBox("Kanji Entry Content")
        kanji_layout = QFormLayout()
        self.form_layouts.append(kanji_layout)

        self.show_kanji_check = QCheckBox()
        self.show_kanji_check.setChecked(config.show_kanji)
        self.show_kanji_check.toggled.connect(self._update_kanji_options_state)
        kanji_layout.addRow("Show Kanji Entries:", self.show_kanji_check)

        self.show_examples_check = QCheckBox()
        self.show_examples_check.setChecked(config.show_examples)
        kanji_layout.addRow("Show Examples:", self.show_examples_check)

        self.show_components_check = QCheckBox()
        self.show_components_check.setChecked(config.show_components)
        kanji_layout.addRow("Show Components:", self.show_components_check)

        kanji_group.setLayout(kanji_layout)
        self.tab_content_layout.addWidget(kanji_group)
        self.tab_content_layout.addStretch()

        # ==========================================
        # TAB 3: Popup Appearance
        # ==========================================
        self.tab_appearance = QWidget()
        self.tab_appearance_layout = QVBoxLayout(self.tab_appearance)

        # --- Group 1: Theme ---
        theme_group = QGroupBox("Theme")
        theme_layout = QFormLayout()
        self.form_layouts.append(theme_layout)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(THEMES.keys())
        self.theme_combo.setCurrentText(config.theme_name if config.theme_name in THEMES else "Custom")
        self.theme_combo.currentTextChanged.connect(self._apply_theme)
        self._set_expanding(self.theme_combo)
        theme_layout.addRow("Preset:", self.theme_combo)

        self.opacity_slider_container = QWidget()
        opacity_layout = QHBoxLayout(self.opacity_slider_container)
        opacity_layout.setContentsMargins(0, 0, 0, 0)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(50, 255)
        self.opacity_slider.setValue(config.background_opacity)
        self.opacity_label = QLabel(f"{config.background_opacity}")
        self.opacity_label.setMinimumWidth(30)
        self.opacity_slider.valueChanged.connect(lambda val: self.opacity_label.setText(str(val)))
        self.opacity_slider.valueChanged.connect(self._mark_as_custom)
        opacity_layout.addWidget(self.opacity_slider)
        opacity_layout.addWidget(self.opacity_label)
        theme_layout.addRow("Background Opacity:", self.opacity_slider_container)

        theme_group.setLayout(theme_layout)
        self.tab_appearance_layout.addWidget(theme_group)

        # --- Group 2: Typography ---
        typo_group = QGroupBox("Typography")
        typo_layout = QFormLayout()
        self.form_layouts.append(typo_layout)

        self.font_family_combo = QFontComboBox()
        self.font_family_combo.setWritingSystem(QFontDatabase.WritingSystem.Japanese)
        self._set_expanding(self.font_family_combo)
        default_font_name = self.font().family()
        if self.font_family_combo.findText(default_font_name) == -1:
            self.font_family_combo.insertItem(0, default_font_name)
        target_font_name = config.font_family if config.font_family else default_font_name
        index = self.font_family_combo.findText(target_font_name)
        if index != -1:
            self.font_family_combo.setCurrentIndex(index)
        else:
            self.font_family_combo.setCurrentText(default_font_name)
        typo_layout.addRow("Font Family:", self.font_family_combo)

        self.font_size_header_spin = QSpinBox()
        self.font_size_header_spin.setRange(8, 72)
        self.font_size_header_spin.setValue(config.font_size_header)
        typo_layout.addRow("Font Size (Header):", self.font_size_header_spin)

        self.font_size_def_spin = QSpinBox()
        self.font_size_def_spin.setRange(8, 72)
        self.font_size_def_spin.setValue(config.font_size_definitions)
        typo_layout.addRow("Font Size (Definitions):", self.font_size_def_spin)

        typo_group.setLayout(typo_layout)
        self.tab_appearance_layout.addWidget(typo_group)

        # --- Group 3: Colors ---
        color_group = QGroupBox("Colors")
        color_layout = QFormLayout()
        self.form_layouts.append(color_layout)

        self.color_widgets = {}
        color_settings_map = {"Background": "color_background", "Foreground": "color_foreground",
                              "Highlight Word": "color_highlight_word", "Highlight Reading": "color_highlight_reading"}
        for name, key in color_settings_map.items():
            btn = QPushButton(getattr(config, key))
            btn.clicked.connect(lambda _, k=key, b=btn: self.pick_color(k, b))
            self.color_widgets[key] = btn
            color_layout.addRow(f"{name}:", btn)

        color_group.setLayout(color_layout)
        self.tab_appearance_layout.addWidget(color_group)
        self.tab_appearance_layout.addStretch()

        # ==========================================
        # TAB 4: Dictionaries
        # ==========================================
        self.tab_dictionaries = QWidget()
        self.tab_dictionaries_layout = QVBoxLayout(self.tab_dictionaries)

        self._import_worker: DictImportWorker | None = None

        dict_info_label = QLabel(
            "Drag order via Move Up / Move Down. Higher entries have higher display priority."
        )
        dict_info_label.setWordWrap(True)
        self.tab_dictionaries_layout.addWidget(dict_info_label)

        self.dict_list_widget = QListWidget()
        self.dict_list_widget.currentRowChanged.connect(self._update_dict_buttons)
        self.tab_dictionaries_layout.addWidget(self.dict_list_widget)

        dict_btn_row = QHBoxLayout()
        self.import_dict_btn = QPushButton("Import Yomitan .zip...")
        self.import_dict_btn.clicked.connect(self._import_dict_zip)
        self.move_up_btn = QPushButton("Move Up")
        self.move_up_btn.clicked.connect(self._move_dict_up)
        self.move_down_btn = QPushButton("Move Down")
        self.move_down_btn.clicked.connect(self._move_dict_down)
        self.remove_dict_btn = QPushButton("Remove")
        self.remove_dict_btn.clicked.connect(self._remove_selected_dict)

        dict_btn_row.addWidget(self.import_dict_btn)
        dict_btn_row.addStretch()
        dict_btn_row.addWidget(self.move_up_btn)
        dict_btn_row.addWidget(self.move_down_btn)
        dict_btn_row.addWidget(self.remove_dict_btn)
        self.tab_dictionaries_layout.addLayout(dict_btn_row)

        self.dict_status_label = QLabel("")
        self.dict_status_label.setWordWrap(True)
        self.tab_dictionaries_layout.addWidget(self.dict_status_label)

        self.dict_progress_bar = QProgressBar()
        self.dict_progress_bar.setRange(0, 0)
        self.dict_progress_bar.setVisible(False)
        self.tab_dictionaries_layout.addWidget(self.dict_progress_bar)

        self._populate_dict_list()
        self._update_dict_buttons()

        # Add tabs to main layout
        self.tabs.addTab(self.tab_general, "General")
        self.tabs.addTab(self.tab_content, "Popup Content")
        self.tabs.addTab(self.tab_appearance, "Popup Appearance")
        self.tabs.addTab(self.tab_dictionaries, "Dictionaries")
        main_layout.addWidget(self.tabs)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save_and_accept)
        buttons.rejected.connect(self.reject)
        main_layout.addWidget(buttons)

        # Calculate Layout Alignment
        self._finalize_layout_styling()

        # Initialize UI States
        self._update_color_buttons()
        self._update_auto_scan_state(self.auto_scan_check.isChecked())
        self._update_cursor_anchor_state(self.cursor_scan_anchor_combo.currentText())
        self._update_glens_state(self.ocr_provider_combo.currentText())
        self._update_kanji_options_state(self.show_kanji_check.isChecked())

    def _set_expanding(self, widget):
        """Helper to let a widget expand horizontally"""
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _finalize_layout_styling(self):
        """ Sets all label columns to that width to align the controls perfectly"""
        max_label_width = 0

        # Pass 1: Measure largest label
        for layout in self.form_layouts:
            for i in range(layout.rowCount()):
                item = layout.itemAt(i, QFormLayout.ItemRole.LabelRole)
                if item and item.widget():
                    max_label_width = max(max_label_width, item.widget().sizeHint().width())

        # Add a little padding to be safe
        max_label_width += 5

        # Pass 2: Apply width and standard styling
        for layout in self.form_layouts:
            # Important: AllNonFixedFieldsGrow ensures combo boxes fill the space
            layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
            layout.setHorizontalSpacing(15)  # Unified gap size

            for i in range(layout.rowCount()):
                item = layout.itemAt(i, QFormLayout.ItemRole.LabelRole)
                if item and item.widget():
                    item.widget().setMinimumWidth(max_label_width)

    def _update_auto_scan_state(self, is_checked):
        """Grays out auto scan options if the main toggle is off."""
        self.auto_scan_interval_spin.setEnabled(is_checked)
        self.auto_scan_no_hotkey_check.setEnabled(is_checked)
        self.auto_scan_mouse_move_check.setEnabled(is_checked)
        self.auto_scan_interval_spin_label.setEnabled(is_checked)
        self.auto_scan_no_hotkey_check_label.setEnabled(is_checked)
        self.auto_scan_mouse_move_check_label.setEnabled(is_checked)

    def _update_cursor_anchor_state(self, current_anchor):
        """Disables the margin spinbox when the Center anchor is selected."""
        is_center = self.cursor_anchor_map.get(current_anchor, "center") == "center"
        self.cursor_scan_margin_spin.setEnabled(not is_center)
        self.cursor_scan_margin_label.setEnabled(not is_center)

    def _update_glens_state(self, current_provider):
        """Grays out Google Lens options if another provider is selected."""
        is_glens = "Google Lens (remote)" in current_provider
        self.glens_compression_check.setEnabled(is_glens)
        self.glens_compression_check_label.setEnabled(is_glens)

    def _update_kanji_options_state(self, is_checked):
        """Enables/Disables kanji specific sub-options."""
        self.show_examples_check.setEnabled(is_checked)
        self.show_components_check.setEnabled(is_checked)
        self.lookup.clear_cache()

    def _mark_as_custom(self):
        if self.theme_combo.currentText() != "Custom":
            self.theme_combo.setCurrentText("Custom")

    def _apply_theme(self, theme_name):
        if theme_name in THEMES and theme_name != "Custom":
            theme_data = THEMES[theme_name]
            for key, value in theme_data.items():
                setattr(config, key, value)
            self._update_color_buttons()
            self.opacity_slider.setValue(config.background_opacity)

    def _update_color_buttons(self):
        for key, btn in self.color_widgets.items():
            color_hex = getattr(config, key)
            btn.setText(color_hex)
            q_color = QColor(color_hex)
            text_color = "#000000" if q_color.lightness() > 127 else "#FFFFFF"
            btn.setStyleSheet(f"background-color: {color_hex}; color: {text_color};")

    def pick_color(self, key, btn):
        color = QColorDialog.getColor(QColor(getattr(config, key)), self)
        if color.isValid():
            setattr(config, key, color.name())
            self._update_color_buttons()
            self._mark_as_custom()

    def _make_dict_list_item(self, entry: dict) -> QListWidgetItem:
        name = str(entry.get("name", "")).strip()
        kind = str(entry.get("kind", "")).strip()
        item = QListWidgetItem(f"{name}  [{kind}]")
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if entry.get("enabled", True) else Qt.CheckState.Unchecked)
        item.setData(Qt.ItemDataRole.UserRole, dict(entry))
        return item

    def _populate_dict_list(self):
        self.dict_list_widget.clear()
        for entry in getattr(config, "dictionaries", []) or []:
            self.dict_list_widget.addItem(self._make_dict_list_item(entry))
        if self.dict_list_widget.count() > 0:
            self.dict_list_widget.setCurrentRow(0)

    def _collect_dict_entries(self) -> list[dict]:
        result: list[dict] = []
        for i in range(self.dict_list_widget.count()):
            item = self.dict_list_widget.item(i)
            data = dict(item.data(Qt.ItemDataRole.UserRole) or {})
            data["enabled"] = item.checkState() == Qt.CheckState.Checked
            result.append(data)
        return result

    def _update_dict_buttons(self):
        row = self.dict_list_widget.currentRow()
        count = self.dict_list_widget.count()
        busy = self._import_worker is not None and self._import_worker.isRunning()
        self.import_dict_btn.setEnabled(not busy)
        self.move_up_btn.setEnabled((not busy) and row > 0)
        self.move_down_btn.setEnabled((not busy) and 0 <= row < count - 1)
        can_remove = False
        if not busy and 0 <= row < count:
            data = self.dict_list_widget.item(row).data(Qt.ItemDataRole.UserRole) or {}
            can_remove = data.get("id") != MAIN_DICT_ID and data.get("kind") != "pkl"
        self.remove_dict_btn.setEnabled(can_remove)

    def _move_dict_up(self):
        row = self.dict_list_widget.currentRow()
        if row <= 0:
            return
        item = self.dict_list_widget.takeItem(row)
        self.dict_list_widget.insertItem(row - 1, item)
        self.dict_list_widget.setCurrentRow(row - 1)
        self._update_dict_buttons()

    def _move_dict_down(self):
        row = self.dict_list_widget.currentRow()
        if row < 0 or row >= self.dict_list_widget.count() - 1:
            return
        item = self.dict_list_widget.takeItem(row)
        self.dict_list_widget.insertItem(row + 1, item)
        self.dict_list_widget.setCurrentRow(row + 1)
        self._update_dict_buttons()

    def _remove_selected_dict(self):
        row = self.dict_list_widget.currentRow()
        if row < 0:
            return
        item = self.dict_list_widget.item(row)
        data = item.data(Qt.ItemDataRole.UserRole) or {}
        if data.get("id") == MAIN_DICT_ID or data.get("kind") == "pkl":
            QMessageBox.information(self, "Remove Dictionary", "The built-in Main Dictionary cannot be removed.")
            return

        name = data.get("name", "this dictionary")
        answer = QMessageBox.question(
            self,
            "Remove Dictionary",
            f"Remove '{name}' and delete its imported folder from disk?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        dict_path = str(data.get("path") or "")
        if dict_path and os.path.isdir(dict_path):
            # Ensure imported folder is inside HOSHIDICTS_DIR before deleting
            try:
                base_real = os.path.realpath(HOSHIDICTS_DIR)
                target_real = os.path.realpath(dict_path)
                if os.path.commonpath([base_real, target_real]) == base_real and target_real != base_real:
                    parent_real = os.path.dirname(target_real)
                    shutil.rmtree(target_real, ignore_errors=True)
                    if (
                        parent_real != base_real
                        and os.path.commonpath([base_real, parent_real]) == base_real
                        and os.path.isdir(parent_real)
                        and not os.listdir(parent_real)
                    ):
                        os.rmdir(parent_real)
            except Exception as e:
                QMessageBox.warning(self, "Remove Dictionary", f"Failed to delete folder: {e}")

        self.dict_list_widget.takeItem(row)
        self.dict_status_label.setText(f"Removed '{name}'. Click Save to apply changes.")
        self._update_dict_buttons()

    def _import_dict_zip(self):
        if self._import_worker is not None and self._import_worker.isRunning():
            return
        zip_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Yomitan Dictionary (.zip)",
            "",
            "Zip Archives (*.zip);;All Files (*)",
        )
        if not zip_path:
            return

        output_dir = _unique_dict_dir(HOSHIDICTS_DIR, Path(zip_path).stem)
        self.dict_status_label.setText(f"Importing {os.path.basename(zip_path)}...")
        self.dict_progress_bar.setVisible(True)

        worker = DictImportWorker(zip_path, output_dir)
        worker.finished_ok.connect(self._on_import_finished)
        worker.failed.connect(self._on_import_failed)
        worker.finished.connect(self._on_import_thread_done)
        self._import_worker = worker
        self._update_dict_buttons()
        worker.start()

    def _on_import_finished(self, resp: dict, zip_path: str, output_dir: str):
        kind = _detect_dict_kind(resp)
        name = str(resp.get("title") or resp.get("name") or Path(zip_path).stem).strip()
        revision = str(resp.get("revision") or "").strip()
        resolved_path = resolve_hoshi_dict_path(output_dir)
        if resolved_path == output_dir and name:
            title_sub = os.path.join(output_dir, name)
            if os.path.isdir(title_sub):
                resolved_path = resolve_hoshi_dict_path(title_sub)
        entry = {
            "id": uuid.uuid4().hex[:12],
            "name": name,
            "kind": kind,
            "path": resolved_path,
            "enabled": True,
            "revision": revision,
        }
        item = self._make_dict_list_item(entry)
        self.dict_list_widget.addItem(item)
        self.dict_list_widget.setCurrentItem(item)
        self.dict_status_label.setText(f"Imported '{name}' [{kind}]. Click Save to apply changes.")

    def _on_import_failed(self, error_msg: str):
        self.dict_status_label.setText(f"Import failed: {error_msg}")
        QMessageBox.warning(self, "Dictionary Import Failed", error_msg)

    def _on_import_thread_done(self):
        self.dict_progress_bar.setVisible(False)
        self._import_worker = None
        self._update_dict_buttons()

    def save_and_accept(self):
        # Update OCR Provider
        selected_provider = self.ocr_provider_combo.currentText()
        if selected_provider != config.ocr_provider:
            self.ocr_processor.switch_provider(selected_provider)

        # Update all other config values
        config.hotkey = self.hotkey_combo.currentText()
        config.scroll_hotkey = self.scroll_hotkey_recorder.get_hotkey()
        config.pause_hotkey = self.pause_hotkey_recorder.get_hotkey()
        config.glens_low_bandwidth = self.glens_compression_check.isChecked()
        config.max_lookup_length = self.max_lookup_spin.value()
        config.cursor_scan_width = self.cursor_scan_width_spin.value()
        config.cursor_scan_height = self.cursor_scan_height_spin.value()
        selected_anchor = self.cursor_scan_anchor_combo.currentText()
        config.cursor_scan_anchor = self.cursor_anchor_map.get(selected_anchor, "center")
        config.cursor_scan_margin = self.cursor_scan_margin_spin.value()
        config.japanese_only = self.japanese_only_check.isChecked()
        config.auto_scan_mode = self.auto_scan_check.isChecked()
        config.auto_scan_interval_seconds = self.auto_scan_interval_spin.value()
        config.auto_scan_mode_lookups_without_hotkey = self.auto_scan_no_hotkey_check.isChecked()
        config.auto_scan_on_mouse_move = self.auto_scan_mouse_move_check.isChecked()

        if IS_WINDOWS:
            config.magpie_compatibility = self.magpie_check.isChecked()
        config.compact_mode = self.compact_check.isChecked()
        config.max_popup_width = self.max_popup_width_spin.value()
        config.max_popup_height = self.max_popup_height_spin.value()
        config.max_popup_entries = self.max_popup_entries_spin.value()
        config.show_all_glosses = self.show_glosses_check.isChecked()
        config.show_deconjugation = self.show_deconj_check.isChecked()
        config.show_pos = self.show_pos_check.isChecked()
        config.show_tags = self.show_tags_check.isChecked()
        config.show_frequency = self.show_frequency_check.isChecked()
        config.show_kanji = self.show_kanji_check.isChecked()
        config.show_examples = self.show_examples_check.isChecked()
        config.show_components = self.show_components_check.isChecked()

        selected_friendly_name = self.popup_position_combo.currentText()
        config.popup_position_mode = self.popup_mode_map.get(selected_friendly_name, "flip_vertically")
        config.theme_name = self.theme_combo.currentText()
        config.background_opacity = self.opacity_slider.value()
        config.font_family = self.font_family_combo.currentFont().family()
        config.font_size_header = self.font_size_header_spin.value()
        config.font_size_definitions = self.font_size_def_spin.value()
        config.dictionaries = self._collect_dict_entries()
        config.save()

        # Reconfigure dictionary backends and clear lookup cache
        self.lookup.configure_dictionaries()
        self.lookup.clear_cache()

        # Tell the live components to re-apply settings
        self.input_loop.reapply_settings()
        self.popup_window.reapply_settings()
        self.tray_icon.reapply_settings()
        self.ocr_processor.shared_state.screenshot_trigger_event.set()

        self.accept()