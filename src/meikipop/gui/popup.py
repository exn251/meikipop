# meikipop/gui/popup.py
import html
import logging
import re
import threading
import time
from typing import List, Optional

from PyQt6.QtCore import QTimer, QPoint, QSize
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QCursor, QFont, QFontMetrics, QFontInfo
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame, QApplication, QScrollArea

from meikipop.config.config import config, IS_MACOS, MAIN_DICT_NAME
from meikipop.dictionary.lookup import DictionaryEntry, KanjiEntry
from meikipop.gui.magpie_manager import magpie_manager

# macOS-specific imports for focus management
if IS_MACOS:
    try:
        import Quartz
    except ImportError:
        Quartz = None

logger = logging.getLogger(__name__)

_HTML_BREAK_RE = re.compile(r'<(?:br|hr)\b[^>]*>', re.IGNORECASE)
_HTML_TAG_RE = re.compile(r'<[^>]+>')


class Popup(QWidget):
    def __init__(self, shared_state, input_loop):
        super().__init__()
        self._latest_data = None
        self._last_latest_data = None
        self._last_html = None
        self._last_size = None
        self._lazy_rendered_sections: list[str] = []
        self._lazy_pending_sections: list[str] = []
        self._holds_screen_lock = False
        self._data_lock = threading.Lock()
        self._pending_scroll_delta = 0
        self._scroll_lock = threading.Lock()
        self._previous_active_window_on_mac = None

        self.shared_state = shared_state
        self.input_loop = input_loop

        self.is_visible = False
        self._is_visible_flag = False
        self._last_mouse_pos = None
        self._last_cursor_xy = None
        self._last_cursor_move_ts = time.monotonic()
        self._empty_since = None
        self._move_timer = QTimer(self)
        self._move_timer.timeout.connect(self._move_timer_tick)
        self._move_timer.start(16)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_latest_data_loop)
        self.timer.start(50)

        self.is_calibrated = False
        self.header_chars_per_line = 50
        self.def_chars_per_line = 50
        self._fg_color_80 = config.color_foreground
        self._fg_color_70 = config.color_foreground
        self._fg_color_60 = config.color_foreground

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool |
            Qt.WindowType.X11BypassWindowManagerHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setStyleSheet("background: transparent;")

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        self.frame = QFrame()
        self._apply_frame_stylesheet()
        main_layout.addWidget(self.frame)

        self.content_layout = QVBoxLayout(self.frame)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.scroll_area.viewport().setStyleSheet("background: transparent; border: none;")

        self.scroll_content = QWidget()
        self.scroll_content.setStyleSheet("background: transparent; border: none;")
        scroll_content_layout = QVBoxLayout(self.scroll_content)
        scroll_content_layout.setContentsMargins(0, 0, 0, 0)
        scroll_content_layout.setSpacing(0)

        self.display_label = QLabel()
        self.display_label.setWordWrap(True)
        self.display_label.setTextFormat(Qt.TextFormat.RichText)
        self.display_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll_content_layout.addWidget(self.display_label)

        self.scroll_area.setWidget(self.scroll_content)
        self.content_layout.addWidget(self.scroll_area)

        self.hide()

    @staticmethod
    def _blend_color_hex(fg_hex: str, bg_hex: str, alpha: float) -> str:
        fg = QColor(fg_hex)
        bg = QColor(bg_hex)
        r = int(round(fg.red() * alpha + bg.red() * (1.0 - alpha)))
        g = int(round(fg.green() * alpha + bg.green() * (1.0 - alpha)))
        b = int(round(fg.blue() * alpha + bg.blue() * (1.0 - alpha)))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _update_blended_colors(self):
        self._fg_color_80 = self._blend_color_hex(config.color_foreground, config.color_background, 0.8)
        self._fg_color_70 = self._blend_color_hex(config.color_foreground, config.color_background, 0.7)
        self._fg_color_60 = self._blend_color_hex(config.color_foreground, config.color_background, 0.6)

    def _apply_frame_stylesheet(self):
        bg_color = QColor(config.color_background)
        r, g, b = bg_color.red(), bg_color.green(), bg_color.blue()
        a = config.background_opacity
        self._update_blended_colors()
        self.frame.setStyleSheet(f"""
            QFrame {{
                background-color: rgba({r}, {g}, {b}, {a});
                color: {config.color_foreground};
                border-radius: 8px;
                border: 1px solid #555;
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollArea > QWidget > QWidget {{
                background: transparent;
                border: none;
            }}
            QLabel {{
                background-color: transparent;
                border: none;
                font-family: "{config.font_family}";
            }}
            hr {{
                border: none;
                height: 1px;
            }}
        """)

    def _calibrate_empirically(self):
        logger.debug("--- Calibrating Font Metrics Empirically (One-Time) ---")

        # Log font info
        actual_font = self.display_label.font()
        font_info = QFontInfo(actual_font)
        logger.debug(f"[FONT DEBUG] Requested font family: '{config.font_family}' (or default)")
        logger.debug(f"[FONT DEBUG]   -> Actual resolved font family: '{font_info.family()}'")
        logger.debug(f"[FONT DEBUG]   -> Actual style name: '{font_info.styleName()}'")
        logger.debug(f"[FONT DEBUG]   -> Actual point size: {font_info.pointSize()}")
        logger.debug(f"[FONT DEBUG]   -> Actual pixel size: {font_info.pixelSize()}")
        logger.debug(f"[FONT DEBUG]   -> Is it bold? {font_info.bold()}")

        margins = self.content_layout.contentsMargins()
        border_width = 1
        horizontal_padding = margins.left() + margins.right() + (border_width * 2)

        max_popup_width = max(200, int(config.max_popup_width))
        self.max_content_width = max(100, max_popup_width - horizontal_padding)

        header_font = QFont(config.font_family)
        header_font.setPixelSize(config.font_size_header)
        header_metrics = QFontMetrics(header_font)
        self.header_chars_per_line = self._find_chars_for_width(header_metrics, "Header")

        def_font = QFont(config.font_family)
        def_font.setPixelSize(config.font_size_definitions)
        def_metrics = QFontMetrics(def_font)
        self.def_chars_per_line = self._find_chars_for_width(def_metrics, "Definition")

        logger.debug(f"[CALIBRATE] Max content width: {self.max_content_width}px")
        logger.debug(f"[CALIBRATE] Empirically found {self.header_chars_per_line} header chars/line")
        logger.debug(f"[CALIBRATE] Empirically found {self.def_chars_per_line} definition chars/line")
        self._update_blended_colors()
        self.is_calibrated = True

    def _find_chars_for_width(self, metrics: QFontMetrics, name: str) -> int:
        low = 1
        high = 500
        best_fit = 1

        while low <= high:
            mid = (low + high) // 2
            if mid == 0: break

            test_string = 'x' * mid
            current_width = metrics.horizontalAdvance(test_string)

            if current_width <= self.max_content_width:
                best_fit = mid
                low = mid + 1
            else:
                high = mid - 1

        return best_fit if best_fit > 0 else 50

    def set_latest_data(self, data):
        with self._data_lock:
            self._latest_data = data

    def get_latest_data(self):
        with self._data_lock:
            return self._latest_data

    def is_popup_visible(self) -> bool:
        """Thread-safe visibility check without touching Qt widget state."""
        return self._is_visible_flag

    def request_scroll(self, delta_y: int):
        """Queue a vertical scroll delta safely from any thread."""
        if not self._is_visible_flag or delta_y == 0:
            return
        with self._scroll_lock:
            self._pending_scroll_delta += delta_y

    def _apply_pending_scroll(self):
        with self._scroll_lock:
            delta_y = self._pending_scroll_delta
            self._pending_scroll_delta = 0
        if delta_y == 0 or not self.is_visible:
            return
        vbar = self.scroll_area.verticalScrollBar()
        if delta_y > 0 and self._lazy_pending_sections:
            if vbar.maximum() == 0 or (vbar.value() + delta_y) >= vbar.maximum() * 0.60:
                for _ in range(2):
                    if not self._lazy_pending_sections:
                        break
                    self._lazy_rendered_sections.append(self._lazy_pending_sections.pop(0))
                full_html = "".join(self._lazy_rendered_sections)
                self._last_html = full_html
                self.display_label.setUpdatesEnabled(False)
                self.display_label.setText(full_html)
                self.display_label.setUpdatesEnabled(True)
                vbar.setValue(vbar.value() + delta_y)
                return
        new_value = max(vbar.minimum(), min(vbar.maximum(), vbar.value() + delta_y))
        vbar.setValue(new_value)

    def _estimate_min_height(self, full_html: str) -> int:
        chars_per_line = max(1, self.def_chars_per_line)
        line_height = max(1, int(config.font_size_definitions * 1.15))
        total_lines = 0
        for segment in _HTML_BREAK_RE.split(full_html):
            plain_len = len(_HTML_TAG_RE.sub('', segment))
            if plain_len <= 0:
                continue
            total_lines += 1 + (plain_len // chars_per_line)
        hr_count = full_html.count('<hr')
        return total_lines * line_height + hr_count * 4

    def _move_timer_tick(self):
        mouse_pos = QCursor.pos()
        mp = (mouse_pos.x(), mouse_pos.y())
        if mp != self._last_cursor_xy:
            self._last_cursor_xy = mp
            self._last_cursor_move_ts = time.monotonic()

        latest_data = self.get_latest_data()
        hotkey_active = self.input_loop.is_virtual_hotkey_down() and config.is_enabled
        if not hotkey_active:
            self._empty_since = None
            self.hide_popup()
        elif not latest_data:
            if self.is_visible:
                if self._empty_since is None:
                    self._empty_since = time.monotonic()
                elif (time.monotonic() - self._empty_since) >= 0.15:
                    self.hide_popup()
        elif self.is_visible or self._last_latest_data == latest_data:
            self._empty_since = None
            self.show_popup()

        if self.is_visible:
            if self._last_mouse_pos is None:
                self.move_to(mp[0], mp[1])
                self._last_mouse_pos = mp
            else:
                dx = mp[0] - self._last_mouse_pos[0]
                dy = mp[1] - self._last_mouse_pos[1]
                if abs(dx) > 1 or abs(dy) > 1:
                    self.move_to(mp[0], mp[1])
                    self._last_mouse_pos = mp

        self._apply_pending_scroll()

    def process_latest_data_loop(self):
        if not self.is_calibrated:
            self._calibrate_empirically()

        latest_data = self.get_latest_data()
        if latest_data != self._last_latest_data:
            if not latest_data:
                # Apply empty/None promptly without blocking hiding
                self._last_latest_data = latest_data
                self._lazy_rendered_sections = []
                self._lazy_pending_sections = []
            else:
                debounce_sec = max(0, int(config.hover_debounce_ms)) / 1000.0
                if (time.monotonic() - self._last_cursor_move_ts) >= debounce_sec:
                    sections, _ = self._calculate_content_sections(latest_data)
                    if sections:
                        initial_sections = []
                        remaining_sections = []
                        cumulative_chars = 0
                        for idx, section in enumerate(sections):
                            initial_sections.append(section)
                            cumulative_chars += section[1]
                            if cumulative_chars >= 700:
                                remaining_sections = sections[idx + 1:]
                                break
                        self._lazy_rendered_sections = [s[0] for s in initial_sections]
                        self._lazy_pending_sections = [s[0] for s in remaining_sections]
                        full_html = "".join(self._lazy_rendered_sections)
                        target_size = QSize(
                            max(200, int(config.max_popup_width)),
                            max(50, int(config.max_popup_height)),
                        )
                        if target_size != self._last_size:
                            self.setFixedSize(target_size)
                            self._last_size = target_size

                        if full_html != self._last_html:
                            self.display_label.setUpdatesEnabled(False)
                            self.display_label.setText(full_html)
                            self.display_label.setUpdatesEnabled(True)
                            self._last_html = full_html
                            self.scroll_area.verticalScrollBar().setValue(0)
                            with self._scroll_lock:
                                self._pending_scroll_delta = 0
                    self._last_latest_data = latest_data

    def _render_kanji_entry(self, entry: KanjiEntry):
        # Colors and sizes from config
        c_word = config.color_highlight_word
        c_read = config.color_highlight_reading
        c_text = config.color_foreground
        fs_head = config.font_size_header
        fs_def = config.font_size_definitions
        show_details = config.show_examples or config.show_components

        readings_str = ", ".join(entry.readings)
        readings_str = f"[{readings_str}]"

        header_html = f"""
                    <span style="font-size:{fs_head}px; color:{c_word}; padding-right: 8px;">{entry.character}</span>
                    <span style="font-size:{fs_head - 2}px; color:{c_read};"> {readings_str}</span>
        """

        meanings_str = ", ".join(entry.meanings)
        meanings_html = f'<span style="font-size:{fs_def}px; color:{c_text};"> {meanings_str}</span>'
        if not config.compact_mode:
            meanings_html = f'<span style="font-size:{fs_def}px; color:{c_text};"> [字]</span><div>{meanings_html}</div>'

        examples_html = ""
        if config.show_examples:
            ex_parts = []
            for ex in entry.examples:
                part = (f"<span style='font-size:{fs_head - 2}px; color:{c_word}'>{ex['w']}</span> "
                        f"<span style='font-size:{fs_def}px; color:{c_read}'>[{ex['r']}]</span> "
                        f"<span style='font-size:{fs_def}px; color:{c_text}'>{ex['m']}</span>")
                ex_parts.append(part)
            if ex_parts:
                examples_html = f'<div>' \
                                f'{"; ".join(ex_parts)}</div>'

        components_html = ""
        if config.show_components:
            comp_parts = []
            for c in entry.components:
                part = (f"<span style='font-size:{fs_def}px; color:{c_word}'>{c.get('c', '')}</span> "
                        f"<span style='font-size:{fs_def}px; color:{c_text}'>{c.get('m', '')}</span>")
                comp_parts.append(part)
            if comp_parts:
                components_html = f'<div>{", ".join(comp_parts)}</div>'

        return f"""
        <div style="border: 1px solid {config.color_highlight_word};">
            {header_html}
            {meanings_html}
            {examples_html}
            {components_html}
        </div>
        """

    @staticmethod
    def _plain_char_count(html_chunk: str) -> int:
        return len(html.unescape(_HTML_TAG_RE.sub('', html_chunk)))

    def _calculate_content_sections(self, entries: Optional[List[DictionaryEntry]]) -> tuple[
        Optional[list[tuple[str, int]]], Optional[int]]:
        if not self.is_calibrated: return None, None
        if not entries: return None, None

        sections: list[tuple[str, int]] = []
        max_ratio = 0.0

        for i, entry in enumerate(entries):
            hr_html = '<hr style="margin-top: 0px; margin-bottom: 0px;">' if i > 0 else ''

            if isinstance(entry, KanjiEntry):
                header_definition = ', '.join(
                    entry.meanings) if config.show_examples or config.show_components else '[字]'
                header_text_calc = f"{entry.character} {', '.join(entry.readings)} {header_definition}"
                max_ratio = max(max_ratio, len(header_text_calc) / self.header_chars_per_line)

                max_ratio = max(max_ratio, 0.7)

                kanji_html = f"{hr_html}{self._render_kanji_entry(entry)}"
                sections.append((kanji_html, self._plain_char_count(kanji_html)))
                continue

            header_text_calc = entry.written_form
            if entry.reading: header_text_calc += f" [{entry.reading}]"
            header_ratio = len(header_text_calc) / self.header_chars_per_line
            max_ratio = max(max_ratio, header_ratio)

            # --- HTML construction ---
            header_html = f'<span style="color: {config.color_highlight_word}; font-size:{config.font_size_header}px;">{entry.written_form}</span>'
            if entry.reading: header_html += f' <span style="color: {config.color_highlight_reading}; font-size:{config.font_size_header - 2}px;">[{entry.reading}]</span>'
            if entry.deconjugation_process and config.show_deconjugation:
                deconj_str = " ← ".join(p for p in entry.deconjugation_process if p)
                if deconj_str:
                    header_html += f' <span style="color:{self._fg_color_80}; font-size:{config.font_size_definitions - 2}px;">({deconj_str})</span>'
            if config.show_frequency and entry.freq < 999_999:
                header_html += f' <span style="color:{self._fg_color_60}; font-size:{config.font_size_definitions - 2}px;">#{entry.freq}</span>'
            entry_def_parts_calc = []

            # Group consecutive/same-dict senses in order of appearance
            dict_groups = []
            group_index = {}
            for sense in entry.senses:
                d_name = str(sense.get('dict_name') or MAIN_DICT_NAME)
                if d_name not in group_index:
                    group_index[d_name] = len(dict_groups)
                    dict_groups.append((d_name, []))
                dict_groups[group_index[d_name]][1].append(sense)

            show_dict_headers = (
                len(dict_groups) > 1
                or (len(dict_groups) == 1 and dict_groups[0][0] != MAIN_DICT_NAME)
            )

            group_htmls = []
            for g_idx, (d_name, group_senses) in enumerate(dict_groups):
                group_parts_html = []
                group_parts_calc = []
                header_line = None
                if show_dict_headers:
                    escaped_name = html.escape(d_name)
                    label_text = f"{d_name}:"
                    header_line = f'<b>{escaped_name}:</b>'
                    group_parts_html.append(header_line)
                    group_parts_calc.append(label_text)

                total_gloss_count = sum(len(s.get('glosses', [])) for s in group_senses)
                is_non_main = (d_name != MAIN_DICT_NAME)

                for idx, sense in enumerate(group_senses):
                    glosses = sense.get('glosses', [])
                    glosses_str = ""
                    if glosses:
                        raw_glosses = glosses if config.show_all_glosses else [glosses[0]]
                        glosses_str = ", ".join(str(g) for g in raw_glosses)
                    glosses_html = html.escape(glosses_str).replace("\n", "<br>")
                    pos_list = sense.get('pos', [])
                    tags_list = sense.get('tags', [])
                    if is_non_main:
                        show_num = config.show_all_glosses and (len(group_senses) > 1 or total_gloss_count > 1)
                    else:
                        show_num = config.show_all_glosses
                    sense_calc = f"({idx + 1})" if show_num else ""
                    sense_html = f"<b>({idx + 1})</b> " if show_num else ""
                    if config.show_pos and pos_list:
                        pos_str = f' ({", ".join(pos_list)})'
                        sense_calc += pos_str
                        sense_html += f'<span style="color:{self._fg_color_70};"><i>{html.escape(pos_str)}</i></span> '
                    if config.show_tags and tags_list:
                        tags_str = f' [{", ".join(tags_list)}]'
                        sense_calc += tags_str
                        sense_html += f'<span style="color:{self._fg_color_70}; font-size:{config.font_size_definitions - 2}px;">{html.escape(tags_str)}</span> '
                    if "\n" in glosses_str:
                        for line in glosses_str.split("\n"):
                            group_parts_calc.append(line)
                    else:
                        sense_calc += glosses_str
                        group_parts_calc.append(sense_calc)
                    sense_html += glosses_html
                    group_parts_html.append(sense_html)

                if config.compact_mode and not show_dict_headers:
                    group_html = "; ".join(group_parts_html)
                elif config.compact_mode and show_dict_headers:
                    # Keep senses compact on lines under each bold dict sub-header
                    if len(group_parts_html) > 1:
                        group_html = f"{header_line} {'; '.join(group_parts_html[1:])}"
                    else:
                        group_html = header_line
                else:
                    group_html = "<br>".join(group_parts_html)
                group_htmls.append(group_html)
                entry_def_parts_calc.extend(group_parts_calc)

            if config.compact_mode and not show_dict_headers:
                def_ratio = len("; ".join(entry_def_parts_calc)) / self.def_chars_per_line
                max_ratio = max(max_ratio, def_ratio)
            else:
                for def_text_calc in entry_def_parts_calc:
                    def_ratio = len(def_text_calc) / self.def_chars_per_line
                    max_ratio = max(max_ratio, def_ratio)

            definitions_separator = " " if (config.compact_mode and not show_dict_headers) else "<br>"
            first_section = (
                f'{hr_html}{header_html}{definitions_separator}'
                f'<span style="font-size:{config.font_size_definitions}px;">{group_htmls[0]}</span>'
            )
            sections.append((first_section, self._plain_char_count(first_section)))
            for subsequent_dict_html in group_htmls[1:]:
                section = (
                    f'<span style="font-size:{config.font_size_definitions}px;">'
                    f'<br>{subsequent_dict_html}</span>'
                )
                sections.append((section, self._plain_char_count(section)))

        min_content_width = min(200, self.max_content_width)
        optimal_content_width = self.max_content_width * min(1.0, max_ratio)
        optimal_content_width = max(min_content_width, min(self.max_content_width, optimal_content_width))
        content_width = int(optimal_content_width)

        return sections, content_width

    def _calculate_content_and_size_char_count(self, entries: Optional[List[DictionaryEntry]]) -> tuple[
        Optional[str], Optional[int]]:
        sections, content_width = self._calculate_content_sections(entries)
        if not sections:
            return None, None
        return "".join(section[0] for section in sections), content_width

    def move_to(self, x, y):
        cursor_point = QPoint(x, y)
        screen = QApplication.screenAt(cursor_point) or QApplication.primaryScreen()
        screen_geo = screen.geometry()
        popup_size = self.size()
        offset = 15

        ratio = screen.devicePixelRatio()
        x, y = magpie_manager.transform_raw_to_visual((int(x), int(y)), ratio)

        # --- Positioning logic based on mode ---
        mode = config.popup_position_mode

        if mode == 'visual_novel_mode':
            # --- Vertical Position (VN Mode) ---
            screen_height = screen_geo.height()
            cursor_y_in_screen = y - screen_geo.top()
            is_below = True
            if cursor_y_in_screen > (2 * screen_height / 3):  # Lower third
                is_below = False  # Place above
            elif cursor_y_in_screen < (screen_height / 3):  # Upper third
                is_below = True  # Place below
            else:  # Middle third
                is_below = cursor_y_in_screen < (screen_height / 2)
            final_y = (y + offset) if is_below else (y - popup_size.height() - offset)

            # Vertical Push
            if final_y < screen_geo.top(): final_y = screen_geo.top()
            if final_y + popup_size.height() > screen_geo.bottom():
                final_y = screen_geo.bottom() - popup_size.height()

            # --- Horizontal Position (VN Mode) ---
            screen_width = screen_geo.width()
            cursor_x_in_screen = x - screen_geo.left()
            # Define anchor points for interpolation
            pos_right = x + offset
            pos_center = x - popup_size.width() / 2.0
            pos_left = x - popup_size.width() - offset

            # Interpolate smoothly between right, center, and left alignment
            if cursor_x_in_screen < screen_width / 2.0:
                ratio = cursor_x_in_screen / (screen_width / 2.0)
                final_x = pos_right * (1 - ratio) + pos_center * ratio
            else:
                ratio = (cursor_x_in_screen - (screen_width / 2.0)) / (screen_width / 2.0)
                final_x = pos_center * (1 - ratio) + pos_left * ratio

        elif mode == 'flip_horizontally':
            # X: Flip, Y: Push
            preferred_x = x + offset
            final_x = preferred_x if preferred_x + popup_size.width() <= screen_geo.right() else x - popup_size.width() - offset

            final_y = y + offset
            if final_y + popup_size.height() > screen_geo.bottom(): final_y = screen_geo.bottom() - popup_size.height()
            if final_y < screen_geo.top(): final_y = screen_geo.top()

        elif mode == 'flip_vertically':
            # X: Push, Y: Flip
            final_x = x + offset
            if final_x + popup_size.width() > screen_geo.right(): final_x = screen_geo.right() - popup_size.width()
            if final_x < screen_geo.left(): final_x = screen_geo.left()

            preferred_y = y + offset
            final_y = preferred_y if preferred_y + popup_size.height() <= screen_geo.bottom() else y - popup_size.height() - offset

        else:  # 'flip_both'
            # X: Flip
            preferred_x = x + offset
            final_x = preferred_x if preferred_x + popup_size.width() <= screen_geo.right() else x - popup_size.width() - offset

            # Y: Flip
            preferred_y = y + offset
            final_y = preferred_y if preferred_y + popup_size.height() <= screen_geo.bottom() else y - popup_size.height() - offset

        # Final clamp to ensure the popup is always fully visible.
        # This acts as a safeguard against any edge cases.
        final_x = max(screen_geo.left(), min(final_x, screen_geo.right() - popup_size.width()))
        final_y = max(screen_geo.top(), min(final_y, screen_geo.bottom() - popup_size.height()))

        self.move(int(final_x), int(final_y))

    def hide_popup(self):
        # logger.debug(f"hide_popup triggered while visibility:{self.is_visible}")
        if not self.is_visible:
            return
        self.hide()
        self.is_visible = False
        self._is_visible_flag = False
        self._last_mouse_pos = None
        self._empty_since = None
        QTimer.singleShot(50, lambda: self._release_lock_safely())  # prevent popup from being screenshotted
        self._restore_focus_on_mac()

    def _release_lock_safely(self):
        if self.is_visible or not self._holds_screen_lock:
            return
        logger.debug("hide_popup releasing lock...")
        try:
            self.shared_state.screen_lock.release()
        except RuntimeError:
            pass
        finally:
            self._holds_screen_lock = False
        logger.debug("...successfully released lock by hide_popup")

    def show_popup(self):
        # logger.debug(f"show_popup triggered while visibility:{self.is_visible}")
        if self.is_visible:
            return
        if not self._holds_screen_lock:
            logger.debug("show_popup acquiring lock...")
            if not self.shared_state.screen_lock.acquire(blocking=False):
                return
            self._holds_screen_lock = True
            logger.debug("...successfully acquired lock by show_popup")

        self._store_active_window_on_mac()
        mouse_pos = QCursor.pos()
        pos_tuple = (mouse_pos.x(), mouse_pos.y())
        self.move_to(pos_tuple[0], pos_tuple[1])
        self._last_mouse_pos = pos_tuple
        self.show()
        if IS_MACOS:
            self.raise_()

        self.is_visible = True
        self._is_visible_flag = True

    def reapply_settings(self):
        logger.debug("Popup: Re-applying settings and triggering font recalibration.")
        self._apply_frame_stylesheet()
        # By setting is_calibrated to False, the main loop will automatically
        # run _calibrate_empirically() again with the new font settings.
        self.is_calibrated = False
        self._last_html = None
        self._last_latest_data = None
        self._last_size = None

    def _store_active_window_on_mac(self):
        """Store the currently active window for focus restoration (macOS only)."""
        if not IS_MACOS or not Quartz:
            return

        try:
            # Get the currently active application
            active_app = Quartz.NSWorkspace.sharedWorkspace().frontmostApplication()
            if active_app:
                # Store the application reference instead of trying to get the window
                # We'll use the application to restore focus later
                self._previous_active_window_on_mac = active_app
        except Exception as e:
            logger.warning(f"Failed to store active window: {e}")
            self._previous_active_window_on_mac = None

    def _restore_focus_on_mac(self):
        """Restore focus to the previously active application (macOS only)."""
        if not IS_MACOS or not Quartz or not self._previous_active_window_on_mac:
            return

        try:
            # Activate the previously active application
            self._previous_active_window_on_mac.activateWithOptions_(Quartz.NSApplicationActivateAllWindows)
        except Exception as e:
            logger.warning(f"Failed to restore focus: {e}")
        finally:
            # Clear the stored application reference
            self._previous_active_window_on_mac = None
