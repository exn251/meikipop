# meikipop/config/config.py
import configparser
import json
import logging
import os
import sys

from meikipop.utils.paths import paths

logger = logging.getLogger(__name__)

APP_NAME = "meikipop"
APP_VERSION = "2.1.2"
MAX_DICT_ENTRIES = 10
IS_LINUX = sys.platform.startswith('linux')
IS_WINDOWS = sys.platform.startswith('win')
IS_MACOS = sys.platform.startswith('darwin')
# todo should we use this instead?: IS_WAYLAND = IS_LINUX and bool(os.environ.get('WAYLAND_DISPLAY'))
IS_WAYLAND = IS_LINUX and os.environ.get('XDG_SESSION_TYPE', '').lower() == 'wayland'

# Force xwayland so windows can pop up in arbitary locations
if IS_WAYLAND:
    os.environ['QT_QPA_PLATFORM'] = 'xcb'

CONFIG_PATH = paths.config_path
DICT_PATH = paths.dictionary_path
HOSHIDICTS_DIR = paths.hoshidicts_dir
DICTIONARIES_MANIFEST_PATH = paths.dictionaries_manifest_path

MAIN_DICT_ID = "main-pkl"
MAIN_DICT_NAME = "Main Dictionary"
VALID_DICT_KINDS = ("pkl", "term", "freq", "pitch", "kanji")


def default_main_dict_entry() -> dict:
    return {
        "id": MAIN_DICT_ID,
        "name": MAIN_DICT_NAME,
        "kind": "pkl",
        "path": DICT_PATH,
        "enabled": True,
        "revision": "",
    }

class Config:
    _instance = None

    _SCHEMA = {
        'Settings': {
            'hotkey': 'shift',
            'scroll_hotkey': 'ctrl+wheel',
            'pause_hotkey': '',
            'scan_region': 'cursor',
            'cursor_scan_width': 450,
            'cursor_scan_height': 350,
            'cursor_scan_anchor': 'center',
            'cursor_scan_margin': 40,
            'max_lookup_length': 25,
            'glens_low_bandwidth': False,
            'ocr_provider': 'Chrome Screen AI (local)',
            'auto_scan_mode': True,
            'auto_scan_mode_lookups_without_hotkey': True,
            'auto_scan_interval_seconds': 1.0,
            'auto_scan_on_mouse_move': True,
            'hover_debounce_ms': 50,
            'magpie_compatibility': True,
            'japanese_only': True,
            'validated_dict_ts': -1
        },
        'Theme': {
            'theme_name': 'Washi Paper',
            'font_family': 'Yu Gothic UI',
            'font_size_definitions': 18,
            'font_size_header': 20,
            'compact_mode': False,
            'show_all_glosses': True,
            'show_deconjugation': True,
            'show_pos': False,
            'show_tags': True,
            'show_frequency': True,
            'show_kanji': False,
            'show_examples': True,
            'show_components': True,
            'color_background': '#F7F3EB',
            'color_foreground': '#2A241E',
            'color_highlight_word': '#824E1E',
            'color_highlight_reading': '#6B5E52',
            'background_opacity': 255,
            'popup_position_mode': 'flip_horizontally',
            'max_popup_width': 450,
            'max_popup_height': 400,
            'max_popup_entries': 3
        }
    }

    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
            cls._instance._load()
        return cls._instance

    def _load(self):
        parser = configparser.ConfigParser()
        found = parser.read(CONFIG_PATH, encoding='utf-8')

        for section, settings in self._SCHEMA.items():
            for key, default in settings.items():
                if parser.has_option(section, key):
                    if isinstance(default, bool):
                        val = parser.getboolean(section, key)
                    elif isinstance(default, int):
                        val = parser.getint(section, key)
                    elif isinstance(default, float):
                        val = parser.getfloat(section, key)
                    else:
                        val = parser.get(section, key)
                else:
                    val = default
                setattr(self, key, val)

        self.is_enabled = True
        self.dictionaries = self._load_dictionaries()
        if found:
            logger.info(f"Configuration loaded from '{CONFIG_PATH}'.")
        else:
            logger.info(f"No configuration found at '{CONFIG_PATH}'. A new one will be created with default values.")

    def _load_dictionaries(self) -> list[dict]:
        items: list[dict] = []
        if os.path.isfile(DICTIONARIES_MANIFEST_PATH):
            try:
                with open(DICTIONARIES_MANIFEST_PATH, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    for entry in raw:
                        if not isinstance(entry, dict):
                            continue
                        dict_id = str(entry.get("id", "")).strip()
                        name = str(entry.get("name", "")).strip()
                        kind = str(entry.get("kind", "")).strip()
                        path = str(entry.get("path", "")).strip()
                        if not dict_id or not name or kind not in VALID_DICT_KINDS:
                            continue
                        if dict_id == MAIN_DICT_ID:
                            path = DICT_PATH
                            kind = "pkl"
                        items.append({
                            "id": dict_id,
                            "name": name,
                            "kind": kind,
                            "path": path,
                            "enabled": bool(entry.get("enabled", True)),
                            "revision": str(entry.get("revision", "") or ""),
                        })
            except Exception as e:
                logger.warning(f"Failed to load dictionary manifest '{DICTIONARIES_MANIFEST_PATH}': {e}")

        if not any(d["id"] == MAIN_DICT_ID for d in items):
            items.insert(0, default_main_dict_entry())

        return items

    def save_dictionaries(self):
        os.makedirs(os.path.dirname(DICTIONARIES_MANIFEST_PATH), exist_ok=True)
        with open(DICTIONARIES_MANIFEST_PATH, 'w', encoding='utf-8') as f:
            json.dump(self.dictionaries, f, ensure_ascii=False, indent=2)
        logger.info(f"Dictionary manifest saved to '{DICTIONARIES_MANIFEST_PATH}'.")

    def save(self):
        parser = configparser.ConfigParser()
        for section, settings in self._SCHEMA.items():
            parser.add_section(section)
            for key in settings:
                val = getattr(self, key)
                parser.set(section, key, str(val).lower() if isinstance(val, bool) else str(val))

        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            parser.write(f)
        self.save_dictionaries()
        logger.info(f"Settings saved to '{CONFIG_PATH}'.")


config = Config()