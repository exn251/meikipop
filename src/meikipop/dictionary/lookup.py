# lookup.py
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from meikipop.config.config import (
    config,
    MAX_DICT_ENTRIES,
    DICT_PATH,
    MAIN_DICT_ID,
    MAIN_DICT_NAME,
)
from meikipop.dictionary.customdict import (
    Dictionary,
    WRITTEN_FORM_INDEX,
    READING_INDEX,
    FREQUENCY_INDEX,
    ENTRY_ID_INDEX,
    DEFAULT_FREQ,
)
from meikipop.dictionary.deconjugator import Deconjugator, Form
from meikipop.dictionary.hoshidicts_backend import HoshiDictsBackend

KANJI_REGEX = re.compile(r'[\u4e00-\u9faf]')
_WHITESPACE_RE = re.compile(r'\s+')
_HORIZONTAL_WS_RE = re.compile(r'[ \t\f\v]+')
_STANDALONE_MARKER_RE = re.compile(r'^[\u2460-\u2473]$')
_BLOCK_TAGS = frozenset({"ol", "ul", "li", "div", "p", "table", "tr", "tbody", "thead"})
_SKIP_TAGS = frozenset({"rp", "rt", "img", "script", "style"})
_INLINE_BLOCK_PAD_TAGS = frozenset({"div", "p", "li", "tr", "td", "th", "h1", "h2", "h3", "h4"})
_HOSHI_MARKER_FILES = ("index.json", "phf.table")


def resolve_hoshi_dict_path(path: str) -> str:
    """Resolve a HoshiDicts folder path, descending one level if files are nested inside <title>/."""
    if not path or not os.path.isdir(path):
        return path
    for marker in _HOSHI_MARKER_FILES:
        if os.path.isfile(os.path.join(path, marker)):
            return path
    try:
        for entry in sorted(os.scandir(path), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            for marker in _HOSHI_MARKER_FILES:
                if os.path.isfile(os.path.join(entry.path, marker)):
                    return entry.path
    except OSError:
        pass
    return path
JAPANESE_SEPARATORS = {
    "、", "。", "「", "」", "｛", "｝", "（", "）", "【", "】",
    "『", "』", "〈", "〉", "《", "》", "：", "・", "／",
    "…", "︙", "‥", "︰", "＋", "＝", "－", "÷", "？", "！",
    "．", "～", "―", "!", "?",
}

logger = logging.getLogger(__name__)


def _clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _clean_multiline_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in normalized.split("\n"):
        cleaned = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(_merge_standalone_markers(lines))


def _merge_standalone_markers(lines: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _STANDALONE_MARKER_RE.match(line) and i + 1 < len(lines):
            out.append(f"{line} {lines[i + 1]}")
            i += 2
        else:
            out.append(line)
            i += 1
    return out


def _is_gloss_list_node(node: Any) -> bool:
    """Return True for list-style gloss dicts (e.g. wty-ja-en top-level ol[data.content='glosses'])."""
    if isinstance(node, dict):
        if node.get("type") == "structured-content":
            return _is_gloss_list_node(node.get("content"))
        tag = str(node.get("tag", "")).lower()
        return tag in ("ol", "ul")
    if isinstance(node, list):
        has_gloss_ol = False
        has_other_block = False
        for child in node:
            if not isinstance(child, dict):
                continue
            tag = str(child.get("tag", "")).lower()
            data = child.get("data")
            dc = data.get("content", "") if isinstance(data, dict) else ""
            if tag == "ol" and dc == "glosses":
                has_gloss_ol = True
            elif tag in ("ol", "ul"):
                has_gloss_ol = True
            elif tag in ("div", "p") and dc != "related-words":
                has_other_block = True
        return has_gloss_ol and not has_other_block
    return False


def _article_lines(node: Any) -> List[str]:
    """Extract logical text lines from a rich structured-content article."""
    if node is None:
        return []
    if isinstance(node, str):
        return [l for l in (_HORIZONTAL_WS_RE.sub(" ", s).strip() for s in node.replace("\r\n", "\n").replace("\r", "\n").split("\n")) if l]
    if isinstance(node, (int, float, bool)):
        s = _clean_text(str(node))
        return [s] if s else []
    if isinstance(node, list):
        lines: List[str] = []
        inline_buf: List[str] = []

        def _flush_buf():
            if inline_buf:
                merged = _clean_text("".join(inline_buf))
                inline_buf.clear()
                if merged:
                    lines.append(merged)

        for child in node:
            if isinstance(child, dict):
                tag = str(child.get("tag", "")).lower()
                if tag in _SKIP_TAGS:
                    continue
                if tag == "br":
                    _flush_buf()
                    continue
                if tag in _BLOCK_TAGS:
                    _flush_buf()
                    lines.extend(_article_lines(child))
                    continue
                if child.get("type") == "structured-content":
                    _flush_buf()
                    lines.extend(_article_lines(child.get("content")))
                    continue
            inline_part = _inline_text(child)
            if "\n" in inline_part:
                parts = inline_part.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                inline_buf.append(parts[0])
                _flush_buf()
                for mid in parts[1:-1]:
                    m = _HORIZONTAL_WS_RE.sub(" ", mid).strip()
                    if m:
                        lines.append(m)
                inline_buf.append(parts[-1])
            else:
                inline_buf.append(inline_part)
        _flush_buf()
        return lines
    if isinstance(node, dict):
        node_type = node.get("type")
        if node_type == "text":
            return _article_lines(str(node.get("text", "")))
        if node_type == "image":
            return []
        if node_type == "structured-content":
            return _article_lines(node.get("content"))
        tag = str(node.get("tag", "")).lower()
        if tag in _SKIP_TAGS:
            return []
        if tag == "br":
            return []
        content = node.get("content")
        if tag in _BLOCK_TAGS:
            return _article_lines(content)
        if "content" in node:
            if _contains_block_tag(content):
                return _article_lines(content)
            text = _clean_text(_inline_text(content))
            return [text] if text else []
        if "text" in node:
            return _article_lines(str(node.get("text", "")))
    return []


def _contains_block_tag(node: Any) -> bool:
    if isinstance(node, list):
        return any(_contains_block_tag(child) for child in node)
    if isinstance(node, dict):
        tag = str(node.get("tag", "")).lower()
        if tag in _BLOCK_TAGS:
            return True
        if "content" in node:
            return _contains_block_tag(node["content"])
    return False


def _inline_text(node: Any) -> str:
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, (int, float, bool)):
        return str(node)
    if isinstance(node, list):
        return "".join(_inline_text(child) for child in node)
    if isinstance(node, dict):
        tag = str(node.get("tag", "")).lower()
        if tag in _SKIP_TAGS:
            return ""
        if tag == "br":
            return " "
        node_type = node.get("type")
        if node_type == "text":
            return str(node.get("text", ""))
        if "content" in node:
            inner = _inline_text(node["content"])
            if tag in _INLINE_BLOCK_PAD_TAGS:
                return f" {inner} "
            return inner
        if "text" in node:
            return str(node.get("text", ""))
    return ""


def _extract_structured_content(node: Any) -> List[str]:
    if node is None:
        return []
    if isinstance(node, str):
        cleaned = _clean_text(node)
        return [cleaned] if cleaned else []
    if isinstance(node, (int, float, bool)):
        cleaned = _clean_text(str(node))
        return [cleaned] if cleaned else []
    if isinstance(node, list):
        out: List[str] = []
        for child in node:
            out.extend(_extract_structured_content(child))
        return out
    if isinstance(node, dict):
        node_type = node.get("type")
        if node_type == "text":
            cleaned = _clean_text(str(node.get("text", "")))
            return [cleaned] if cleaned else []
        if node_type == "image":
            return []
        if node_type == "structured-content":
            return _extract_structured_content(node.get("content"))

        tag = str(node.get("tag", "")).lower()
        if tag in _SKIP_TAGS:
            return []

        content = node.get("content")
        if tag in ("ol", "ul"):
            out = []
            children = content if isinstance(content, list) else ([content] if content is not None else [])
            for child in children:
                if isinstance(child, dict) and str(child.get("tag", "")).lower() == "li":
                    text = _clean_text(_inline_text(child.get("content")))
                    if text:
                        out.append(text)
                else:
                    out.extend(_extract_structured_content(child))
            return out

        if tag == "li":
            text = _clean_text(_inline_text(content))
            return [text] if text else []

        if tag == "div":
            data = node.get("data")
            data_content = data.get("content", "") if isinstance(data, dict) else ""
            if data_content == "related-words":
                text = _clean_text(_inline_text(content))
                return [text] if text else []
            if _contains_block_tag(content):
                return _extract_structured_content(content)
            text = _clean_text(_inline_text(content))
            return [text] if text else []

        if "content" in node:
            if _contains_block_tag(content):
                return _extract_structured_content(content)
            text = _clean_text(_inline_text(content))
            return [text] if text else []

        if "text" in node:
            text = _clean_text(str(node.get("text", "")))
            return [text] if text else []
    return []


def parse_yomitan_glossary_item(item: Any) -> List[str]:
    """Parse a single Yomitan/HoshiDicts glossary item into readable plain strings."""
    if item is None:
        return []
    if isinstance(item, str):
        stripped = item.strip()
        if not stripped:
            return []
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                cleaned = _clean_multiline_text(stripped)
                return [cleaned] if cleaned else []
            return parse_yomitan_glossary_item(parsed)
        cleaned = _clean_multiline_text(stripped)
        return [cleaned] if cleaned else []
    if isinstance(item, list):
        out: List[str] = []
        for elem in item:
            out.extend(parse_yomitan_glossary_item(elem))
        return out
    if isinstance(item, dict):
        node_type = item.get("type")
        if node_type == "text":
            cleaned = _clean_multiline_text(str(item.get("text", "")))
            return [cleaned] if cleaned else []
        if node_type == "structured-content":
            if _is_gloss_list_node(item):
                return _extract_structured_content(item)
            lines = _merge_standalone_markers(_article_lines(item.get("content")))
            return ["\n".join(lines)] if lines else []
        if _is_gloss_list_node(item):
            return _extract_structured_content(item)
        return _extract_structured_content(item)
    return []


def parse_yomitan_glossaries(items: Any) -> List[str]:
    """Parse a glossary list/value into non-empty readable gloss strings."""
    if items is None:
        return []
    raw_list = items if isinstance(items, list) else [items]
    out: List[str] = []
    for item in raw_list:
        for text in parse_yomitan_glossary_item(item):
            if text:
                out.append(text)
    return out


def _normalize_tag_list(value: Any) -> List[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [t for t in value.split() if t]
    if isinstance(value, list):
        out: List[str] = []
        for elem in value:
            if isinstance(elem, str) and elem.strip():
                out.append(elem.strip())
        return out
    return []


def _extract_hoshi_freq(res: dict, preferred_freq_names: List[str]) -> Optional[int]:
    freq_groups = res.get("frequencies") or []
    if not isinstance(freq_groups, list):
        return None

    by_name: Dict[str, int] = {}
    fallback_val: Optional[int] = None

    for grp in freq_groups:
        if not isinstance(grp, dict):
            continue
        dict_name = str(grp.get("dict_name") or grp.get("dictionary") or "").strip()
        vals: List[int] = []

        if isinstance(grp.get("frequencies"), list):
            for fobj in grp["frequencies"]:
                if isinstance(fobj, dict):
                    raw_v = fobj.get("value")
                    if isinstance(raw_v, (int, float)) and 0 < int(raw_v) < DEFAULT_FREQ:
                        vals.append(int(raw_v))
                elif isinstance(fobj, (int, float)) and 0 < int(fobj) < DEFAULT_FREQ:
                    vals.append(int(fobj))
        else:
            for key in ("value", "frequency", "freq"):
                raw_v = grp.get(key)
                if isinstance(raw_v, (int, float)) and 0 < int(raw_v) < DEFAULT_FREQ:
                    vals.append(int(raw_v))
                    break

        if not vals:
            continue
        best = min(vals)
        if dict_name and (dict_name not in by_name or best < by_name[dict_name]):
            by_name[dict_name] = best
        if fallback_val is None or best < fallback_val:
            fallback_val = best

    for name in preferred_freq_names:
        if name in by_name:
            return by_name[name]
    return fallback_val


def _extract_hoshi_senses(res: dict) -> List[dict]:
    raw_groups = res.get("glossaries")
    if raw_groups is None:
        raw_groups = res.get("glossary")
    if raw_groups is None:
        raw_groups = res.get("definitions")
    if not raw_groups:
        return []

    senses: List[dict] = []
    if isinstance(raw_groups, list):
        for grp in raw_groups:
            if not isinstance(grp, dict):
                glosses = parse_yomitan_glossaries(grp)
                if glosses:
                    senses.append({
                        'glosses': glosses,
                        'pos': [],
                        'tags': [],
                        'misc': [],
                        'dict_name': str(res.get("dict_name") or "HoshiDicts"),
                    })
                continue

            dict_name = str(
                grp.get("dict_name")
                or grp.get("dictionary")
                or res.get("dict_name")
                or "HoshiDicts"
            ).strip()
            gloss_field = grp.get("glossary")
            if gloss_field is None:
                gloss_field = grp.get("glosses")
            glosses = parse_yomitan_glossaries(gloss_field)
            if not glosses:
                continue

            tags = _normalize_tag_list(grp.get("definition_tags") or grp.get("tags"))
            pos = _normalize_tag_list(grp.get("pos") or grp.get("rules"))
            senses.append({
                'glosses': glosses,
                'pos': pos,
                'tags': tags,
                'misc': [],
                'dict_name': dict_name,
            })
    return senses


def normalize_hoshi_form(expression: str, reading: str) -> Tuple[str, str]:
    expr = (expression or "").strip()
    read = (reading or "").strip()
    if not read or read == expr or not KANJI_REGEX.search(expr):
        read = ""
    return expr, read


def normalize_hoshi_trace(trace: Any) -> Tuple[str, ...]:
    if not trace:
        return ()
    if isinstance(trace, (list, tuple)):
        return tuple(str(t).strip() for t in trace if t and str(t).strip())
    if isinstance(trace, str) and trace.strip():
        return (trace.strip(),)
    return ()


def calculate_entry_priority(
    written_form: str,
    freq: int,
    deconj_process: Tuple[str, ...],
    match_len: int,
    original_lookup: str,
) -> float:
    priority = float(match_len)

    # Frequency: log scale maps rank 1..999_999 evenly to ~0..10
    if freq < DEFAULT_FREQ and freq > 0:
        priority += 10.0 * (1.0 - math.log(freq) / math.log(DEFAULT_FREQ))

    # Kana vs kanji preference
    original_is_kana = not KANJI_REGEX.search(original_lookup)
    written_is_kana = not KANJI_REGEX.search(written_form) if written_form else True
    if original_is_kana and written_is_kana and not deconj_process:
        priority += 3.0

    # Deconjugation cost
    priority -= len(deconj_process)
    return priority


def merge_lookup_results(
    pkl_items: List[dict],
    hoshi_items: List[dict],
    dict_order: Dict[str, int],
    original_lookup: str,
    max_entries: int = MAX_DICT_ENTRIES,
) -> List["DictionaryEntry"]:
    """
    Merge normalized .pkl and HoshiDicts result dicts by (written_form, reading).

    - Senses stay tagged with `dict_name` and ordered by user's priority order.
    - When both sources match the same (written_form, reading):
      - Prefer HoshiDicts' trace when non-empty.
      - Prefer HoshiDicts' freq dict value when available, else .pkl's Jiten freq.
    - Rank final entries by (match_len DESC, priority DESC).
    """
    merged: Dict[Tuple[str, str], dict] = {}

    for item in pkl_items:
        key = (item['written_form'], item['reading'])
        if key not in merged:
            merged[key] = {
                'id': item['id'],
                'written_form': item['written_form'],
                'reading': item['reading'],
                'senses': list(item['senses']),
                'freq': item['freq'],
                'has_hoshi_freq': False,
                'deconjugation_process': item['deconjugation_process'],
                'match_len': item['match_len'],
                'priority': item['priority'],
            }
        else:
            cur = merged[key]
            if item['id'] != cur['id']:
                cur['senses'].extend(item['senses'])
            if item['priority'] > cur['priority']:
                cur['priority'] = item['priority']
                cur['id'] = item['id']
                cur['deconjugation_process'] = item['deconjugation_process']
            if item['freq'] < cur['freq']:
                cur['freq'] = item['freq']
            if item['match_len'] > cur['match_len']:
                cur['match_len'] = item['match_len']

    for item in hoshi_items:
        key = (item['written_form'], item['reading'])
        hoshi_freq = item.get('hoshi_freq')
        hoshi_trace = item.get('deconjugation_process') or ()
        hoshi_match_len = item.get('match_len', len(item['written_form']))

        if key not in merged:
            eff_freq = hoshi_freq if (hoshi_freq is not None and hoshi_freq < DEFAULT_FREQ) else DEFAULT_FREQ
            merged[key] = {
                'id': item.get('id', -1),
                'written_form': item['written_form'],
                'reading': item['reading'],
                'senses': list(item['senses']),
                'freq': eff_freq,
                'has_hoshi_freq': hoshi_freq is not None,
                'deconjugation_process': hoshi_trace,
                'match_len': hoshi_match_len,
                'priority': 0.0,
            }
        else:
            cur = merged[key]
            cur['senses'].extend(item['senses'])
            if hoshi_trace:
                cur['deconjugation_process'] = hoshi_trace
            if hoshi_freq is not None and hoshi_freq < DEFAULT_FREQ:
                if not cur['has_hoshi_freq'] or hoshi_freq < cur['freq']:
                    cur['freq'] = hoshi_freq
                    cur['has_hoshi_freq'] = True
            if hoshi_match_len > cur['match_len']:
                cur['match_len'] = hoshi_match_len

    for cur in merged.values():
        cur['senses'].sort(key=lambda s: dict_order.get(s.get('dict_name', MAIN_DICT_NAME), 999))
        cur['priority'] = calculate_entry_priority(
            cur['written_form'],
            cur['freq'],
            cur['deconjugation_process'],
            cur['match_len'],
            original_lookup,
        )

    sorted_entries = sorted(
        merged.values(),
        key=lambda x: (x['match_len'], x['priority']),
        reverse=True,
    )

    return [
        DictionaryEntry(
            id=d['id'],
            written_form=d['written_form'],
            reading=d['reading'],
            senses=d['senses'],
            freq=d['freq'],
            deconjugation_process=d['deconjugation_process'],
            priority=d['priority'],
        )
        for d in sorted_entries[:max_entries]
    ]


@dataclass
class DictionaryEntry:
    id: int
    written_form: str
    reading: str  # empty when written_form is already kana
    senses: list
    freq: int
    deconjugation_process: tuple
    priority: float = 0.0


@dataclass
class KanjiEntry:
    character: str
    meanings: List[str]
    readings: List[str]
    components: List[Dict[str, str]]
    examples: List[Dict[str, str]]


class Lookup(threading.Thread):
    def __init__(self, shared_state, popup_window):
        super().__init__(daemon=True, name="Lookup")
        self.shared_state = shared_state
        self.popup_window = popup_window
        self.last_hit_result = None

        self.dictionary = Dictionary()
        self.lookup_cache: OrderedDict = OrderedDict()
        self.CACHE_SIZE = 500
        self._last_max_popup_entries = max(1, int(config.max_popup_entries))

        if not self.dictionary.load_dictionary(DICT_PATH):
            raise RuntimeError("Failed to load dictionary.")
        self.deconjugator = Deconjugator(self.dictionary.deconjugator_rules)

        self.hoshidicts = HoshiDictsBackend()
        self._main_dict_enabled = True
        self._has_enabled_term_dicts = False
        self._enabled_freq_dict_names: List[str] = []
        self._dict_order: Dict[str, int] = {MAIN_DICT_NAME: 0}
        self.configure_dictionaries()

    def configure_dictionaries(self):
        """Reconfigure enabled .pkl and HoshiDicts dictionaries in priority order."""
        entries = list(getattr(config, "dictionaries", []) or [])
        self._dict_order = {}
        self._main_dict_enabled = False
        self._enabled_freq_dict_names = []

        term_paths: List[str] = []
        freq_paths: List[str] = []
        pitch_paths: List[str] = []
        kanji_paths: List[str] = []

        for idx, d in enumerate(entries):
            name = str(d.get("name", "")).strip()
            kind = str(d.get("kind", "")).strip()
            path = str(d.get("path", "")).strip()
            enabled = bool(d.get("enabled", True))
            dict_id = str(d.get("id", "")).strip()

            if name:
                self._dict_order[name] = idx

            if not enabled:
                continue

            if dict_id == MAIN_DICT_ID or kind == "pkl":
                self._main_dict_enabled = True
            elif kind == "term" and path:
                resolved = resolve_hoshi_dict_path(path)
                if os.path.isdir(resolved):
                    term_paths.append(resolved)
            elif kind == "freq" and path:
                resolved = resolve_hoshi_dict_path(path)
                if os.path.isdir(resolved):
                    freq_paths.append(resolved)
                    if name:
                        self._enabled_freq_dict_names.append(name)
            elif kind == "pitch" and path:
                resolved = resolve_hoshi_dict_path(path)
                if os.path.isdir(resolved):
                    pitch_paths.append(resolved)
            elif kind == "kanji" and path:
                resolved = resolve_hoshi_dict_path(path)
                if os.path.isdir(resolved):
                    kanji_paths.append(resolved)

        if not entries:
            self._main_dict_enabled = True
            self._dict_order[MAIN_DICT_NAME] = 0

        self._has_enabled_term_dicts = len(term_paths) > 0
        any_hoshi_enabled = bool(term_paths or freq_paths or pitch_paths or kanji_paths)

        if any_hoshi_enabled and self._has_enabled_term_dicts:
            try:
                resp = self.hoshidicts.configure(
                    term_dicts=term_paths,
                    freq_dicts=freq_paths,
                    pitch_dicts=pitch_paths,
                    kanji_dicts=kanji_paths,
                )
                if not resp.get("ok"):
                    logger.error(f"HoshiDicts configure failed: {resp.get('error')}")
            except Exception as e:
                logger.error(f"Failed to configure HoshiDicts worker: {e}")
        else:
            try:
                self.hoshidicts.close()
            except Exception as e:
                logger.warning(f"Failed to close HoshiDicts worker: {e}")

        self.clear_cache()

    def close(self):
        try:
            self.hoshidicts.close()
        except Exception as e:
            logger.warning(f"Error closing HoshiDicts backend: {e}")

    def clear_cache(self):
        self.lookup_cache = OrderedDict()

    def run(self):
        logger.debug("Lookup thread started.")
        while self.shared_state.running:
            try:
                hit_result = self.shared_state.lookup_queue.get()
                if not self.shared_state.running: break
                logger.debug("Lookup: Triggered")

                # skip lookup if hit_result didnt change
                if hit_result == self.last_hit_result:
                    continue
                self.last_hit_result = hit_result

                lookup_result = self.lookup(self.last_hit_result) if self.last_hit_result else None
                self.popup_window.set_latest_data(lookup_result)
            except:
                logger.exception("An unexpected error occurred in the lookup loop. Continuing...")
        logger.debug("Lookup thread stopped.")

    def lookup(self, lookup_string: str) -> List:
        if not lookup_string:
            return []
        logger.info(f"Looking up: {lookup_string}")  # keep at info level so people know whats up

        text = lookup_string.strip()
        text = text[:config.max_lookup_length]
        for i, ch in enumerate(text):
            if ch in JAPANESE_SEPARATORS:
                text = text[:i]
                break
        if not text:
            return []

        max_entries = max(1, int(config.max_popup_entries))
        if max_entries != self._last_max_popup_entries:
            self._last_max_popup_entries = max_entries
            self.clear_cache()

        if text in self.lookup_cache:
            self.lookup_cache.move_to_end(text)
            return self.lookup_cache[text]

        results = self._do_lookup(text, max_entries=max_entries)

        # Append kanji entry for the first character if applicable
        if config.show_kanji and KANJI_REGEX.match(text[0]):
            kd = self.dictionary.kanji_entries.get(text[0])
            if kd:
                results.append(KanjiEntry(
                    character=kd['character'],
                    meanings=kd['meanings'],
                    readings=kd['readings'],
                    components=kd.get('components', []),
                    examples=kd.get('examples', []),
                ))

        self.lookup_cache[text] = results
        if len(self.lookup_cache) > self.CACHE_SIZE:
            self.lookup_cache.popitem(last=False)
        return results

    def _do_lookup(self, text: str, max_entries: Optional[int] = None) -> List[DictionaryEntry]:
        """
        Option A lookup:
        - Run the built-in .pkl dictionary using its own deconjugator + Jiten global freq (if enabled).
        - Run HoshiDictsBackend.lookup(...) ONLY when at least one HoshiDicts term dictionary is enabled.
        - Merge results by (written_form, reading), preserving each dictionary's senses tagged with dict_name.
        """
        if max_entries is None:
            max_entries = max(1, int(config.max_popup_entries))
        pkl_items: List[dict] = []
        if self._main_dict_enabled:
            # entry_id -> (map_entry, form, match_len)
            collected: Dict[int, Tuple[tuple, Form, int]] = {}
            found_primary_match = False

            for prefix_len in range(len(text), 0, -1):
                prefix = text[:prefix_len]

                forms = self.deconjugator.deconjugate(prefix)
                forms.add(Form(text=prefix))

                prefix_hits = []

                for form in forms:
                    map_entries = self._get_map_entries(form.text)
                    if not map_entries:
                        continue

                    for map_entry in map_entries:
                        written = map_entry[WRITTEN_FORM_INDEX]
                        entry_id = map_entry[ENTRY_ID_INDEX]

                        if written is None and KANJI_REGEX.search(form.text):
                            logger.warning(f"Skipping malformed dictionary entry: kanji key '{form.text}'")
                            continue

                        # POS validation: if the deconjugator tagged this form,
                        # the entry must contain that part-of-speech.
                        if form.tags:
                            required_pos = form.tags[-1]
                            entry_senses = self.dictionary.entries.get(entry_id, [])
                            all_pos = {p for s in entry_senses for p in s['pos']}
                            if required_pos not in all_pos:
                                logger.debug(
                                    f"Pruning id={entry_id} ({written}): "
                                    f"required POS '{required_pos}' not in {all_pos}"
                                )
                                continue

                        # Kana-only prefix filter: once a primary match with kanji
                        # exists, suppress kana-path entries that have a kanji form
                        if found_primary_match and not KANJI_REGEX.search(prefix):
                            if written and KANJI_REGEX.search(written):
                                continue

                        prefix_hits.append((map_entry, form))

                if prefix_hits:
                    if not found_primary_match:
                        found_primary_match = True

                    for map_entry, form in prefix_hits:
                        entry_id = map_entry[ENTRY_ID_INDEX]
                        if entry_id not in collected:
                            collected[entry_id] = (map_entry, form, prefix_len)

            pkl_items = self._collect_pkl_items(list(collected.values()), text)

        hoshi_items: List[dict] = []
        if self._has_enabled_term_dicts:
            hoshi_items = self._do_hoshi_lookup(text, max_entries=max_entries)

        return merge_lookup_results(
            pkl_items=pkl_items,
            hoshi_items=hoshi_items,
            dict_order=self._dict_order,
            original_lookup=text,
            max_entries=max_entries,
        )

    def _collect_pkl_items(
        self,
        raw: List[Tuple[tuple, Form, int]],
        original_lookup: str,
    ) -> List[dict]:
        items: List[dict] = []
        for map_entry, form, match_len in raw:
            written = map_entry[WRITTEN_FORM_INDEX]
            reading = map_entry[READING_INDEX] or ''
            freq = map_entry[FREQUENCY_INDEX]
            entry_id = map_entry[ENTRY_ID_INDEX]

            raw_senses = self.dictionary.entries.get(entry_id, [])
            tagged_senses = [{**s, 'dict_name': MAIN_DICT_NAME} for s in raw_senses]
            priority = self._calculate_priority(written, freq, form, match_len, original_lookup)
            items.append({
                'id': entry_id,
                'written_form': written,
                'reading': reading,
                'senses': tagged_senses,
                'freq': freq,
                'deconjugation_process': form.process,
                'priority': priority,
                'match_len': match_len,
            })
        return items

    def _do_hoshi_lookup(self, text: str, max_entries: Optional[int] = None) -> List[dict]:
        if max_entries is None:
            max_entries = max(1, int(config.max_popup_entries))
        try:
            raw_results = self.hoshidicts.lookup(
                text,
                max_results=max(10, max_entries * 2),
                scan_length=max(20, int(config.max_lookup_length)),
            )
        except Exception as e:
            logger.error(f"HoshiDicts lookup failed for '{text}': {e}")
            return []

        items: List[dict] = []
        for idx, res in enumerate(raw_results):
            if not isinstance(res, dict):
                continue
            if not (res.get("glossaries") or res.get("glossary") or res.get("definitions")):
                continue
            raw_expr = str(res.get("expression") or res.get("term") or "").strip()
            raw_read = str(res.get("reading") or "").strip()
            if not raw_expr:
                continue

            written, reading = normalize_hoshi_form(raw_expr, raw_read)
            senses = _extract_hoshi_senses(res)
            if not senses:
                continue

            matched = str(res.get("matched") or "").strip()
            match_len = len(matched) if matched else len(written)
            trace = normalize_hoshi_trace(res.get("trace"))
            hoshi_freq = _extract_hoshi_freq(res, self._enabled_freq_dict_names)

            items.append({
                'id': -(idx + 1),
                'written_form': written,
                'reading': reading,
                'senses': senses,
                'hoshi_freq': hoshi_freq,
                'deconjugation_process': trace,
                'match_len': match_len,
            })
        return items

    def _get_map_entries(self, text: str) -> List[tuple]:
        """
        Look up `text` in lookup_map with hira↔kata fallback.
        Kanji and kana strings never share keys so a single map suffices.
        """
        result = self.dictionary.lookup_map.get(text, [])
        if result:
            return list(result)
        kata = self._hira_to_kata(text)
        if kata != text:
            result = self.dictionary.lookup_map.get(kata, [])
            if result:
                return list(result)
        hira = self._kata_to_hira(text)
        if hira != text:
            result = self.dictionary.lookup_map.get(hira, [])
            if result:
                return list(result)
        return []

    def _format_and_sort(
        self,
        raw: List[Tuple[tuple, Form, int]],
        original_lookup: str,
    ) -> List[DictionaryEntry]:
        """
        Merge map entries that share (written_form, reading) across different
        deconjugation paths, compute priority, then sort and return DictionaryEntry list.
        """
        # Key: (written_form, reading)  Value: accumulated data dict
        merged: Dict[Tuple[str, str], dict] = {}

        for map_entry, form, match_len in raw:
            written  = map_entry[WRITTEN_FORM_INDEX]
            reading  = map_entry[READING_INDEX] or ''
            freq     = map_entry[FREQUENCY_INDEX]
            entry_id = map_entry[ENTRY_ID_INDEX]

            entry_senses = self.dictionary.entries.get(entry_id, [])
            priority     = self._calculate_priority(written, freq, form, match_len, original_lookup)

            key = (written, reading)
            if key not in merged:
                merged[key] = {
                    'id':                    entry_id,
                    'written_form':          written,
                    'reading':               reading,
                    'senses':                list(entry_senses),
                    'freq':                  freq,
                    'deconjugation_process': form.process,
                    'priority':              priority,
                    'match_len':             match_len,
                }
            else:
                # Same (written_form, reading) reached via a different deconjugation path
                # or from a different entry ID (genuine homograph with identical display forms).
                # Merge senses from the other entry and keep the best freq/priority/match_len.
                cur = merged[key]
                if entry_id != cur['id']:
                    cur['senses'].extend(entry_senses)
                if priority > cur['priority']:
                    cur['priority']              = priority
                    cur['id']                    = entry_id
                    cur['deconjugation_process'] = form.process
                if freq < cur['freq']:
                    cur['freq'] = freq
                if match_len > cur['match_len']:
                    cur['match_len'] = match_len

        sorted_entries = sorted(
            merged.values(),
            key=lambda x: (x['match_len'], x['priority']),
            reverse=True,
        )

        results = []
        for d in sorted_entries[:max(1, int(config.max_popup_entries))]:
            results.append(DictionaryEntry(
                id=d['id'],
                written_form=d['written_form'],
                reading=d['reading'],
                senses=d['senses'],
                freq=d['freq'],
                deconjugation_process=d['deconjugation_process'],
                priority=d['priority'],
            ))
        return results

    def _calculate_priority(
        self,
        written_form: str,
        freq: int,
        form: Form,
        match_len: int,
        original_lookup: str,
    ) -> float:
        priority = float(match_len)

        # Frequency: log scale maps rank 1..999_999 evenly to ~0..10
        # rank 1 → ~10, rank 1000 → ~5, rank 50000 → ~2.8, rank 999_999 → 0
        if freq < DEFAULT_FREQ:
            priority += 10.0 * (1.0 - math.log(freq) / math.log(DEFAULT_FREQ))

        # Kana vs kanji preference
        original_is_kana = not KANJI_REGEX.search(original_lookup)
        written_is_kana = not KANJI_REGEX.search(written_form) if written_form else True

        if original_is_kana:
            # Kana-only entry looked up via kana: small bonus
            if written_is_kana and not form.process:
                priority += 3.0

        # Deconjugation cost
        priority -= len(form.process)

        return priority

    def _hira_to_kata(self, text: str) -> str:
        res = []
        for c in text:
            code = ord(c)
            res.append(chr(code + 0x60) if 0x3041 <= code <= 0x3096 else c)
        return ''.join(res)

    def _kata_to_hira(self, text: str) -> str:
        res = []
        for c in text:
            code = ord(c)
            if   0x30A1 <= code <= 0x30F6: res.append(chr(code - 0x60))
            elif code == 0x30FD:           res.append('\u309D')  # ヽ → ゝ
            elif code == 0x30FE:           res.append('\u309E')  # ヾ → ゞ
            else:                          res.append(c)
        return ''.join(res)
