# deconjugator.py
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Set

MAX_DECONJ_ITERATIONS = 10
_STARTER_TYPES = frozenset({'stdrule', 'rewriterule', 'onlyfinalrule', 'contextrule'})


@dataclass(frozen=True)
class Form:
    text: str
    process: tuple = field(default_factory=tuple)
    tags: tuple = field(default_factory=tuple)

    def __repr__(self):
        return f"Form(text='{self.text}', process={self.process}, tags={self.tags})"


class Deconjugator:
    def __init__(self, rules: list[dict]):
        self.rules = [r for r in rules if isinstance(r, dict)]

        self._starter_by_char: dict[str, list[tuple]] = defaultdict(list)
        self._starter_empty: list[tuple] = []
        self._tag_by_key: dict[tuple[Any, str], list[tuple]] = defaultdict(list)
        self._tag_empty: dict[Any, list[tuple]] = defaultdict(list)

        self._index_rules()

    def _index_rules(self):
        for rule in self.rules:
            rule_type = rule.get('type')
            if not rule_type or rule_type == 'substitution':
                continue
            if 'dec_end' not in rule or 'con_end' not in rule:
                continue

            dec_ends = rule['dec_end'] if isinstance(rule['dec_end'], list) else [rule['dec_end']]
            con_ends = rule['con_end'] if isinstance(rule['con_end'], list) else [rule['con_end']]

            con_tags_from_rule = rule.get('con_tag')
            dec_tags_from_rule = rule.get('dec_tag')

            con_tags = (
                [con_tags_from_rule]
                if con_tags_from_rule and not isinstance(con_tags_from_rule, list)
                else con_tags_from_rule
            )
            dec_tags = (
                [dec_tags_from_rule]
                if dec_tags_from_rule and not isinstance(dec_tags_from_rule, list)
                else dec_tags_from_rule
            )

            max_len = 1
            list_source = next((lst for lst in (dec_ends, con_ends, dec_tags, con_tags) if isinstance(lst, list)), None)
            if list_source:
                max_len = len(list_source)

            detail = rule.get('detail', '')
            is_rewrite = (rule_type == 'rewriterule')
            is_starter = (rule_type in _STARTER_TYPES)
            allows_chained = (rule_type != 'onlyfinalrule')

            for i in range(max_len):
                con_end = con_ends[i % len(con_ends)] if con_ends else ""
                con_tag = con_tags[i % len(con_tags)] if con_tags else None
                dec_end = dec_ends[i % len(dec_ends)] if dec_ends else ""
                dec_tag = dec_tags[i % len(dec_tags)] if dec_tags else None

                entry = (is_rewrite, con_end, len(con_end), dec_end, dec_tag, detail)

                if is_starter:
                    if con_end:
                        self._starter_by_char[con_end[-1]].append(entry)
                    else:
                        self._starter_empty.append(entry)

                if allows_chained:
                    if con_end:
                        self._tag_by_key[(con_tag, con_end[-1])].append(entry)
                    else:
                        self._tag_empty[con_tag].append(entry)

    def deconjugate(self, text: str) -> Set[Form]:
        clean_text = text.strip()
        if not clean_text:
            return set()

        processed: Set[Form] = set()
        novel: Set[Form] = {Form(text=clean_text)}

        starter_by_char = self._starter_by_char
        starter_empty = self._starter_empty
        tag_by_key = self._tag_by_key
        tag_empty = self._tag_empty

        iteration = 0
        while novel:
            iteration += 1
            if iteration > MAX_DECONJ_ITERATIONS:
                break

            new_novel: Set[Form] = set()
            for form in novel:
                f_text = form.text
                f_tags = form.tags
                f_proc = form.process
                last_ch = f_text[-1] if f_text else ""

                if not f_tags:
                    buckets = (starter_empty, starter_by_char.get(last_ch))
                    tag_prefix = ()
                else:
                    cur_tag = f_tags[-1]
                    buckets = (tag_empty.get(cur_tag), tag_by_key.get((cur_tag, last_ch)))
                    tag_prefix = f_tags[:-1]

                for bucket in buckets:
                    if not bucket:
                        continue
                    for is_rewrite, con_end, con_len, dec_end, dec_tag, detail in bucket:
                        if con_len:
                            if not f_text.endswith(con_end):
                                continue
                            if is_rewrite and f_text != con_end:
                                continue
                            new_text = f_text[:-con_len] + dec_end
                        else:
                            if is_rewrite and f_text != "":
                                continue
                            new_text = f_text + dec_end

                        new_tags = tag_prefix + (dec_tag,) if dec_tag is not None else tag_prefix
                        new_form = Form(text=new_text, process=f_proc + (detail,), tags=new_tags)
                        if new_form not in processed and new_form not in novel and new_form not in new_novel:
                            new_novel.add(new_form)

            processed.update(novel)
            novel = new_novel

        processed.add(Form(text=clean_text))
        return processed