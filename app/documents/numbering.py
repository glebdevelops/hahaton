"""Render Word numbering, which is stored outside paragraph text."""

import re
from collections import defaultdict

from docx.oxml.ns import qn


def child(element, name):
    return None if element is None else element.find(qn(f"w:{name}"))


def value(element, name, default=None):
    node = child(element, name)
    return default if node is None else node.get(qn("w:val"), default)


def style_chain(paragraph):
    style = paragraph.style
    seen = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        yield style
        style = style.base_style


def paragraph_properties(paragraph):
    yield paragraph._p.pPr
    for style in style_chain(paragraph):
        yield child(style.element, "pPr")


def format_number(number: int, kind: str) -> str:
    if kind in {"upperLetter", "lowerLetter"} and number > 0:
        letter = chr(65 + (number - 1) % 26) * ((number - 1) // 26 + 1)
        return letter if kind == "upperLetter" else letter.lower()
    if kind in {"upperRoman", "lowerRoman"} and 0 < number <= 3999:
        parts = []
        for unit, symbol in (
            (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
            (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
            (5, "V"), (4, "IV"), (1, "I"),
        ):
            count, number = divmod(number, unit)
            parts.append(symbol * count)
        roman = "".join(parts)
        return roman if kind == "upperRoman" else roman.lower()
    if kind == "decimalZero":
        return f"{number:02d}"
    return str(number)


class Numbering:
    def __init__(self, document):
        try:
            root = document.part.numbering_part.element
        except (KeyError, NotImplementedError):
            root = []
        self.abstract = {}
        self.instances = {}
        for node in root:
            if node.tag == qn("w:abstractNum"):
                self.abstract[node.get(qn("w:abstractNumId"))] = self._levels(node, "lvl")
            elif node.tag == qn("w:num"):
                self.instances[node.get(qn("w:numId"))] = (
                    value(node, "abstractNumId"), self._levels(node, "lvlOverride")
                )
        self.counters = defaultdict(dict)

    @staticmethod
    def _levels(element, tag):
        return {int(node.get(qn("w:ilvl"))): node for node in element.findall(qn(f"w:{tag}"))}

    def _definition(self, num_id, level):
        abstract_id, overrides = self.instances.get(num_id, (None, {}))
        base = self.abstract.get(abstract_id, {}).get(level)
        override = overrides.get(level)
        explicit = child(override, "lvl")
        return (base if explicit is None else explicit), value(override, "startOverride")

    def _start(self, num_id, level):
        definition, override = self._definition(num_id, level)
        return int(override if override is not None else value(definition, "start", "1"))

    def next(self, paragraph):
        num_id = level = None
        for props in paragraph_properties(paragraph):
            num = child(props, "numPr")
            if num_id is None:
                num_id = value(num, "numId")
            if level is None:
                level = value(num, "ilvl")
        if num_id in {None, "0"} or num_id not in self.instances:
            return None

        if level is None:
            styles = {style.style_id for style in style_chain(paragraph)}
            abstract_id, overrides = self.instances[num_id]
            for index in sorted(self.abstract.get(abstract_id, {}).keys() | overrides.keys()):
                definition, _ = self._definition(num_id, index)
                if value(definition, "pStyle") in styles:
                    level = index
                    break
        level = int(level or 0)
        definition, _ = self._definition(num_id, level)
        counters = self.counters[num_id]
        for lower in tuple(counters):
            if lower > level:
                lower_definition, _ = self._definition(num_id, lower)
                restart = int(value(lower_definition, "lvlRestart", str(lower)))
                if restart and level <= restart - 1:
                    del counters[lower]
        counters[level] = counters.get(level, self._start(num_id, level) - 1) + 1

        kind = value(definition, "numFmt", "decimal")
        pattern = value(definition, "lvlText", f"%{level + 1}.")
        legal = child(definition, "isLgl")
        use_decimal = legal is not None and legal.get(qn("w:val")) not in {"0", "false", "off"}

        def substitute(match):
            index = int(match[1]) - 1
            source, _ = self._definition(num_id, index)
            number = counters.get(index, self._start(num_id, index))
            return format_number(number, "decimal" if use_decimal else value(source, "numFmt", "decimal"))

        marker = "" if kind == "none" else re.sub(r"%([1-9])", substitute, pattern)
        # Built-in Word bullets often use private-use glyphs from Symbol fonts.
        if kind == "bullet" and any("\ue000" <= char <= "\uf8ff" for char in marker):
            marker = "•"
        return level, marker, kind
