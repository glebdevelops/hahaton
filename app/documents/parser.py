import json
import re
from collections import Counter
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from lxml.etree import XMLSyntaxError

from app.core.models import ExtractedFragment, Section
from app.documents.numbering import Numbering, paragraph_properties, value


class InvalidDocument(ValueError):
    pass


CLAUSE = re.compile(r"^\s*(\d+(?:\.\d+)*)(?:[.)])?\s+(.+)$", re.DOTALL)
LIST_MARKER = re.compile(r"^\s*([•◦▪‣–—-]|(?:[A-Za-zА-Яа-яЁё]|[ivxlcdmIVXLCDM]+)[.)])\s+")
HEADING_STYLE = re.compile(r"heading\s*([1-9])", re.IGNORECASE)


def heading_level(paragraph):
    for props in paragraph_properties(paragraph):
        outline = value(props, "outlineLvl")
        if outline is not None:
            level = int(outline)
            return level + 1 if 0 <= level <= 8 else None
    match = HEADING_STYLE.fullmatch(paragraph.style.style_id)
    return int(match[1]) if match else None


def table_text(table, numbering):
    rows = []
    seen = set()
    for row in table.rows:
        cells = []
        for cell in row.cells:
            if cell._tc in seen:
                cells.append("")
                continue
            seen.add(cell._tc)
            blocks = []
            for block in cell.iter_inner_content():
                if isinstance(block, Table):
                    nested = table_text(block, numbering)
                    if nested.strip():
                        blocks.append(nested)
                else:
                    label = numbering.next(block)
                    text = block.text.strip()
                    if text:
                        blocks.append(f"{label[1]} {text}".strip() if label else text)
            cells.append("\n".join(blocks))
        if any(cells):
            rows.append("\t".join(cells))
    return "\n".join(rows)


def extract_fragments(content: bytes) -> list[ExtractedFragment]:
    stream = BytesIO(content)
    try:
        with ZipFile(stream) as archive:
            entries = archive.infolist()
            if len(entries) > 4096 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                raise InvalidDocument("DOCX exceeds expanded size limits")
        stream.seek(0)
        document = Document(stream)
        fragments = _extract(document)
    except InvalidDocument:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError,
            BadZipFile, RuntimeError, SyntaxError, XMLSyntaxError, NotImplementedError) as exc:
        raise InvalidDocument("Invalid or unsupported DOCX") from exc
    if not fragments:
        raise InvalidDocument("DOCX has no supported text")
    return fragments


def _extract(document):
    numbering = Numbering(document)
    sections = []
    fragments = []
    clause = None
    occurrences = Counter()
    for position, block in enumerate(document.iter_inner_content(), start=1):
        level = marker = number = para_id = None
        if isinstance(block, Table):
            text = table_text(block, numbering)
            kind = "table"
        else:
            text = block.text.strip()
            para_id = block._p.get(qn("w14:paraId"))
            label = numbering.next(block)
            if not text:
                continue
            heading = heading_level(block)
            literal = CLAUSE.match(text)
            manual_list = LIST_MARKER.match(text)
            number = literal[1] if literal else None
            if label is not None:
                level, marker, fmt = label
                if marker:
                    text = f"{marker} {text}"
                    number = marker.rstrip(".)") if fmt not in {"bullet", "none"} else None
            elif manual_list or (literal and heading is None):
                marker = manual_list[1] if manual_list else text.split(maxsplit=1)[0]
            if heading is not None:
                while sections and sections[-1].level >= heading:
                    sections.pop()
                sections.append(Section(level=heading, title=block.text.strip(), number=number))
                clause = number
                kind = "heading"
            else:
                if number is not None:
                    clause = number
                kind = "list_item" if label or manual_list or literal else "paragraph"
        if text:
            location = f"body/{position}"
            if para_id and para_id != "00000000":
                key = ("paragraph-id", para_id)
            elif number is not None:
                parents = sections[:-1] if kind == "heading" else sections
                path = tuple(section.number or section.title for section in parents)
                key = ("numbered", kind, *path, number)
            else:
                key = ("location", location)
            occurrences[key] += 1
            anchor = json.dumps((*key, occurrences[key]), ensure_ascii=False)
            fragments.append(ExtractedFragment(
                kind=kind, text=text, sections=tuple(sections), clause_number=clause,
                heading=sections[-1].title if sections else None,
                location=location, anchor=anchor, list_level=level, marker=marker,
            ))
    return fragments
