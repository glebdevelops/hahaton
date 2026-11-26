from io import BytesIO

import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def element(name, **attrs):
    node = OxmlElement(f"w:{name}")
    for key, val in attrs.items():
        node.set(qn(f"w:{key}"), str(val))
    return node


def save(document):
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def add_numbering(document):
    root = document.part.numbering_part.element
    abstract = element("abstractNum", abstractNumId=90)
    for level, pattern in enumerate(["%1.", "%1.%2."]):
        item = element("lvl", ilvl=level)
        item.extend([element("start", val=1), element("numFmt", val="decimal"),
                     element("lvlText", val=pattern)])
        abstract.append(item)
    root.insert(0, abstract)
    instance = element("num", numId=90)
    override = element("lvlOverride", ilvl=0)
    override.append(element("startOverride", val=3))
    instance.extend([element("abstractNumId", val=90), override])
    root.append(instance)


def numbered(document, text, level):
    para = document.add_paragraph(text)
    props = para._p.get_or_add_pPr().get_or_add_numPr()
    props.get_or_add_ilvl().val = level
    props.get_or_add_numId().val = 90


@pytest.fixture
def synthetic_docx(tmp_path):
    def make(note="Первая редакция"):
        document = Document()
        document.add_heading("Учебный пример", level=1)
        document.add_heading("1. Игрушечные заявки", level=2)
        add_numbering(document)
        numbered(document, "Условие", 0)
        numbered(document, "Подпункт", 1)
        numbered(document, "Следующий подпункт", 1)
        table = document.add_table(rows=2, cols=2)
        for row, values in zip(table.rows, [("Код", "Описание"), ("S-1", "Образец")]):
            for cell, text in zip(row.cells, values):
                cell.text = text
        document.add_paragraph("Маркер", style="List Bullet")
        numbered(document, "Другое условие", 0)
        numbered(document, "Новый подпункт", 1)
        document.add_heading("Вторая глава", level=1)
        document.add_paragraph(note)
        path = tmp_path / "synthetic.docx"
        path.write_bytes(save(document))
        return path
    return make


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(database_path=tmp_path / "test.sqlite3"))) as client:
        yield client
