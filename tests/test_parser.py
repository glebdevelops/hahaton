from docx import Document

from app.documents.parser import extract_fragments


def test_structure_numbering_and_tables(synthetic_docx):
    fragments = extract_fragments(synthetic_docx().read_bytes())
    assert [f.kind for f in fragments] == [
        "heading", "heading", "list_item", "list_item", "list_item", "table",
        "list_item", "list_item", "list_item", "heading", "paragraph",
    ]
    assert [(item.level, item.title, item.number) for item in fragments[3].sections] == [
        (1, "Учебный пример", None), (2, "1. Игрушечные заявки", "1"),
    ]
    assert [fragments[i].clause_number for i in [2, 3, 4, 7, 8]] == ["3", "3.1", "3.2", "4", "4.1"]
    assert fragments[3].text == "3.1. Подпункт"
    assert fragments[3].list_level == 1
    assert fragments[5].text == "Код\tОписание\nS-1\tОбразец"
    assert fragments[5].clause_number == "3.2"
    assert fragments[6].text == "• Маркер"
    assert fragments[-1].clause_number is None
    assert fragments[-1].heading == "Вторая глава"


def test_literal_numbering(tmp_path):
    doc = Document()
    doc.add_heading("2) Выдуманный раздел", level=1)
    doc.add_paragraph("2.4.1) Вложенный пункт")
    doc.add_paragraph("а) Первый вариант")
    doc.add_paragraph("Продолжение")
    path = tmp_path / "literal.docx"
    doc.save(path)
    sections = extract_fragments(path.read_bytes())
    assert [fragment.clause_number for fragment in sections] == ["2", "2.4.1", "2.4.1", "2.4.1"]
    assert sections[2].marker == "а)"
