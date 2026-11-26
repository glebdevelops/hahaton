"""Synthetic regulations shared by search tests and the demo generator."""

from io import BytesIO
from pathlib import Path
from sys import argv

from docx import Document

WAREHOUSE = "Учебная дирекция склада"
LOGISTICS = "Учебная дирекция перевозок"
REGULATION = "Регламент учебной приёмки.docx"
CHECKLIST = "Памятка инспектора.docx"
CLAUSE = "2.1. Акт приёмки подписывает инспектор после проверки упаковки."


def make_document(*sections):
    document = Document()
    for heading, paragraphs in sections:
        document.add_heading(heading, level=1)
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def corpus():
    return [
        (WAREHOUSE, REGULATION, make_document(
            ("2. Контроль поставок", [
                CLAUSE, "2.2. Проверки упаковки и маркировки фиксируют в журнале.",
                "2.10. Пломбы сверяют в присутствии инспектора.",
            ]),
            ("3. Хранение", ["3.1. Акт помещают в архив после проверки документов."]),
        )),
        (WAREHOUSE, CHECKLIST, make_document(
            ("1. Подготовка", ["1.1. Упаковка адресата проходит осмотр."]),
        )),
        (LOGISTICS, REGULATION, make_document(
            ("2. Транспортировка", ["2.1. Акт приёмки хранит диспетчер."]),
        )),
    ]


if __name__ == "__main__":
    destination = Path(argv[1])
    for directorate, name, content in corpus():
        folder = destination / directorate
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).open("xb").write(content)
