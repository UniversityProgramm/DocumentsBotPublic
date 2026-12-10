"""Demonstrate structural distinctions lost in the existing DOCX index.

Usage: PYTHONPATH=. .venv/bin/python scripts/check_docx_structure_loss.py
"""
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document as Word
from docx.oxml import OxmlElement

from documents_bot.core.importer import load_document


def make(path, marked_header, empty_second):
    doc = Word()
    table = doc.add_table(rows=2, cols=3)
    for cell, text in zip(table.rows[0].cells, ('Программа', 'Дней', 'Человек')):
        cell.text = text
    if marked_header:
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    values = ('Орбита', '', '45') if empty_second else ('Орбита', '45', '')
    for cell, text in zip(table.rows[1].cells, values):
        cell.text = text
    doc.save(path)


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        variants = []
        for name, marked, empty in (('a.docx', True, True), ('b.docx', False, False)):
            path = root / name
            make(path, marked, empty)
            document = Word(path)
            rows = document.tables[0].rows
            header = rows[0]._tr.trPr
            flag = header is not None and header.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblHeader') is not None
            loaded = load_document(path, root, {'title': 'Данные'})
            variants.append({'file': name, 'header_flag': flag,
                             'cells': [[cell.text for cell in row.cells] for row in rows],
                             'indexed_text': [chunk.text for chunk in loaded.chunks],
                             'indexed_chunks': [asdict(chunk) for chunk in loaded.chunks],
                             'table_snapshots': [asdict(snapshot) for snapshot in loaded.table_snapshots or ()]})
        assert variants[0]['header_flag'] != variants[1]['header_flag']
        assert variants[0]['cells'][1] != variants[1]['cells'][1]
        print(json.dumps({'variants': variants,
                          'structure_loss_reproduced': variants[0]['indexed_text'] == variants[1]['indexed_text']},
                         ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
