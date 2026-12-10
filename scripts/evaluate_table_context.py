"""Experimental DOCX table-header context; never modifies the product importer/index.

Usage: PYTHONPATH=. .venv/bin/python scripts/evaluate_table_context.py OUTPUT.jsonl.gz
Use evaluate_fixed_inputs.py to run the recorded distinct inputs through a model.
"""
import gzip
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from docx import Document as Word
from docx.oxml import OxmlElement
from docx.table import Table
from docx.text.paragraph import Paragraph

from documents_bot.ai import rag
from documents_bot.core import importer
from documents_bot.core.search import SearchService
from documents_bot.core.models import SearchResult


def create_document(path):
    doc = Word()
    doc.add_heading('Регламент программ учебного центра', 0)
    table = doc.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, ('Программа', 'Срок подачи заявления, дней', 'Размер группы, человек')):
        cell.text = text
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for number in range(1, 41):
        name = 'Орбита' if number == 35 else f'Программа {number}'
        values = (name, '45' if number == 35 else str(number + 3), '12' if number == 35 else str(number + 2))
        for cell, text in zip(table.add_row().cells, values):
            cell.text = text
    doc.add_paragraph('После подачи заявления документы проверяет сотрудник центра.')
    doc.save(path)


def contextual_rows(path):
    """Prototype: repeat only an explicitly marked Word table header in each row."""
    for block in Word(path).iter_inner_content():
        if isinstance(block, Paragraph):
            yield block.text
        elif isinstance(block, Table):
            headers = []
            for row in block.rows:
                value = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                properties = row._tr.trPr
                header = properties is not None and properties.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblHeader') is not None
                if header:
                    headers.append(value)
                    yield value
                elif headers:
                    yield 'Заголовок таблицы: ' + ' | '.join(headers) + '\nСтрока таблицы: ' + value
                else:
                    yield value


class Capture:
    def __init__(self):
        self.input = None

    def create_chat_completion(self, **kwargs):
        self.input = kwargs
        return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}


def main(output):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / 'centre.docx'
        create_document(path)
        for version in ('baseline', 'marked_header_prototype', 'baseline_fixed_row', 'marked_header_fixed_row', 'baseline_direct_row', 'marked_header_direct_row'):
            parser = importer._word_paragraphs if version.startswith('baseline') else contextual_rows
            with patch.object(importer, '_word_paragraphs', parser):
                document = importer.load_document(path, root, {'title': 'Регламент учебного центра', 'download_url': 'https://example.org/centre.docx'})
            search = SearchService([document])
            for index, (question, expected) in enumerate((
                ('Сколько дней составляет срок подачи заявления на программу Орбита?', '45 дней'),
                ('Сколько человек в группе программы Орбита?', '12 человек'),
                ('Сколько стоит обучение по программе Орбита?', 'отказ: цены нет'),
            ), 1):
                if version.endswith('direct_row'):
                    row = next(part for part in parser(path) if 'Орбита' in part)
                    sources = [SearchResult(document.id, document.title, row, None,
                                            document.download_url, fragment=row)]
                elif version.endswith('fixed_row'):
                    chunk = next(chunk for chunk in document.chunks if 'Орбита' in chunk.text)
                    sources = [SearchResult(document.id, document.title, chunk.text, None,
                                            document.download_url, fragment=chunk.text)]
                else:
                    sources = search.retrieve(question)
                candidates = rag._candidate_passages(question, sources)
                capture = Capture()
                answerer = rag.RAGAnswerer('unused', model_factory=lambda **_: capture)
                answerer.answer_with_sources(question, sources)
                row = {'number': index + 10 * ('baseline', 'marked_header_prototype', 'baseline_fixed_row', 'marked_header_fixed_row', 'baseline_direct_row', 'marked_header_direct_row').index(version),
                       'version': version, 'question': question, 'expected': expected,
                       'context': [asdict(x) for x in sources],
                       'candidates': [asdict(x) for x in candidates], 'model_input': capture.input}
                output.write(json.dumps(row, ensure_ascii=False) + '\n')
            search.connection.close()


if __name__ == '__main__':
    with gzip.open(sys.argv[1], 'wt', encoding='utf-8') as output:
        main(output)
