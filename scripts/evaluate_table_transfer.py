"""Evaluate a preregistered mixed PDF/DOCX transfer set; make real model calls."""
import argparse
import gzip
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from docx import Document as Word
from docx.oxml import OxmlElement
from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.importer import load_document, load_documents
from documents_bot.core.search import SearchService
from scripts.evaluate_rag import Recorder

CASES = [
    (801, 'Сколько рублей стоит прокат прибора Альтаир?', '130 рублей', 'docx'),
    (802, 'Какой залог в рублях за прибор Альтаир?', 'залог не указан', 'docx'),
    (803, 'Сколько рублей залог за прибор Спектр?', '800 рублей', 'docx'),
    (804, 'Сколько рублей стоит прокат прибора Спектр?', 'стоимость не указана', 'docx'),
    (805, 'Какая цена проката прибора Луч?', '60 рублей', 'docx'),
    (806, 'Сколько рублей штраф за прибор Луч?', 'штраф не указан', 'docx'),
    (807, 'СТО 006: куда помещают объёмный программный код?', 'в приложение; в основной текст не включают', 'pdf'),
    (808, 'СТО 004: при переносе формулы на знаке умножения какой знак пишут в следующей строке?', 'повторяют знак, применяя знак X', 'pdf'),
]


def fixture(path):
    document = Word()
    document.add_heading('Правила проката приборов обсерватории', 0)
    table = document.add_table(rows=1, cols=4)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, ('Прибор', 'Срок, дней', 'Стоимость проката, рублей', 'Залог, рублей')):
        cell.text = value
    for values in [('Альтаир', '10', '130', ''), ('Спектр', '5', '', '800'), ('Луч', '3', '60', '200')]:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    document.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    docs = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        path = root / 'observatory.docx'
        fixture(path)
        word = load_document(path, root, {'title': 'Правила проката обсерватории', 'download_url': 'https://example.org/observatory.docx'})
        service = SearchService(docs + [word], entity_extractor=extractor)
        recorder = Recorder(args.model, -1, None)
        warm = 'СТО 006: куда помещают объёмный программный код?'
        recorder.row = {'number': 0}
        recorder.answer_with_sources(warm, service.retrieve(warm))
        with gzip.open(args.output, 'wt', encoding='utf-8') as output:
            for number, question, expected, kind in CASES:
                start = perf_counter()
                context = service.retrieve(question)
                search_seconds = perf_counter() - start
                recorder.row = {'number': number, 'question': question, 'expected': expected, 'kind': kind,
                                'search_seconds': search_seconds, 'context': [asdict(x) for x in context],
                                'model_input': None, 'model_response': None, 'model_seconds': None,
                                'verified_ids': None, 'candidates': []}
                if recorder.model is not None:
                    recorder.model.reset()
                start = perf_counter()
                recorder.answer_with_sources(question, context)
                recorder.row['rag_seconds'] = perf_counter() - start
                output.write(json.dumps(recorder.row, ensure_ascii=False) + '\n')
                output.flush()
                print(number, recorder.row['verification'], round(search_seconds, 3), flush=True)


if __name__ == '__main__':
    main()
