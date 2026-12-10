"""Run independent synthetic DOCX table cases through the real local RAG path.

Use the same script with PYTHONPATH pointing at a baseline checkout and at the
candidate checkout. Each run records full model inputs and responses; it is not
replay. The fixture and labels were authored independently of the table patch.
"""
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
    (601, 'На сколько суток выдают прибор Жасмин в медиатеке?', '14 суток'),
    (602, 'Сколько рублей стоит выдача прибора Жасмин в медиатеке?', 'цена не указана'),
    (603, 'Какая цена выдачи прибора Ракурс в медиатеке?', '310 рублей'),
    (604, 'На сколько суток выдают прибор Ракурс в медиатеке?', 'срок не указан'),
    (605, 'Назови срок выдачи и цену прибора Парус в медиатеке.', '6 суток и 90 рублей'),
    (606, 'Сколько рублей залог за прибор Парус в медиатеке?', 'залог не указан'),
]


def fixture(path):
    document = Word()
    document.add_heading('Правила выдачи приборов медиатеки', 0)
    document.add_paragraph('Данные о выдаче приборов приведены в таблице.')
    table = document.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, ('Прибор медиатеки', 'Срок выдачи, суток', 'Стоимость, рублей')):
        cell.text = text
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for number in range(1, 41):
        data = (f'Прибор {number}', str(number + 1), str(number * 10))
        if number == 22:
            data = ('Жасмин', '14', '')
        elif number == 27:
            data = ('Ракурс', '', '310')
        elif number == 35:
            data = ('Парус', '6', '90')
        for cell, value in zip(table.add_row().cells, data):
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
        path = root / 'media.docx'
        fixture(path)
        word = load_document(path, root, {'title': 'Правила выдачи медиатеки', 'download_url': 'https://example.org/media.docx'})
        service = SearchService(docs + [word], entity_extractor=extractor)
        recorder = Recorder(args.model, -1, None)
        warm = 'СТО 006: куда помещают объёмный программный код?'
        recorder.row = {'number': 0}
        recorder.answer_with_sources(warm, service.retrieve(warm))
        with gzip.open(args.output, 'wt', encoding='utf-8') as output:
            for number, question, expected in CASES:
                start = perf_counter()
                context = service.retrieve(question)
                search_seconds = perf_counter() - start
                recorder.row = {'number': number, 'question': question, 'expected': expected,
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
