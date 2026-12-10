"""Compare reverse-printing query expansion on diagnostic and fresh questions."""
import argparse
import gzip
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from documents_bot.ai import rag
from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core import search
from documents_bot.core.importer import load_documents
from documents_bot.core.search import SearchService
from scripts.evaluate_rag import Recorder, synthetic_word

QUESTIONS = [
    (303, 'Можно ли распечатать учебную работу с оборотом по СТО 006?', False, '006/27; разрешена для экономии бумаги'),
    (501, 'По СТО 006 разрешена печать учебной работы с оборотом?', False, '006/27; разрешена для экономии бумаги'),
    (502, 'СТО 006: можно распечатать отчёт с оборотом листа?', False, '006/27; разрешена для экономии бумаги'),
    (503, 'Сколько рублей штраф за печать учебной работы с оборотом по СТО 006?', False, 'Штраф не указан'),
    (504, 'Разрешалась ли печать учебной работы с оборотом по СТО 006–2022?', False, 'Редакции 2022 нет в источниках'),
    (505, 'За сколько дней подать заявку в учебный центр, если напечатать документ с оборотом?', True, 'DOCX; за три рабочих дня'),
]

current = search.expand_query

def baseline(words):
    expanded = current(words)
    old_two_sided = (any(w.startswith(('обеих', 'двух')) for w in words)
                     and any(w.startswith('сторон') for w in words))
    # The only change from the recorded baseline is this added expansion.
    if not old_two_sided and 'двухсторонняя' not in words:
        expanded = [word for word in expanded if word != 'двухсторонняя']
    return expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    docs = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    with tempfile.TemporaryDirectory() as directory:
        word = synthetic_word(Path(directory))
        services = {False: SearchService(docs, entity_extractor=extractor),
                    True: SearchService(docs + [word], entity_extractor=extractor)}
        recorder = Recorder(args.model, -1, None)
        # Distinct warmup; exclude model and GLiNER startup from timings.
        recorder.row = {'number': 0}
        warm_query = 'СТО 006: куда помещают объёмный программный код?'
        recorder.answer_with_sources(warm_query, services[False].retrieve(warm_query))
        with gzip.open(args.output, 'wt', encoding='utf-8') as output:
            for number, question, mixed, expected in QUESTIONS:
                for name, expand in [('baseline', baseline), ('expanded', current)]:
                    with patch.object(search, 'expand_query', expand), patch.object(rag, 'expand_query', expand):
                        t = perf_counter()
                        context = services[mixed].retrieve(question)
                        search_seconds = perf_counter() - t
                        recorder.row = {'number': number, 'question': question, 'mixed': mixed,
                                        'expected': expected, 'variant': name,
                                        'search_seconds': search_seconds,
                                        'context': [asdict(item) for item in context],
                                        'model_input': None, 'model_response': None,
                                        'model_seconds': None, 'verified_ids': None, 'candidates': []}
                        if recorder.model is not None:
                            recorder.model.reset()
                        t = perf_counter()
                        recorder.answer_with_sources(question, context)
                        recorder.row['rag_seconds'] = perf_counter() - t
                    output.write(json.dumps(recorder.row, ensure_ascii=False) + '\n')
                    output.flush()
                    print(number, name, recorder.row['verification'], round(search_seconds, 3), flush=True)


if __name__ == '__main__':
    main()
