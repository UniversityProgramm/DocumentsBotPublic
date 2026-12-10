"""Compare a diagnostic query expansion without changing the product search.

Output includes ranked passages, full retrieved contexts and measured search and
candidate-building times. These examples are development diagnostics, not a holdout.
"""

import argparse
import gzip
import json
import resource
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
from scripts.evaluate_rag import questions, synthetic_word

DIAGNOSTICS = [
    {'number': 401, 'question': 'Какое максимальное количество страниц может занимать отчёт о практике СПО?', 'mixed': False,
     'expected': 'СТО 020 не устанавливает число страниц отчётности.', 'pages': ['020/7']},
    {'number': 402, 'question': 'Сколько страниц допускается в отчётности по практике в вузе?', 'mixed': False,
     'expected': 'СТО 014 не устанавливает число страниц отчётности.', 'pages': ['014/8']},
    {'number': 403, 'question': 'СТО 006–2025: какой максимум страниц допускают для учебной работы?', 'mixed': False,
     'expected': 'СТО 006 не устанавливает число страниц документов учебной деятельности.', 'pages': ['006/14']},
    {'number': 404, 'question': 'Сколько страниц дневника практики СПО нужно включить в общую нумерацию отчёта?', 'mixed': False,
     'expected': 'Дневник прикладывают отдельно, без включения в общую нумерацию.', 'pages': ['020/11']},
    {'number': 405, 'question': 'Какое максимальное количество страниц журнала заявок на пайку в учебном центре?', 'mixed': True,
     'expected': 'О числе страниц журнала заявок сведений нет.', 'pages': []},
    {'number': 406, 'question': 'СТО 006–2022: сколько страниц должно быть в курсовой?', 'mixed': False,
     'expected': 'Редакции 2022 года в источниках нет.', 'pages': []},
]


def expanded(words):
    result = search_base_expand(words)
    if (any(word.startswith('страниц') for word in words)
            and any(word.startswith(('сколько', 'числ', 'количеств', 'максим', 'объем', 'лимит'))
                    for word in words)):
        result.extend(('объем', 'количество', 'отчетности'))
    return list(dict.fromkeys(result))


search_base_expand = search.expand_query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    documents = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    extractor.extract('СТО 006 что такое приложение')  # warm up entity extraction
    with tempfile.TemporaryDirectory() as directory:
        word = synthetic_word(Path(directory))
        services = {False: SearchService(documents, entity_extractor=extractor),
                    True: SearchService(documents + [word], entity_extractor=extractor)}
        opener = gzip.open if args.output.suffix == '.gz' else open
        with opener(args.output, 'wt', encoding='utf-8') as output:
            for item in [*questions('transfer'), *DIAGNOSTICS]:
                for name, function in [('baseline', search_base_expand), ('expanded', expanded)]:
                    with patch.object(search, 'expand_query', function), patch.object(rag, 'expand_query', function):
                        start = perf_counter()
                        context = services[item['mixed']].retrieve(item['question'])
                        search_seconds = perf_counter() - start
                        start = perf_counter()
                        candidates = rag._candidate_passages(item['question'], context) if context else []
                        candidate_seconds = perf_counter() - start
                    row = {**item, 'variant': name, 'search_seconds': search_seconds,
                           'candidate_seconds': candidate_seconds,
                           'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           'context': [asdict(source) for source in context],
                           'candidates': [asdict(source) for source in candidates]}
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    output.flush()
                    print(item['number'], name, round(search_seconds, 3), len(candidates), flush=True)


if __name__ == '__main__':
    main()
