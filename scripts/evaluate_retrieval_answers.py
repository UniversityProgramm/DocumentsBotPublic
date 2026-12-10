"""Run 7B on saved retrieval variants; no search, Telegram or replay involved."""

import argparse
import gzip
import json
from time import perf_counter
from unittest.mock import patch

from documents_bot.ai import rag
from documents_bot.core.models import Chunk, SearchResult
from scripts.evaluate_rag import Recorder
from scripts.evaluate_retrieval_expansion import expanded, search_base_expand


def load_source(value):
    value = dict(value)
    if value['continuation'] is not None:
        value['continuation'] = Chunk(**value['continuation'])
    return SearchResult(**value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('inputs')
    parser.add_argument('output')
    parser.add_argument('--questions', default='217,401,402,403,404,405,406')
    args = parser.parse_args()
    requested = {int(number) for number in args.questions.split(',') if number}
    with gzip.open(args.inputs, 'rt', encoding='utf-8') as file:
        all_rows = list(map(json.loads, file))
    rows = [row for row in all_rows if row['number'] in requested]
    recorder = Recorder(args.model, -1, None)
    # Warm the same model on a saved input; do not record warm-up latency.
    warm = next(row for row in all_rows if row['number'] == 201 and row['variant'] == 'baseline')
    recorder.row = {'number': warm['number']}
    recorder.answer_with_sources(warm['question'], [load_source(item) for item in warm['context']])
    with gzip.open(args.output, 'wt', encoding='utf-8') as output:
        for row in rows:
            context = [load_source(item) for item in row['context']]
            recorder.row = {key: row[key] for key in ('number', 'variant', 'question', 'expected', 'pages')}
            recorder.row.update(model_seconds=None, model_input=None, model_response=None,
                                verified_ids=None, candidates=[])
            with patch.object(rag, 'expand_query', expanded if row['variant'] == 'expanded' else search_base_expand):
                start = perf_counter()
                recorder.answer_with_sources(row['question'], context)
                recorder.row['rag_seconds'] = perf_counter() - start
            output.write(json.dumps(recorder.row, ensure_ascii=False) + '\n')
            output.flush()
            print(row['number'], row['variant'], recorder.row['model_seconds'],
                  recorder.row['verification'], recorder.row['verified_ids'], flush=True)


if __name__ == '__main__':
    main()
