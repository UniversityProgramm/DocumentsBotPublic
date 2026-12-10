"""Compare only monetary table postprocessing on recorded, unchanged candidates.

This never calls the model. The candidate objects and raw model response come
from a single actual run; disabling the table-cell flag simulates the previous
whole-row fact check and is not an end-to-end rerun of an older checkout.
"""
import argparse
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import _complete_facts, _empty_selection, _verified_answer
from documents_bot.core.models import Chunk, SearchResult


def restore(item):
    item = dict(item)
    if item.get('continuation'):
        item['continuation'] = Chunk(**item['continuation'])
    item['table_headers'] = tuple(item.get('table_headers', ()))
    item['table_cells'] = tuple(item.get('table_cells', ()))
    item['table_header_cells'] = tuple(tuple(row) for row in item.get('table_header_cells', ()))
    return SearchResult(**item)


def assess(content, candidates, question):
    answer = _verified_answer(content, candidates)
    facts = requested_facts(question)
    if facts and (answer.sources or _empty_selection(content)):
        answer = _complete_facts(answer, candidates, facts, question)
    return {'text': answer.text, 'insufficient': answer.insufficient,
            'sources': [asdict(item) for item in answer.sources]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with gzip.open(args.input, 'rt', encoding='utf-8') as source, args.output.open('w', encoding='utf-8') as output:
        for line in source:
            row = json.loads(line)
            if row.get('model_response') is None:
                continue
            candidates = [restore(item) for item in row['candidates']]
            content = row['model_response']['choices'][0]['message']['content']
            with_guard = assess(content, candidates, row['question'])
            if with_guard['text'] != row['answer']:
                raise ValueError(f"Recorded production answer differs: {row['number']}")
            without_guard = assess(content, [replace(item, table_cells=()) for item in candidates], row['question'])
            result = {'number': row['number'], 'question': row['question'], 'expected': row['expected'],
                      'model_response': row['model_response'], 'with_guard': with_guard,
                      'without_table_guard': without_guard}
            output.write(json.dumps(result, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
