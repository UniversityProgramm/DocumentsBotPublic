"""Compare a new snapshot against recorded retry inputs and postprocessing.

The fake model returns a recorded response only after the complete model request
matches byte-for-byte as Python data. An input mismatch is an error, never a replay.
Runs no model inference and is not an evaluation of new model behaviour.
"""
import argparse
import asyncio
import copy
import gzip
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from documents_bot.ai import rag
from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.importer import load_documents
from documents_bot.core.models import Chunk, SearchResult
from scripts import evaluate_rag, evaluate_retry_paired


def clean_citations(citations):
    value = copy.deepcopy(citations)
    for citation in value:
        extra = citation.pop('table_header_cells', [])
        if extra:
            raise ValueError('Nonempty header structure cannot be ignored')
        following = citation.get('continuation')
        if following is not None:
            extra = following.pop('table_header_cells', [])
            if extra:
                raise ValueError('Nonempty continuation header structure')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('variants', nargs='+', type=Path)
    parser.add_argument('--questions', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    numbers = {int(value) for value in args.questions.split(',')}
    with gzip.open(args.baseline, 'rt', encoding='utf-8') as stream:
        original = {r['number']: r for r in map(json.loads, stream) if r['number'] in numbers}
    if numbers != original.keys():
        raise ValueError('Incomplete original baseline')
    variants = {}
    for path in args.variants:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for row in map(json.loads, stream):
                key = (row['number'], row['limit'])
                if row['number'] in numbers:
                    variants.setdefault(key, row)  # Keep the first completed call after interruption.
    expected = {(number, limit) for number in numbers for limit in (1, 3, 5)}
    if expected != variants.keys():
        raise ValueError(f'Incomplete variants: {expected - variants.keys()}')

    docs = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    items = json.loads(evaluate_retry_paired.QUESTIONS.read_text(encoding='utf-8'))
    opts = SimpleNamespace(model=Path('.models/qwen2.5-7b-instruct-q4_k_m/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'),
                           gpu_layers=-1, replay=args.baseline, questions=args.questions,
                           suite='retry-paired')
    class Collect:
        def __init__(self): self.rows = []
        def write(self, text): self.rows.append(json.loads(text))
        def flush(self): pass
    output = Collect()
    with tempfile.TemporaryDirectory() as directory:
        word = evaluate_retry_paired.paired_word(Path(directory))
        with patch.object(evaluate_rag, 'questions', return_value=items):
            asyncio.run(evaluate_rag.run(opts, docs, word, extractor, output))
    fresh = {row['number']: row for row in output.rows}
    comparisons = []
    for number in sorted(numbers):
        before, after = original[number], fresh[number]
        if after['model_input'] != before['model_input']:
            raise ValueError(f'Full model input changed: {number}')
        if after['answer'] != before['answer'] or clean_citations(after['citations']) != clean_citations(before['citations']):
            raise ValueError(f'Baseline postprocessing changed: {number}')
        payload = json.loads(after['model_input']['messages'][1]['content'])
        passages = []
        for candidate in after['candidates'][:len(payload['sources'])]:
            candidate = dict(candidate)
            if candidate.get('continuation') is not None:
                candidate['continuation'] = Chunk(**candidate['continuation'])
            passages.append(SearchResult(**candidate))
        if [rag._model_source(i, passage) for i, passage in enumerate(passages, 1)] != payload['sources']:
            raise ValueError(f'Candidate representation changed: {number}')
        for limit in (1, 3, 5):
            recorded = variants[number, limit]
            request = copy.deepcopy(after['model_input'])
            short = json.loads(request['messages'][1]['content'])
            short['sources'] = short['sources'][:limit]
            request['messages'][1]['content'] = json.dumps(short, ensure_ascii=False)
            if request != recorded['model_input']:
                raise ValueError(f'Variant model input changed: {number}/{limit}')
            content = recorded['model_response']['choices'][0]['message']['content']
            selected = passages[:limit]
            answer = rag._verified_answer(content, selected)
            facts = rag.requested_facts(after['question'])
            if facts and (answer.sources or rag._empty_selection(content)):
                answer = rag._complete_facts(answer, selected, facts, after['question'])
            if answer.text != recorded['answer'] or clean_citations([asdict(s) for s in answer.sources]) != clean_citations(recorded['citations']):
                raise ValueError(f'Variant postprocessing changed: {number}/{limit}')
            comparisons.append({'number': number, 'limit': limit, 'full_input_equal': True,
                                'variant_input_equal': True, 'answer_and_citations_equal': True})
    args.output.write_text(json.dumps(comparisons, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Compared {len(numbers)} full inputs and {len(comparisons)} variant inputs and answers')


if __name__ == '__main__':
    main()
