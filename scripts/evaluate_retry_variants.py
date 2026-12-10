"""Evaluate shortened-context selections offline; never changes the application path.

Inputs are recorded full-model calls from evaluate_rag.py. Each variant copies the
complete original request and changes only the number of sources. This is a new
model invocation, not a replay of the original response.
"""
import argparse
import copy
import gzip
import json
from pathlib import Path
from time import perf_counter

from llama_cpp import Llama
from dataclasses import asdict

from documents_bot.ai import rag
from documents_bot.core.models import Chunk, SearchResult


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('input', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--questions', required=True, help='Comma-separated question numbers')
    args = parser.parse_args()
    numbers = {int(value) for value in args.questions.split(',')}
    rows = {}
    for path in args.input:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for row in map(json.loads, stream):
                if row['number'] in numbers:
                    if row['number'] in rows:
                        raise ValueError(f'Duplicate question: {row["number"]}')
                    rows[row['number']] = row
    if numbers - rows.keys():
        raise ValueError(f'Missing questions: {numbers - rows.keys()}')
    model = Llama(model_path=str(args.model), n_ctx=8192, n_gpu_layers=-1, seed=42, verbose=False)
    warmed = False
    with gzip.open(args.output, 'wt', encoding='utf-8') as output:
        for number in sorted(numbers):
            row = rows[number]
            original = row.get('model_input')
            if original is None:
                print(number, 'no original model call', flush=True)
                continue
            original_payload = json.loads(original['messages'][1]['content'])
            passages = []
            for candidate in row['candidates'][:len(original_payload['sources'])]:
                candidate = dict(candidate)
                if candidate.get('continuation') is not None:
                    candidate['continuation'] = Chunk(**candidate['continuation'])
                passages.append(SearchResult(**candidate))
            if [rag._model_source(i, passage) for i, passage in enumerate(passages, 1)] != original_payload['sources']:
                raise ValueError(f'Candidate and recorded model input differ: {number}')
            for limit in (1, 3, 5):
                request = copy.deepcopy(original)
                payload = json.loads(request['messages'][1]['content'])
                original_count = len(payload['sources'])
                payload['sources'] = payload['sources'][:limit]
                request['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
                if not warmed:
                    model.create_chat_completion(**request)
                    warmed = True
                # Prevent a shorter variant from reusing the previous variant's
                # token prefix; the model itself remains loaded and warm.
                model.reset()
                start = perf_counter()
                response = model.create_chat_completion(**request)
                elapsed = perf_counter() - start
                content = response['choices'][0]['message']['content']
                short_passages = passages[:limit]
                answer = rag._verified_answer(content, short_passages)
                facts = rag.requested_facts(row['question'])
                if facts and (answer.sources or rag._empty_selection(content)):
                    answer = rag._complete_facts(answer, short_passages, facts, row['question'])
                result = {'number': number, 'question': row['question'], 'limit': limit,
                          'original_source_count': original_count,
                          'original_verification': row.get('verification'),
                          'original_model_input': original,
                          'original_model_response': row['model_response'],
                          'model_input': request, 'model_response': response,
                          'answer': answer.text,
                          'citations': [asdict(source) for source in answer.sources],
                          'model_seconds': elapsed}
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
                output.flush()
                print(number, limit, round(elapsed, 2),
                      response['choices'][0]['message']['content'], flush=True)


if __name__ == '__main__':
    main()
