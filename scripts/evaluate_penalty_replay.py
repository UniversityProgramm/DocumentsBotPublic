"""Re-evaluate 503 on saved passages; does not execute current retrieval."""
import argparse
import gzip
import json
from pathlib import Path

from documents_bot.ai import rag
from documents_bot.core.models import Chunk, SearchResult


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new output JSONL file')
    parser.add_argument('--input', type=Path, default=Path('tests/fixtures/reverse-printing-503.jsonl.gz'),
                        help='saved input JSONL.GZ (default: historical reverse-printing run)')
    args = parser.parse_args()
    source, target = args.input, args.output
    if source.resolve() == target.resolve():
        parser.error('input and output must be different files')
    with gzip.open(source, 'rt', encoding='utf-8') as stream, target.open('x', encoding='utf-8') as output:
        for row in map(json.loads, stream):
            if row['number'] != 503:
                continue
            payload = json.loads(row['model_input']['messages'][1]['content'])
            passages = []
            for data in row['candidates'][:len(payload['sources'])]:
                data = dict(data)
                if data.get('continuation'):
                    data['continuation'] = Chunk(**data['continuation'])
                passages.append(SearchResult(**data))
            # Compare all prompt/parameters reconstructed from saved passages.
            # Retrieval is deliberately not rerun and may now rank differently.
            expected_messages = [{'role': 'system', 'content': rag.SYSTEM_PROMPT},
                                 {'role': 'user', 'content': json.dumps({
                                     'sources': [rag._model_source(i, p) for i, p in enumerate(passages, 1)],
                                     'question': row['question'],
                                 }, ensure_ascii=False)}]
            expected_input = {'messages': expected_messages, 'max_tokens': 512, 'temperature': 0,
                              'response_format': rag.EVIDENCE_FORMAT}
            if expected_input != row['model_input']:
                raise ValueError(f'Вход модели изменился: {row["variant"]}')
            content = row['model_response']['choices'][0]['message']['content']
            answer = rag._verified_answer(content, passages)
            facts = rag.requested_facts(row['question'])
            if facts and (answer.sources or rag._empty_selection(content)):
                answer = rag._complete_facts(answer, passages, facts, row['question'])
            result = {'number': row['number'], 'variant': row['variant'],
                      'reconstructed_input_equal': True, 'retrieval_rerun': False, 'before': row['answer'],
                      'after': answer.text, 'source_count': len(answer.sources)}
            output.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(row['variant'], 'reconstructed_input_equal', True, 'source_count', len(answer.sources))


if __name__ == '__main__':
    main()
