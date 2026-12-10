import gzip
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from documents_bot.ai import rag
from documents_bot.core.models import SearchResult


ROOT = Path(__file__).resolve().parents[1]


def run_script(name, *args):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, str(ROOT / 'scripts' / name), *map(str, args)],
                          cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', timeout=120)


def test_docx_structure_experiment_reports_both_variants():
    result = run_script('check_docx_structure_loss.py')
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    first, second = data['variants']
    assert first['cells'] != second['cells']
    assert first['header_flag'] != second['header_flag']
    assert data['structure_loss_reproduced'] == (first['indexed_text'] == second['indexed_text'])


def test_table_performance_script():
    result = run_script('evaluate_table_performance.py')
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data['rows'] == 300 and data['chunks'] > 0
    assert 'max_rss_platform_units' in data
    if sys.platform == 'win32':
        assert data['max_rss_platform_units'] is None


def test_citation_parts_reads_and_writes_utf8(tmp_path, monkeypatch):
    class FakeLlama:
        def __init__(self, **kwargs):
            pass

        def create_chat_completion(self, **kwargs):
            system = kwargs['messages'][0]['content']
            content = {'parts': ['Какой срок?']} if 'Разбей вопрос' in system else {
                'mapping': [{'part': 1, 'evidence': [1]}]}
            return {'choices': [{'message': {'content': json.dumps(content, ensure_ascii=False)}}]}

    monkeypatch.setitem(sys.modules, 'llama_cpp', types.SimpleNamespace(Llama=FakeLlama))
    script = importlib.import_module('scripts.evaluate_citation_parts')
    annotations = tmp_path / 'аннотации.json'
    output = tmp_path / 'результат.jsonl.gz'
    annotations.write_text(json.dumps([{'run': 'тест', 'number': 1, 'labels': [1],
                                        'question': 'Какой срок?', 'passages': [{'excerpt': 'Срок три дня'}]}],
                                      ensure_ascii=False), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['evaluate_citation_parts.py', 'dummy.gguf', str(annotations), str(output)])
    script.main()
    with gzip.open(output, 'rt', encoding='utf-8') as stream:
        row = json.loads(stream.readline())
    assert row['parts'] == ['Какой срок?'] and row['predicted_ids'] == [1]


def test_penalty_replay_requires_new_distinct_output_and_matching_input(tmp_path):
    candidate = {'id': 'doc', 'title': 'Документ', 'excerpt': 'Текст документа.', 'page': 1,
                 'download_url': None}
    question = 'Что сказано?'
    passage = SearchResult(**candidate)
    payload = {'sources': [rag._model_source(1, passage)], 'question': question}
    model_input = {'messages': [{'role': 'system', 'content': rag.SYSTEM_PROMPT},
                                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                   'max_tokens': 512, 'temperature': 0, 'response_format': rag.EVIDENCE_FORMAT}
    row = {'number': 503, 'variant': 'test', 'question': question, 'candidates': [candidate],
           'model_input': model_input, 'model_response': {'choices': [{'message': {'content': '{"evidence":[1]}'}}]},
           'answer': 'до'}
    source = tmp_path / 'input.jsonl.gz'
    with gzip.open(source, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    target = tmp_path / 'output.jsonl'
    result = run_script('evaluate_penalty_replay.py', target, '--input', source)
    assert result.returncode == 0, result.stderr
    assert json.loads(target.read_text(encoding='utf-8'))['reconstructed_input_equal'] is True
    original = target.read_bytes()
    assert run_script('evaluate_penalty_replay.py', target, '--input', source).returncode != 0
    assert target.read_bytes() == original
    assert run_script('evaluate_penalty_replay.py', source, '--input', source).returncode != 0
    row['model_input']['temperature'] = 1
    with gzip.open(source, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    result = run_script('evaluate_penalty_replay.py', tmp_path / 'mismatch.jsonl', '--input', source)
    assert result.returncode != 0 and 'Вход модели изменился' in result.stderr
