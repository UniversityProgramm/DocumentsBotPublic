import json
from types import SimpleNamespace

import pytest
from documents_bot.ai import rag
from documents_bot.core.models import SearchResult
from scripts.evaluate_rag import Recorder


def test_summary_status_preserves_insufficient_when_search_results_empty():
    from scripts.evaluate_rag import summary_status

    row = {'message': 'Недостаточно данных в найденных документах для ответа',
           'summary_shown': False, 'context': [], 'verification': 'insufficient'}
    assert summary_status(row) == 'insufficient'
    row['verification'] = 'fallback'
    assert summary_status(row) == 'no_search_results'
    del row['context']
    assert summary_status(row) == 'search_failed'


def response(value):
    return {'choices': [{'message': {'content': value}}]}


@pytest.mark.parametrize(('answer', 'expected'), [
    (None, 'fallback'),
    (rag.GroundedAnswer('error', failed=True), 'failed'),
    (rag.GroundedAnswer('missing', insufficient=True), 'insufficient'),
    (rag.GroundedAnswer('form'), 'form'),
    (rag.GroundedAnswer('quote'), 'verified'),
])
def test_outcome_priority(monkeypatch, answer, expected):
    recorder = Recorder('unused', 0, None)
    source = SearchResult('f.docx', 'Form', 'text', None, None, form_title='Form')
    monkeypatch.setattr(recorder.answerer, 'answer_with_sources', lambda q, s: answer)
    recorder.row = {}
    recorder.answer_with_sources('q', [source] if expected != 'verified' else [])
    assert recorder.row['verification'] == expected


def test_invalid_json_and_empty_selection(monkeypatch):
    source = SearchResult('a.pdf', 'Doc', 'A useful passage.', 1, None)
    class Model:
        def __init__(self): self.content = 'not json'
        def tokenize(self, *args, **kwargs): return []
        def create_chat_completion(self, **kwargs): return response(self.content)
    model = Model()
    monkeypatch.setattr(rag, '_load_llama', lambda **kwargs: model)
    for content, status in [('not json', 'fallback'), ('{"evidence": []}', 'insufficient'),
                            ('{"evidence": [1]}', 'verified')]:
        model.content = content
        recorder = Recorder('unused', 0, None)
        recorder.row = {'number': 1, 'question': 'q'}
        recorder.answer_with_sources('q', [source])
        assert recorder.row['verification'] == status
        if content == 'not json':
            assert recorder.row['verified_ids'] == []


def test_all_sent_messages_in_order(monkeypatch, tmp_path):
    import asyncio
    import io
    from documents_bot.telegram.handlers import _pack_messages, _source_blocks
    from scripts import evaluate_rag as evaluation

    sources = [SearchResult(f'{i}.pdf', f'Doc {i}', str(i) * 3000, i, f'https://example.test/{i}')
               for i in range(1, 4)]
    expected = _pack_messages([block for source in sources for block in _source_blocks(source)])
    assert len(expected) == 3

    class StubRecorder(evaluation.Recorder):
        def retrieve(self, query):
            return sources
        def answer_with_sources(self, query, selected):
            self.row['model_response'] = {'stub': True}
            self.row['verification'] = 'verified'
            return rag.GroundedAnswer(' '.join(source.excerpt for source in sources), tuple(sources))

    monkeypatch.setattr(evaluation, 'Recorder', StubRecorder)
    monkeypatch.setattr(evaluation, 'questions', lambda suite: [dict(number=1, question='q', mixed=False), dict(number=2, question='q2', mixed=False)])
    args = SimpleNamespace(suite='x', questions='', replay=None, model='unused', gpu_layers=0)
    output = io.StringIO()
    word = evaluation.synthetic_word(tmp_path)
    asyncio.run(evaluation.run(args, [], word, None, output))
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(rows) == 2
    assert all(row['messages'] == expected and row['message'] == '\n\n'.join(expected) for row in rows)
