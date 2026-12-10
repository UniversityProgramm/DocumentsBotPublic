import copy
import json
import pytest
from documents_bot.ai import rag
from documents_bot.core.models import SearchResult
from scripts.evaluate_rag import Recorder


def test_summary_records_and_replays_both_model_calls(monkeypatch):
    source = SearchResult('a.pdf', 'Doc', 'Relevant text.', 1, None)
    monkeypatch.setattr(rag, '_candidate_passages', lambda q, s: s)

    class Model:
        def tokenize(self, *args, **kwargs):
            return []

        def create_chat_completion(self, **kwargs):
            if 'sentences' in json.loads(kwargs['messages'][1]['content']):
                content = '{"summary":[1]}'
            else:
                content = '{"evidence":[1]}'
            return {'choices': [{'message': {'content': content}}]}

    monkeypatch.setattr(rag, '_load_llama', lambda **kwargs: Model())
    original = Recorder('unused', 0, None, summary=True)
    original.row = {'number': 1, 'question': 'q'}
    answer = original.answer_with_sources('q', [source])
    assert answer.summary == 'Relevant text.'
    assert len(original.row['model_calls']) == 2
    record = copy.deepcopy(original.row)
    replay = Recorder('unused', 0, {1: record}, summary=True)
    replay.row = {'number': 1, 'question': 'q'}
    assert replay.answer_with_sources('q', [source]).summary == answer.summary
    assert replay.call_index == 2
    assert replay.replay_error is None


def test_short_context_replays_exact_truncated_input(monkeypatch):
    sources = [SearchResult(f'{i}.pdf', 'Doc', f'Passage {i} text.', i, None) for i in range(1, 4)]
    monkeypatch.setattr(rag, '_candidate_passages', lambda q, s: s)
    class Model:
        def tokenize(self, data, **kwargs):
            if data.startswith(b'{'):
                return [0] * (len(json.loads(data)['sources']) * 90)
            return [0] * 10
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}
    monkeypatch.setattr(rag, '_load_llama', lambda **kwargs: Model())
    original = Recorder('unused', 0, None, context_size=400, max_tokens=100)
    original.row = {'number': 1, 'question': 'q'}
    original.answer_with_sources('q', sources)
    record = copy.deepcopy(original.row)
    assert len(record['candidates']) == 3
    assert len(json.loads(record['model_input']['messages'][1]['content'])['sources']) == 1
    replay = Recorder('unused', 0, {1: record}, context_size=400, max_tokens=100)
    replay.row = {'number': 1, 'question': 'q'}
    replay.answer_with_sources('q', sources)
    assert replay.replay_error is None
    assert replay.row['model_input'] == record['model_input']
    broken = copy.deepcopy(record)
    broken['tokenization'][0]['sha256'] = 'wrong'
    replay = Recorder('unused', 0, {1: broken}, context_size=400, max_tokens=100)
    replay.row = {'number': 1, 'question': 'q'}
    replay.answer_with_sources('q', sources)
    assert 'вопрос 1' in str(replay.replay_error)
    assert replay.row.get('model_response') is None


def test_legacy_replay_requires_matching_input(monkeypatch):
    source = SearchResult('a.pdf', 'Doc', 'Relevant text.', 1, None)
    class Model:
        def tokenize(self, *args, **kwargs): return []
        def create_chat_completion(self, **kwargs): return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}
    monkeypatch.setattr(rag, '_load_llama', lambda **kwargs: Model())
    original = Recorder('unused', 0, None)
    original.row = {'number': 1, 'question': 'q'}
    original.answer_with_sources('q', [source])
    record = copy.deepcopy(original.row)
    record.pop('tokenization')
    replay = Recorder('unused', 0, {1: record})
    replay.row = {'number': 1, 'question': 'q'}
    replay.answer_with_sources('q', [source])
    assert replay.replay_error is None
    replay = Recorder('unused', 0, {1: record})
    replay.row = {'number': 1, 'question': 'changed'}
    replay.answer_with_sources('changed', [source])
    assert replay.replay_error is not None


def test_persistent_mixed_index_preserves_text_pages_and_urls(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from scripts import evaluate_rag as evaluation
    root = tmp_path / 'corpus'
    root.mkdir()
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 20 250 Td (xylophone uniquemarker) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(content)
    with (root / 'rules.pdf').open('wb') as stream: writer.write(stream)
    doc = Document()
    doc.add_paragraph('xylophone wordmarker')
    doc.save(root / 'other.docx')
    (root / 'metadata.json').write_text(json.dumps({'rules.pdf': {'download_url': 'https://example.test/a'}, 'other.docx': {'download_url': 'https://example.test/b'}}), encoding='utf-8')
    async def inspect(args, standard, mixed, output):
        results = mixed.retrieve('xylophone')
        pdf = next(x for x in results if x.id == 'rules.pdf')
        word = next(x for x in results if x.id == 'other.docx')
        assert (pdf.page, pdf.download_url) == (2, 'https://example.test/a')
        assert (word.page, word.download_url) == (None, 'https://example.test/b')
        assert not any(x.id == '__diagnostic_training_centre__.docx' for x in standard.retrieve('журнал заявок'))
    monkeypatch.setattr(evaluation, '_run_with_services', inspect)
    asyncio.run(evaluation.run(SimpleNamespace(persistent=True, documents=root), [], None, None, None))
    assert sorted(p.name for p in root.iterdir()) == ['metadata.json', 'other.docx', 'rules.pdf']


def test_cli_settings_priority_and_question_file(monkeypatch, tmp_path):
    import sys
    from scripts import evaluate_rag as evaluation
    settings = tmp_path / 'settings.env'
    settings.write_text('RAG_CONTEXT_SIZE=4096\nRAG_MAX_TOKENS=256\nGLINER_ENABLED=0\n', encoding='utf-8')
    questions = tmp_path / 'questions.json'
    questions.write_text(json.dumps([{'number': 7, 'question': 'Вопрос', 'mixed': False}], ensure_ascii=False), encoding='utf-8')
    seen = {}
    async def fake_run(args, documents, word, extractor, output):
        seen.update(vars(args)); seen['extractor'] = extractor
    monkeypatch.setenv('RAG_CONTEXT_SIZE', '6000')
    monkeypatch.delenv('RAG_MAX_TOKENS', raising=False)
    monkeypatch.setenv('GLINER_ENABLED', '0')
    monkeypatch.setattr(evaluation, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['evaluate_rag', str(tmp_path / 'out.jsonl'), 'unused', '--persistent', '--env-file', str(settings), '--context-size', '7000', '--questions-file', str(questions)])
    evaluation.main()
    assert (seen['context_size'], seen['max_tokens'], seen['extractor']) == (7000, 256, None)
    assert seen['questions_file'] == questions
    assert seen['effective_settings']['index'] == 'temporary_sqlite'
    assert seen['effective_settings']['gliner_available'] is False
    assert seen['effective_settings']['seed'] == 42


def test_rejects_duplicate_or_invalid_question_records(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from scripts.evaluate_rag import _run_with_services
    for rows in ([{'number': 1, 'question': 'a', 'mixed': False}, {'number': 1, 'question': 'b', 'mixed': True}],
                 [{'number': True, 'question': ' ', 'mixed': 0}]):
        path = tmp_path / 'questions.json'
        path.write_text(json.dumps(rows), encoding='utf-8')
        with pytest.raises(ValueError, match='набор вопросов'):
            asyncio.run(_run_with_services(SimpleNamespace(questions_file=path, suite='primary'), None, None, None))
