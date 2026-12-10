"""A document's declared scope is not limited to its metadata title."""

import pytest
from docx import Document as WordDocument

from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_spo_scope_in_document_body_excludes_higher_education(tmp_path, method):
    root = tmp_path / 'documents'
    root.mkdir()
    document = WordDocument()
    document.add_paragraph('Практика студентов СПО. uniquebodymarker')
    document.save(root / 'Регламент.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        assert not store.sync().failed
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        search = getattr(service, method)
        results = search('СПО практика uniquebodymarker')
        assert results and results[0].id == 'Регламент.docx' and results[0].page is None
        assert not search('ВО практика uniquebodymarker')
    finally:
        store.close()


def test_scope_survives_to_rag_even_when_selected_passage_has_no_level(tmp_path):
    root = tmp_path / 'documents'
    root.mkdir()
    document = WordDocument()
    document.add_paragraph('Практика студентов СПО.')
    document.add_paragraph('Другой текст. ' * 100)
    document.add_paragraph('Направление студентов на практику оформляется приказом директора.')
    document.save(root / 'Регламент.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        assert not store.sync().failed
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        question = 'Кто издаёт приказ о направлении студентов колледжа на практику?'
        sources = service.retrieve(question)
        assert any('директора' in (s.fragment or '') for s in sources)

        class EmptySelection:
            def create_chat_completion(self, **kwargs):
                return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}

        answer = RAGAnswerer('unused', model_factory=lambda **kw: EmptySelection()).answer_with_sources(question, sources)
        assert answer and not answer.insufficient
        assert 'директора' in answer.text
    finally:
        store.close()


def test_incidental_reference_does_not_limit_general_document(tmp_path):
    root = tmp_path / 'documents'
    root.mkdir()
    document = WordDocument()
    document.add_paragraph('Общие правила для всех обучающихся. Существуют отдельные нормы для СПО. uniquemarker')
    document.save(root / 'Регламент.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        assert not store.sync().failed
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        assert service.search('ВО uniquemarker')
        assert service.retrieve('ВО uniquemarker')
    finally:
        store.close()


def test_rag_cannot_confirm_other_level_even_if_passed_directly():
    source = SearchResult('regulation.docx', 'Регламент',
                          'Направление студентов на практику оформляется приказом директора.',
                          None, None, education_scope=('СПО',))
    answerer = RAGAnswerer('unused', model_factory=lambda **kw: pytest.fail('Исключённый источник дошёл до модели'))
    result = answerer.answer_with_sources('Кто издаёт приказ о направлении студентов вуза на практику?', [source])
    assert result.insufficient and not result.sources
