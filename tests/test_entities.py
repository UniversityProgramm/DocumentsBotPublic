import sqlite3

import pytest

from documents_bot.core.models import Chunk, Document
from documents_bot.core.search import SearchService


def document(document_id, text):
    return Document(document_id, 'Материалы', (), None, (Chunk(document_id, text, 1),))


class Extractor:
    def __init__(self, values):
        self.values = values

    def extract(self, query):
        if isinstance(self.values, Exception):
            raise self.values
        return self.values


def test_recognized_phrase_improves_relevance_without_dropping_other_words():
    docs = [document('first', 'практики дневник'), document('second', 'дневник практики'), document('third', 'практики архив')]
    baseline = SearchService(docs)
    assert baseline.search('дневник практики')[0].id == 'first'
    service = SearchService(docs, entity_extractor=Extractor(['дневник практики']))
    results = service.search('дневник практики')
    assert results[0].id == 'second'
    assert {r.id for r in results} == {'first', 'second', 'third'}


@pytest.mark.parametrize('entities', [[], RuntimeError('model unavailable')])
def test_no_entities_or_model_failure_falls_back_to_original_search(entities):
    docs = [document('one', 'правила практики'), document('two', 'правила отпуска')]
    query = 'правила практики'
    baseline = SearchService(docs).search(query)
    service = SearchService(docs, entity_extractor=Extractor(entities))
    assert service.search(query) == baseline


def test_unsafe_entity_output_cannot_inject_fts_query():
    docs = [document('one', 'дневник практики'), document('two', 'секретный текст')]
    service = SearchService(docs, entity_extractor=Extractor(['дневник практики" OR секретный']))
    results = service.search('дневник практики')
    assert [r.id for r in results] == ['one']


def test_external_index_observes_documents_added_later():
    connection = sqlite3.connect(':memory:')
    connection.execute("CREATE VIRTUAL TABLE chunks USING fts5(title, aliases, text, document_id UNINDEXED, page UNINDEXED, original UNINDEXED, tokenize='unicode61')")
    current_documents = {}
    service = SearchService(connection=connection, documents_provider=lambda: current_documents)
    assert service.search('unique') == []
    doc = document('new', 'unique')
    current_documents[doc.id] = doc
    connection.execute('INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)', ('материалы', '', 'unique', 'new', 1, 'unique'))
    assert [r.id for r in service.search('unique')] == ['new']


def test_real_gliner_adapter_uses_document_labels_and_extracts_entity_text():
    from documents_bot.ai.entities import GLiNEREntityExtractor

    class Model:
        def predict_entities(self, query, labels, threshold):
            assert query == 'Покажи СТО 014'
            assert 'standard number' in labels and 'document type' in labels
            assert threshold == 0.35
            return [{'text': 'СТО 014', 'label': 'standard number', 'start': 7, 'end': 14, 'score': 0.9}]

    assert GLiNEREntityExtractor(Model()).extract('Покажи СТО 014') == ['СТО 014']


def test_gliner_loads_only_local_files(monkeypatch):
    import sys
    from types import SimpleNamespace
    from documents_bot.ai.entities import GLiNEREntityExtractor

    model = object()
    calls = []
    monkeypatch.setitem(sys.modules, 'gliner', SimpleNamespace(
        GLiNER=SimpleNamespace(from_pretrained=lambda name, **kwargs: calls.append((name, kwargs)) or model)
    ))
    extractor = GLiNEREntityExtractor.from_pretrained('local-model')
    assert extractor.model is model
    assert calls == [('local-model', {'local_files_only': True})]


def test_search_returns_full_fragment_for_generation():
    full_text = 'Преамбула. ' * 50 + 'Дневник практики содержит сведения.'
    service = SearchService([document('one', full_text)])
    result = service.search('дневник')[0]
    assert result.fragment == full_text
    assert len(result.excerpt) <= 282


def test_rag_finds_other_word_forms_and_keeps_adjacent_pdf_passages():
    doc = Document('rules.pdf', 'Регламент', (), 'https://example.org/rules.pdf', (
        Chunk('rules.pdf', 'Резервирование студии звукозаписи.', 4),
        Chunk('rules.pdf', 'Заявку подают не позднее чем за 48 часов.', 4),
    ))
    results = SearchService([doc]).retrieve('Как зарезервировать время в студиях звукозаписи?')
    assert [r.fragment for r in results] == [chunk.text for chunk in doc.chunks]
    assert all(r.page == 4 and r.download_url == doc.download_url for r in results)


def test_rag_restricts_explicit_standard_and_keeps_both_for_comparison():
    old = Document('old.pdf', 'СТО 002–2024', (), None, (Chunk('old.pdf', 'Обновлённый стандарт СТО 001 действует с апреля.', 7),))
    new = Document('new.pdf', 'СТО 001–2025', (), None, (Chunk('new.pdf', 'Утверждён в январе.', 2),))
    service = SearchService([old, new])
    assert [r.id for r in service.retrieve('Когда утвердили СТО 001?')] == ['new.pdf']
    assert {r.id for r in service.retrieve('Чем отличаются СТО 001 и СТО 002?')} == {'old.pdf', 'new.pdf'}


def test_rag_respects_revision_when_both_editions_are_indexed():
    docs = [
        document('СТО 006–2021.pdf', 'Срок подачи — 30 дней.'),
        document('СТО 006–2025.pdf', 'Срок подачи — 14 дней.'),
    ]
    results = SearchService(docs).retrieve('Какой срок подачи по СТО 006-2025?')
    assert [item.id for item in results] == ['СТО 006–2025.pdf']


def test_reference_in_docx_body_does_not_identify_its_edition():
    other = document('СТО 006–2025.pdf', 'Оформление документов.')
    docx = Document('rules.docx', 'Правила выдачи', (), None, (
        Chunk('rules.docx', 'Срок подачи по СТО 555–2023 составляет 10 дней.'),
    ))
    service = SearchService([other, docx])
    assert service.retrieve('Какой срок подачи по СТО 555–2023?') == []
    results = service.retrieve('Какой срок подачи?')
    assert any(result.id == docx.id and result.page is None for result in results)
