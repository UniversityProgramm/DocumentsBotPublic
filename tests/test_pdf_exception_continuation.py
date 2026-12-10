import json

import pytest

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import Chunk, Document
from documents_bot.core.search import SearchService


URL = 'https://example.test/rules.pdf'


def build_search(next_page):
    pdf = Document('rules.pdf', 'Правила', (), URL, (
        Chunk('rules.pdf', '4.1 Отчёт марципан необходимо представить до пятницы.', 3),
        Chunk('rules.pdf', next_page, 4),
    ))
    word = Document('other.docx', 'Другие правила', (), 'https://example.test/other.docx', (
        Chunk('other.docx', 'Марципан упомянут в другом документе.', None),
    ))
    return SearchService([pdf, word])


def test_explicit_exception_on_next_page_reaches_final_answer():
    search = build_search('Исключение из этого правила: при болезни отчёт представляют в понедельник.\n\n4.2 Другой пункт.')
    class SelectRule:
        def create_chat_completion(self, *, messages, **kwargs):
            sources = json.loads(messages[1]['content'])['sources']
            rule = next(source for source in sources if source['page'] == 3)
            return {'choices': [{'message': {'content': json.dumps({'evidence': [rule['id']]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectRule()).answer_with_sources(
        'Когда представить отчёт марципан?', search.retrieve('Когда представить отчёт марципан?'))
    assert 'до пятницы' in answer.text and 'при болезни' in answer.text
    assert [source.page for source in answer.sources] == [3, 4]
    assert all(source.download_url == URL for source in answer.sources)
    assert '4.2 Другой пункт' not in answer.text


def test_query_matching_only_exception_also_retrieves_prior_rule():
    search = build_search('Исключение из этого правила: при болезни отчёт представляют в понедельник.')
    results = search.retrieve('болезни понедельник')
    assert any(item.id == 'rules.pdf' and item.page == 3 and item.continuation
               and item.continuation.page == 4 for item in results)


@pytest.mark.parametrize('next_page', [
    '4.2 Новое правило. Исключение из этого правила: документы хранят отдельно.',
    'Новый раздел\n\nИсключение из этого правила: документы хранят отдельно.',
    'Исключение: отчёты другого подразделения хранят отдельно.',
])
def test_other_rules_are_not_attached_to_previous_page(next_page):
    search = build_search(next_page)
    result = next(item for item in search.retrieve('отчёт марципан') if item.id == 'rules.pdf' and item.page == 3)
    assert result.continuation is None


def test_exception_does_not_attach_after_unrelated_paragraph():
    pdf = Document('rules.pdf', 'Правила', (), URL, (
        Chunk('rules.pdf', '4.1 Отчёт марципан необходимо представить до пятницы.\n\nДокументы архива хранят постоянно.', 3),
        Chunk('rules.pdf', 'Исключение из этого правила: архив уничтожают по акту.', 4),
    ))
    search = SearchService([pdf])
    result = next(item for item in search.retrieve('отчёт марципан') if item.page == 3)
    assert result.continuation is None


def test_exception_heading_without_body_is_not_added_alone():
    search = build_search('Исключение из этого правила:\n\nПри болезни отчёт представляют в понедельник.')
    result = next(item for item in search.retrieve('отчёт марципан') if item.id == 'rules.pdf' and item.page == 3)
    assert result.continuation is None


def test_exception_heading_followed_by_numbered_clause_is_not_added_alone():
    search = build_search('Исключение из этого правила: 4.2 Новый пункт.')
    result = next(item for item in search.retrieve('отчёт марципан') if item.id == 'rules.pdf' and item.page == 3)
    assert result.continuation is None

@pytest.mark.parametrize('next_page,expected', [
    ('Исключение из правила 4.1: при болезни отчёт представляют в понедельник.\n\n4.2 Другой пункт.', True),
    ('Исключение из пункта 4.1: при болезни отчёт представляют в понедельник.', True),
    ('Исключение из правила 4.2: при болезни отчёт представляют в понедельник.', False),
    ('Исключение из правила 4.1:\n\nПри болезни отчёт представляют в понедельник.', False),
])
def test_numbered_exception_must_match_clause_and_have_body(next_page, expected):
    result = next(item for item in build_search(next_page).retrieve('отчёт марципан') if item.page == 3)
    assert bool(result.continuation) == expected


def test_real_pdf_continuation_excludes_marked_footnote(tmp_path):
    import shutil
    from pathlib import Path
    from documents_bot.core.storage import PersistentStore
    root = Path(__file__).resolve().parents[1] / 'documents'
    source = next(root.glob('*006*.pdf'))
    docs = tmp_path / 'docs'; docs.mkdir()
    shutil.copy2(source, docs / source.name)
    metadata = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    from unicodedata import normalize
    metadata = {source.name: next(value for key, value in metadata.items()
                                  if normalize('NFC', key) == normalize('NFC', source.name))}
    (docs / 'metadata.json').write_text(json.dumps({source.name: metadata[source.name]}, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite', docs); store.sync()
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    question = 'Из чего состоит гриф утверждения по п. 7.1.6 СТО 006?'
    class SelectRule:
        def create_chat_completion(self, *, messages, **kwargs):
            candidates = json.loads(messages[1]['content'])['sources']
            rule = next(s for s in candidates if s['page'] == 16 and '7.1.6' in s['excerpt'])
            assert rule['continuation']['page'] == 17
            assert 'при наличии' not in rule['excerpt']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [rule['id']]})}}]}
    answer = RAGAnswerer('unused', model_factory=lambda **kw: SelectRule()).answer_with_sources(question, service.retrieve(question))
    assert 'личная подпись должностного' in answer.text
    assert 'лица, утверждающего документ' in answer.text
    assert 'при наличии' not in answer.sources[0].excerpt
    assert {s.page for s in answer.sources} == {16, 17}
    assert all(s.download_url == metadata[source.name]['download_url'] for s in answer.sources)
    store.close()
