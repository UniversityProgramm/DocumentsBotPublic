import json
import pytest
from documents_bot.ai.rag import RAGAnswerer, _candidate_passages
from documents_bot.core.models import Chunk, Document, SearchResult
from documents_bot.core.search import SearchService

class Select:
    def __init__(self): self.sources = []
    def create_chat_completion(self, *, messages, **kwargs):
        self.sources = json.loads(messages[1]['content'])['sources']
        ids = [s['id'] for s in self.sources if 'марципан' in s['excerpt'].lower()]
        return {'choices': [{'message': {'content': json.dumps({'evidence': ids[:3]})}}]}

@pytest.mark.parametrize('count', [20, 120, 150])
def test_title_heavy_pdf_does_not_hide_docx_body_match(count):
    pdf = Document('a', 'Марципан', (), 'https://example.test/a', tuple(Chunk('a', f'Текст номер {i}', i+1) for i in range(count)))
    word = Document('b', 'Другой документ', (), 'https://example.test/b', (Chunk('b', 'Марципан находится в содержимом.'),))
    search = SearchService([pdf, word])
    assert {x.id for x in search.search('марципан')} == {'a', 'b'}
    results = search.retrieve('марципан')
    assert any(x.id == 'b' for x in results)
    model = Select()
    answer = RAGAnswerer('unused', model_factory=lambda **kw: model).answer_with_sources('марципан', results)
    assert any('Марципан находится' in x['excerpt'] for x in model.sources)
    assert any(x.id == 'b' and x.page is None and x.download_url == word.download_url for x in answer.sources)

def test_identical_excerpts_keep_document_and_page():
    sources = [SearchResult('a', 'A', 'Общая цитата.', 2, 'https://a'), SearchResult('b', 'B', 'Общая цитата.', None, 'https://b')]
    passages = _candidate_passages('Общая цитата', sources)
    assert {(p.id, p.page) for p in passages} == {('a', 2), ('b', None)}


def test_explicit_comparison_preserves_distinct_sources_with_identical_text():
    pdf = Document('a', 'СТО 014-2025', (), 'https://example.test/a', (
        Chunk('a', 'Отчёт подают ежегодно.', 3),))
    word = Document('b', 'СТО 020-2025', (), 'https://example.test/b', (
        Chunk('b', 'Отчёт подают ежегодно.'),
        Chunk('b', 'Отчёт подают ежегодно в деканат по утверждённому порядку.'),))
    service = SearchService([pdf, word])
    class Both:
        def create_chat_completion(self, *, messages, **kwargs):
            candidates = json.loads(messages[1]['content'])['sources']
            selected = [s for s in candidates if s['excerpt'] == 'Отчёт подают ежегодно.']
            assert {s['title'] for s in selected} == {pdf.title, word.title}
            return {'choices': [{'message': {'content': json.dumps({'evidence': [s['id'] for s in selected]})}}]}
    q = 'Сравни СТО 014-2025 и СТО 020-2025: как ежегодно подают отчёт в деканат?'
    answer = RAGAnswerer('unused', model_factory=lambda **kw: Both()).answer_with_sources(q, service.retrieve(q))
    assert {(s.id, s.page, s.download_url) for s in answer.sources} == {('a', 3, pdf.download_url), ('b', None, word.download_url)}
    from documents_bot.telegram.handlers import format_results
    html = format_results(answer.sources)
    assert pdf.download_url in html and word.download_url in html and 'Страница: 3' in html
    import asyncio
    from aiogram import Bot
    from aiogram.types import Update
    from documents_bot.telegram.handlers import create_dispatcher
    async def exercise():
        dispatcher = create_dispatcher(service, answerer=RAGAnswerer('unused', model_factory=lambda **kw: Both()), default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []
        async def send(bot, method, **kwargs):
            messages.append(method.text)
            return True
        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': q}})
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()
        text = '\n'.join(messages)
        assert pdf.download_url in text and word.download_url in text
        assert 'Страница: 3' in text and text.count('Страница:') == 1
    asyncio.run(exercise())


def test_pdf_body_only_match_keeps_page_and_url_in_mixed_search():
    pdf = Document('a', 'Регламент', (), 'https://example.test/a.pdf', (Chunk('a', 'Уникальный кардамон хранится в архиве.', 7),))
    word = Document('b', 'Другая инструкция', (), 'https://example.test/b.docx', (Chunk('b', 'Кардамон используется для занятий.'),))
    service = SearchService([pdf, word])
    for results in (service.search('кардамон'), service.retrieve('кардамон')):
        match = next(item for item in results if item.id == 'a')
        assert match.page == 7 and match.download_url == pdf.download_url
        assert next(item for item in results if item.id == 'b').page is None
