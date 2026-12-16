"""Regression controls for the SPO practice-report frame rule and its exception."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Update

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.search import SearchService, normalize
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import WAITING_MESSAGE, create_dispatcher

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ('Отчёт о практике колледжа: какие поля слева и справа и есть ли '
            'исключения из требования рамки для технических специальностей?')
QUESTION_205 = 'Как СТО 006–2025 велит оформлять цифру страницы внизу, если на листе нет рамки?'


def contains_all(passage, *words):
    text = normalize(passage['excerpt'])
    return all(word in text for word in words)


def is_020_page9(passage):
    return 'СТО 020' in passage['title'] and passage['page'] == 9


def is_margins(p):
    return is_020_page9(p) and contains_all(p, 'левое', '30 мм', 'правое', '15 мм')


def is_requirement(p):
    return is_020_page9(p) and contains_all(p, 'обучающиеся технических специальностей', 'ограничительной рамкой')


def is_exception(p):
    return is_020_page9(p) and contains_all(p, 'титульный лист', 'задание на практику', 'дневник', 'без рамки')


@pytest.fixture(scope='module')
def corpus(tmp_path_factory):
    store = PersistentStore(tmp_path_factory.mktemp('practice_frame') / 'index.sqlite', ROOT / 'documents')
    report = store.sync()
    assert not report.failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    yield service, store.documents()
    store.close()


class SelectIncomplete:
    def __init__(self):
        self.sources = []
        self.selected = []

    def create_chat_completion(self, *, messages, **kwargs):
        self.sources = json.loads(messages[1]['content'])['sources']
        for predicate in (is_margins, is_exception,
                          lambda p: 'СТО 006' in p['title'] and contains_all(p, 'размеров полей')):
            match = next((p for p in self.sources if predicate(p)), None)
            if match:
                self.selected.append(match['id'])
        return {'choices': [{'message': {'content': json.dumps({'evidence': self.selected})}}]}


def assert_expected_answer(text):
    text = normalize(text)
    for marker in ('левое', '30 мм', 'правое', '15 мм', 'обучающиеся технических специальностей',
                   'ограничительной рамкой', 'титульный лист', 'задание на практику', 'дневник', 'без рамки'):
        assert marker in text
    assert '05121346' not in text
    assert '51151189' not in text
    assert '8.1.6' not in text
    assert '5.7' not in text


def test_practice_report_frame_keeps_requirement_and_exception(corpus):
    service, documents = corpus
    model = SelectIncomplete()
    result = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        QUESTION, service.retrieve(QUESTION))
    for predicate in (is_margins, is_requirement, is_exception):
        assert any(predicate(p) for p in model.sources), 'Expected rule was absent from model input'
    assert not any(is_requirement(p) and p['id'] in model.selected for p in model.sources)
    assert_expected_answer(result.text)
    url = next(doc.download_url for doc in documents.values() if 'СТО 020' in doc.title)
    assert result.sources
    assert all('СТО 020' in source.title and source.page == 9 and source.download_url == url
               for source in result.sources)


def test_telegram_practice_report_frame(corpus):
    service, documents = corpus
    url = next(doc.download_url for doc in documents.values() if 'СТО 020' in doc.title)

    async def exercise():
        answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectIncomplete())
        dispatcher = create_dispatcher(service, answerer=answerer, default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            update = Update.model_validate({
                'update_id': 1,
                'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000,
                            'chat': {'id': 123, 'type': 'private'}, 'text': QUESTION},
            })
            await dispatcher.feed_update(bot, update)
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list
                        if isinstance(call.args[1], SendMessage) and call.args[1].text != WAITING_MESSAGE]
            text = '\n'.join(messages)
            assert_expected_answer(text)
            assert 'страница: 9' in normalize(text)
            assert normalize(url) in normalize(text)
            assert 'сто 006' not in normalize(text)
        finally:
            await bot.session.close()

    asyncio.run(exercise())


def test_existing_page_numbering_question_205_is_not_changed(corpus):
    service, documents = corpus

    class Page28:
        def create_chat_completion(self, *, messages, **kwargs):
            sources = json.loads(messages[1]['content'])['sources']
            p = next(p for p in sources if 'СТО 006' in p['title'] and p['page'] == 28
                     and contains_all(p, 'в центре нижней части листа', 'без точки'))
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id']]})}}]}

    result = RAGAnswerer('unused', model_factory=lambda **kwargs: Page28()).answer_with_sources(
        QUESTION_205, service.retrieve(QUESTION_205))
    assert 'в центре нижней части листа' in normalize(result.text)
    assert 'без точки' in normalize(result.text)
    url = next(doc.download_url for doc in documents.values() if 'СТО 006' in doc.title)
    assert all('СТО 006' in p.title and p.page == 28 and p.download_url == url for p in result.sources)


def test_exception_is_only_accepted_from_same_document_page_and_footnote():
    from documents_bot.ai.evidence import requested_facts
    from documents_bot.ai.rag import GroundedAnswer, _complete_facts
    from documents_bot.core.models import SearchResult

    def source(doc_id, page, text):
        return SearchResult(doc_id, 'Практика СПО', text, page, 'https://example.org/' + doc_id)

    main = source('a.pdf', 9, 'Обучающиеся технических специальностей выполняют отчёт на листах с ограничительной рамкой 2 и основной надписью.')
    margin = source('a.pdf', 9, 'Отчётность о практике оформляется с соблюдением следующих размеров полей: левое – 30 мм; правое – 15 мм.')
    exception_text = 'титульный лист, задание на практику, дневник по практике оформляются на листах без рамки.'
    other = source('b.pdf', 9, '2 ' + exception_text)
    different_page = source('a.pdf', 10, '2 ' + exception_text)
    wrong_note = source('a.pdf', 9, '3 ' + exception_text)
    result = _complete_facts(GroundedAnswer(''), [main, margin, other, different_page, wrong_note], requested_facts(QUESTION), QUESTION)
    assert 'ограничительной рамкой' in normalize(result.text)
    assert 'без рамки' not in normalize(result.text)
    assert 'не удалось найти' in normalize(result.text)
    assert all(s.id == 'a.pdf' and s.page == 9 for s in result.sources)


def test_exception_does_not_link_to_unrelated_frame_mention():
    from documents_bot.ai.evidence import requested_facts
    from documents_bot.ai.rag import GroundedAnswer, _complete_facts
    from documents_bot.core.models import SearchResult

    title = 'Практика СПО'
    unrelated = SearchResult('a.pdf', title, 'Описание рамки 2 приводится в примере.', 9, None)
    exception = SearchResult('a.pdf', title, '2 Титульный лист, задание на практику, дневник по практике оформляются на листах без рамки.', 9, None)
    result = _complete_facts(GroundedAnswer(''), [unrelated, exception], requested_facts(QUESTION), QUESTION)
    assert result.insufficient and not result.sources
