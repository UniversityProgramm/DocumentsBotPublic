"""Controls for preserving selected answers to compound questions."""

import asyncio
import json

import pytest

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult
from documents_bot.telegram.handlers import create_dispatcher
from aiogram import Bot
from aiogram.types import Update


def test_storage_period_does_not_inherit_the_leave_application_procedure():
    class SelectStorage:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            selected = next(passage['id'] for passage in passages if 'хранятся' in passage['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [selected]})}}]}

    url = 'https://example.test/academic-leave.pdf'
    procedure = SearchResult('leave.pdf', 'Положение об академическом отпуске',
                             'Академический отпуск предоставляется на основании заявления.', 4, url)
    retention = SearchResult('leave.pdf', procedure.title,
                             'Протоколы хранятся у секретаря комиссии 5 лет.', 8, url)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectStorage()).answer_with_sources(
        'Сколько лет хранят протоколы комиссии по академическому отпуску?', [procedure, retention])
    assert 'у секретаря комиссии 5 лет' in answer.text
    assert [source.page for source in answer.sources] == [8]
    assert answer.sources[0].download_url == url


def test_partial_answer_warns_that_requested_confirmation_phone_is_not_in_quotes():
    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    sources = [SearchResult('rules.docx', 'Правила',
                            'Заявку на пайку подают за три рабочих дня.', None, None)]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        'За сколько рабочих дней подают заявку на пайку и по какому телефону её подтверждают?', sources)
    assert 'три рабочих дня' in answer.text
    assert 'не удалось' in answer.text.lower() and 'телефон' in answer.text.lower()


def test_partial_phone_answer_in_telegram():
    class Search:
        def retrieve(self, query):
            return [SearchResult('rules.docx', 'Правила', 'Заявку на пайку подают за три рабочих дня.',
                                 None, 'https://example.test/rules')]

    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    async def exercise():
        dispatcher = create_dispatcher(Search(), answerer=RAGAnswerer('unused', model_factory=lambda **kwargs: Model()), default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            if getattr(method, 'text', None) != 'Ищу ответ в документах…':
                messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            await dispatcher.feed_update(bot, Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'},
                'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                'text': 'За сколько рабочих дней подают заявку на пайку и по какому телефону её подтверждают?'}}))
        finally:
            await bot.session.close()
        text = '\n'.join(messages)
        assert 'три рабочих дня' in text and 'не удалось' in text.lower() and 'телефон' in text.lower()
        assert 'https://example.test/rules' in text and 'Страница:' not in text

    asyncio.run(exercise())


def test_phone_in_selected_quote_is_not_reported_missing():
    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    sources = [SearchResult('rules.docx', 'Правила',
                            'Заявку подают за три рабочих дня, подтверждают по телефону 8-800-555-35-35.', None, None)]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        'За сколько рабочих дней подают заявку и по какому телефону её подтверждают?', sources)
    assert '8-800-555-35-35' in answer.text
    assert 'не удалось' not in answer.text.lower()


def test_confirmation_phone_with_matching_subject_is_preserved():
    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    sources = [SearchResult('rules.docx', 'Правила',
                            'Заявку на пайку подают за три рабочих дня. Заявку на пайку подтверждают по телефону 8-800-555-35-35.',
                            None, 'https://example.test/rules')]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        'За сколько рабочих дней подают заявку на пайку и по какому телефону её подтверждают?', sources)
    assert '8-800-555-35-35' in answer.text and 'не удалось' not in answer.text.lower()
    assert answer.sources and answer.sources[0].download_url == 'https://example.test/rules'


@pytest.mark.parametrize('extra', [
    'Документ действует с 01.03.2026.',
    'ИНН организации 1234567890.',
    'Телефон отдела кадров 8-800-555-35-35.',
])
def test_unrelated_numbers_do_not_hide_phone_check_notice(extra):
    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}

    sources = [SearchResult('rules.docx', 'Правила',
                            'Заявку на пайку подают за три рабочих дня. ' + extra, None, None)]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        'За сколько рабочих дней подают заявку на пайку и по какому телефону её подтверждают?', sources)
    assert 'не удалось' in answer.text.lower() and 'телефон' in answer.text.lower()


@pytest.mark.parametrize('include_place', [True, False])
def test_selected_signature_place_survives_date_completion(include_place):
    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    sources = [SearchResult('one.pdf', 'СТО 006', 'Введён в действие с 01.03.2026.', 2, 'https://example.test/one')]
    if include_place:
        sources.append(SearchResult('two.docx', 'Правила',
                                     'Личную подпись ставят в правом нижнем углу титульного листа.',
                                     None, 'https://example.test/two'))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        'С какого числа введён в действие СТО 006 и где поставить личную подпись?', sources)
    assert any(p.page == 2 and p.download_url == 'https://example.test/one' for p in answer.sources)
    if include_place:
        assert any(p.page is None and p.download_url == 'https://example.test/two' for p in answer.sources)
        assert 'не удалось' not in answer.text.lower()
    else:
        assert 'место личной подписи' in answer.text.lower() and 'не удалось' in answer.text.lower()


def test_generic_document_topic_does_not_confirm_a_due_date():
    sources = [
        SearchResult('rules.pdf', 'СТО 006', 'Введён в действие с 01.03.2026.', 2, None),
        SearchResult('other.pdf', 'Правила', 'Отчёт по практике содержит 12 страниц.', 3, None),
    ]

    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        'Когда вступил в действие СТО 006? Срок отчёта по практике?', sources)
    assert '01.03.2026' in answer.text
    assert all(source.id != 'other.pdf' for source in answer.sources)
