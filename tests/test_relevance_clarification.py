"""Regression checks for relevance across existing and newly imported documents."""

import json
import shutil
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.methods import EditMessageReplyMarkup, SendMessage
from aiogram.types import Update
from docx import Document as WordDocument

from documents_bot.ai.rag import _candidate_passages
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.core.models import SearchResult
from documents_bot.telegram.handlers import create_dispatcher


ROOT = Path(__file__).resolve().parents[1]


class ClarificationHarness:
    def __init__(self):
        self.questions = []
        self.sent = []
        self.dispatcher = create_dispatcher(self)
        self.bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        self.bot.session.make_request = AsyncMock(side_effect=self.request)
        self.number = 0

    def search(self, question):
        self.questions.append(question)
        return [SearchResult('practice', 'Практика СПО', 'Правило практики.', 1, None,
                             education_scope=('СПО',))]

    async def request(self, bot, method, **kwargs):
        if isinstance(method, SendMessage):
            self.number += 1
            message = {'message_id': 1000 + self.number, 'date': 1700000000,
                       'chat': {'id': method.chat_id, 'type': 'private'},
                       'from': {'id': 123456, 'is_bot': True, 'first_name': 'Bot'},
                       'text': method.text}
            self.sent.append((method, message))
            from aiogram.types import Message
            return Message.model_validate(message).as_(bot)
        return True

    async def send(self, text, chat=100, user=42, reply=None):
        self.number += 1
        message = {'message_id': self.number, 'date': 1700000000,
                   'chat': {'id': chat, 'type': 'private'},
                   'from': {'id': user, 'is_bot': False, 'first_name': 'Student'}, 'text': text}
        if reply is not None:
            message['reply_to_message'] = reply
        await self.dispatcher.feed_update(self.bot, Update.model_validate(
            {'update_id': self.number, 'message': message}))

    def prompt(self):
        for method, message in reversed(self.sent):
            markup = method.reply_markup
            if markup is not None and hasattr(markup, 'inline_keyboard'):
                buttons = {button.text: button.callback_data for row in markup.inline_keyboard for button in row}
                if 'ВО' in buttons or 'По практике' in buttons:
                    return message, buttons
        raise AssertionError('Нет сообщения с кнопками уточнения')

    async def choose(self, prompt, data, chat=None, user=42):
        self.number += 1
        message = dict(prompt)
        if chat is not None:
            message['chat'] = {'id': chat, 'type': 'private'}
        update = Update.model_validate({'update_id': self.number, 'callback_query': {
            'id': str(self.number), 'from': {'id': user, 'is_bot': False, 'first_name': 'Student'},
            'chat_instance': 'test', 'message': message, 'data': data}})
        await self.dispatcher.feed_update(self.bot, update)


def test_inline_clarification_choices_chain_and_no_model():
    async def exercise():
        h = ClarificationHarness()
        try:
            for level in ('ВО', 'СПО'):
                await h.send('Как оформить отчёт по практике?')
                prompt, buttons = h.prompt()
                assert set(buttons) == {'ВО', 'СПО'}
                await h.choose(prompt, buttons[level])
                assert h.questions[-1] == f'Как оформить отчёт по практике? {level}'
            await h.send('Как оформить отчёт?')
            prompt, buttons = h.prompt()
            assert {'По практике', 'По лабораторной работе'} <= set(buttons)
            await h.choose(prompt, buttons['По лабораторной работе'])
            assert 'лаборатор' in h.questions[-1].lower()
            await h.send('Как оформить отчёт?')
            prompt, buttons = h.prompt()
            await h.choose(prompt, buttons['По практике'])
            prompt, buttons = h.prompt()
            assert set(buttons) == {'ВО', 'СПО'}
            await h.choose(prompt, buttons['ВО'])
            assert 'практик' in h.questions[-1].lower() and 'ВО' in h.questions[-1]
        finally:
            await h.bot.session.close()
    asyncio.run(exercise())


def test_inline_clarification_isolation_double_click_and_text():
    async def exercise():
        h = ClarificationHarness()
        try:
            await h.send('Как оформить отчёт по практике?')
            prompt, buttons = h.prompt()
            count = len(h.questions)
            await h.choose(prompt, buttons['СПО'], user=43)
            await h.choose(prompt, buttons['СПО'], chat=200)
            await h.choose({**prompt, 'message_id': prompt['message_id'] + 1}, buttons['СПО'])
            await h.choose(prompt, buttons['СПО'] + 'fake')
            assert len(h.questions) == count
            await h.send('СПО', reply=prompt)
            assert len(h.questions) == count
            assert 'кноп' in h.sent[-1][0].text.lower()
            await h.choose(prompt, buttons['СПО'])
            assert len(h.questions) == count + 1
            assert any(isinstance(call.args[1], EditMessageReplyMarkup)
                       and call.args[1].message_id == prompt['message_id']
                       for call in h.bot.session.make_request.call_args_list)
            await h.choose(prompt, buttons['СПО'])
            assert len(h.questions) == count + 1
            await h.send('Как оформить отчёт по практике?')
            old, old_buttons = h.prompt()
            await h.send('Что написано в СТО 004?')
            count = len(h.questions)
            await h.choose(old, old_buttons['ВО'])
            assert len(h.questions) == count
        finally:
            await h.bot.session.close()
    asyncio.run(exercise())


def test_inline_clarification_expires(monkeypatch):
    import documents_bot.telegram.handlers as handlers
    import types
    original_time = handlers.time
    now = [1000.0]
    monkeypatch.setattr(handlers, 'time', types.SimpleNamespace(monotonic=lambda: now[0],
                                                               perf_counter=original_time.perf_counter))
    async def exercise():
        h = ClarificationHarness()
        try:
            await h.send('Как оформить отчёт по практике?')
            prompt, buttons = h.prompt()
            count = len(h.questions)
            now[0] += 301
            await h.choose(prompt, buttons['ВО'])
            assert len(h.questions) == count
        finally:
            await h.bot.session.close()
    asyncio.run(exercise())


def test_reformulation_after_no_results_is_independent():
    async def exercise():
        h = ClarificationHarness()
        h.search = lambda question: h.questions.append(question) or []
        try:
            await h.send('Несуществующая тема')
            await h.send('Другая формулировка')
            assert h.questions == ['Несуществующая тема', 'Другая формулировка']
        finally:
            await h.bot.session.close()
    asyncio.run(exercise())


def test_slow_search_cannot_restore_obsolete_clarification():
    import threading
    async def exercise():
        h = ClarificationHarness()
        started, release = threading.Event(), threading.Event()
        original = h.search
        def slow(question):
            if question == 'Как оформить отчёт по практике?':
                started.set()
                assert release.wait(5)
            return original(question)
        h.search = slow
        try:
            first = asyncio.create_task(h.send('Как оформить отчёт по практике?'))
            assert await asyncio.to_thread(started.wait, 5)
            await h.send('Что написано в СТО 004?')
            release.set()
            await first
            assert not any(getattr(method.reply_markup, 'inline_keyboard', None)
                           for method, _ in h.sent)
        finally:
            release.set()
            await h.bot.session.close()
    asyncio.run(exercise())


def test_laboratory_question_reaches_actual_rule(tmp_path):
    docs = tmp_path / 'documents'
    docs.mkdir()
    for source in (ROOT / 'documents').glob('*.pdf'):
        shutil.copyfile(source, docs / source.name)
    shutil.copyfile(ROOT / 'documents' / 'metadata.json', docs / 'metadata.json')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert not store.sync().failed
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        question = 'Что входит в отчёт по лабе? Мне бы список разделов.'
        assert '004' in service.search(question)[0].id
        passages = _candidate_passages(question, service.retrieve(question))
        assert any('004' in passage.id and passage.page == 12 for passage in passages)
        assert not any('020' in passage.id and passage.page == 8 for passage in passages)
    finally:
        store.close()


def test_new_word_document_body_is_searchable_with_existing_pdf(tmp_path):
    docs = tmp_path / 'documents'
    docs.mkdir()
    pdf = next((ROOT / 'documents').glob('*004*.pdf'))
    shutil.copyfile(pdf, docs / pdf.name)
    index = tmp_path / 'index.sqlite'
    writer = PersistentStore(index, docs)
    reader = PersistentStore(index, docs)
    try:
        assert not writer.sync().failed
        service = SearchService(connection=reader.connection, documents_provider=reader.documents)
        word = WordDocument()
        word.add_paragraph('Для бронирования студии звукозаписи требуется заявка за 48 часов.')
        word.save(docs / 'new.docx')
        (docs / 'metadata.json').write_text(json.dumps({
            'new.docx': {'download_url': 'https://example.test/new.docx'},
        }), encoding='utf-8')
        assert not writer.sync().failed
        question = 'За сколько часов нужно бронировать студию звукозаписи?'
        result = service.search(question)[0]
        assert result.id == 'new.docx' and result.page is None
        assert result.download_url == 'https://example.test/new.docx'
        passages = _candidate_passages(question, service.retrieve(question))
        assert any(p.id == 'new.docx' and '48' in p.excerpt for p in passages)
    finally:
        reader.close()
        writer.close()
