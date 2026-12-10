"""Regression checks for relevance across existing and newly imported documents."""

import json
import shutil
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Update
from docx import Document as WordDocument

from documents_bot.ai.rag import _candidate_passages
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.core.models import SearchResult
from documents_bot.telegram.handlers import create_dispatcher


ROOT = Path(__file__).resolve().parents[1]


def test_education_clarification_is_isolated_by_chat_and_resumes_question():
    class Service:
        def __init__(self):
            self.questions = []

        def search(self, question):
            self.questions.append(question)
            return [SearchResult('practice', 'Практика СПО', 'Правило практики.', 1, None,
                                 education_scope=('СПО',))]

    async def exercise():
        service = Service()
        dispatcher = create_dispatcher(service)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)

        async def send(number, chat, text):
            update = Update.model_validate({'update_id': number, 'message': {
                'message_id': number, 'date': 1700000000, 'chat': {'id': chat, 'type': 'private'},
                'from': {'id': 42, 'is_bot': False, 'first_name': 'Student'}, 'text': text}})
            await dispatcher.feed_update(bot, update)

        try:
            await send(1, 100, 'Как оформить отчёт по практике?')
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list
                        if isinstance(call.args[1], SendMessage)]
            assert any('ВО или СПО' in message for message in messages)
            await send(2, 200, 'СПО')
            assert service.questions[-1] == 'СПО'
            await send(3, 100, 'СПО')
            assert service.questions[-1] == 'Как оформить отчёт по практике? СПО'
            await send(4, 100, 'Как оформить отчёт?')
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list
                        if isinstance(call.args[1], SendMessage)]
            assert any('каком отчёте' in message for message in messages)
            await send(5, 100, 'лабораторная работа')
            assert service.questions[-1] == 'Как оформить отчёт? лабораторная работа'
            await send(6, 100, 'Как оформить отчёт по практике?')
            await send(7, 100, 'Что написано в СТО 004?')
            assert service.questions[-1] == 'Что написано в СТО 004?'
        finally:
            await bot.session.close()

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
