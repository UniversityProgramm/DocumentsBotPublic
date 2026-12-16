"""Regression for irrelevant evidence in the final illustration answer."""
import asyncio
import json

import pytest
from aiogram import Bot
from aiogram.types import Update

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import Chunk, SearchResult
from documents_bot.telegram.handlers import create_dispatcher


def test_illustration_message_keeps_both_pages_without_unrelated_table():
    url = 'https://example.test/standard.pdf'
    sources = [
        SearchResult('rules.pdf', 'Стандарт',
                     '8.5.3 Если иллюстрация не умещается на одной странице, название помещают на первой, пояснения на любой',
                     20, url, continuation=Chunk('rules.pdf', 'странице; под каждой частью пишут «Рисунок, лист».', 21)),
        SearchResult('rules.pdf', 'Стандарт',
                     'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.',
                     22, url),
    ]

    class Search:
        def retrieve(self, query):
            return sources

    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            content = json.dumps({'evidence': [p['id'] for p in passages[:3]]})
            return {'choices': [{'message': {'content': content}}]}

    async def exercise():
        dispatcher = create_dispatcher(Search(), answerer=RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()), default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            question = 'Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?'
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': question}})
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()
        message = '\n'.join(messages)
        assert '8.5.3' in message and 'Рисунок, лист' in message
        assert 'Страница: 20' in message and 'Страница: 21' in message
        assert url in message
        assert 'При переносе таблицы' not in message

    asyncio.run(exercise())
