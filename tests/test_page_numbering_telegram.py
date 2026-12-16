"""Telegram output preserves both page-numbering rules from the real standard."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Update

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.search import SearchService, normalize
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import create_dispatcher


ROOT = Path(__file__).resolve().parents[1]


def test_telegram_comparison_preserves_both_numbering_rules(tmp_path):
    store = PersistentStore(tmp_path / 'index.sqlite3', ROOT / 'documents')
    store.sync()
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    url = next(doc.download_url for doc in store.documents().values() if 'СТО 006' in doc.title)
    assert url

    class SelectRules:
        def create_chat_completion(self, *, messages, **kwargs):
            sources = json.loads(messages[1]['content'])['sources']
            selected = []
            for page, marker in ((28, 'в центре нижней части листа'),
                                 (29, 'в специально отведенной графе')):
                match = next(p for p in sources if p['page'] == page and marker in normalize(p['excerpt']))
                selected.append(match['id'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': selected})}}]}

    async def exercise():
        answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectRules())
        dispatcher = create_dispatcher(service, answerer=answerer, default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            update = Update.model_validate({
                'update_id': 1,
                'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000,
                            'chat': {'id': 123, 'type': 'private'},
                            'text': 'Где проставляют номер страницы на листах с рамкой и без рамки по СТО 006?'},
            })
            await dispatcher.feed_update(bot, update)
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list
                        if isinstance(call.args[1], SendMessage)
                        and call.args[1].text != 'Ищу ответ в документах…']
            text = normalize('\n'.join(messages))
            assert 'в центре нижней части листа' in text
            assert 'в специально отведенной графе' in text
            assert 'страница: 28' in text and 'страница: 29' in text
            assert normalize(url) in text
        finally:
            await bot.session.close()

    try:
        asyncio.run(exercise())
    finally:
        store.close()
