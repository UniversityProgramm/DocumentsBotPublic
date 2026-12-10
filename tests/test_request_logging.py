import asyncio
import logging
import re
import time
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.types import Update

from documents_bot.logging_setup import ServiceFormatter
from documents_bot.telegram.handlers import create_dispatcher


@pytest.mark.parametrize('fails', [False, True])
def test_search_request_logs_duration_and_result_without_user_data(fails, caplog):
    question = 'личный пользовательский запрос'
    token = '123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi'

    class Search:
        def search(self, query):
            assert query == question
            time.sleep(0.02)
            if fails:
                raise ValueError(f'{token} {question}')
            return []

    async def exercise():
        dispatcher = create_dispatcher(Search())
        bot = Bot(token)
        bot.session.make_request = AsyncMock(return_value=True)
        update = Update.model_validate({'update_id': 1, 'message': {
            'message_id': 1, 'date': 1700000000,
            'chat': {'id': 123, 'type': 'private'},
            'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'},
            'text': question}})
        try:
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()

    with caplog.at_level(logging.INFO, logger='documents_bot.telegram.handlers'):
        asyncio.run(exercise())
    records = [r for r in caplog.records if getattr(r, 'service_event', None) == 'request']
    assert len(records) == 1
    output = ServiceFormatter().format(records[0])
    result = 'failed' if fails else 'ok'
    match = re.search(rf'event=request result={result} duration_ms=(\d+)', output)
    assert match and int(match.group(1)) >= 15
    assert question not in output and token not in output
    assert question not in str(records[0].__dict__) and token not in str(records[0].__dict__)
