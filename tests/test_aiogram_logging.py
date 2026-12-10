import asyncio
import logging

import pytest
from aiogram import Bot, Dispatcher
from aiogram.types import Update

from documents_bot.logging_setup import ServiceFormatter


@pytest.mark.parametrize('handled', [True, False])
def test_real_aiogram_update_log_contains_duration_without_identifiers(caplog, handled):
    token = '123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi'
    question = 'личный пользовательский запрос'

    async def exercise():
        dispatcher = Dispatcher()
        if handled:
            @dispatcher.message()
            async def handler(message):
                return None
        bot = Bot(token)
        update = Update.model_validate({'update_id': 99887766, 'message': {
            'message_id': 1, 'date': 1700000000,
            'chat': {'id': 11223344, 'type': 'private'},
            'from': {'id': 11223344, 'is_bot': False, 'first_name': 'Test'},
            'text': question}})
        try:
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()

    with caplog.at_level(logging.INFO, logger='aiogram.event'):
        asyncio.run(exercise())
    record = next(r for r in caplog.records if r.name == 'aiogram.event')
    output = ServiceFormatter().format(record)
    assert f'event=update result={"ok" if handled else "unhandled"} duration_ms=' in output
    assert 'duration_ms=-' not in output
    assert all(value not in output for value in (token, question, '99887766', '11223344', '123456'))


def test_other_external_logs_do_not_expose_message_or_fake_duration():
    record = logging.LogRecord('aiogram.event', logging.INFO, __file__, 1,
                               'secret %s %s %s %s', ('token', 'question', 31, 123456), None)
    output = ServiceFormatter().format(record)
    assert 'event=operation result=ok duration_ms=-' in output
    assert all(value not in output for value in ('secret', 'token', 'question', '123456'))
