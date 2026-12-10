import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from docx import Document


def test_startup_configures_persistent_search_admin_and_optional_rag(tmp_path, monkeypatch):
    from documents_bot import __main__ as app
    root = tmp_path / 'documents'
    root.mkdir()
    document = Document()
    document.add_paragraph('информация о практике')
    document.save(root / 'practice.docx')
    index = tmp_path / 'index.sqlite3'
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'test-token')
    monkeypatch.setenv('DOCUMENTS_PATH', str(root))
    monkeypatch.setenv('INDEX_PATH', str(index))
    monkeypatch.setenv('GLINER_ENABLED', '0')
    monkeypatch.setenv('RAG_MODEL_PATH', str(tmp_path / 'model.gguf'))
    monkeypatch.setenv('ADMIN_TELEGRAM_IDS', '123, 456')
    monkeypatch.setenv('RAG_CONTEXT_SIZE', '6144')
    monkeypatch.setenv('RAG_MAX_TOKENS', '640')
    captured = {}
    class Dispatcher:
        async def start_polling(self, bot):
            captured['results'] = captured['service'].search('практике')
    def dispatcher(service, **kwargs):
        captured.update(service=service, **kwargs)
        return Dispatcher()
    fake_bot = SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock())
    monkeypatch.setattr('aiogram.Bot', lambda token: fake_bot)
    monkeypatch.setattr(app, 'create_dispatcher', dispatcher)
    asyncio.run(app.main())
    assert index.exists()
    assert captured['results'][0].id == 'practice.docx'
    assert captured['admin_ids'] == {123, 456}
    assert captured['answerer'].model_path == str(tmp_path / 'model.gguf')
    assert captured['answerer'].context_size == 6144
    assert captured['answerer'].max_tokens == 640
    assert captured['answerer'].summary_enabled
    assert captured['require_mode_selection'] is True
    assert callable(captured['upload_service'])
    assert [command.command for command in fake_bot.set_my_commands.await_args.args[0]] == ['start', 'help', 'search', 'mode']
    fake_bot.session.close.assert_awaited_once()


def test_invalid_rag_setting_names_the_variable(monkeypatch):
    import pytest
    from documents_bot.__main__ import _rag_int
    monkeypatch.setenv('RAG_MAX_TOKENS', 'many')
    with pytest.raises(ValueError, match='RAG_MAX_TOKENS'):
        _rag_int('RAG_MAX_TOKENS', 512)


@pytest.mark.parametrize('registration_fails', [False, True])
def test_bot_startup_reads_env_file_and_leaves_rag_disabled(tmp_path, monkeypatch, registration_fails, caplog):
    from documents_bot import __main__ as app
    from aiogram.exceptions import TelegramAPIError
    root = tmp_path / 'docs'
    root.mkdir()
    document = Document()
    document.add_paragraph('проверочный документ')
    document.save(root / 'sample.docx')
    (tmp_path / '.env').write_text('TELEGRAM_BOT_TOKEN=file-token\nDOCUMENTS_PATH=docs\nINDEX_PATH=idx.sqlite3\nGLINER_ENABLED=0\nRAG_MODEL_PATH=\n', encoding='utf-8')
    for key in ('TELEGRAM_BOT_TOKEN', 'DOCUMENTS_PATH', 'INDEX_PATH', 'GLINER_ENABLED', 'RAG_MODEL_PATH'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    captured = {}
    fake_bot = SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock())
    if registration_fails:
        fake_bot.set_my_commands.side_effect = TelegramAPIError(method=None, message='registration failed')
    def make_bot(token):
        captured['token'] = token
        return fake_bot
    def dispatcher(service, **kwargs):
        captured['answerer'] = kwargs['answerer']
        captured['results'] = service.search('проверочный')
        return SimpleNamespace(start_polling=AsyncMock())
    monkeypatch.setattr('aiogram.Bot', make_bot)
    monkeypatch.setattr(app, 'create_dispatcher', dispatcher)
    asyncio.run(app.main())
    assert captured['token'] == 'file-token'
    assert captured['answerer'] is None
    assert [command.command for command in fake_bot.set_my_commands.await_args.args[0]] == ['start', 'help', 'search']
    if registration_fails:
        assert 'Не удалось зарегистрировать команды Telegram' in caplog.text
    assert captured['results'][0].id == 'sample.docx'
    assert (tmp_path / 'idx.sqlite3').exists()


def test_failed_warmup_keeps_sources_available_and_closes_bot(tmp_path, monkeypatch, caplog):
    import threading

    from documents_bot import __main__ as app

    directory = tmp_path / 'docs'
    directory.mkdir()
    document = Document()
    document.add_paragraph('уникальная информация о практике')
    document.save(directory / 'sample.docx')
    monkeypatch.setattr(app, 'load_settings', lambda: {
        'TELEGRAM_BOT_TOKEN': 'test-token',
        'DOCUMENTS_PATH': str(directory),
        'INDEX_PATH': str(tmp_path / 'index.sqlite3'),
        'GLINER_ENABLED': '0',
        'RAG_MODEL_PATH': 'missing.gguf',
    })
    warmup_started = threading.Event()

    class BrokenAnswerer:
        def warmup(self):
            warmup_started.set()
            raise RuntimeError('model unavailable')

    monkeypatch.setattr(app, 'RAGAnswerer', lambda *args, **kwargs: BrokenAnswerer())
    fake_bot = SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock())
    monkeypatch.setattr('aiogram.Bot', lambda token: fake_bot)
    captured = {}

    def dispatcher(service, **kwargs):
        async def polling(bot):
            assert await asyncio.to_thread(warmup_started.wait, 2)
            captured['results'] = service.search('уникальная')

        return SimpleNamespace(start_polling=polling)

    monkeypatch.setattr(app, 'create_dispatcher', dispatcher)
    asyncio.run(app.main())

    assert captured['results'][0].id == 'sample.docx'
    assert 'Прогрев модели не удался' in caplog.text
    fake_bot.session.close.assert_awaited_once()
