import asyncio
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiogram import Bot
from aiogram.types import Update
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import create_dispatcher
from documents_bot.telegram.uploads import save_uploaded_document


def make_pdf(path, pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        if text:
            font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
            page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
            content = DecodedStreamObject()
            content.set_data(f'BT /F1 12 Tf 20 250 Td ({text}) Tj ET'.encode('ascii'))
            page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as out:
        writer.write(out)


def test_index_cli_reports_blank_and_previously_text_pages(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    pdf = docs / 'rules.pdf'
    make_pdf(pdf, ['firstmarker', 'secondmarker', ''])
    env = {**os.environ, 'DOCUMENTS_PATH': str(docs), 'INDEX_PATH': str(tmp_path / 'index.sqlite'), 'PYTHONUTF8': '1'}

    def run():
        return subprocess.run([os.sys.executable, '-m', 'documents_bot.import_documents'],
                              capture_output=True, text=True, encoding='utf-8', env=env)

    initial = run()
    assert initial.returncode == 0
    assert 'rules.pdf' in initial.stdout and '3' in initial.stdout and 'страниц' in initial.stdout.lower()
    make_pdf(pdf, ['firstmarker', '', ''])
    updated = run()
    assert updated.returncode == 0
    assert 'rules.pdf' in updated.stdout and '2' in updated.stdout and '3' in updated.stdout
    assert 'ранее' in updated.stdout.lower()


def test_bot_start_logs_pdf_coverage_warning_without_running_telegram(tmp_path, caplog):
    import logging
    from documents_bot import __main__ as app

    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf(docs / 'rules.pdf', ['firstmarker', ''])
    bot = SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock())
    dispatcher = SimpleNamespace(start_polling=AsyncMock())
    settings = {'TELEGRAM_BOT_TOKEN': '123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi',
                'DOCUMENTS_PATH': str(docs), 'INDEX_PATH': str(tmp_path / 'index.sqlite')}
    with caplog.at_level(logging.WARNING), patch.object(app, 'load_settings', return_value=settings), \
            patch.object(app, '_load_extractor', return_value=None), \
            patch.object(app, 'create_dispatcher', return_value=dispatcher), patch('aiogram.Bot', return_value=bot):
        asyncio.run(app.main())
    assert any(record.name == 'documents_bot.application' and
               record.message == 'Обнаружено предупреждение о покрытии PDF'
               for record in caplog.records)
    dispatcher.start_polling.assert_awaited_once()


def test_uploaded_pdf_warning_reaches_admin_only_for_uploaded_document(tmp_path):
    async def exercise():
        docs = tmp_path / 'docs'
        docs.mkdir()
        make_pdf(docs / 'other.pdf', ['othermarker', 'othermarker2', ''])
        incoming = tmp_path / 'incoming.pdf'
        make_pdf(incoming, ['uploadmarker', ''])
        store = PersistentStore(tmp_path / 'index.sqlite', docs)
        assert store.sync().pdf_warnings['other.pdf'].empty_pages == (3,)

        def upload(filename, content, url):
            return save_uploaded_document(docs, filename, content, url, store.sync, include_warning=True)

        dispatcher = create_dispatcher(SearchService([]), admin_ids={123}, upload_service=upload)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)

        async def download(document, destination):
            destination.write(incoming.read_bytes())

        bot.download = download
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1, 'date': 1700000000,
                'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'},
                'document': {'file_id': 'abc', 'file_unique_id': 'xyz', 'file_name': 'uploaded.pdf', 'file_size': incoming.stat().st_size}}})
            await dispatcher.feed_update(bot, update)
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list]
            assert len(messages) == 1 and len(messages[0].encode('utf-16-le')) // 2 <= 4096
            assert 'uploaded.pdf' in messages[0] and 'добавлен' in messages[0].lower()
            assert 'страниц' in messages[0].lower() and '2' in messages[0]
            assert 'other.pdf' not in messages[0] and '3' not in messages[0]
        finally:
            await bot.session.close()
            store.close()
    asyncio.run(exercise())


def test_uploaded_many_empty_pages_warning_is_bounded_and_explicit(tmp_path):
    from documents_bot.core.storage import PdfCoverageWarning, SyncReport

    async def exercise():
        warning = PdfCoverageWarning(2000, 1000, None, tuple(range(1001, 2001)), ())
        report = SyncReport(pdf_warnings={'uploaded.pdf': warning})
        def upload(filename, content, url):
            return save_uploaded_document(tmp_path, filename, content, url, lambda: report, include_warning=True)
        dispatcher = create_dispatcher(SearchService([]), admin_ids={123}, upload_service=upload)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        async def download(document, destination):
            destination.write(b'file')
        bot.download = download
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1, 'date': 1700000000,
                'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'},
                'document': {'file_id': 'abc', 'file_unique_id': 'xyz', 'file_name': 'uploaded.pdf', 'file_size': 4}}})
            await dispatcher.feed_update(bot, update)
            messages = [call.args[1].text for call in bot.session.make_request.call_args_list]
            assert all(len(text.encode('utf-16-le')) // 2 <= 4096 for text in messages)
            assert any('1000' in text and 'страниц' in text.lower() for text in messages)
            assert any('показан' in text.lower() or 'ещё' in text.lower() for text in messages)
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_index_cli_reports_changed_nonempty_pdf_page_and_retains_warning(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    pdf = docs / 'rules.pdf'
    make_pdf(pdf, ['firstpage', 'originalmarker alpha beta', ''])
    env = {**os.environ, 'DOCUMENTS_PATH': str(docs), 'INDEX_PATH': str(tmp_path / 'index.sqlite'), 'PYTHONUTF8': '1'}
    def run():
        return subprocess.run([os.sys.executable, '-m', 'documents_bot.import_documents'],
                              capture_output=True, text=True, encoding='utf-8', env=env)
    assert run().returncode == 0
    make_pdf(pdf, ['firstpage', 'replacementmarker gamma delta', ''])
    updated = run()
    assert updated.returncode == 0
    assert 'Заметно изменился извлечённый текст на страницах' in updated.stdout
    assert '2' in updated.stdout and '3' in updated.stdout
    unchanged = run()
    assert unchanged.returncode == 0
    assert 'Заметно изменился извлечённый текст на страницах' in unchanged.stdout


def test_changed_pdf_pages_warning_respects_display_limit():
    from documents_bot.core.storage import PdfCoverageWarning, format_pdf_warning
    warning = PdfCoverageWarning(30, 30, 30, (), (), tuple(range(1, 21)))
    message = format_pdf_warning(warning, max_pages=3)
    assert 'Заметно изменился извлечённый текст на страницах' in message
    assert '1, 2, 3' in message and 'показано 3 из 20' in message
    assert '4, 5' not in message
