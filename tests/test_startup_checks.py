import hashlib
import logging
import sqlite3

import pytest

from documents_bot.logging_setup import ServiceFormatter
from documents_bot.startup import check_settings, ensure_corpus_safe


def settings_for(tmp_path):
    root = tmp_path / 'docs'
    root.mkdir()
    return {'TELEGRAM_BOT_TOKEN': '123456:fake-token', 'DOCUMENTS_PATH': str(root),
            'INDEX_PATH': str(tmp_path / 'index.sqlite'), 'GLINER_ENABLED': '0'}


def test_check_uses_memory_fts_without_creating_index_or_connecting_network(tmp_path, monkeypatch):
    settings = settings_for(tmp_path)
    import socket
    monkeypatch.setattr(socket.socket, 'connect', lambda *args: pytest.fail('network used'))
    check_settings(settings)
    assert not (tmp_path / 'index.sqlite').exists()


def test_empty_corpus_rejected_without_changing_populated_index(tmp_path):
    settings = settings_for(tmp_path)
    index = tmp_path / 'index.sqlite'
    with sqlite3.connect(index) as db:
        db.execute('CREATE TABLE documents (id TEXT)')
        db.execute("INSERT INTO documents VALUES ('one.pdf')")
    before = hashlib.sha256(index.read_bytes()).digest()
    with pytest.raises(ValueError, match='папка документов пуста'):
        ensure_corpus_safe(index, settings['DOCUMENTS_PATH'])
    assert hashlib.sha256(index.read_bytes()).digest() == before
    (tmp_path / 'docs' / 'one.pdf').write_bytes(b'PDF')
    ensure_corpus_safe(index, settings['DOCUMENTS_PATH'])
    assert hashlib.sha256(index.read_bytes()).digest() == before


def test_check_rejects_bad_rag_settings_and_missing_model(tmp_path):
    settings = settings_for(tmp_path)
    settings.update(RAG_MODEL_PATH=str(tmp_path / 'missing.gguf'), RAG_MAX_TOKENS='not-a-number')
    with pytest.raises(ValueError, match='RAG_MAX_TOKENS'):
        check_settings(settings)
    settings['RAG_MAX_TOKENS'] = '512'
    with pytest.raises(ValueError, match='RAG_MODEL_PATH'):
        check_settings(settings)


def test_service_formatter_excludes_secrets_and_user_text():
    token = '123456:fictional-token'
    question = 'личный пользовательский запрос'
    try:
        raise ValueError(f'{token} {question}')
    except ValueError:
        import sys
        record = logging.LogRecord('documents_bot.telegram.handlers', logging.ERROR,
                                   __file__, 1, 'failure %s %s', (token, question), sys.exc_info())
    record.service_event = 'timeout'
    record.service_result = 'fallback'
    record.duration_ms = 24
    output = ServiceFormatter().format(record)
    assert token not in output and question not in output
    assert 'component=documents_bot.telegram.handlers' in output
    assert 'event=timeout result=fallback duration_ms=24' in output


def test_check_cli_checks_without_creating_index(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    settings = settings_for(tmp_path)
    env = {**os.environ, **settings}
    env.pop('RAG_MODEL_PATH', None)
    env.pop('ADMIN_TELEGRAM_IDS', None)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    run = subprocess.run([sys.executable, '-m', 'documents_bot', '--check'], cwd=tmp_path,
                         env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    assert not (tmp_path / 'index.sqlite').exists()
    assert settings['TELEGRAM_BOT_TOKEN'] not in run.stdout + run.stderr


def test_close_cancels_waiters_and_waits_for_active_work():
    async def exercise():
        import asyncio
        import threading
        from documents_bot.ai.queue import RAGQueue
        started, release = threading.Event(), threading.Event()
        calls = []
        def work(value):
            calls.append(value)
            if value == 1:
                started.set()
                release.wait(5)
            return value
        queue = RAGQueue(max_waiting=1, timeout=5)
        try:
            first = asyncio.create_task(queue.run(work, 1))
            assert await asyncio.to_thread(started.wait, 2)
            second = asyncio.create_task(queue.run(work, 2))
            await asyncio.sleep(0)
            closing = asyncio.create_task(queue.close())
            await asyncio.sleep(0)
            assert not closing.done()
            release.set()
            assert await first == 1
            with pytest.raises(asyncio.CancelledError):
                await second
            await closing
            assert calls == [1]
        finally:
            release.set()
            await queue.close()
    import asyncio
    asyncio.run(exercise())


def test_import_log_includes_only_approved_numeric_counts():
    token = '123456:fictional-token'
    question = 'личный пользовательский запрос'
    record = logging.LogRecord('documents_bot.import_documents', logging.INFO, __file__, 1,
                               '%s %s', (token, question), None)
    record.service_event = 'import'
    record.service_result = 'ok'
    record.service_counts = {'imported': 3, 'updated': 2, 'unchanged': 1, 'deleted': 0,
                             'failed': 0, 'unexpected': token, 'other': question}
    output = ServiceFormatter().format(record)
    assert 'imported=3 updated=2 unchanged=1 deleted=0 failed=0' in output
    assert token not in output and question not in output
    record.service_counts['failed'] = question
    record.service_counts['imported'] = token
    output = ServiceFormatter().format(record)
    assert token not in output and question not in output
    assert 'imported=' not in output and 'failed=' not in output


def test_failed_document_import_log_record_contains_no_user_data(tmp_path, monkeypatch, caplog):
    from documents_bot.core import importer
    token = '123456:fictional-token'
    user_text = 'личный пользовательский запрос'
    document = tmp_path / f'{token.replace(":", "-")}.docx'
    document.write_bytes(b'placeholder')
    monkeypatch.setattr(importer, 'read_metadata', lambda root: {})
    monkeypatch.setattr(importer, 'validate_metadata', lambda *args: None)
    def fail(*args):
        raise ValueError(f'{token} {user_text}')
    monkeypatch.setattr(importer, 'load_document', fail)
    with caplog.at_level(logging.ERROR, logger='documents_bot.core.importer'):
        assert importer.load_documents(tmp_path) == []
    records = [r for r in caplog.records if r.name == 'documents_bot.core.importer']
    assert records
    for record in records:
        assert token not in str(record.__dict__)
        assert user_text not in str(record.__dict__)
        assert document.name not in str(record.__dict__)
        assert record.exc_info is None and record.exc_text is None
