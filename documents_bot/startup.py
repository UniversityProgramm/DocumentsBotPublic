"""Offline startup checks that never initialise or update the working index."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path


def _index_has_documents(index_path):
    path = Path(index_path)
    if not path.exists():
        return False
    if not path.is_file():
        raise ValueError('Путь индекса не является файлом')
    try:
        # Read-only mode keeps the database intact and still sees any WAL content.
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'").fetchone()
            return bool(table and db.execute('SELECT 1 FROM documents LIMIT 1').fetchone())
    except sqlite3.Error as exc:
        raise ValueError('Не удалось прочитать существующий индекс') from exc


def ensure_corpus_safe(index_path, directory):
    """Stop startup before synchronisation can delete a non-empty index."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError('Папка документов не найдена или недоступна')
    if _index_has_documents(index_path):
        try:
            has_files = any(p.is_file() and p.suffix.lower() in {'.pdf', '.docx'}
                            and not p.name.startswith('~$') for p in root.rglob('*'))
        except OSError as exc:
            raise ValueError('Не удалось прочитать папку документов') from exc
        if not has_files:
            raise ValueError('Индекс содержит документы, но папка документов пуста. '
                             'Для намеренной синхронизации запустите python -m documents_bot.import_documents')


def check_settings(settings):
    """Validate settings, paths and in-memory FTS5, without network or index writes."""
    if not settings.get('TELEGRAM_BOT_TOKEN'):
        raise ValueError('Укажите TELEGRAM_BOT_TOKEN в .env или переменных окружения')
    from .ai.rag import DEFAULT_CONTEXT_SIZE, DEFAULT_MAX_TOKENS, RAGAnswerer
    try:
        ids = [int(part.strip()) for part in settings.get('ADMIN_TELEGRAM_IDS', '').split(',') if part.strip()]
        if any(value <= 0 for value in ids):
            raise ValueError
    except ValueError as exc:
        raise ValueError('ADMIN_TELEGRAM_IDS должен содержать числовые ID пользователей через запятую') from exc
    model = settings.get('RAG_MODEL_PATH')
    if model:
        for name in ('RAG_CONTEXT_SIZE', 'RAG_MAX_TOKENS', 'RAG_GPU_LAYERS'):
            try:
                int(settings.get(name, str({'RAG_CONTEXT_SIZE': DEFAULT_CONTEXT_SIZE,
                                            'RAG_MAX_TOKENS': DEFAULT_MAX_TOKENS,
                                            'RAG_GPU_LAYERS': 0}[name])))
            except ValueError as exc:
                raise ValueError(f'{name} должен быть целым числом') from exc
        RAGAnswerer(model, context_size=int(settings.get('RAG_CONTEXT_SIZE', DEFAULT_CONTEXT_SIZE)),
                    max_tokens=int(settings.get('RAG_MAX_TOKENS', DEFAULT_MAX_TOKENS)),
                    gpu_layers=int(settings.get('RAG_GPU_LAYERS', 0)))
        if not Path(model).is_file():
            raise ValueError('Файл RAG_MODEL_PATH не найден')
    root = Path(settings.get('DOCUMENTS_PATH') or 'documents')
    index = Path(settings.get('INDEX_PATH') or 'documents.sqlite3')
    ensure_corpus_safe(index, root)
    parent = index.resolve().parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        raise ValueError('Нет доступа к каталогу индекса')
    try:
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE VIRTUAL TABLE fts_check USING fts5(text)')
            db.execute('INSERT INTO fts_check VALUES (?)', ('probe',))
            if not db.execute("SELECT 1 FROM fts_check WHERE fts_check MATCH 'probe'").fetchone():
                raise ValueError('SQLite FTS5 не работает')
    except sqlite3.Error as exc:
        raise ValueError('SQLite FTS5 недоступен') from exc
