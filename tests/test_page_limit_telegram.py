"""Telegram output for general and organization-specific practice limits."""

import asyncio
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Update
from docx import Document

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.search import SearchService, normalize
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import create_dispatcher

ROOT = Path(__file__).resolve().parents[1]
CENTRE_URL = 'https://example.org/training-centre.docx'
FACULTY_URL = 'https://example.org/physics-faculty.docx'
GENERAL = 'Сколько приложению «Дневник практики» дают страниц максимум по правилам СПО?'
ADDRESSED = 'Сколько страниц максимум в дневнике практики СПО физического факультета?'


@pytest.fixture(scope='module')
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp('page_limit_telegram')
    docs = root / 'documents'
    docs.mkdir()
    for path in (ROOT / 'documents').glob('*.pdf'):
        shutil.copyfile(path, docs / path.name)
    metadata = json.loads((ROOT / 'documents' / 'metadata.json').read_text(encoding='utf-8'))
    examples = (
        ('centre.docx', 'Дневник практики СПО учебного центра', CENTRE_URL,
         'Дневник практики СПО учебного центра. Максимум страниц дневника практики — 12.'),
        ('faculty.docx', 'Дневник практики СПО физического факультета', FACULTY_URL,
         'Дневник практики СПО физического факультета. Максимум листов дневника практики — 14.'),
    )
    for filename, title, url, text in examples:
        metadata[filename] = {'title': title, 'download_url': url}
        doc = Document()
        doc.add_paragraph(text)
        doc.save(docs / filename)
    (docs / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(root / 'index.sqlite', docs)
    report = store.sync()
    assert not report.failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    documents = store.documents()
    url = next(doc.download_url for doc in documents.values() if 'СТО 020' in doc.title)
    yield service, url
    store.close()


class SelectPrivate:
    def create_chat_completion(self, *, messages, **kwargs):
        sources = json.loads(messages[1]['content'])['sources']
        selected = next((p['id'] for p in sources if '14' in p['excerpt'] and p['page'] is None), None)
        return {'choices': [{'message': {'content': json.dumps({'evidence': [selected] if selected else []})}}]}


async def send(service, question):
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectPrivate())
    dispatcher = create_dispatcher(service, answerer=answerer, default_mode='rag')
    bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
    bot.session.make_request = AsyncMock(return_value=True)
    try:
        update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000,
            'chat': {'id': 123, 'type': 'private'}, 'text': question}})
        await dispatcher.feed_update(bot, update)
        messages = [c.args[1].text for c in bot.session.make_request.call_args_list
                    if isinstance(c.args[1], SendMessage)]
        return normalize('\n'.join(messages))
    finally:
        await bot.session.close()


def test_general_practice_limit_in_telegram(indexed):
    service, url = indexed
    output = asyncio.run(send(service, GENERAL))
    assert 'данным стандартом не устанавливается' in output
    assert 'страница: 7' in output and normalize(url) in output
    assert 'максимум листов дневника практики — 14' not in output
    assert 'максимум страниц дневника практики — 12' not in output
    assert normalize(FACULTY_URL) not in output and normalize(CENTRE_URL) not in output


def test_faculty_practice_limit_in_telegram(indexed):
    service, url = indexed
    output = asyncio.run(send(service, ADDRESSED))
    assert 'максимум листов дневника практики — 14' in output
    assert normalize(FACULTY_URL) in output
    assert 'страница:' not in output
    assert normalize(url) not in output and normalize(CENTRE_URL) not in output
