"""Practice direction orders retain both educational levels end to end."""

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
QUESTION = 'Кто издаёт приказ о направлении на практику у студентов вуза и у студентов колледжа?'
WORD_URL = 'https://example.org/practice.docx'
RULES = {'014': (8, 'проректора по учебной работе'),
         '020': (7, 'директора института довузовского образования')}


@pytest.fixture(scope='module')
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp('practice_orders')
    docs = root / 'documents'
    docs.mkdir()
    for path in (ROOT / 'documents').glob('*.pdf'):
        shutil.copyfile(path, docs / path.name)
    metadata = json.loads((ROOT / 'documents' / 'metadata.json').read_text(encoding='utf-8'))
    metadata['private.docx'] = {'title': 'Локальные правила', 'download_url': WORD_URL}
    (docs / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    word = Document()
    word.add_paragraph('Приказ о направлении на практику. Уникальноеметкослово.')
    word.save(docs / 'private.docx')
    store = PersistentStore(root / 'index.sqlite', docs)
    report = store.sync()
    assert not report.failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    yield service, store.documents()
    store.close()


class Select:
    def __init__(self, mode='rules'):
        self.mode = mode
        self.sources = []

    def create_chat_completion(self, *, messages, **kwargs):
        self.sources = json.loads(messages[1]['content'])['sources']
        if self.mode == 'rules':
            ids = [p['id'] for p in self.sources for code, (page, marker) in RULES.items()
                   if code in p['title'] and p['page'] == page and marker in normalize(p['excerpt'])]
        elif self.mode == 'wrong':
            ids = [p['id'] for p in self.sources if p['page'] == 2][:2]
        else:
            ids = []
        return {'choices': [{'message': {'content': json.dumps({'evidence': ids[:3]})}}]}


def run_answer(service, question=QUESTION, mode='rules', context=None):
    model = Select(mode)
    result = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, service.retrieve(question) if context is None else context)
    return result, model


@pytest.mark.parametrize('question', [QUESTION, 'Чьи приказы направляют на практику студентов ВО и СПО?'])
def test_practice_direction_order_for_both_levels(indexed, question):
    service, docs = indexed
    word = service.search('уникальноеметкослово')
    assert len(word) == 1 and word[0].id == 'private.docx'
    assert word[0].page is None and word[0].download_url == WORD_URL
    answer, model = run_answer(service, question=question)
    for code, (page, marker) in RULES.items():
        assert any(code in p['title'] and p['page'] == page and marker in normalize(p['excerpt'])
                   for p in model.sources)
        assert any(code in s.title and s.page == page and marker in normalize(s.excerpt)
                   and s.download_url == docs[s.id].download_url for s in answer.sources)
    assert len(answer.sources) == 2


@pytest.mark.parametrize('mode', ['empty', 'wrong'])
def test_completion_restores_practice_orders(indexed, mode):
    service, _ = indexed
    answer, _ = run_answer(service, mode=mode)
    assert all(marker in normalize(answer.text) for _, marker in RULES.values())
    assert {s.page for s in answer.sources} == {7, 8}


def test_partial_answer_identifies_missing_higher_education(indexed):
    service, _ = indexed
    context = [p for p in service.retrieve(QUESTION) if not ('014' in p.title and p.page == 8)]
    answer, _ = run_answer(service, mode='empty', context=context)
    assert RULES['020'][1] in normalize(answer.text)
    assert 'не удалось найти' in normalize(answer.text) and 'во' in normalize(answer.text)
    assert all('014' not in s.title for s in answer.sources)


def test_college_only(indexed):
    service, _ = indexed
    answer, model = run_answer(service, 'Кто издаёт приказ о направлении студентов колледжа на практику?')
    assert any(p['page'] == 7 and '020' in p['title'] for p in model.sources)
    assert len(answer.sources) == 1 and answer.sources[0].page == 7
    assert RULES['020'][1] in normalize(answer.text)


def test_telegram_practice_orders(indexed):
    service, docs = indexed
    async def exercise():
        model = Select('wrong')
        dispatcher = create_dispatcher(service, answerer=RAGAnswerer('unused', model_factory=lambda **kw: model),
                                       default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000,
                'chat': {'id': 123, 'type': 'private'}, 'text': QUESTION}})
            await dispatcher.feed_update(bot, update)
            output = normalize('\n'.join(c.args[1].text for c in bot.session.make_request.call_args_list
                if isinstance(c.args[1], SendMessage)))
            for code, (page, marker) in RULES.items():
                assert marker in output and f'страница: {page}' in output
                url = next(d.download_url for d in docs.values() if f'СТО {code}' in d.title)
                assert normalize(url) in output
            assert 'страница: 2' not in output
        finally:
            await bot.session.close()
    asyncio.run(exercise())
