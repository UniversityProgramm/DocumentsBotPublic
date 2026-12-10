"""Final messages for a form and an unanswered part of a question."""
import asyncio
import json
import shutil
from pathlib import Path

from aiogram import Bot
from aiogram.types import Update

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import MESSAGE_LIMIT, _message_length, create_dispatcher


URL = 'https://example.test/standard.pdf'
QUESTION = 'Где скачать форму дневника практики СПО и что вносить каждый день?'


def _message(sources, model_factory, question=QUESTION, *, parts=False, mode='rag'):
    class Search:
        def retrieve(self, query):
            return sources

    async def exercise():
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            if getattr(method, 'text', None):
                messages.append(method.text)
            return True

        bot.session.make_request = send
        dispatcher = create_dispatcher(Search(), answerer=RAGAnswerer('unused', model_factory=model_factory, include_summary=True), default_mode='rag')
        update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1,
            'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
            'from': {'id': 123, 'is_bot': False, 'first_name': 'T'}, 'text': question}})
        try:
            if mode == 'rag_summary':
                await dispatcher.feed_update(bot, Update.model_validate({'update_id': 2, 'callback_query': {
                    'id': '1', 'chat_instance': 'x', 'from': {'id': 123, 'is_bot': False, 'first_name': 'T'},
                    'data': 'mode:rag_summary', 'message': {'message_id': 2, 'date': 1700000000,
                    'chat': {'id': 123, 'type': 'private'}}}}))
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()
        return messages if parts else '\n'.join(messages)

    return asyncio.run(exercise())


def _form():
    return SearchResult('rules.pdf', 'Стандарт', 'Форма дневника практики', 22, URL,
                        form_title='Форма дневника практики')


def test_summary_mode_shows_found_form_without_failure_notice():
    message = _message([_form()], lambda **kwargs: None, 'Шаблон дневника практики', mode='rag_summary')
    assert 'Форма дневника практики' in message
    assert 'Страница: 22' in message and URL in message
    assert 'Не удалось сформировать краткий ответ' not in message


def test_form_only_message_reports_unanswered_daily_entries():
    message = _message([_form()], lambda **kwargs: None)
    assert 'Форма дневника практики' in message
    assert 'Страница: 22' in message and URL in message
    assert 'Не удалось сформировать ответ' not in message
    assert 'ежеднев' in message.lower() and ('не удалось' in message.lower() or 'недостаточно' in message.lower())


def test_model_failure_message_keeps_confirmed_form_and_distinguishes_failure():
    class FailedModel:
        def create_chat_completion(self, **kwargs):
            raise RuntimeError('model failure')

    other = SearchResult('other.pdf', 'Другой документ', 'Текст о практике.', 5,
                         'https://example.test/other.pdf')
    message = _message([_form(), other], lambda **kwargs: FailedModel())
    assert 'Форма дневника практики' in message
    assert 'Страница: 22' in message and URL in message
    assert 'Недостаточно данных' not in message
    assert 'Не удалось' in message and 'ежеднев' in message.lower()
    assert 'Другой документ' in message and 'https://example.test/other.pdf' in message


def test_empty_selection_keeps_form_and_other_search_result_cards():
    class EmptyModel:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}

    other = SearchResult('other.pdf', 'Другой документ', 'Текст о практике.', 5,
                         'https://example.test/other.pdf')
    message = _message([_form(), other], lambda **kwargs: EmptyModel())
    assert 'Форма дневника практики' in message
    assert 'Страница: 22' in message and URL in message
    assert 'Не удалось сформировать ответ' not in message
    assert 'Другой документ' in message and 'https://example.test/other.pdf' in message


def test_long_grounded_message_keeps_two_forms_and_quote():
    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1,2]}'}}]}

    forms = [_form(), SearchResult('rules.pdf', 'Стандарт', 'Путёвка', 17, URL, form_title='Путёвка')]
    quote = 'Проверенная выдержка < & ' + 'слово ' * 400
    other = SearchResult('other.pdf', 'Другой документ', quote, 5, URL, fragment=quote)
    quote2 = 'Вторая выдержка < & ' + 'текст ' * 400
    other2 = SearchResult('third.pdf', 'Третий документ', quote2, 6, URL, fragment=quote2)
    parts = _message([*forms, other, other2], lambda **kwargs: Model(), 'информация', parts=True)
    parts = [part for part in parts if 'Ищу ответ' not in part]
    assert all(_message_length(part) <= MESSAGE_LIMIT for part in parts)
    message = '\n'.join(parts)
    assert len(parts) > 1
    assert 'Путёвка' in message and 'Страница: 17' in message
    assert 'Страница: 22' in message and message.count(URL) >= 4
    assert 'Проверенная выдержка &lt; &amp;' in message
    assert 'Вторая выдержка &lt; &amp;' in message
    for excerpt, page in [('Форма дневника практики', 22), ('Путёвка', 17),
                          ('Проверенная выдержка', 5), ('Вторая выдержка', 6)]:
        assert any(excerpt in part and f'Страница: {page}' in part and URL in part for part in parts)
    assert message.index('Путёвка') < message.index('Проверенная выдержка') < message.index('Вторая выдержка')


def test_two_practice_forms_survive_both_modes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    pdf = next((root / 'documents').glob('*СТО 020*.pdf'))
    shutil.copyfile(pdf, tmp_path / pdf.name)
    shutil.copyfile(root / 'tests/fixtures/sample.docx', tmp_path / 'sample.docx')
    metadata = json.loads((root / 'documents/metadata.json').read_text(encoding='utf-8'))
    from unicodedata import normalize
    metadata = {pdf.name: next(value for key, value in metadata.items()
                               if normalize('NFC', key) == normalize('NFC', pdf.name))}
    (tmp_path / 'metadata.json').write_text(json.dumps({pdf.name: metadata[pdf.name]}, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite3', tmp_path)
    try:
        store.sync()
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        question = 'Где скачать задание на практику и путёвку на практику СПО?'
        for search in (service.search, service.retrieve):
            forms = [item for item in search(question) if item.id == pdf.name]
            assert {item.page for item in forms} == {17, 19}
            assert all(item.download_url == metadata[pdf.name]['download_url'] for item in forms)
        assert all(item.form_title for item in service.retrieve(question))
        assert {item.page for item in service.retrieve('Где скачать путёвку на практику СПО?')} == {17}
        word = service.search('internshipmarker')[0]
        assert word.id == 'sample.docx' and word.page is None
    finally:
        store.close()
