import asyncio
import html
import re
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.types import Update

from documents_bot.core.models import Chunk, Document, SearchResult
from documents_bot.core.search import SearchService
from documents_bot.telegram.handlers import create_dispatcher


@pytest.mark.parametrize('rag_enabled', [False, True])
def test_command_help_search_and_mode(rag_enabled):
    async def exercise():
        dp = create_dispatcher(SearchService([]), answerer=object() if rag_enabled else None)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            for i, command in enumerate(('/help', '/search', '/mode'), 1):
                update = Update.model_validate({'update_id': i, 'message': {'message_id': i,
                    'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                    'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': command}})
                await dp.feed_update(bot, update)
            help_text, search_text, mode_text = [call.args[1].text for call in bot.session.make_request.call_args_list]
            assert all(command in help_text for command in ('/start', '/help', '/search'))
            assert ('/mode' in help_text) == rag_enabled
            assert 'Напишите вопрос' in search_text
            assert ('Выберите режим ответа' if rag_enabled else 'только источники') in mode_text
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_telegram_dispatcher_handles_start_search_and_no_results():
    async def exercise():
        document = Document('rules.pdf', 'Правила', ('академ',), 'https://example.org/rules.pdf', (Chunk('rules.pdf', 'Текст документа', 2),))
        dispatcher = create_dispatcher(SearchService([document]))
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            for i, query in enumerate(('/start', 'как взять академ?', 'несуществующееслово'), 1):
                update = Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': query}})
                await dispatcher.feed_update(bot, update)
            calls = [call for call in bot.session.make_request.call_args_list
                     if call.args[1].text != 'Ищу ответ в документах…']
            assert len(calls) == 3
            start, found, missing = [call.args[1].text for call in calls]
            assert 'дневнике практики' in start and 'неполный или неверный' in start
            assert 'Правила' in found and 'Страница: 2' in found
            assert 'https://example.org/rules.pdf' in found
            assert 'уточн' in missing.lower()
        finally:
            await bot.session.close()

    asyncio.run(exercise())


def test_telegram_upload_requires_admin_and_confirms_indexing():
    async def exercise():
        service = SearchService([])
        calls = []
        def upload(filename, content, url):
            calls.append((filename, content, url))
            return filename
        dispatcher = create_dispatcher(service, admin_ids={123}, upload_service=upload)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        async def download(document, destination):
            destination.write(b'example pdf')
        bot.download = download
        try:
            for i, user_id in enumerate((999, 123), 1):
                update = Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': user_id, 'is_bot': False, 'first_name': 'Test'}, 'document': {'file_id': 'abc', 'file_unique_id': 'xyz', 'file_name': 'file.pdf', 'file_size': 11}, 'caption': 'https://example.org/file.pdf'}})
                await dispatcher.feed_update(bot, update)
            assert calls == [('file.pdf', b'example pdf', 'https://example.org/file.pdf')]
            first, second = [call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].text != 'Ищу ответ в документах…']
            assert 'нет прав' in first.lower() or 'недостаточно прав' in first.lower()
            assert 'добавлен' in second.lower()
        finally:
            await bot.session.close()
    asyncio.run(exercise())


@pytest.mark.parametrize('chat_type,admin', [('private', True), ('private', False), ('supergroup', True), ('supergroup', False)])
def test_upload_menu_and_direct_file_policy(chat_type, admin):
    async def exercise():
        calls = []
        def upload(filename, content, url):
            calls.append(filename)
            return filename
        dp = create_dispatcher(SearchService([]), admin_ids={1}, upload_service=upload)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        downloads = []
        async def download(document, destination):
            downloads.append(document.file_id)
            destination.write(b'pdf')
        bot.download = download
        user = {'id': 1 if admin else 2, 'is_bot': False, 'first_name': 'T'}
        chat = {'id': 100, 'type': chat_type}
        def message(i, **fields):
            return Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000,
                'chat': chat, 'from': user, **fields}})
        try:
            await dp.feed_update(bot, message(1, text='/start'))
            start = bot.session.make_request.call_args.args[1]
            assert ('menu:upload' in str(start.reply_markup)) == (admin and chat_type == 'private')
            bot.session.make_request.reset_mock()
            await dp.feed_update(bot, Update.model_validate({'update_id': 2, 'callback_query': {'id': '2',
                'chat_instance': 'x', 'from': user, 'data': 'menu:upload',
                'message': {'message_id': 2, 'date': 1700000000, 'chat': chat}}}))
            texts = [getattr(call.args[1], 'text', '') or '' for call in bot.session.make_request.call_args_list]
            assert any(('Отправьте PDF' if admin and chat_type == 'private' else 'Недостаточно прав') in text for text in texts)
            bot.session.make_request.reset_mock()
            await dp.feed_update(bot, message(3, document={'file_id': 'abc', 'file_unique_id': 'xyz',
                'file_name': 'file.pdf', 'file_size': 3}))
            assert bool(downloads) == admin and bool(calls) == admin
            texts = [getattr(call.args[1], 'text', '') or '' for call in bot.session.make_request.call_args_list]
            assert any(('добавлен в поиск' if admin else 'Недостаточно прав') in text for text in texts)
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_telegram_rag_answer_and_failure_keep_sources():
    async def exercise():
        document = Document('rules.pdf', 'Правила', (), None, (Chunk('rules.pdf', 'записи ежедневно', 2),))
        class Answerer:
            def __init__(self):
                self.responses = iter(['Записи делаются ежедневно.', None])
            def answer(self, query, results):
                return next(self.responses)
        dispatcher = create_dispatcher(SearchService([document]), answerer=Answerer(), default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            for i in (1, 2):
                update = Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': 'записи'}})
                await dispatcher.feed_update(bot, update)
            first, second = [call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].text != 'Ищу ответ в документах…']
            assert 'Записи делаются ежедневно.' in first and 'Правила' in first
            assert 'Правила' in second and 'Страница: 2' in second
            assert 'не удалось сформировать ответ' in second.lower()
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_telegram_distinguishes_invalid_model_response_from_empty_selection():
    from documents_bot.ai.rag import RAGAnswerer

    async def exercise():
        document = Document('rules.pdf', 'Правила', (), 'https://example.org/rules.pdf',
                            (Chunk('rules.pdf', 'записи ежедневно', 2),))
        class Model:
            def __init__(self):
                self.responses = iter(['{', '{"evidence": []}'])
            def create_chat_completion(self, **kwargs):
                return {'choices': [{'message': {'content': next(self.responses)}}]}
        model = Model()
        dispatcher = create_dispatcher(SearchService([document]),
                                       answerer=RAGAnswerer('unused', model_factory=lambda **kwargs: model), default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            for i in (1, 2):
                update = Update.model_validate({'update_id': i, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': i, 'date': 1700000000,
                    'chat': {'id': 123, 'type': 'private'}, 'text': 'записи'}})
                await dispatcher.feed_update(bot, update)
            invalid, empty = [call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].text != 'Ищу ответ в документах…']
            assert 'Не удалось сформировать ответ' in invalid and 'Страница: 2' in invalid
            assert 'https://example.org/rules.pdf' in invalid
            assert 'Недостаточно данных' in empty and 'Не удалось сформировать ответ' not in empty
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_oversized_generated_answer_falls_back_to_document_sources():
    async def exercise():
        document = Document('rules.pdf', 'Правила', (), None, (Chunk('rules.pdf', 'записи ежедневно', 2),))
        class Answerer:
            def answer(self, query, results):
                return 'А' * 5000
        dispatcher = create_dispatcher(SearchService([document]), answerer=Answerer(), default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': 'записи'}})
            await dispatcher.feed_update(bot, update)
            text = bot.session.make_request.call_args.args[1].text
            assert len(text) <= 4096
            assert 'Правила' in text and 'Страница: 2' in text
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_rag_telegram_shows_only_cited_pdf_page_and_uses_docx_content():
    import json
    from documents_bot.ai.rag import RAGAnswerer

    async def exercise():
        pdf = Document('schedule.pdf', 'Расписание', (), 'https://example.org/schedule.pdf', (
            Chunk('schedule.pdf', 'Время бронируют заранее.', 4),
            Chunk('schedule.pdf', 'Время бронируют за 48 часов.', 5),
        ))
        word = Document('rules.docx', 'Регламент', (), None, (
            Chunk('rules.docx', 'Ключ от шкафчика выдают на 30 дней.', None),
        ))

        class Model:
            def create_chat_completion(self, *, messages, **kwargs):
                data = json.loads(messages[1]['content'])
                wanted = '48 часов' if 'бронируют' in data['question'] else '30 дней'
                chosen = next(source['id'] for source in data['sources'] if wanted in source['excerpt'])
                return {'choices': [{'message': {'content': json.dumps({'evidence': [chosen]})}}]}

        answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: Model())
        dispatcher = create_dispatcher(SearchService([pdf, word]), answerer=answerer, default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            for i, query in enumerate(('За сколько часов бронируют время?', 'На сколько выдают ключ от шкафчика?'), 1):
                update = Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': query}})
                await dispatcher.feed_update(bot, update)
            first, second = [call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].text != 'Ищу ответ в документах…']
            assert '48 часов' in first and 'Страница: 5' in first
            assert 'Страница: 4' not in first and 'https://example.org/schedule.pdf' in first
            assert '30 дней' in second and 'Страница:' not in second
        finally:
            await bot.session.close()

    asyncio.run(exercise())


def test_rag_refusal_displays_only_labeled_search_cards():
    from documents_bot.ai.rag import RAGAnswerer

    async def exercise():
        pdf = Document('schedule.pdf', 'Расписание', (), 'https://example.org/schedule.pdf', (
            Chunk('schedule.pdf', 'Выписку с баллами ЕГЭ для перевода заверяет декан.', 5),
        ))

        class Model:
            def create_chat_completion(self, **kwargs):
                return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}

        answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: Model())
        dispatcher = create_dispatcher(SearchService([pdf]), answerer=answerer, default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        try:
            update = Update.model_validate({
                'update_id': 1,
                'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                            'text': 'Как заказать выписку с баллами ЕГЭ для перевода?'},
            })
            await dispatcher.feed_update(bot, update)
            message = bot.session.make_request.call_args.args[1].text
            refusal, search = message.split('<b>Результаты поиска</b>')
            assert 'Недостаточно данных' in refusal
            assert 'Уточните тему или название документа.' in refusal
            assert 'Страница: 5' in search and 'https://example.org/schedule.pdf' in search
            assert 'заверяет декан' not in message
        finally:
            await bot.session.close()

    asyncio.run(exercise())


@pytest.mark.parametrize('model_failure', [False, True])
def test_long_search_results_are_sent_as_complete_source_cards(model_failure):
    async def exercise():
        sources = [
            SearchResult(f'{i}.pdf', f'Документ {i}',
                         f'Если условие {i}, ' + 'текст ' * 290 + f'применяется правило {i}.',
                         i, f'https://example.org/{i}.pdf')
            for i in range(1, 4)
        ]

        class Search:
            def search(self, query):
                return sources
            retrieve = search

        class FailingAnswerer:
            def answer(self, query, results):
                raise RuntimeError('model failure')

        dispatcher = create_dispatcher(Search(), answerer=FailingAnswerer() if model_failure else None, default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            visible = html.unescape(re.sub(r'<[^>]+>', '', method.text))
            assert len(visible.encode('utf-16-le')) // 2 <= 4096
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'правило'}})
            await dispatcher.feed_update(bot, update)
            assert len(messages) >= 2
            for i in range(1, 4):
                message = next(text for text in messages if f'Документ {i}' in text)
                assert f'Если условие {i}' in message and f'применяется правило {i}' in message
                assert f'Страница: {i}' in message and f'https://example.org/{i}.pdf' in message
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_long_grounded_answer_preserves_each_rule_with_source_metadata():
    from documents_bot.ai.rag import GroundedAnswer

    async def exercise():
        sources = [
            SearchResult(f'{i}.pdf', f'Документ {i}',
                         f'Если условие {i}, ' + 'текст ' * 290 + f'применяется правило {i}.',
                         i, f'https://example.org/{i}.pdf')
            for i in range(1, 4)
        ]

        class Search:
            def retrieve(self, query):
                return sources

        class Answerer:
            def answer_with_sources(self, query, results):
                return GroundedAnswer('\n\n'.join(source.excerpt for source in sources), tuple(sources))

        dispatcher = create_dispatcher(Search(), answerer=Answerer(), default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            visible = html.unescape(re.sub(r'<[^>]+>', '', method.text))
            assert len(visible.encode('utf-16-le')) // 2 <= 4096
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'правило'}})
            await dispatcher.feed_update(bot, update)
            assert len(messages) >= 2
            for i in range(1, 4):
                message = next(text for text in messages if f'Если условие {i}' in text)
                assert f'применяется правило {i}' in message
                assert f'Страница: {i}' in message and f'https://example.org/{i}.pdf' in message
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_single_oversized_source_sends_metadata_and_explains_omission():
    async def exercise():
        source = SearchResult('one.pdf', 'Правила', 'Условие ' + 'очень длинный текст ' * 300,
                              9, 'https://example.org/one.pdf')

        class Search:
            def search(self, query):
                return [source]

        dispatcher = create_dispatcher(Search())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            visible = html.unescape(re.sub(r'<[^>]+>', '', method.text))
            assert len(visible.encode('utf-16-le')) // 2 <= 4096
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'правило'}})
            await dispatcher.feed_update(bot, update)
            assert any('Страница: 9' in text and 'https://example.org/one.pdf' in text for text in messages)
            assert any('выдержк' in text.lower() and 'не помещ' in text.lower() for text in messages)
            assert all('Условие ' not in text for text in messages)
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_oversized_title_and_link_are_reported_without_silent_url_truncation():
    async def exercise():
        url = 'https://example.org/' + 'path/' * 1000
        source = SearchResult('one.pdf', 'Правила ' + 'А' * 5000, 'Условие и правило.', 9, url)

        class Search:
            def search(self, query):
                return [source]

        dispatcher = create_dispatcher(Search())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            assert len(method.text.encode('utf-16-le')) // 2 <= 4096
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'правило'}})
            await dispatcher.feed_update(bot, update)
            assert any('Страница: 9' in text for text in messages)
            assert any('название сокращено' in text.lower() for text in messages)
            parts = [html.unescape(text.split('\n', 1)[1]) for text in messages if text.startswith('Ссылка, часть ')]
            assert len(parts) >= 2 and ''.join(parts) == url
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_long_grounded_table_answer_keeps_header_with_its_row():
    from documents_bot.ai.rag import GroundedAnswer

    async def exercise():
        header = 'Категория и срок ' * 25
        row = 'Студент — 12 дней. ' + 'Примечание ' * 80
        sources = [
            SearchResult('one.pdf', 'Первый документ', 'Общие условия: ' + 'текст ' * 530, 1, None),
            SearchResult('table.docx', 'Таблица', header, None, 'https://example.org/table.docx'),
            SearchResult('table.docx', 'Таблица', row, None, 'https://example.org/table.docx', table_headers=(header,)),
        ]

        class Search:
            def retrieve(self, query):
                return sources

        class Answerer:
            def answer_with_sources(self, query, results):
                return GroundedAnswer('\n\n'.join(source.excerpt for source in sources), tuple(sources))

        dispatcher = create_dispatcher(Search(), answerer=Answerer(), default_mode="rag")
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []

        async def send(bot, method, **kwargs):
            assert len(method.text.encode('utf-16-le')) // 2 <= 4096
            messages.append(method.text)
            return True

        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'срок'}})
            await dispatcher.feed_update(bot, update)
            message = next(text for text in messages if 'Студент — 12 дней' in text)
            assert header in message and 'https://example.org/table.docx' in message
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_menu_and_per_user_mode():
    async def exercise():
        class Service:
            def search(self, query):
                calls.append(('search', query)); return []
            def retrieve(self, query):
                calls.append(('retrieve', query)); return []
        class Answerer:
            def answer(self, query, results): return None
        calls = []
        dp = create_dispatcher(Service(), answerer=Answerer(), upload_service=lambda *a: None, admin_ids={1})
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        async def message(i, user, text):
            await dp.feed_update(bot, Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': user, 'type': 'private'}, 'from': {'id': user, 'is_bot': False, 'first_name': 'T'}, 'text': text}}))
        async def callback(i, user, data):
            await dp.feed_update(bot, Update.model_validate({'update_id': i, 'callback_query': {'id': str(i), 'chat_instance': 'x', 'from': {'id': user, 'is_bot': False, 'first_name': 'T'}, 'data': data, 'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': user, 'type': 'private'}}}}))
        try:
            await message(1, 1, '/start')
            markup = bot.session.make_request.call_args.args[1].reply_markup
            assert 'Добавить документ' in str(markup) and 'Поиск' in str(markup)
            await callback(2, 1, 'menu:search')
            assert not calls
            await message(3, 1, 'первый')
            await callback(4, 1, 'mode:rag')
            await callback(40, 1, 'mode:rag')
            await callback(41, 1, 'menu:mode')
            assert 'Выдержки из документов' in bot.session.make_request.call_args.args[1].text
            await message(42, 1, '/start')
            assert 'Выдержки из документов' in bot.session.make_request.call_args.args[1].text
            await callback(43, 1, 'menu:upload')
            assert '20 МиБ' in bot.session.make_request.call_args.args[1].text
            await message(5, 1, 'второй')
            await message(6, 2, 'третий')
            await callback(7, 1, 'mode:sources')
            await message(8, 1, 'четвертый')
            assert calls == [('search', 'первый'), ('retrieve', 'второй'), ('search', 'третий'), ('search', 'четвертый')]
            await callback(9, 2, 'menu:upload')
            assert 'прав' in bot.session.make_request.call_args.args[1].text.lower()
            dp = create_dispatcher(Service(), admin_ids={1})
            await message(10, 1, '/start')
            markup = bot.session.make_request.call_args.args[1].reply_markup
            assert 'Добавить документ' not in str(markup) and 'Режим ответа' not in str(markup)
            await callback(11, 1, 'menu:upload')
            assert 'прав' in bot.session.make_request.call_args.args[1].text.lower()
            await callback(12, 1, 'mode:rag')
            assert 'недоступен' in bot.session.make_request.call_args.args[1].text.lower()
        finally:
            await bot.session.close()
    asyncio.run(exercise())

@pytest.mark.parametrize('mode', ['sources', 'rag'])
@pytest.mark.parametrize('fail_answer', [False, True])
def test_search_shows_and_removes_waiting_message(mode, fail_answer):
    from aiogram.methods import DeleteMessage, SendMessage
    from aiogram.types import Message

    async def exercise():
        events = []
        class Search:
            def search(self, query):
                events.append('search')
                return []
            retrieve = search
        class Answerer:
            def answer(self, query, results):
                events.append('generate')
                if fail_answer:
                    raise RuntimeError('failure')
                return 'Ответ'
        dispatcher = create_dispatcher(Search(), answerer=Answerer(), default_mode=mode)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        async def send(bot, method, **kwargs):
            if isinstance(method, DeleteMessage):
                events.append(('delete', method.message_id))
                return True
            assert isinstance(method, SendMessage)
            events.append(('send', method.text))
            return Message.model_validate({'message_id': 42, 'date': 1700000000,
                'chat': {'id': 123, 'type': 'private'}, 'text': method.text}, context={'bot': bot})
        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'вопрос'}})
            await dispatcher.feed_update(bot, update)
            assert events[0] == ('send', 'Ищу ответ в документах…')
            assert events[1] == 'search'
            assert events[-1] == ('delete', 42)
            assert events[-2][0] == 'send'
        finally:
            await bot.session.close()
    asyncio.run(exercise())

@pytest.mark.parametrize('mode', ['sources', 'rag'])
@pytest.mark.parametrize('failure', ['send', 'delete', 'search'])
def test_waiting_message_failure_does_not_hide_search_response(failure, mode):
    from aiogram.exceptions import TelegramBadRequest
    from aiogram.methods import DeleteMessage
    from aiogram.types import Message

    async def exercise():
        events = []
        class Search:
            def search(self, query):
                if failure == 'search':
                    raise RuntimeError('search failed')
                return []
            retrieve = search
        class Answerer:
            def answer(self, query, results):
                return None
        dispatcher = create_dispatcher(Search(), answerer=Answerer(), default_mode=mode)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        async def send(bot, method, **kwargs):
            if isinstance(method, DeleteMessage):
                events.append('delete')
                if failure == 'delete':
                    raise TelegramBadRequest(method=method, message='cannot delete')
                return True
            events.append(method.text)
            if method.text == 'Ищу ответ в документах…' and failure == 'send':
                raise TelegramBadRequest(method=method, message='cannot send')
            return Message.model_validate({'message_id': 42, 'date': 1700000000,
                'chat': {'id': 123, 'type': 'private'}, 'text': method.text}, context={'bot': bot})
        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'вопрос'}})
            await dispatcher.feed_update(bot, update)
            if failure == 'search':
                assert events == ['Ищу ответ в документах…',
                                  'Не удалось выполнить поиск из-за технического сбоя. Попробуйте позже.',
                                  'delete']
                assert not any('search failed' in item or 'вопрос' in item for item in events)
            else:
                assert any('Документы не найдены' in item for item in events)
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_first_mode_selection_and_reopening_menu():
    from aiogram.types import ReplyKeyboardMarkup, ReplyKeyboardRemove

    async def exercise():
        calls = []
        class Search:
            def search(self, query): calls.append(('search', query)); return []
            def retrieve(self, query): calls.append(('retrieve', query)); return []
        class Answerer:
            summary_enabled = True
            def answer(self, query, results): calls.append(('model', query)); return None
        dp = create_dispatcher(Search(), answerer=Answerer(), require_mode_selection=True)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        async def message(i, user, text, chat_type='private'):
            await dp.feed_update(bot, Update.model_validate({'update_id': i, 'message': {'message_id': i,
                'date': 1700000000, 'chat': {'id': user, 'type': chat_type},
                'from': {'id': user, 'is_bot': False, 'first_name': 'T'}, 'text': text}}))
        async def callback(i, user, data):
            await dp.feed_update(bot, Update.model_validate({'update_id': i, 'callback_query': {'id': str(i),
                'chat_instance': 'x', 'from': {'id': user, 'is_bot': False, 'first_name': 'T'}, 'data': data,
                'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': user, 'type': 'private'}}}}))
        try:
            for i, text in enumerate(('/start', 'вопрос'), 1):
                await message(i, 1, text)
                markup = bot.session.make_request.call_args.args[1].reply_markup
                assert isinstance(markup, ReplyKeyboardMarkup) and markup.is_persistent
                assert [row[0].text for row in markup.keyboard] == [
                    'Только источники', 'Выдержки из документов', 'Краткий ответ + выдержки']
            assert calls == []
            await message(3, 1, 'Выдержки из документов')
            assert isinstance(bot.session.make_request.call_args_list[-2].args[1].reply_markup, ReplyKeyboardRemove)
            assert calls == []
            await message(4, 1, '/start')
            assert 'Выдержки из документов' in bot.session.make_request.call_args.args[1].text
            await callback(5, 1, 'menu:mode')
            assert isinstance(bot.session.make_request.call_args.args[1].reply_markup, ReplyKeyboardMarkup)
            await message(6, 1, 'Только источники')
            await message(7, 1, 'вопрос')
            await message(8, 2, 'Выдержки из документов')
            await message(9, 2, 'вопрос')
            await message(11, 1, 'вопрос')
            before_group = len(bot.session.make_request.call_args_list)
            await message(10, 3, 'вопрос', 'supergroup')
            group_calls = bot.session.make_request.call_args_list[before_group:]
            assert all(not isinstance(getattr(call.args[1], 'reply_markup', None), ReplyKeyboardMarkup)
                       for call in group_calls)
            assert calls == [('search', 'вопрос'), ('retrieve', 'вопрос'), ('model', 'вопрос'),
                             ('search', 'вопрос'), ('search', 'вопрос')]
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_mode_selection_availability_and_no_rag_default():
    async def exercise():
        class Search:
            def search(self, query): return []
        class Answerer:
            summary_enabled = False
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1, 'date': 1700000000,
            'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123, 'is_bot': False, 'first_name': 'T'},
            'text': '/start'}})
        try:
            dp = create_dispatcher(Search(), answerer=Answerer(), require_mode_selection=True)
            await dp.feed_update(bot, update)
            markup = bot.session.make_request.call_args.args[1].reply_markup
            assert len(markup.keyboard) == 2
            dp = create_dispatcher(Search(), require_mode_selection=True)
            search_update = Update.model_validate({'update_id': 2, 'message': {'message_id': 2,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                'from': {'id': 123, 'is_bot': False, 'first_name': 'T'}, 'text': 'вопрос'}})
            await dp.feed_update(bot, search_update)
            assert bot.session.make_request.call_args.args[1].text.startswith('Документы не найдены')
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_reordered_mode_callbacks_keep_latest_selection():
    async def exercise():
        from aiogram.methods import AnswerCallbackQuery
        entered, release = asyncio.Event(), asyncio.Event()
        class Search:
            def search(self, query): calls.append('search'); return []
            def retrieve(self, query): calls.append('retrieve'); return []
        class Answerer:
            def answer(self, query, results): return None
        calls = []
        dp = create_dispatcher(Search(), answerer=Answerer())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        sent = []
        async def send(bot, method, **kwargs):
            if isinstance(method, AnswerCallbackQuery) and method.callback_query_id == '1':
                entered.set(); await release.wait()
            elif isinstance(getattr(method, 'text', None), str):
                sent.append(method.text)
            return True
        bot.session.make_request = send
        def callback(i, data, user_id=1):
            return Update.model_validate({'update_id': i, 'callback_query': {'id': str(i), 'chat_instance': 'x',
                'from': {'id': user_id, 'is_bot': False, 'first_name': 'T'}, 'data': data,
                'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': user_id, 'type': 'private'}}}})
        try:
            await dp.feed_update(bot, callback(4, 'mode:rag', 2))
            first = asyncio.create_task(dp.feed_update(bot, callback(1, 'mode:rag')))
            await entered.wait()
            await dp.feed_update(bot, callback(2, 'mode:sources'))
            release.set(); await first
            assert sum('Выдержки из документов' in text for text in sent) == 1
            await dp.feed_update(bot, Update.model_validate({'update_id': 3, 'message': {'message_id': 3,
                'date': 1700000000, 'chat': {'id': 1, 'type': 'private'},
                'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'text': 'вопрос'}}))
            await dp.feed_update(bot, Update.model_validate({'update_id': 5, 'message': {'message_id': 5,
                'date': 1700000000, 'chat': {'id': 2, 'type': 'private'},
                'from': {'id': 2, 'is_bot': False, 'first_name': 'T'}, 'text': 'вопрос'}}))
            assert calls == ['search', 'retrieve']
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_stale_callback_is_suppressed_after_same_mode_is_reselected():
    from aiogram.methods import AnswerCallbackQuery
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        class Answerer:
            pass
        dp = create_dispatcher(SearchService([]), answerer=Answerer())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        sent = []
        async def send(bot, method, **kwargs):
            if isinstance(method, AnswerCallbackQuery) and method.callback_query_id == '1':
                entered.set()
                await release.wait()
            if getattr(method, 'text', None):
                sent.append(method.text)
            return True
        bot.session.make_request = send
        def callback(i, data):
            return Update.model_validate({'update_id': i, 'callback_query': {'id': str(i), 'chat_instance': 'x',
                'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'data': data,
                'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 1, 'type': 'private'}}}})
        try:
            first = asyncio.create_task(dp.feed_update(bot, callback(1, 'mode:rag')))
            await entered.wait()
            await dp.feed_update(bot, callback(2, 'mode:sources'))
            await dp.feed_update(bot, callback(3, 'mode:rag'))
            release.set()
            await first
            assert sum('Выдержки из документов' in text for text in sent) == 1
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_mode_snapshot_before_waiting_message():
    from aiogram.methods import AnswerCallbackQuery
    from documents_bot.ai.rag import GroundedAnswer
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        class Search:
            def search(self, query): calls.append('search'); return []
            def retrieve(self, query): calls.append('retrieve'); return []
        class Answerer:
            summary_enabled = True
            def prepare_answer(self, query, results): return object()
            def answer_prepared(self, query, results, prepared, *, allow_summary=True):
                calls.append(('model', allow_summary)); return GroundedAnswer('ответ', ())
        dp = create_dispatcher(Search(), answerer=Answerer())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        async def send(bot, method, **kwargs):
            if getattr(method, 'text', None) == 'Ищу ответ в документах…' and not entered.is_set():
                entered.set(); await release.wait()
            return True
        bot.session.make_request = send
        def callback(i, data):
            return Update.model_validate({'update_id': i, 'callback_query': {'id': str(i), 'chat_instance': 'x',
                'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'data': data,
                'message': {'message_id': i, 'date': 1700000000, 'chat': {'id': 1, 'type': 'private'}}}})
        def message(i):
            return Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000,
                'chat': {'id': 1, 'type': 'private'}, 'from': {'id': 1, 'is_bot': False, 'first_name': 'T'},
                'text': 'вопрос'}})
        try:
            await dp.feed_update(bot, callback(1, 'mode:rag_summary'))
            first = asyncio.create_task(dp.feed_update(bot, message(2)))
            await entered.wait()
            await dp.feed_update(bot, callback(3, 'mode:sources'))
            release.set(); await first
            await dp.feed_update(bot, message(4))
            assert calls == ['retrieve', ('model', True), 'search']
        finally:
            await bot.session.close()
    asyncio.run(exercise())


@pytest.mark.parametrize('oversized', [False, True])
def test_summary_precedes_long_visible_evidence(oversized):
    from documents_bot.ai.rag import GroundedAnswer
    from documents_bot.telegram.handlers import _message_length
    async def exercise():
        sources = [SearchResult(f'{i}.pdf', f'Документ {i}', 'Правило ' + 'текст ' * (900 if oversized else 290),
                                i, f'https://example.org/{i}.pdf') for i in range(1, 4)]
        class Search:
            def retrieve(self, query): return sources
        class Answerer:
            summary_enabled = True
            def answer_with_sources(self, query, results):
                return GroundedAnswer('\n\n'.join(s.excerpt for s in sources), tuple(sources), summary='Ответ <важен> & точен.')
        dp = create_dispatcher(Search(), answerer=Answerer())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []
        async def send(bot, method, **kwargs):
            if hasattr(method, 'text'): messages.append(method.text)
            return True
        bot.session.make_request = send
        try:
            await dp.feed_update(bot, Update.model_validate({'update_id': 1, 'callback_query': {'id': '1',
                'chat_instance': 'x', 'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'data': 'mode:rag_summary',
                'message': {'message_id': 1, 'date': 1700000000, 'chat': {'id': 1, 'type': 'private'}}}}))
            messages.clear()
            await dp.feed_update(bot, Update.model_validate({'update_id': 2, 'message': {'message_id': 2,
                'date': 1700000000, 'chat': {'id': 1, 'type': 'private'},
                'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'text': 'вопрос'}}))
            useful = [m for m in messages if m != 'Ищу ответ в документах…']
            assert all(_message_length(m) <= 4096 for m in useful)
            if oversized:
                assert useful[0].startswith('Не удалось сформировать краткий ответ.')
                assert not any('<b>Краткий ответ</b>' in m for m in useful)
                assert any('Выдержка не помещается' in m for m in useful)
            else:
                assert useful[0].startswith('<b>Краткий ответ</b>')
                assert 'Ответ &lt;важен&gt; &amp; точен.' in useful[0]
                assert not any('Не удалось сформировать краткий ответ.' in m for m in useful)
                for i in range(1, 4):
                    assert any(f'Страница: {i}' in m and f'https://example.org/{i}.pdf' in m for m in useful)
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_summary_shows_support_before_oversized_unrelated_excerpt():
    from documents_bot.ai.rag import GroundedAnswer

    async def exercise():
        support = SearchResult('one.pdf', 'Первый документ', 'Срок подачи — три дня.', 2,
                               'https://example.org/one.pdf')
        extra = SearchResult('two.pdf', 'Другой документ', 'Дополнение ' * 600, 4,
                             'https://example.org/two.pdf')

        class Search:
            def retrieve(self, query):
                return [extra, support]

        class Answerer:
            summary_enabled = True

            def answer_with_sources(self, query, results):
                return GroundedAnswer('Ответ', (extra, support), summary=support.excerpt,
                                      summary_sources=(support,))

        dp = create_dispatcher(Search(), answerer=Answerer(), default_mode='rag_summary')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        sent = []

        async def send(bot, method, **kwargs):
            if getattr(method, 'text', None):
                sent.append(method.text)
            return True

        bot.session.make_request = send
        try:
            await dp.feed_update(bot, Update.model_validate({'update_id': 1, 'message': {
                'message_id': 1, 'date': 1700000000, 'chat': {'id': 1, 'type': 'private'},
                'from': {'id': 1, 'is_bot': False, 'first_name': 'T'}, 'text': 'вопрос'}}))
            useful = [text for text in sent if text != 'Ищу ответ в документах…']
            output = '\n'.join(useful)
            assert output.startswith('<b>Краткий ответ</b>')
            assert output.index(support.excerpt, output.index('Выдержки из документов')) < output.index('Другой документ')
            assert 'Страница: 2' in output and support.download_url in output
            assert 'Выдержка не помещается' in output
        finally:
            await bot.session.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(('mode', 'error', 'expect_notice'), [
    ('rag_summary', False, True),
    ('rag_summary', True, True),
    ('rag_summary', 'busy', False),
    ('rag', False, False),
    ('sources', False, False),
])
def test_missing_summary_notice_preserves_results(mode, error, expect_notice):
    from documents_bot.ai.rag import GroundedAnswer
    from documents_bot.telegram.handlers import _message_length

    async def exercise():
        source = SearchResult('one.pdf', 'Регламент', 'Срок подачи заявки — три дня.', 2,
                              'https://example.org/one.pdf')

        class Search:
            def search(self, query): return [source]
            def retrieve(self, query): return [source]

        class Answerer:
            summary_enabled = True

            def answer_with_sources(self, query, results):
                if error == 'busy':
                    raise asyncio.TimeoutError
                if error:
                    raise RuntimeError('model unavailable')
                return GroundedAnswer(source.excerpt, (source,))

        dp = create_dispatcher(Search(), answerer=Answerer())
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        sent = []

        async def send(bot, method, **kwargs):
            if getattr(method, 'text', None):
                sent.append(method.text)
            return True

        bot.session.make_request = send
        user = {'id': 1, 'is_bot': False, 'first_name': 'T'}
        chat = {'id': 1, 'type': 'private'}
        try:
            await dp.feed_update(bot, Update.model_validate({'update_id': 1, 'callback_query': {
                'id': '1', 'chat_instance': 'x', 'from': user, 'data': 'mode:' + mode,
                'message': {'message_id': 1, 'date': 1700000000, 'chat': chat}}}))
            sent.clear()
            await dp.feed_update(bot, Update.model_validate({'update_id': 2, 'message': {
                'message_id': 2, 'date': 1700000000, 'chat': chat, 'from': user, 'text': 'вопрос'}}))
            useful = [text for text in sent if text != 'Ищу ответ в документах…']
            output = '\n'.join(useful)
            notice = 'Не удалось сформировать краткий ответ.'
            assert (notice in output) is expect_notice
            if error == 'busy':
                assert output.count('Модель занята.') == 1
                assert 'Не удалось сформировать' not in output
            if expect_notice:
                assert useful[0].startswith(notice)
                assert output.count('Не удалось сформировать') == 1
                if error:
                    assert 'Показаны результаты поиска.' in output
            assert 'Регламент' in output and 'Страница: 2' in output
            assert 'https://example.org/one.pdf' in output
            assert source.excerpt in output
            assert all(_message_length(text) <= 4096 for text in useful)
        finally:
            await bot.session.close()

    asyncio.run(exercise())


@pytest.mark.parametrize('second_error', [False, True])
def test_two_stage_summary_precedes_visible_excerpts(monkeypatch, second_error):
    import json
    import documents_bot.ai.rag as rag
    from aiogram.methods import SendMessage

    source = SearchResult('sto.pdf', 'СТО 006', 'На листе без рамки номер страницы проставляют в центре нижней части листа без точки.', 28, 'https://example.org/sto.pdf')
    extra = SearchResult('sto.pdf', 'СТО 006', 'Оформление следующего раздела документа.', 29, 'https://example.org/sto.pdf')
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source, extra])

    class Model:
        def __init__(self):
            self.calls = []

        def create_chat_completion(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                content = {'evidence': [1, 2]}
            elif second_error:
                raise RuntimeError('summary failed')
            else:
                content = {'summary': [1]}
            return {'choices': [{'message': {'content': json.dumps(content, ensure_ascii=False)}}]}

    class Search:
        def retrieve(self, query):
            return [source, extra]

    async def exercise():
        model = Model()
        answerer = rag.RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
        dp = create_dispatcher(Search(), answerer=answerer)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        sent = []
        async def send(bot, method, **kwargs):
            if isinstance(method, SendMessage):
                sent.append(method.text)
            return True
        bot.session.make_request = send
        user = {'id': 1, 'is_bot': False, 'first_name': 'T'}
        chat = {'id': 1, 'type': 'private'}
        try:
            await dp.feed_update(bot, Update.model_validate({'update_id': 1, 'callback_query': {'id': '1', 'chat_instance': 'x', 'from': user, 'data': 'mode:rag_summary', 'message': {'message_id': 1, 'date': 1700000000, 'chat': chat}}}))
            sent.clear()
            await dp.feed_update(bot, Update.model_validate({'update_id': 2, 'message': {'message_id': 2, 'date': 1700000000, 'chat': chat, 'from': user, 'text': 'Где проставляют номер страницы на листе без рамки по СТО 006 и ставят ли после него точку?'}}))
            output = '\n'.join(text for text in sent if text != 'Ищу ответ в документах…')
            assert len(model.calls) == 2
            assert source.excerpt in output
            assert 'Страница: 28' in output and source.download_url in output
            assert 'Страница: 29' not in output
            if second_error:
                assert output.startswith('Не удалось сформировать краткий ответ.')
            else:
                assert output.startswith('<b>Краткий ответ</b>')
                assert output.index('в центре нижней части листа без точки') < output.index('<b>Выдержки из документов</b>')
                assert source.excerpt in output.split('<b>Выдержки из документов</b>', 1)[1]
        finally:
            await bot.session.close()
    asyncio.run(exercise())


def test_corrupt_docx_chunk_structure_does_not_break_pdf_response(tmp_path):
    import json
    from aiogram.methods import SendMessage
    from docx import Document as WordDocument
    from docx.oxml import OxmlElement
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from documents_bot.core.storage import PersistentStore

    docs = tmp_path / 'docs'
    docs.mkdir()
    document = WordDocument()
    table = document.add_table(rows=2, cols=2)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for row, values in zip(table.rows, [('Name', 'Count'), ('wordmarker', '12')]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    document.save(docs / 'table.docx')
    pdf = PdfWriter()
    pdf.add_blank_page(width=300, height=300)
    page = pdf.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): pdf._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 20 250 Td (pdfonlymarker) Tj ET')
    page[NameObject('/Contents')] = pdf._add_object(content)
    with (docs / 'rules.pdf').open('wb') as stream:
        pdf.write(stream)
    (docs / 'metadata.json').write_text(json.dumps({
        'rules.pdf': {'download_url': 'https://example.test/rules.pdf'},
        'table.docx': {'download_url': 'https://example.test/table.docx'},
    }), encoding='utf-8')
    writer = PersistentStore(tmp_path / 'index.sqlite', docs)
    reader = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert not writer.sync().failed
        rowid = next(row[0] for row in writer.connection.execute(
            "SELECT rowid, original FROM chunks WHERE document_id='table.docx'") if 'wordmarker' in row[1])
        writer.connection.execute('UPDATE chunk_structure SET data=? WHERE chunk_rowid=?', ('{', rowid))
        writer.connection.commit()
        service = SearchService(connection=reader.connection, documents_provider=reader.documents)
        async def exercise():
            dispatcher = create_dispatcher(service)
            bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
            bot.session.make_request = AsyncMock(return_value=True)
            try:
                update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000,
                    'chat': {'id': 123, 'type': 'private'}, 'text': 'pdfonlymarker'}})
                await dispatcher.feed_update(bot, update)
                messages = [call.args[1].text for call in bot.session.make_request.call_args_list
                            if isinstance(call.args[1], SendMessage)]
                output = '\n'.join(messages)
                assert 'Страница: 2' in output and 'https://example.test/rules.pdf' in output
                assert 'технического сбоя' not in output
            finally:
                await bot.session.close()
        asyncio.run(exercise())
    finally:
        reader.close()
        writer.close()


def test_upload_confirmation_failure_preserves_successful_import(tmp_path, caplog):
    from pathlib import Path
    from documents_bot.core.storage import PersistentStore
    from documents_bot.core.upload import ImportService

    async def exercise():
        root = tmp_path / 'documents'
        root.mkdir()
        index = tmp_path / 'index.sqlite3'
        store = PersistentStore(index, root)
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        dispatcher = create_dispatcher(service, admin_ids={123}, upload_service=ImportService(root, index))
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(side_effect=RuntimeError('delivery failed'))
        payload = (Path(__file__).parent / 'fixtures' / 'sample.docx').read_bytes()

        async def download(document, destination):
            destination.write(payload)

        bot.download = download
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'message_id': 1,
                'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'},
                'document': {'file_id': 'abc', 'file_unique_id': 'xyz',
                             'file_name': 'student.docx', 'file_size': len(payload)},
                'caption': 'https://example.org/student.docx'}})
            await dispatcher.feed_update(bot, update)
            assert bot.session.make_request.await_count == 1
            found = service.search('internshipmarker')
            assert found and found[0].id == 'student.docx'
            assert found[0].download_url == 'https://example.org/student.docx'
            assert (root / 'student.docx').exists()
            assert any(getattr(record, 'service_event', None) == 'import_confirmation'
                       and getattr(record, 'service_result', None) == 'failed' for record in caplog.records)
        finally:
            await bot.session.close()
            store.close()

    asyncio.run(exercise())
