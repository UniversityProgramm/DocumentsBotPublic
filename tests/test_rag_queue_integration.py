import asyncio
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.types import Update
from docx import Document

from documents_bot.ai.queue import RAGQueue
from documents_bot.core.models import SearchResult
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram import handlers
from documents_bot.telegram.uploads import save_uploaded_document


def test_sources_and_upload_work_while_rag_queue_is_full(monkeypatch, tmp_path):
    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        queue = RAGQueue(max_waiting=2, timeout=5)
        monkeypatch.setattr(handlers, 'RAGQueue', lambda: queue)
        model_started = threading.Event()
        release_model = threading.Event()
        root = tmp_path / 'documents'
        root.mkdir()
        index = tmp_path / 'index.sqlite3'
        document = Document()
        document.add_paragraph('добавленная информация о практике')
        content = io.BytesIO()
        document.save(content)

        class Service:
            def search(self, query):
                return [SearchResult('rules.pdf', 'Правила', 'практика', 2, 'https://example.org/rules.pdf')]

            retrieve = search

        class Answerer:
            def answer(self, question, results):
                model_started.set()
                assert release_model.wait(5)
                return 'Ответ по документу'

        def upload(filename, content, url):
            def sync():
                store = PersistentStore(index, root)
                try:
                    return store.sync()
                finally:
                    store.close()
            return save_uploaded_document(root, filename, content, url, sync)

        dispatcher = handlers.create_dispatcher(Service(), answerer=Answerer(), upload_service=upload,
                                                admin_ids={100}, default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)

        async def download(document, destination):
            destination.write(content.getvalue())

        bot.download = download

        async def message(number, user, **payload):
            update = Update.model_validate({'update_id': number, 'message': {
                'message_id': number, 'date': 1700000000,
                'chat': {'id': user, 'type': 'private'},
                'from': {'id': user, 'is_bot': False, 'first_name': 'Test'}, **payload}})
            await dispatcher.feed_update(bot, update)

        async def fill_queue():
            while len(queue._tasks) < 3:
                await asyncio.sleep(0)

        tasks = []
        try:
            first = asyncio.create_task(message(1, 1, text='практика'))
            tasks.append(first)
            assert await asyncio.to_thread(model_started.wait, 2)
            tasks.extend(asyncio.create_task(message(i, i, text='практика')) for i in (2, 3))
            await asyncio.wait_for(fill_queue(), 2)

            callback = Update.model_validate({'update_id': 4, 'callback_query': {
                'id': '4', 'chat_instance': 'x', 'from': {'id': 100, 'is_bot': False, 'first_name': 'Test'},
                'data': 'mode:sources', 'message': {'message_id': 4, 'date': 1700000000,
                'chat': {'id': 100, 'type': 'private'}}}})
            await dispatcher.feed_update(bot, callback)
            await asyncio.wait_for(asyncio.gather(
                message(5, 100, text='практика'),
                message(6, 100, document={'file_id': 'a', 'file_unique_id': 'b',
                                          'file_name': 'file.docx', 'file_size': len(content.getvalue())},
                        caption='https://example.org/file.docx'),
                message(7, 7, text='практика'),
            ), 2)

            texts = [getattr(call.args[1], 'text', '') or ''
                     for call in bot.session.make_request.call_args_list]
            assert any('Правила' in text and 'Страница: 2' in text for text in texts)
            assert any('добавлен' in text.lower() for text in texts)
            assert any('модель занята' in text.lower() and 'Правила' in text for text in texts)
            assert (root / 'file.docx').read_bytes() == content.getvalue()
            store = PersistentStore(index, root)
            try:
                assert 'добавленная информация' in store.documents()['file.docx'].chunks[0].text
                assert store.documents()['file.docx'].download_url == 'https://example.org/file.docx'
            finally:
                store.close()
        finally:
            release_model.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await dispatcher.emit_shutdown()
            await bot.session.close()

    asyncio.run(exercise())
