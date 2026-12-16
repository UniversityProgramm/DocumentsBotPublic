import asyncio
import json
from unittest.mock import AsyncMock, Mock

from aiogram import Bot
from aiogram.types import Update
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.importer import load_documents
from documents_bot.core.search import SearchService
from documents_bot.telegram.handlers import create_dispatcher


def test_mixed_index_sources_and_rag_through_telegram(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 20 250 Td (Internshipmarker pdf evidence.) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    with (tmp_path / 'a.pdf').open('wb') as out:
        writer.write(out)
    document = Document()
    document.add_paragraph('Internshipmarker word evidence.')
    document.save(tmp_path / 'b.docx')
    (tmp_path / 'metadata.json').write_text(json.dumps({
        'a.pdf': {'title': 'PDF source', 'download_url': 'https://example.org/a.pdf'},
        'b.docx': {'title': 'Word source', 'download_url': 'https://example.org/b.docx'},
    }), encoding='utf-8')
    service = SearchService(load_documents(tmp_path))
    service.search = Mock(wraps=service.search)
    service.retrieve = Mock(wraps=service.retrieve)
    calls = []
    query = 'Internshipmarker?'
    unknown = 'Где хранится окаменелость?'

    class Model:
        failed = False

        def create_chat_completion(self, *, messages, **kwargs):
            if self.failed:
                raise RuntimeError('Model unavailable')
            payload = json.loads(messages[1]['content'])
            calls.append(kwargs['response_format'])
            if 'summary' in json.dumps(kwargs['response_format']):
                result = {'summary': [payload['sentences'][0]['id']]}
            else:
                result = {'evidence': [s['id'] for s in payload['sources']]}
            return {'choices': [{'message': {'content': json.dumps(result)}}]}

    async def exercise():
        model = Model()
        answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
        dp = create_dispatcher(service, answerer=answerer)
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        user = {'id': 42, 'is_bot': False, 'first_name': 'Test'}
        chat = {'id': 42, 'type': 'private'}

        async def select_mode(i, mode):
            await dp.feed_update(bot, Update.model_validate({
                'update_id': i,
                'callback_query': {'id': str(i), 'chat_instance': 'x', 'from': user,
                                   'data': 'mode:' + mode,
                                   'message': {'message_id': i, 'date': 1700000000, 'chat': chat}},
            }))

        async def question(i, text=query):
            bot.session.make_request.reset_mock()
            await dp.feed_update(bot, Update.model_validate({
                'update_id': i,
                'message': {'message_id': i, 'date': 1700000000, 'chat': chat, 'from': user, 'text': text},
            }))
            return '\n'.join(call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].__class__.__name__ == 'SendMessage'
                             and 'Ищу' not in call.args[1].text)

        try:
            sources = await question(1)
            service.search.assert_called_once_with(query)
            service.retrieve.assert_not_called()
            assert 'Уточните тему' in await question(2, unknown)
            service.search.assert_called_with(unknown)
            assert not calls

            await select_mode(3, 'rag')
            rag = await question(4)
            service.retrieve.assert_called_once_with(query)
            assert 'Уточните тему' in await question(5, unknown)
            service.retrieve.assert_called_with(unknown)
            assert len(calls) == 1 and 'summary' not in json.dumps(calls[0])

            await select_mode(6, 'rag_summary')
            summary = await question(7)
            service.retrieve.assert_called_with(query)
            assert 'Уточните тему' in await question(8, unknown)
            service.retrieve.assert_called_with(unknown)
            assert service.search.call_count == 2
            assert len(calls) == 3 and 'summary' not in json.dumps(calls[1]) and 'summary' in json.dumps(calls[2])
            assert summary.index('Краткий ответ') < summary.index('Выдержки из документов')

            model.failed = True
            summary_failure = await question(9)
            await select_mode(10, 'rag')
            rag_failure = await question(11)
            for output in (rag_failure, summary_failure):
                assert 'Показаны результаты поиска.' in output
            for output in (sources, rag, summary, rag_failure, summary_failure):
                assert 'https://example.org/a.pdf' in output
                assert 'https://example.org/b.docx' in output
                assert 'Страница: 2' in output
                assert output.count('Страница:') == 1
                assert 'internshipmarker' in output.lower()
                assert 'PDF source' in output and 'Word source' in output
        finally:
            await dp.emit_shutdown()
            await bot.session.close()
            service.connection.close()
    asyncio.run(exercise())
