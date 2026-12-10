import asyncio
import json
from unittest.mock import AsyncMock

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
    calls = []

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            payload = json.loads(messages[1]['content'])
            calls.append(kwargs['response_format'])
            if 'summary' in json.dumps(kwargs['response_format']):
                result = {'summary': [payload['sentences'][0]['id']]}
            else:
                result = {'evidence': [s['id'] for s in payload['sources']]}
            return {'choices': [{'message': {'content': json.dumps(result)}}]}

    async def exercise():
        dp = create_dispatcher(service, answerer=RAGAnswerer('unused', model_factory=lambda **kwargs: Model(), include_summary=True))
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        bot.session.make_request = AsyncMock(return_value=True)
        user = {'id': 42, 'is_bot': False, 'first_name': 'Test'}
        chat = {'id': 42, 'type': 'private'}
        async def question(i):
            bot.session.make_request.reset_mock()
            await dp.feed_update(bot, Update.model_validate({'update_id': i, 'message': {'message_id': i, 'date': 1700000000, 'chat': chat, 'from': user, 'text': 'internshipmarker'}}))
            return '\n'.join(call.args[1].text for call in bot.session.make_request.call_args_list
                             if call.args[1].__class__.__name__ == 'SendMessage'
                             and 'Ищу' not in call.args[1].text)
        try:
            sources = await question(1)
            assert not calls
            await dp.feed_update(bot, Update.model_validate({'update_id': 2, 'callback_query': {'id': '2', 'chat_instance': 'x', 'from': user, 'data': 'mode:rag', 'message': {'message_id': 2, 'date': 1700000000, 'chat': chat}}}))
            rag = await question(3)
            assert len(calls) == 1 and 'summary' not in json.dumps(calls[0])
            await dp.feed_update(bot, Update.model_validate({'update_id': 4, 'callback_query': {'id': '4', 'chat_instance': 'x', 'from': user, 'data': 'mode:rag_summary', 'message': {'message_id': 4, 'date': 1700000000, 'chat': chat}}}))
            summary = await question(5)
            assert len(calls) == 3 and 'summary' not in json.dumps(calls[1]) and 'summary' in json.dumps(calls[2])
            assert summary.index('Краткий ответ') < summary.index('Выдержки из документов')
            for output in (sources, rag, summary):
                assert 'https://example.org/a.pdf' in output
                assert 'https://example.org/b.docx' in output
                assert 'Страница: 2' in output
                assert output.count('Страница:') == 1
                assert 'internshipmarker' in output.lower()
                assert 'PDF source' in output and 'Word source' in output
        finally:
            await bot.session.close()
            service.connection.close()
    asyncio.run(exercise())
