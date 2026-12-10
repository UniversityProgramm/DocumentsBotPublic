"""Revision and education-scope regressions through the persistent search index."""

import asyncio
import html
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Update
from docx import Document as WordDocument
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore
from documents_bot.telegram.handlers import create_dispatcher

ROOT = Path(__file__).resolve().parents[1]
OLD_URL = 'https://example.org/014-2022.docx'
SPO_URL = 'https://example.org/college.docx'
FIRST_URL = 'https://example.org/006-2021.pdf'
SECOND_URL = 'https://example.org/014-2025.pdf'


def make_word(path, text):
    doc = WordDocument()
    doc.add_paragraph(text)
    doc.save(path)


def make_pdf(path, page_with_marker):
    writer = PdfWriter()
    for number in range(1, page_with_marker + 1):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                                 NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        content = DecodedStreamObject()
        marker = f'sharedrevisionmarker {path.stem}' if number == page_with_marker else 'otherpage'
        content.set_data(f'BT /F1 12 Tf 20 250 Td ({marker}) Tj ET'.encode('ascii'))
        page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as out:
        writer.write(out)


@pytest.fixture(scope='module')
def mixed(tmp_path_factory):
    root = tmp_path_factory.mktemp('revision_scope')
    docs = root / 'documents'
    shutil.copytree(ROOT / 'documents', docs)
    make_word(docs / 'old.docx', 'СТО 014–2022\nsharedrevisionmarker старое положение.')
    make_word(docs / 'college.docx', 'ФГБОУ ВО. Практика студентов СПО. uniquecollegemarker')
    make_word(docs / 'reference.docx', 'Методическая записка с упоминанием СТО 006–2025. uniquereferencemarker')
    make_word(docs / 'identified.docx', 'СТО 013–2024\nuniqueidentificationmarker')
    metadata_path = docs / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    metadata.update({
        'old.docx': {'title': 'СТО 014–2022', 'download_url': OLD_URL},
        'college.docx': {'title': 'ФГБОУ ВО. Практика студентов СПО', 'download_url': SPO_URL},
        'reference.docx': {'title': 'Методическая записка', 'download_url': 'https://example.org/reference.docx'},
        'identified.docx': {'title': 'Учебное положение', 'download_url': 'https://example.org/identified.docx'},
    })
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(root / 'index.sqlite', docs)
    report = store.sync()
    assert not report.failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    yield service, store
    store.close()


@pytest.fixture(scope='module')
def compared(tmp_path_factory):
    root = tmp_path_factory.mktemp('revision_comparison')
    docs = root / 'documents'
    docs.mkdir()
    make_pdf(docs / 'first.pdf', 2)
    make_pdf(docs / 'second.pdf', 3)
    make_pdf(docs / 'old.pdf', 1)
    metadata = {
        'first.pdf': {'title': 'СТО 006–2021', 'download_url': FIRST_URL},
        'second.pdf': {'title': 'СТО 014–2025', 'download_url': SECOND_URL},
        'old.pdf': {'title': 'СТО 014–2022', 'download_url': OLD_URL},
    }
    (docs / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(root / 'index.sqlite', docs)
    assert not store.sync().failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    yield service
    store.close()


@pytest.mark.parametrize('number', [
    'СТО 006-2022', 'СТО 006‑2022', 'СТО 006–2022', 'СТО 006—2022',
    'СТО № 006–2022', 'СТО № 006 – 2022',
])
@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_explicit_revision_filters_both_modes(mixed, number, method):
    service, _ = mixed
    assert getattr(service, method)(f'{number}: сколько страниц должно быть в курсовой?') == []


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_comparison_does_not_replace_missing_edition(mixed, method):
    service, _ = mixed
    results = getattr(service, method)('СТО 006–2021 или 014–2025: практика')
    assert results
    assert all('СТО 014' in r.title and '2025' in r.title for r in results)
    assert all(r.id != 'old.docx' and r.download_url != OLD_URL for r in results)


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_comparison_keeps_both_requested_pdf_editions(compared, method):
    results = getattr(compared, method)('СТО 006–2021 или 014–2025 sharedrevisionmarker')
    by_id = {r.id: r for r in results}
    assert set(by_id) == {'first.pdf', 'second.pdf'}
    assert (by_id['first.pdf'].page, by_id['first.pdf'].download_url) == (2, FIRST_URL)
    assert (by_id['second.pdf'].page, by_id['second.pdf'].download_url) == (3, SECOND_URL)


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_organization_prefix_is_not_an_education_scope(mixed, method):
    service, _ = mixed
    search = getattr(service, method)
    assert not any(r.id == 'college.docx' for r in search('ВО практика uniquecollegemarker'))
    matches = [r for r in search('СПО практика uniquecollegemarker') if r.id == 'college.docx']
    assert matches and matches[0].page is None and matches[0].download_url == SPO_URL


def test_without_revision_known_revision_and_replaced_edition_still_find_current_standard(mixed):
    service, _ = mixed
    queries = [
        'СТО 006: когда введен в действие?',
        'СТО 006–2025: когда введен в действие?',
        'Взамен какого стандарта введен СТО 006–2025?',
    ]
    for query in queries:
        results = service.retrieve(query)
        assert results and all('СТО 006' in r.title and '2025' in r.title for r in results)
        assert any(r.page is not None and r.download_url for r in results)


class SelectAll:
    def __init__(self):
        self.inputs = []

    def create_chat_completion(self, *, messages, **kwargs):
        sources = json.loads(messages[1]['content'])['sources']
        self.inputs.append(sources)
        return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in sources[:3]]})}}]}


async def dispatch(service, mode, question, model):
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model)
    dispatcher = create_dispatcher(service, answerer=answerer, default_mode=mode)
    bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
    bot.session.make_request = AsyncMock(return_value=True)
    try:
        update = Update.model_validate({
            'update_id': 1,
            'message': {'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'},
                        'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'text': question},
        })
        await dispatcher.feed_update(bot, update)
        return '\n'.join(html.unescape(call.args[1].text) for call in bot.session.make_request.call_args_list
                         if isinstance(call.args[1], SendMessage) and call.args[1].text != 'Ищу ответ в документах…')
    finally:
        await bot.session.close()


@pytest.mark.parametrize('mode', ['sources', 'rag'])
def test_missing_edition_never_leaks_into_telegram(mixed, mode):
    service, store = mixed
    current_url = next(doc.download_url for doc in store.documents().values() if 'СТО 006' in doc.title)
    model = SelectAll()
    text = asyncio.run(dispatch(service, mode, 'СТО № 006‑2022: когда введен в действие?', model))
    assert current_url not in text and '2025' not in text
    assert all('2025' not in p['title'] for sources in model.inputs for p in sources)


def test_known_edition_keeps_page_and_url_in_telegram(mixed):
    service, store = mixed
    current_url = next(doc.download_url for doc in store.documents().values() if 'СТО 006' in doc.title)
    text = asyncio.run(dispatch(service, 'sources', 'СТО 006–2025: когда введен в действие?', SelectAll()))
    assert current_url in text and 'Страница:' in text


def test_model_input_comparison_contains_only_requested_editions(compared):
    model = SelectAll()
    question = 'СТО 006–2021 или 014–2025 sharedrevisionmarker'
    result = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, compared.retrieve(question))
    assert result is not None and model.inputs
    assert {p['title'] for p in model.inputs[0]} == {'СТО 006–2021', 'СТО 014–2025'}


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_reference_in_document_body_is_not_document_identity(mixed, method):
    service, _ = mixed
    results = getattr(service, method)('СТО 006–2025 uniquereferencemarker')
    assert all(r.id != 'reference.docx' for r in results)


@pytest.mark.parametrize('method', ['search', 'retrieve'])
def test_docx_can_declare_its_revision_in_identification_line(mixed, method):
    service, _ = mixed
    results = getattr(service, method)('СТО 013–2024 uniqueidentificationmarker')
    assert any(r.id == 'identified.docx' and r.page is None
               and r.download_url == 'https://example.org/identified.docx' for r in results)


def test_ordinary_calendar_year_is_not_a_revision(mixed):
    service, _ = mixed
    results = service.retrieve('СТО 006: когда введен в действие за 2022 год?')
    assert results and all('СТО 006' in r.title and '2025' in r.title for r in results)
