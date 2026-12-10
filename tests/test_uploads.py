import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from documents_bot.telegram.uploads import UploadError, save_uploaded_document


def test_upload_saves_document_and_metadata_then_indexes(tmp_path):
    def sync():
        assert (tmp_path / 'правила.docx').read_bytes() == b'file content'
        assert json.loads((tmp_path / 'metadata.json').read_text(encoding='utf-8'))['правила.docx']['download_url'] == 'https://university.example/правила.docx'
        return SimpleNamespace(failed=[])

    result = save_uploaded_document(tmp_path, 'правила.docx', b'file content', 'https://university.example/правила.docx', sync)
    assert result == 'правила.docx'


def test_failed_indexing_rolls_back_document_and_metadata(tmp_path):
    before = '{"existing.pdf": {"title": "Already here"}}'
    (tmp_path / 'metadata.json').write_text(before)
    with pytest.raises(UploadError):
        save_uploaded_document(tmp_path, 'bad.pdf', b'bad pdf', 'https://example.org/doc.pdf', lambda: SimpleNamespace(failed=['bad.pdf']))
    assert not (tmp_path / 'bad.pdf').exists()
    assert (tmp_path / 'metadata.json').read_text(encoding='utf-8') == before


@pytest.mark.parametrize('name,url', [('../bad.pdf', None), ('bad.exe', None), ('bad.pdf', 'javascript:alert(1)'), ('bad.pdf', 'not-a-url')])
def test_upload_rejects_unsafe_names_formats_and_links(tmp_path, name, url):
    with pytest.raises(UploadError):
        save_uploaded_document(tmp_path, name, b'content', url, lambda: SimpleNamespace(failed=[]))
    assert list(tmp_path.iterdir()) == []


def test_upload_never_overwrites_existing_file(tmp_path):
    (tmp_path / 'existing.pdf').write_bytes(b'original')
    with pytest.raises(UploadError):
        save_uploaded_document(tmp_path, 'existing.pdf', b'replacement', None, lambda: SimpleNamespace(failed=[]))
    assert (tmp_path / 'existing.pdf').read_bytes() == b'original'



@pytest.mark.parametrize(('existing_form', 'incoming_form'), [('NFC', 'NFD'), ('NFD', 'NFC')])
def test_upload_rejects_canonically_equivalent_name_without_writes(tmp_path, existing_form, incoming_form):
    import unicodedata
    existing_name = unicodedata.normalize(existing_form, 'отчёт.pdf')
    incoming_name = unicodedata.normalize(incoming_form, 'отчёт.pdf')
    assert existing_name != incoming_name
    existing = tmp_path / existing_name
    existing.write_bytes(b'original')
    metadata_path = tmp_path / 'metadata.json'
    metadata_before = json.dumps({existing_name: {'download_url': 'https://example.test/original.pdf'}},
                                 ensure_ascii=False).encode('utf-8')
    metadata_path.write_bytes(metadata_before)
    calls = []
    with pytest.raises(UploadError, match='уже существует'):
        save_uploaded_document(tmp_path, incoming_name, b'replacement', None,
                               lambda: calls.append('sync'))
    assert existing.read_bytes() == b'original'
    assert metadata_path.read_bytes() == metadata_before
    assert len(list(tmp_path.iterdir())) == 2
    assert calls == []



@pytest.mark.parametrize(('metadata_form', 'incoming_form'), [('NFC', 'NFD'), ('NFD', 'NFC'), ('NFC', 'NFC')])
def test_upload_rejects_existing_equivalent_metadata_without_writes(tmp_path, metadata_form, incoming_form):
    import unicodedata
    metadata_name = unicodedata.normalize(metadata_form, 'отчёт.pdf')
    incoming_name = unicodedata.normalize(incoming_form, 'отчёт.pdf')
    metadata_path = tmp_path / 'metadata.json'
    metadata_before = json.dumps({metadata_name: {'download_url': 'https://example.test/original.pdf'}},
                                 ensure_ascii=False).encode('utf-8')
    metadata_path.write_bytes(metadata_before)
    calls = []
    with pytest.raises(UploadError, match='Метаданные.*уже существуют'):
        save_uploaded_document(tmp_path, incoming_name, b'new file', None, lambda: calls.append('sync'))
    assert metadata_path.read_bytes() == metadata_before
    assert list(tmp_path.iterdir()) == [metadata_path]
    assert calls == []


def test_uploaded_docx_becomes_searchable_without_restart(tmp_path):
    from documents_bot.core.search import SearchService
    from documents_bot.core.storage import PersistentStore
    root = tmp_path / 'docs'
    root.mkdir()
    index = tmp_path / 'index.sqlite3'
    reader = PersistentStore(index, root)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    def synchronize():
        writer = PersistentStore(index, root)
        try:
            return writer.sync()
        finally:
            writer.close()
    try:
        assert service.search('internshipmarker') == []
        fixture = Path(__file__).parent / 'fixtures/sample.docx'
        save_uploaded_document(root, 'student.docx', fixture.read_bytes(), 'https://example.org/student.docx', synchronize)
        result = service.search('internshipmarker')[0]
        assert result.id == 'student.docx'
        assert result.page is None
        assert result.download_url == 'https://example.org/student.docx'
        with pytest.raises(UploadError):
            save_uploaded_document(root, 'corrupt.docx', b'bad file', None, synchronize)
        assert service.search('internshipmarker')[0].id == 'student.docx'
    finally:
        reader.close()


def _upload_fixture_pdf(path, marker):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(f'BT /F1 12 Tf 20 250 Td ({marker}) Tj ET'.encode('ascii'))
    page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as stream:
        writer.write(stream)


def _upload_fixture_docx(marker):
    from io import BytesIO
    from docx import Document

    document = Document()
    document.add_paragraph(marker)
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def test_upload_service_targets_new_document_without_cleaning_stale_index(tmp_path, monkeypatch):
    import asyncio
    import sqlite3
    from unittest.mock import AsyncMock
    from documents_bot import __main__ as app
    from documents_bot.core.storage import PersistentStore

    root = tmp_path / 'docs'
    root.mkdir()
    index = tmp_path / 'index.sqlite3'
    _upload_fixture_pdf(root / 'stale.pdf', 'stalepdfmarker')
    _upload_fixture_pdf(root / 'control.pdf', 'controlpdfmarker')
    metadata = {'stale.pdf': {'download_url': 'https://example.test/stale.pdf'},
                'control.pdf': {'download_url': 'https://example.test/control.pdf'}}
    (root / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    monkeypatch.setattr(app, 'load_settings', lambda: {'TELEGRAM_BOT_TOKEN': 'test-token',
        'DOCUMENTS_PATH': str(root), 'INDEX_PATH': str(index), 'GLINER_ENABLED': '0'})
    monkeypatch.setattr('aiogram.Bot', lambda token: SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock()))

    def dispatcher(service, **kwargs):
        async def polling(bot):
            (root / 'stale.pdf').unlink()
            with sqlite3.connect(index) as connection:
                connection.execute("CREATE TRIGGER reject_stale_delete BEFORE DELETE ON documents WHEN OLD.id = 'stale.pdf' BEGIN SELECT RAISE(ABORT, 'stale cleanup'); END")
            assert service.search('uploadwordmarker') == []
            result = kwargs['upload_service']('student.docx', _upload_fixture_docx('uploadwordmarker'), 'https://example.test/student.docx')
            assert result.filename == 'student.docx'
            assert (root / 'student.docx').exists()
            assert json.loads((root / 'metadata.json').read_text(encoding='utf-8'))['student.docx']['download_url'] == 'https://example.test/student.docx'
            found = service.search('uploadwordmarker')
            assert len(found) == 1 and found[0].id == 'student.docx'
            assert found[0].page is None and found[0].download_url == 'https://example.test/student.docx'
            pdf = service.search('controlpdfmarker')[0]
            assert pdf.page == 2 and pdf.download_url == 'https://example.test/control.pdf'
            assert service.search('stalepdfmarker')[0].id == 'stale.pdf'
            with sqlite3.connect(index) as connection:
                connection.execute('DROP TRIGGER reject_stale_delete')
            writer = PersistentStore(index, root)
            try:
                assert writer.sync().deleted == ['stale.pdf']
            finally:
                writer.close()
            assert service.search('stalepdfmarker') == []
            assert len(service.search('uploadwordmarker')) == 1
        return SimpleNamespace(start_polling=polling)

    monkeypatch.setattr(app, 'create_dispatcher', dispatcher)
    asyncio.run(app.main())


def test_upload_service_rolls_back_index_file_and_metadata_on_write_error(tmp_path, monkeypatch):
    import asyncio
    import sqlite3
    from unittest.mock import AsyncMock
    from documents_bot import __main__ as app

    root = tmp_path / 'docs'
    root.mkdir()
    index = tmp_path / 'index.sqlite3'
    _upload_fixture_pdf(root / 'control.pdf', 'controlpdfmarker')
    old_metadata = b'{"control.pdf": {"download_url": "https://example.test/control.pdf"}}\n'
    (root / 'metadata.json').write_bytes(old_metadata)
    monkeypatch.setattr(app, 'load_settings', lambda: {'TELEGRAM_BOT_TOKEN': 'test-token',
        'DOCUMENTS_PATH': str(root), 'INDEX_PATH': str(index), 'GLINER_ENABLED': '0'})
    monkeypatch.setattr('aiogram.Bot', lambda token: SimpleNamespace(session=SimpleNamespace(close=AsyncMock()), set_my_commands=AsyncMock()))

    def dispatcher(service, **kwargs):
        async def polling(bot):
            with sqlite3.connect(index) as connection:
                connection.execute("CREATE TRIGGER reject_upload BEFORE INSERT ON extraction_versions WHEN NEW.document_id = 'student.docx' BEGIN SELECT RAISE(ABORT, 'upload failed'); END")
            payload = _upload_fixture_docx('uploadwordmarker')
            with pytest.raises(UploadError):
                kwargs['upload_service']('student.docx', payload, 'https://example.test/student.docx')
            assert not (root / 'student.docx').exists()
            assert (root / 'metadata.json').read_bytes() == old_metadata
            assert service.search('uploadwordmarker') == []
            with sqlite3.connect(index) as connection:
                for table in ('documents', 'chunks', 'extraction_versions', 'chunk_structure', 'table_snapshots'):
                    column = 'id' if table == 'documents' else 'document_id'
                    assert connection.execute(f'SELECT COUNT(*) FROM {table} WHERE {column} = ?', ('student.docx',)).fetchone()[0] == 0
                connection.execute('DROP TRIGGER reject_upload')
            pdf = service.retrieve('controlpdfmarker')[0]
            assert pdf.page == 2 and pdf.download_url == 'https://example.test/control.pdf'
            kwargs['upload_service']('student.docx', payload, 'https://example.test/student.docx')
            found = service.search('uploadwordmarker')
            assert len(found) == 1 and found[0].page is None
            assert found[0].download_url == 'https://example.test/student.docx'
        return SimpleNamespace(start_polling=polling)

    monkeypatch.setattr(app, 'create_dispatcher', dispatcher)
    asyncio.run(app.main())
