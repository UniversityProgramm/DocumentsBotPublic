import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.core.storage import PersistentStore


def make_docx(path, text):
    doc = Document()
    doc.add_paragraph(text)
    doc.save(path)


def make_pdf(path, text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(f'BT /F1 12 Tf 20 250 Td ({text}) Tj ET'.encode('ascii'))
    page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as out:
        writer.write(out)


def make_pdf_pages(path, pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        if text:
            font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
            page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
            content = DecodedStreamObject()
            content.set_data(f'BT /F1 12 Tf 20 250 Td ({text}) Tj ET'.encode('ascii'))
            page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as out:
        writer.write(out)


def find(store, query):
    return store.connection.execute('SELECT document_id, page, original FROM chunks WHERE chunks MATCH ?', (query,)).fetchall()


def test_pdf_empty_page_warning_survives_unchanged_and_metadata_only_sync(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf_pages(docs / 'rules.pdf', ['firstmarker', ''])
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        report = store.sync()
        assert report.imported == ['rules.pdf'] and not report.failed
        warning = report.pdf_warnings['rules.pdf']
        assert (warning.total_pages, warning.text_page_count, warning.empty_pages) == (2, 1, (2,))
        assert warning.previous_text_page_count is None and warning.lost_text_pages == ()
        assert find(store, 'firstmarker')[0][1] == 1
        with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('reparsed')):
            again = store.sync()
            assert again.unchanged == ['rules.pdf']
            assert again.pdf_warnings['rules.pdf'] == warning
            (docs / 'metadata.json').write_text(json.dumps({'rules.pdf': {'title': 'Updated',
                'download_url': 'https://example.org/rules.pdf'}}), encoding='utf-8')
            changed = store.sync()
        assert changed.updated == ['rules.pdf'] and not changed.failed
        assert changed.pdf_warnings['rules.pdf'] == warning
        assert store.documents()['rules.pdf'].download_url == 'https://example.org/rules.pdf'
        assert find(store, 'firstmarker')[0][1] == 1
        reopened = PersistentStore(tmp_path / 'index.sqlite', docs)
        try:
            with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('reparsed')):
                assert reopened.sync().pdf_warnings['rules.pdf'] == warning
        finally:
            reopened.close()
    finally:
        store.close()


def test_pdf_partial_loss_warning_compares_with_prior_version_and_recovers(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'rules.pdf'
    make_pdf_pages(path, ['firstmarker', 'secondmarker', ''])
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        initial = store.sync()
        assert initial.pdf_warnings['rules.pdf'].empty_pages == (3,)
        make_pdf_pages(path, ['firstmarker', '', ''])
        report = store.sync()
        assert report.updated == ['rules.pdf'] and not report.failed
        warning = report.pdf_warnings['rules.pdf']
        assert (warning.total_pages, warning.text_page_count, warning.empty_pages) == (3, 1, (2, 3))
        assert warning.previous_text_page_count == 2 and warning.lost_text_pages == (2,)
        assert not find(store, 'secondmarker')
        assert store.sync().pdf_warnings['rules.pdf'] == warning
        make_pdf_pages(path, ['firstmarker', 'restoredmarker', ''])
        restored = store.sync()
        warning = restored.pdf_warnings['rules.pdf']
        assert restored.updated == ['rules.pdf'] and not restored.failed
        assert (warning.previous_text_page_count, warning.text_page_count) == (1, 2)
        assert warning.empty_pages == (3,) and warning.lost_text_pages == ()
        assert find(store, 'restoredmarker')[0][1] == 2
    finally:
        store.close()


def test_pdf_failed_transaction_preserves_prior_coverage_text_and_metadata(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'rules.pdf'
    make_pdf_pages(path, ['firstmarker', 'secondmarker'])
    metadata = docs / 'metadata.json'
    metadata.write_text(json.dumps({'rules.pdf': {'title': 'Before'}}), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert store.sync().imported == ['rules.pdf']
        make_pdf_pages(path, ['firstmarker', ''])
        metadata.write_text(json.dumps({'rules.pdf': {'title': 'After'}}), encoding='utf-8')
        store.connection.execute("CREATE TRIGGER fail_version BEFORE INSERT ON extraction_versions BEGIN SELECT RAISE(ABORT, 'fail'); END")
        store.connection.commit()
        failed = store.sync()
        assert failed.failed == ['rules.pdf'] and not failed.updated
        assert 'rules.pdf' not in failed.pdf_warnings
        assert find(store, 'secondmarker')[0][1] == 2
        assert store.documents()['rules.pdf'].title == 'Before'
        store.connection.execute('DROP TRIGGER fail_version')
        store.connection.commit()
        updated = store.sync()
        assert updated.updated == ['rules.pdf'] and not updated.failed
        assert updated.pdf_warnings['rules.pdf'].lost_text_pages == (2,)
        assert store.documents()['rules.pdf'].title == 'After'
        assert not find(store, 'secondmarker')
    finally:
        store.close()


def test_pdf_shorter_replacement_warns_about_removed_text_page(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'rules.pdf'
    make_pdf_pages(path, ['firstmarker', 'secondmarker'])
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert store.sync().imported == ['rules.pdf']
        make_pdf_pages(path, ['firstmarker'])
        report = store.sync()
        warning = report.pdf_warnings['rules.pdf']
        assert report.updated == ['rules.pdf'] and not report.failed
        assert (warning.total_pages, warning.text_page_count, warning.empty_pages) == (1, 1, ())
        assert (warning.previous_text_page_count, warning.lost_text_pages) == (2, (2,))
        assert not find(store, 'secondmarker')
    finally:
        store.close()


def test_legacy_pdf_coverage_migration_preserves_data_on_failure_and_skips_docx(tmp_path):
    from documents_bot.core import storage

    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf_pages(docs / 'rules.pdf', ['pdfmarker', ''])
    make_docx(docs / 'word.docx', 'wordmarker')
    index = tmp_path / 'index.sqlite'
    store = PersistentStore(index, docs)
    store.sync()
    store.connection.execute('DROP TABLE IF EXISTS pdf_coverage')
    store.connection.commit()
    store.close()
    store = PersistentStore(index, docs)
    try:
        with patch('documents_bot.core.storage.load_document', side_effect=OSError('read failed')):
            failed = store.sync()
        assert failed.failed == ['rules.pdf'] and failed.unchanged == ['word.docx']
        assert find(store, 'pdfmarker')[0][1] == 1
        assert find(store, 'wordmarker')[0][1] is None
        original = storage.load_document
        calls = []

        def capture(path, *args, **kwargs):
            calls.append(path.name)
            return original(path, *args, **kwargs)

        with patch('documents_bot.core.storage.load_document', side_effect=capture):
            migrated = store.sync()
            again = store.sync()
        assert calls == ['rules.pdf']
        assert migrated.updated == ['rules.pdf'] and migrated.unchanged == ['word.docx']
        assert migrated.pdf_warnings['rules.pdf'].empty_pages == (2,)
        assert set(again.unchanged) == {'rules.pdf', 'word.docx'}
    finally:
        store.close()


def test_persistent_index_is_incremental_and_visible_to_another_connection(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf(docs / 'rules.pdf', 'commonword pdfmarker')
    make_docx(docs / 'word.docx', 'commonword wordmarker')
    db = tmp_path / 'index.sqlite'
    writer = PersistentStore(db, docs)
    report = writer.sync()
    assert set(report.imported) == {'rules.pdf', 'word.docx'}
    reader = PersistentStore(db, docs)
    assert {x[0] for x in find(reader, 'commonword')} == {'rules.pdf', 'word.docx'}
    assert find(reader, 'pdfmarker')[0][1] == 1
    assert find(reader, 'wordmarker')[0][1] is None
    with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('unchanged file parsed')):
        report = writer.sync()
    assert set(report.unchanged) == {'rules.pdf', 'word.docx'}
    make_docx(docs / 'word.docx', 'newtext')
    assert writer.sync().updated == ['word.docx']
    assert not find(reader, 'wordmarker')
    assert find(reader, 'newtext')[0][0] == 'word.docx'
    writer.close()
    reader.close()


def test_failed_change_preserves_old_text_and_metadata_then_recovers(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'word.docx'
    make_docx(path, 'oldcontent')
    metadata = docs / 'metadata.json'
    metadata.write_text(json.dumps({'word.docx': {'title': 'Before', 'download_url': 'https://old.example'}}, ensure_ascii=False))
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    path.write_bytes(b'broken docx')
    metadata.write_text(json.dumps({'word.docx': {'title': 'After', 'download_url': 'https://new.example'}}, ensure_ascii=False))
    assert store.sync().failed == ['word.docx']
    assert find(store, 'oldcontent')
    assert store.documents()['word.docx'].title == 'Before'
    assert store.documents()['word.docx'].download_url == 'https://old.example'
    make_docx(path, 'newcontent')
    assert store.sync().updated == ['word.docx']
    assert not find(store, 'oldcontent')
    assert find(store, 'newcontent')
    assert store.documents()['word.docx'].title == 'After'
    store.close()


def test_metadata_only_and_deleted_document(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'word.docx'
    make_docx(path, 'content')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    (docs / 'metadata.json').write_text(json.dumps({'word.docx': {'title': 'Зачетная книжка', 'aliases': ['зачетка'], 'download_url': 'https://example.org'}}), encoding='utf-8')
    with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('metadata-only change reparsed document')):
        assert store.sync().updated == ['word.docx']
    assert find(store, 'зачетка')[0][0] == 'word.docx'
    assert store.documents()['word.docx'].title == 'Зачетная книжка'
    assert store.documents()['word.docx'].download_url == 'https://example.org'
    path.unlink()
    assert store.sync().deleted == ['word.docx']
    assert not store.documents()
    assert not find(store, 'content')
    store.close()


def test_cli_updates_database_visible_to_existing_connection(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    db = tmp_path / 'index.sqlite'
    reader = PersistentStore(db, docs)
    make_docx(docs / 'new.docx', 'climarker')
    result = subprocess.run([os.sys.executable, '-m', 'documents_bot.import_documents'], capture_output=True, text=True, env={**os.environ, 'DOCUMENTS_PATH': str(docs), 'INDEX_PATH': str(db)})
    assert result.returncode == 0, result.stderr
    assert find(reader, 'climarker')[0][0] == 'new.docx'
    reader.close()


def test_concurrent_import_cannot_replace_newer_index_with_older_version(tmp_path, monkeypatch):
    import threading
    from docx import Document as WordDocument
    from documents_bot.core import storage

    root = tmp_path / 'docs'
    root.mkdir()
    path = root / 'document.docx'
    index = tmp_path / 'index.sqlite3'
    def write(text):
        document = WordDocument()
        document.add_paragraph(text)
        document.save(path)
    write('initialversion')
    first = storage.PersistentStore(index, root)
    second = storage.PersistentStore(index, root)
    first.sync()
    write('oldversion')
    ready = threading.Event()
    release = threading.Event()
    original_load = storage.load_document

    def controlled_load(file_path, *args, **kwargs):
        if threading.current_thread().name == 'old-sync':
            assert kwargs.get('source') is not None
            ready.set()
            if not release.wait(timeout=10):
                raise TimeoutError('snapshot was not released')
        return original_load(file_path, *args, **kwargs)

    monkeypatch.setattr(storage, 'load_document', controlled_load)
    errors = []
    reports = []

    def run(store):
        try:
            reports.append(store.sync())
        except Exception as exc:
            errors.append(exc)

    older = threading.Thread(name='old-sync', target=run, args=(first,))
    newer = threading.Thread(name='new-sync', target=run, args=(second,))
    try:
        older.start()
        assert ready.wait(timeout=10)
        write('newversion')
        newer.start()
        release.set()
        older.join(timeout=10)
        newer.join(timeout=10)
        assert not older.is_alive() and not newer.is_alive()
        assert not errors and all(not report.failed for report in reports)
        assert first.documents()['document.docx'].chunks[0].text == 'newversion'
    finally:
        release.set()
        older.join(timeout=10)
        if newer.ident is not None:
            newer.join(timeout=10)
        first.close()
        second.close()


def test_inaccessible_directory_does_not_delete_indexed_documents(tmp_path, monkeypatch):
    import os
    import pytest
    from docx import Document as WordDocument
    from documents_bot.core.storage import PersistentStore
    root = tmp_path / 'docs'
    restricted = root / 'restricted'
    restricted.mkdir(parents=True)
    doc = WordDocument()
    doc.add_paragraph('сохранённый документ')
    doc.save(restricted / 'file.docx')
    store = PersistentStore(tmp_path / 'index.sqlite3', root)
    store.sync()
    original = os.scandir
    def failing_scandir(path):
        if Path(path) == restricted:
            raise PermissionError('no access')
        return original(path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, 'scandir', failing_scandir)
            with pytest.raises(PermissionError):
                store.sync()
        assert 'restricted/file.docx' in store.documents()
    finally:
        store.close()


@pytest.mark.parametrize('failure', ['is_file', 'open'])
def test_discovered_document_read_failure_retains_index(tmp_path, monkeypatch, failure):
    from documents_bot.core.search import SearchService

    docs = tmp_path / 'docs'
    docs.mkdir()
    word = docs / 'word.docx'
    make_docx(word, 'persistedwordmarker')
    make_pdf_pages(docs / 'rules.pdf', ['firstpage', 'persistedpdfmarker'])
    urls = {'word.docx': {'download_url': 'https://example.test/word.docx'},
            'rules.pdf': {'download_url': 'https://example.test/rules.pdf'}}
    (docs / 'metadata.json').write_text(json.dumps(urls), encoding='utf-8')
    index = tmp_path / 'index.sqlite'
    writer = PersistentStore(index, docs)
    reader = PersistentStore(index, docs)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    try:
        assert set(writer.sync().imported) == {'word.docx', 'rules.pdf'}
        original_is_file = Path.is_file
        original_open = Path.open
        with monkeypatch.context() as scoped:
            if failure == 'is_file':
                def unavailable_file(path):
                    return False if path == word else original_is_file(path)
                scoped.setattr(Path, 'is_file', unavailable_file)
            else:
                def unavailable_open(path, *args, **kwargs):
                    if path == word:
                        raise FileNotFoundError('temporarily unavailable')
                    return original_open(path, *args, **kwargs)
                scoped.setattr(Path, 'open', unavailable_open)
            report = writer.sync()
        assert report.failed == ['word.docx']
        assert 'word.docx' not in report.deleted + report.updated + report.unchanged
        result = service.search('persistedwordmarker')[0]
        assert result.page is None and result.download_url == urls['word.docx']['download_url']
        result = service.search('persistedpdfmarker')[0]
        assert result.page == 2 and result.download_url == urls['rules.pdf']['download_url']
        assert set(writer.sync().unchanged) == {'word.docx', 'rules.pdf'}
        word.unlink()
        report = writer.sync()
        assert report.deleted == ['word.docx'] and not report.failed
        assert not service.search('persistedwordmarker')
        pdf = service.search('persistedpdfmarker')[0]
        assert pdf.page == 2 and pdf.download_url == urls['rules.pdf']['download_url']
    finally:
        reader.close()
        writer.close()


def test_hash_and_parser_use_one_document_snapshot(tmp_path, monkeypatch):
    from documents_bot.core import storage
    from documents_bot.core.search import SearchService

    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'word.docx'
    make_docx(path, 'initialmarker')
    make_pdf_pages(docs / 'rules.pdf', ['pdfpageone', 'pdfpagetwo'])
    urls = {'word.docx': {'download_url': 'https://example.test/word.docx'},
            'rules.pdf': {'download_url': 'https://example.test/rules.pdf'}}
    (docs / 'metadata.json').write_text(json.dumps(urls), encoding='utf-8')
    index = tmp_path / 'index.sqlite'
    writer = PersistentStore(index, docs)
    reader = PersistentStore(index, docs)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    try:
        assert not writer.sync().failed
        make_docx(path, 'snapshotamarker')
        source_a = path.read_bytes()
        alternate = tmp_path / 'other.docx'
        make_docx(alternate, 'snapshotbmarker')
        source_b = alternate.read_bytes()
        original_load = storage.load_document
        calls = []
        def swap_during_load(file_path, *args, **kwargs):
            if file_path == path:
                assert kwargs.get('source') is not None
                calls.append(file_path)
                path.write_bytes(source_b)
                try:
                    return original_load(file_path, *args, **kwargs)
                finally:
                    path.write_bytes(source_a)
            return original_load(file_path, *args, **kwargs)
        with monkeypatch.context() as scoped:
            scoped.setattr(storage, 'load_document', swap_during_load)
            report = writer.sync()
        assert calls == [path]
        assert report.updated == ['word.docx'] and not report.failed
        digest = writer.connection.execute('SELECT digest FROM documents WHERE id=?', ('word.docx',)).fetchone()[0]
        assert digest == hashlib.sha256(source_a).hexdigest()
        result = service.search('snapshotamarker')[0]
        assert result.page is None and result.download_url == urls['word.docx']['download_url']
        assert not service.search('snapshotbmarker')
        result = service.search('pdfpagetwo')[0]
        assert result.page == 2 and result.download_url == urls['rules.pdf']['download_url']
        assert set(writer.sync().unchanged) == {'word.docx', 'rules.pdf'}
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize('bad_structure', ['{', '{"cells": "text"}', '{"table_index": true}'])
def test_corrupt_docx_chunk_structure_keeps_text_and_sync_repairs_it(tmp_path, bad_structure):
    from docx.oxml import OxmlElement
    from documents_bot.core.search import SearchService

    docs = tmp_path / 'docs'
    docs.mkdir()
    document = Document()
    table = document.add_table(rows=3, cols=2)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for row, values in zip(table.rows, [('Название', 'Количество'), ('brokenrowmarker', '12'), ('validrowmarker', '45')]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    document.save(docs / 'word.docx')
    make_pdf_pages(docs / 'rules.pdf', ['firstpage', 'onlypdfmarker'])
    urls = {'word.docx': {'download_url': 'https://example.test/word.docx'},
            'rules.pdf': {'download_url': 'https://example.test/rules.pdf'}}
    (docs / 'metadata.json').write_text(json.dumps(urls), encoding='utf-8')
    writer = PersistentStore(tmp_path / 'index.sqlite', docs)
    reader = PersistentStore(tmp_path / 'index.sqlite', docs)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    try:
        assert set(writer.sync().imported) == {'word.docx', 'rules.pdf'}
        target = next(row[0] for row in writer.connection.execute(
            "SELECT rowid, original FROM chunks WHERE document_id = 'word.docx'") if 'brokenrowmarker' in row[1])
        writer.connection.execute('UPDATE chunk_structure SET data=? WHERE chunk_rowid=?', (bad_structure, target))
        writer.connection.commit()
        for search in (service.search, service.retrieve):
            pdf = next(result for result in search('onlypdfmarker') if result.id == 'rules.pdf')
            assert pdf.page == 2 and pdf.download_url == urls['rules.pdf']['download_url']
            broken = next(result for result in search('brokenrowmarker') if result.id == 'word.docx')
            assert broken.page is None and broken.download_url == urls['word.docx']['download_url']
            assert 'brokenrowmarker' in broken.fragment
            assert not broken.table_cells and not broken.table_headers and broken.table_snapshot is None
            valid = next(result for result in search('validrowmarker') if result.id == 'word.docx')
            assert valid.table_cells == ('validrowmarker', '45') and valid.table_headers
            assert valid.table_snapshot is None
        assert reader.documents()['word.docx'].table_snapshots is None
        with patch('documents_bot.core.storage.load_document', side_effect=OSError('temporary parse failure')):
            failed = writer.sync()
        assert failed.failed == ['word.docx'] and 'word.docx' not in failed.updated + failed.unchanged
        assert 'rules.pdf' in failed.unchanged
        assert service.search('brokenrowmarker')[0].download_url == urls['word.docx']['download_url']
        recovered = writer.sync()
        assert recovered.updated == ['word.docx'] and not recovered.failed
        assert 'rules.pdf' in recovered.unchanged
        fixed = next(result for result in service.retrieve('brokenrowmarker') if result.id == 'word.docx')
        assert fixed.table_cells == ('brokenrowmarker', '12') and fixed.table_headers
        assert fixed.table_snapshot is not None
        assert set(writer.sync().unchanged) == {'word.docx', 'rules.pdf'}
    finally:
        reader.close()
        writer.close()


def test_pdf_changed_nonempty_page_warns_and_survives_reload(tmp_path):
    from documents_bot.core.search import SearchService

    docs = tmp_path / 'docs'
    docs.mkdir()
    pdf = docs / 'rules.pdf'
    make_pdf_pages(pdf, ['firstpage', 'originalmarker alpha beta', ''])
    make_docx(docs / 'word.docx', 'onlywordmarker')
    metadata = {'rules.pdf': {'download_url': 'https://example.test/rules.pdf'},
                'word.docx': {'download_url': 'https://example.test/word.docx'}}
    (docs / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    index = tmp_path / 'index.sqlite'
    writer = PersistentStore(index, docs)
    reader = PersistentStore(index, docs)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    try:
        assert set(writer.sync().imported) == {'word.docx', 'rules.pdf'}
        make_pdf_pages(pdf, ['firstpage', 'originalmarker, alpha! beta.', ''])
        formatting_only = writer.sync()
        assert formatting_only.updated == ['rules.pdf'] and not formatting_only.failed
        assert formatting_only.pdf_warnings['rules.pdf'].changed_text_pages == ()
        make_pdf_pages(pdf, ['firstpage', 'replacementmarker gamma delta', ''])
        changed = writer.sync()
        assert changed.updated == ['rules.pdf'] and not changed.failed
        warning = changed.pdf_warnings['rules.pdf']
        assert warning.changed_text_pages == (2,)
        assert warning.empty_pages == (3,) and warning.lost_text_pages == ()
        assert not service.search('originalmarker')
        result = service.search('replacementmarker')[0]
        assert result.page == 2 and result.download_url == metadata['rules.pdf']['download_url']
        result = service.search('onlywordmarker')[0]
        assert result.page is None and result.download_url == metadata['word.docx']['download_url']
        reader.close()
        reader = PersistentStore(index, docs)
        with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('unexpected parse')):
            again = reader.sync()
        assert set(again.unchanged) == {'rules.pdf', 'word.docx'}
        assert again.pdf_warnings['rules.pdf'] == warning
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize('bad_value', ['{', '"broken"', '[true]', '[4]'])
def test_pdf_corrupt_coverage_is_reextracted_once_and_failed_parse_is_atomic(tmp_path, bad_value):
    from documents_bot.core import storage
    from documents_bot.core.search import SearchService

    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf_pages(docs / 'rules.pdf', ['firstpage', 'pdfonlymarker', ''])
    make_docx(docs / 'word.docx', 'wordonlymarker')
    metadata_path = docs / 'metadata.json'
    metadata = {'rules.pdf': {'title': 'Before', 'download_url': 'https://example.test/old.pdf'},
                'word.docx': {'download_url': 'https://example.test/word.docx'}}
    metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
    index = tmp_path / 'index.sqlite'
    writer = PersistentStore(index, docs)
    reader = PersistentStore(index, docs)
    service = SearchService(connection=reader.connection, documents_provider=reader.documents)
    try:
        assert set(writer.sync().imported) == {'rules.pdf', 'word.docx'}
        writer.connection.execute("UPDATE pdf_coverage SET empty_pages=? WHERE document_id='rules.pdf'", (bad_value,))
        writer.connection.commit()
        metadata['rules.pdf']['download_url'] = 'https://example.test/new.pdf'
        metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
        with patch('documents_bot.core.storage.load_document', side_effect=OSError('unavailable parser')):
            failed = writer.sync()
        assert failed.failed == ['rules.pdf']
        assert 'rules.pdf' not in failed.imported + failed.updated + failed.unchanged + failed.deleted
        assert failed.unchanged == ['word.docx']
        pdf = service.search('pdfonlymarker')[0]
        assert pdf.page == 2 and pdf.download_url == 'https://example.test/old.pdf'
        word = service.search('wordonlymarker')[0]
        assert word.page is None and word.download_url == metadata['word.docx']['download_url']
        assert writer.connection.execute("SELECT empty_pages FROM pdf_coverage WHERE document_id='rules.pdf'").fetchone()[0] == bad_value
        calls = []
        original_load = storage.load_document
        def record(path, *args, **kwargs):
            calls.append(path.name)
            return original_load(path, *args, **kwargs)
        with patch('documents_bot.core.storage.load_document', side_effect=record):
            repaired = writer.sync()
        assert calls == ['rules.pdf']
        assert repaired.updated == ['rules.pdf'] and repaired.unchanged == ['word.docx'] and not repaired.failed
        assert json.loads(writer.connection.execute("SELECT empty_pages FROM pdf_coverage WHERE document_id='rules.pdf'").fetchone()[0]) == [3]
        metadata['rules.pdf']['download_url'] = 'https://example.test/latest.pdf'
        metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
        with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('metadata-only parsed')):
            updated = writer.sync()
        assert updated.updated == ['rules.pdf'] and updated.unchanged == ['word.docx'] and not updated.failed
        assert service.search('pdfonlymarker')[0].download_url == 'https://example.test/latest.pdf'
    finally:
        reader.close()
        writer.close()


def test_pdf_coverage_schema_migrates_existing_database(tmp_path):
    import sqlite3
    docs = tmp_path / 'docs'
    docs.mkdir()
    make_pdf_pages(docs / 'rules.pdf', ['firstpage', 'pdfonlymarker'])
    index = tmp_path / 'index.sqlite'
    db = sqlite3.connect(index)
    db.execute('CREATE TABLE pdf_coverage (document_id TEXT PRIMARY KEY, total_pages INTEGER NOT NULL, text_pages INTEGER NOT NULL, previous_text_pages INTEGER, empty_pages TEXT NOT NULL, lost_text_pages TEXT NOT NULL)')
    db.commit()
    db.close()
    store = PersistentStore(index, docs)
    try:
        assert store.sync().imported == ['rules.pdf']
        assert 'changed_text_pages' in {row[1] for row in store.connection.execute('PRAGMA table_info(pdf_coverage)')}
    finally:
        store.close()


def test_rebuild_index_from_mixed_corpus_copy_keeps_content_and_metadata(tmp_path):
    import shutil
    from documents_bot.core.search import SearchService
    from documents_bot.telegram.handlers import format_results

    original = tmp_path / 'original'
    original.mkdir()
    make_pdf_pages(original / 'rules.pdf', ['unrelated text', 'sharedrecoverymarker pdfonlymarker'])
    doc = Document()
    doc.add_paragraph('ordinary introduction')
    doc.add_table(rows=1, cols=1).cell(0, 0).text = 'sharedrecoverymarker docxonlymarker'
    doc.save(original / 'notes.docx')
    urls = {'rules.pdf': 'https://example.org/rules.pdf',
            'notes.docx': 'https://example.org/notes.docx'}
    (original / 'metadata.json').write_text(json.dumps({
        name: {'title': title, 'download_url': urls[name]}
        for name, title in [('rules.pdf', 'Regulation'), ('notes.docx', 'Notes')]
    }), encoding='utf-8')

    original_store = PersistentStore(tmp_path / 'original.sqlite3', original)
    try:
        report = original_store.sync()
        assert set(report.imported) == set(urls) and not report.failed
    finally:
        original_store.close()

    backup = tmp_path / 'corpus-copy'
    shutil.copytree(original, backup)
    original.rename(tmp_path / 'offline-original')
    restored_index = tmp_path / 'restored.sqlite3'
    assert not restored_index.exists()
    restored = PersistentStore(restored_index, backup)
    try:
        report = restored.sync()
        assert set(report.imported) == set(urls) and not report.failed
        service = SearchService(connection=restored.connection, documents_provider=restored.documents)
        results = service.search('sharedrecoverymarker')
        assert {result.id for result in results} == set(urls)
        assert {result.id: result.page for result in results} == {'rules.pdf': 2, 'notes.docx': None}
        assert {result.id: result.download_url for result in results} == urls
        assert service.search('pdfonlymarker')[0].id == 'rules.pdf'
        assert service.search('docxonlymarker')[0].id == 'notes.docx'
        output = format_results(results)
        assert output.count('Страница:') == 1 and 'Страница: 2' in output
        assert all(url in output for url in urls.values())
    finally:
        restored.close()
