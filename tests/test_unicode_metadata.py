"""Unicode filesystem forms must not disconnect documents from metadata."""

import json
import unicodedata
from pathlib import Path

import pytest
from docx import Document as WordDocument

from documents_bot.core.importer import load_documents, read_metadata, validate_unique_document_paths
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore


@pytest.mark.parametrize(('file_form', 'metadata_form'), [('NFC', 'NFD'), ('NFD', 'NFC')])
def test_metadata_matches_equivalent_path_without_changing_document_id(tmp_path, file_form, metadata_form, monkeypatch):
    root = tmp_path / 'documents'
    root.mkdir()
    name = 'отчёт.docx'
    actual = unicodedata.normalize(file_form, name)
    key = unicodedata.normalize(metadata_form, name)
    assert actual != key
    word = WordDocument()
    word.add_paragraph('уникальный маркер содержимого')
    word.save(root / actual)
    metadata = {key: {'title': 'Правила', 'aliases': ['образец'],
                      'download_url': 'https://example.test/document.docx',
                      'forms': [{'title': 'Форма', 'aliases': ['заявление'], 'page': 1, 'level': 'ВО'}]}}
    (root / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')

    # On a filesystem that normalizes names itself, use its actual spelling.
    actual = next(root.glob('*.docx')).name
    assert read_metadata(root)[actual]['title'] == 'Правила'
    loaded = load_documents(root)
    assert len(loaded) == 1 and loaded[0].id == actual
    assert loaded[0].download_url == 'https://example.test/document.docx'
    assert loaded[0].forms[0].title == 'Форма'

    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        report = store.sync()
        assert report.imported == [actual]
        results = SearchService(connection=store.connection, documents_provider=store.documents).search('маркер')
        assert len(results) == 1 and results[0].id == actual
        assert results[0].page is None and results[0].download_url == metadata[key]['download_url']
        monkeypatch.setattr('documents_bot.core.storage.load_document',
                            lambda *args, **kwargs: pytest.fail('unchanged file reimported'))
        assert store.sync().unchanged == [actual]
        assert set(store.documents()) == {actual}
    finally:
        store.close()


def test_equivalent_metadata_keys_are_rejected_without_overwriting_index(tmp_path):
    root = tmp_path / 'documents'
    root.mkdir()
    name = 'отчёт.docx'
    composed = unicodedata.normalize('NFC', name)
    decomposed = unicodedata.normalize('NFD', name)
    assert composed != decomposed
    word = WordDocument()
    word.add_paragraph('проверяемый документ')
    word.save(root / composed)
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        store.sync()
        before = store.documents()
        metadata = {composed: {'title': 'Первый'}, decomposed: {'title': 'Второй'}}
        (root / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
        with pytest.raises(ValueError, match='Неоднозначные пути'):
            store.sync()
        assert store.documents() == before
    finally:
        store.close()


def test_canonically_equivalent_file_names_are_rejected_before_index_updates(tmp_path):
    root = tmp_path / 'documents'
    first = root / unicodedata.normalize('NFC', 'отчёт.docx')
    second = root / unicodedata.normalize('NFD', 'отчёт.docx')
    assert str(first) != str(second)
    with pytest.raises(ValueError, match='Неоднозначные имена'):
        validate_unique_document_paths(root, [first, second])


def test_failed_import_after_unicode_name_change_keeps_old_index(tmp_path, monkeypatch):
    root = tmp_path / 'documents'
    root.mkdir()
    first = root / unicodedata.normalize('NFC', 'отчёт.docx')
    second = root / unicodedata.normalize('NFD', 'отчёт.docx')
    assert str(first) != str(second)
    word = WordDocument()
    word.add_paragraph('сохранённый документ')
    word.save(first)
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        store.sync()
        old = next(iter(store.documents()))
        first.rename(second)
        actual = next(root.glob('*.docx')).name
        if actual == old:
            pytest.skip('Файловая система не сохраняет разные формы Unicode в имени')
        monkeypatch.setattr('documents_bot.core.storage.load_document',
                            lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('parse error')))
        report = store.sync()
        assert report.failed == [actual]
        assert report.deleted == []
        assert set(store.documents()) == {old}
    finally:
        store.close()


def test_single_document_sync_rejects_equivalent_physical_names(tmp_path):
    root = tmp_path / 'documents'
    root.mkdir()
    name = 'отчёт.docx'
    first = root / unicodedata.normalize('NFC', name)
    second = root / unicodedata.normalize('NFD', name)
    assert str(first) != str(second)
    word = WordDocument()
    word.add_paragraph('сохранённый документ')
    word.save(first)
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        store.sync()
        before = store.documents()
        word.save(second)
        names = list(root.glob('*.docx'))
        if len(names) != 2:
            pytest.skip('Файловая система не допускает два эквивалентных имени')
        with pytest.raises(ValueError, match='Неоднозначные имена'):
            store.sync_document(second.name)
        assert store.documents() == before
    finally:
        store.close()


def test_single_document_sync_migrates_equivalent_index_id_after_success(tmp_path):
    root = tmp_path / 'documents'
    root.mkdir()
    first = root / unicodedata.normalize('NFC', 'отчёт.docx')
    second = root / unicodedata.normalize('NFD', 'отчёт.docx')
    assert str(first) != str(second)
    word = WordDocument()
    word.add_paragraph('документ для индекса')
    word.save(first)
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        store.sync()
        old = next(iter(store.documents()))
        first.rename(second)
        actual = next(root.glob('*.docx')).name
        if old == actual:
            pytest.skip('Файловая система не сохраняет разные формы Unicode в имени')
        report = store.sync_document(actual)
        assert not report.failed and report.deleted == [old]
        assert set(store.documents()) == {actual}
    finally:
        store.close()


def test_mixed_pdf_docx_content_search_matches_nfd_names_to_nfc_metadata(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    root = tmp_path / 'documents'
    root.mkdir()
    pdf_name, docx_name = 'отчёт.pdf', 'съёмка.docx'
    for name in (pdf_name, docx_name):
        assert unicodedata.normalize('NFC', name) != unicodedata.normalize('NFD', name)
    pdf_path = root / unicodedata.normalize('NFD', pdf_name)
    docx_path = root / unicodedata.normalize('NFD', docx_name)
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                             NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({
        NameObject('/F1'): writer._add_object(font)})})
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 20 250 Td (sharedunicodemarker pdfonlymarker) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(content)
    with pdf_path.open('wb') as stream:
        writer.write(stream)
    word = WordDocument()
    word.add_paragraph('sharedunicodemarker docxonlymarker')
    word.save(docx_path)
    urls = {'pdf': 'https://example.test/unicode.pdf', 'docx': 'https://example.test/unicode.docx'}
    metadata = {pdf_name: {'title': 'PDF source', 'download_url': urls['pdf']},
                docx_name: {'title': 'Word source', 'download_url': urls['docx']}}
    (root / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite', root)
    try:
        report = store.sync()
        assert len(report.imported) == 2 and not report.failed
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        results = service.search('sharedunicodemarker')
        assert len(results) == 2
        pdf = next(result for result in results if result.id.endswith('.pdf'))
        word_result = next(result for result in results if result.id.endswith('.docx'))
        assert pdf.id == next(root.glob('*.pdf')).name
        assert word_result.id == next(root.glob('*.docx')).name
        assert pdf.page == 2 and pdf.download_url == urls['pdf']
        assert word_result.page is None and word_result.download_url == urls['docx']
        assert service.search('pdfonlymarker')[0].id == pdf.id
        assert service.search('docxonlymarker')[0].id == word_result.id
    finally:
        store.close()
