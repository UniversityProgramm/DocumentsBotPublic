from dataclasses import replace
from pathlib import Path

import pytest

from documents_bot.core.models import Chunk, Document
from documents_bot.core.search import SearchService


@pytest.mark.parametrize(('plain', 'layout', 'abbreviation', 'phrase'), [
    ('Поставьте подпись в ЛК после проверки.', 'Поставьте подпись вЛК после проверки.', 'ЛК', 'в ЛК'),
    ('Поставьте подпись через ЛК после проверки.', 'Поставьте подпись черезЛК после проверки.', 'ЛК', 'через ЛК'),
    ('Подготовьте документы для ПК после проверки.', 'Подготовьте документы дляПК после проверки.', 'ПК', 'для ПК'),
])
def test_short_abbreviation_after_preposition_remains_searchable(monkeypatch, tmp_path, plain, layout,
                                                                     abbreviation, phrase):
    import documents_bot.core.importer as importer

    class Page:
        def extract_text(self, **kwargs):
            return layout if kwargs else plain

    monkeypatch.setattr(importer, 'PdfReader', lambda path: type('Reader', (), {'pages': [Page()]})())
    chunks = tuple(importer._pdf_chunks(tmp_path / 'rules.pdf', 'rules.pdf'))
    pdf = Document('rules.pdf', 'Правила', (), 'https://example.test/rules.pdf', chunks)
    word = Document('other.docx', 'Другая инструкция', (), 'https://example.test/other.docx',
                    (Chunk('other.docx', f'Сведения о {abbreviation} доступны после регистрации.'),))
    service = SearchService([pdf, word])
    results = service.search(abbreviation)
    assert {item.id for item in results} == {'rules.pdf', 'other.docx'}
    assert any(item.id == 'rules.pdf' and item.page == 1 and item.download_url == 'https://example.test/rules.pdf'
               and phrase in item.excerpt for item in results)
    assert any(item.id == 'other.docx' and item.page is None and item.download_url == 'https://example.test/other.docx'
               for item in results)
    service.connection.close()


def test_ambiguous_lowercase_word_split_stays_unchanged():
    from documents_bot.core.importer import _repair_pdf_spacing

    plain = 'Все со ответствующие документы представлены.'
    layout = 'Все соответствующие документы представлены.'
    assert _repair_pdf_spacing(plain, layout) == plain


@pytest.mark.parametrize(('plain', 'layout'), [
    ('Документ доступен в ЛК после проверки.', 'Документ доступен вЛК после проверки.'),
    ('Работа с ПК требует согласования.', 'Работа сПК требует согласования.'),
    ('Ссылка на ЭБ указана в задании.', 'Ссылка наЭБ указана в задании.'),
    ('Подпись через ЛК доступна здесь.', 'Подпись черезЛК доступна здесь.'),
    ('Документы для ПК доступны здесь.', 'Документы дляПК доступны здесь.'),
])
def test_short_uppercase_abbreviation_keeps_original_boundary(plain, layout):
    from documents_bot.core.importer import _repair_pdf_spacing

    assert _repair_pdf_spacing(plain, layout) == plain


def test_pdf_line_hyphenation_preserves_compound_words(monkeypatch, tmp_path):
    import documents_bot.core.importer as importer

    class Page:
        def extract_text(self, **kwargs):
            return ('Планируе-\nмый результат. Формируе-\nмого показателя. '
                    'Учебно-методический материал. Научно-\nисследовательский проект.')

    monkeypatch.setattr(importer, 'PdfReader', lambda path: type('Reader', (), {'pages': [Page()]})())
    text = ' '.join(chunk.text for chunk in importer._pdf_chunks(tmp_path / 'rules.pdf', 'rules.pdf'))
    assert 'Планируемый результат' in text
    assert 'Формируемого показателя' in text
    assert 'Учебно-методический' in text
    assert 'Научно- исследовательский' in text


def test_real_ambiguous_spacing_retains_original_boundary():
    from pypdf import PdfReader

    from documents_bot.core.importer import _repair_pdf_spacing

    root = Path(__file__).resolve().parents[1] / 'documents'
    page = PdfReader(next(root.glob('*006*.pdf'))).pages[21]
    plain = page.extract_text()
    layout = page.extract_text(extraction_mode='layout')
    assert 'пояснять со ответствующими' in plain
    assert 'пояснять соответствующими' in layout
    assert 'пояснять со ответствующими' in _repair_pdf_spacing(plain, layout)


def test_real_pdf_page_and_docx_search_after_hyphenation(tmp_path):
    from docx import Document as WordDocument

    from documents_bot.core.importer import load_document, read_metadata

    root = Path(__file__).resolve().parents[1] / 'documents'
    path = next(root.glob('*014*.pdf'))
    pdf = load_document(path, root, read_metadata(root)[path.name])
    assert pdf.download_url
    # Use the actual imported page while keeping another occurrence on a
    # different PDF page from masking the page under test in ranking.
    pdf = replace(pdf, chunks=tuple(chunk for chunk in pdf.chunks if chunk.page == 35))

    word_path = tmp_path / 'control.docx'
    word_file = WordDocument()
    word_file.add_paragraph('Планируемый результат описан в контрольном документе.')
    word_file.save(word_path)
    word = load_document(word_path, tmp_path, {'title': 'Контроль', 'download_url': 'https://example.test/control.docx'})
    service = SearchService([pdf, word])
    results = service.search('планируемый')
    assert any(item.id == pdf.id and item.page == 35 and item.download_url == pdf.download_url
               and 'Планируемый' in item.excerpt for item in results)
    assert any(item.id == word.id and item.page is None and item.download_url == word.download_url
               for item in results)
    service.connection.close()
