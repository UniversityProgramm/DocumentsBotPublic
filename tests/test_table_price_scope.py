import json
from dataclasses import replace

import pytest
from docx import Document
from docx.oxml import OxmlElement
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService
from documents_bot.core.models import SearchResult


QUESTION = 'Сколько рублей стоит прибор Орбита?'


def _document(root, name='one.docx', *, rows=None, prefix='', nested=False, headers=None):
    doc = Document()
    if prefix:
        doc.add_paragraph(prefix)
    headers = headers or ('Прибор', 'Депозит, рублей', 'Стоимость, рублей')
    table = doc.add_table(rows=1, cols=len(headers))
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for values in rows or [('Орбита', '500', '75')]:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    if nested:
        table.rows[1].cells[0].add_table(rows=1, cols=1).cell(0, 0).text = 'Только студентам'
    path = root / name
    doc.save(path)
    return load_document(path, root, {'download_url': f'https://example.test/{name}'})


class SelectAll:
    def create_chat_completion(self, *, messages, **kwargs):
        candidates = json.loads(messages[1]['content'])['sources']
        ids = [item['id'] for item in candidates if item.get('table_cells')][:3]
        return {'choices': [{'message': {'content': json.dumps({'evidence': ids})}}]}


def _answer(documents, question=QUESTION):
    service = SearchService(documents)
    return RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        question, service.retrieve(question))


def test_price_outputs_separate_verbatim_header_and_row_with_source(tmp_path):
    answer = _answer([_document(tmp_path)])
    assert not answer.insufficient
    assert [s.excerpt for s in answer.sources] == ['Орбита | 500 | 75']
    assert answer.sources[0].table_headers == ('Прибор | Депозит, рублей | Стоимость, рублей',)
    assert all(s.title == 'one' and s.page is None and s.download_url == 'https://example.test/one.docx'
               for s in answer.sources)


def test_price_summary_keeps_row_identity_price_header_units_and_link(tmp_path):
    service = SearchService([_document(tmp_path)])
    answer = RAGAnswerer('unused', include_summary=True,
                         model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        QUESTION, service.retrieve(QUESTION))
    assert answer.summary == 'Прибор: Орбита. Стоимость, рублей: 75.'
    assert answer.summary_sources == answer.sources
    assert answer.sources[0].page is None
    assert answer.sources[0].download_url == 'https://example.test/one.docx'


@pytest.mark.parametrize('kwargs', [
    {'prefix': 'Цена указана только для студентов.'},
    {'nested': True},
    {'rows': [('Орбита', '500', '75'), ('Орбита', '500', '100')]},
    {'headers': ('Прибор', 'Депозит, рублей', 'Стоимость, долларов')},
])
def test_ambiguous_price_table_has_no_summary(tmp_path, kwargs):
    service = SearchService([_document(tmp_path, **kwargs)])
    answer = RAGAnswerer('unused', include_summary=True,
                         model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        QUESTION, service.retrieve(QUESTION))
    assert answer.summary is None


@pytest.mark.parametrize('kwargs', [
    {'prefix': 'Цена указана только для студентов.'},
    {'nested': True},
    {'rows': [('Орбита', '500', '75'), ('Орбита', '500', '75')]},
    {'rows': [('Орбита', '500', '75')] * 15 + [('Орбита', '500', '100')]},
    {'headers': ('Прибор', 'Депозит, рублей', 'Стоимость, долларов')},
    {'headers': ('Прибор', 'Срок, дней', 'Стоимость, рублей')},
])
def test_context_conditions_or_ambiguous_values_are_not_priced(tmp_path, kwargs):
    answer = _answer([_document(tmp_path, **kwargs)])
    assert answer.insufficient and not answer.sources


@pytest.mark.parametrize('question', [
    'Сколько рублей стоит прибор Орбита для студентов?',
    'Сколько рублей стоит прибор Орбита и где его получить?',
    'Сколько рублей стоит продление прибора Орбита?',
    'Сколько стоит не Орбита?',
])
def test_other_actions_and_qualifiers_do_not_use_simple_price(tmp_path, question):
    answer = _answer([_document(tmp_path)], question)
    assert answer.insufficient and not answer.sources


def test_two_documents_with_conflicting_prices_do_not_pick_one(tmp_path):
    first = _document(tmp_path)
    second = _document(tmp_path, 'two.docx', rows=[('Орбита', '500', '100')])
    answer = _answer([first, second])
    assert answer.insufficient and not answer.sources


def test_changed_row_does_not_match_original_snapshot(tmp_path):
    document = _document(tmp_path)
    service = SearchService([document])
    source = next(item for item in service.retrieve(QUESTION) if item.table_cells == ('Орбита', '500', '75'))
    changed = replace(source, table_cells=('Орбита', '500', '1'), excerpt='Орбита | 500 | 1',
                      fragment='Орбита | 500 | 1')
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(QUESTION, [changed])
    assert answer.insufficient and not answer.sources


def test_competing_pdf_price_does_not_override_table_validation(tmp_path):
    service = SearchService([_document(tmp_path)])
    pdf = SearchResult('other.pdf', 'Другие правила', 'Прибор Орбита стоит 200 рублей.', 2,
                       'https://example.test/other.pdf', fragment='Прибор Орбита стоит 200 рублей.')
    sources = service.retrieve(QUESTION) + [pdf]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(QUESTION, sources)
    assert answer.insufficient and not answer.sources


def _pdf(root, text):
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(f'BT /F1 12 Tf 20 250 Td ({text}) Tj ET'.encode('ascii'))
    page[NameObject('/Contents')] = writer._add_object(stream)
    path = root / 'other.pdf'
    with path.open('wb') as output:
        writer.write(output)
    return load_document(path, root, {'title': 'Приборы', 'download_url': 'https://example.test/other.pdf'})


@pytest.mark.parametrize(('pdf_text', 'should_answer'), [('unrelated', True), ('Orbita costs 200', False)])
def test_mixed_pdf_and_docx_keep_source_metadata_and_detect_conflict(tmp_path, pdf_text, should_answer):
    question = 'Сколько рублей стоит прибор Orbita?'
    docx = _document(tmp_path, rows=[('Orbita', '500', '75')])
    pdf = _pdf(tmp_path, pdf_text)
    service = SearchService([docx, pdf])
    sources = service.retrieve(question)
    pdf_source = next(item for item in sources if item.id == 'other.pdf')
    row_source = next(item for item in sources if item.table_cells == ('Orbita', '500', '75'))
    assert pdf_source.page == 2 and pdf_source.download_url == 'https://example.test/other.pdf'
    assert row_source.page is None and row_source.download_url == 'https://example.test/one.docx'
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(question, sources)
    if should_answer:
        assert 'Orbita | 500 | 75' in answer.text
        assert all(item.id == 'one.docx' and item.page is None for item in answer.sources)
    else:
        assert answer.insufficient and not answer.sources


def test_price_without_url_keeps_row_and_header(tmp_path):
    answer = _answer([replace(_document(tmp_path), download_url=None)])
    assert not answer.insufficient
    assert answer.sources[0].download_url is None
    assert answer.sources[0].table_headers and answer.sources[0].page is None
    from documents_bot.telegram.handlers import format_results
    html = format_results(answer.sources)
    assert 'Ссылка пока недоступна' in html and 'href=' not in html and 'Страница:' not in html


class SelectEverything:
    def create_chat_completion(self, *, messages, **kwargs):
        sources = json.loads(messages[1]['content'])['sources']
        return {'choices': [{'message': {'content': json.dumps({'evidence': [s['id'] for s in sources[:3]]})}}]}


class SelectNothing:
    def create_chat_completion(self, *, messages, **kwargs):
        return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}


def _text_source(text, name='rules.pdf'):
    return SearchResult(name, 'Правила', text, 2, 'https://example.test/rules.pdf', fragment=text)


@pytest.mark.parametrize('model', [SelectEverything, SelectNothing])
def test_unrelated_rental_never_supplies_requested_price(model):
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model()).answer_with_sources(
        'Сколько стоит осциллограф?', [_text_source('Стоимость аренды паяльника — 100 рублей.')])
    assert answer.insufficient and not answer.sources and '100' not in answer.text
    assert 'стоимость' in answer.missing_facts


@pytest.mark.parametrize('reverse', [False, True])
def test_declined_name_and_conflicting_table_price_fail_closed(tmp_path, reverse):
    service = SearchService([_document(tmp_path)])
    sources = service.retrieve(QUESTION) + [_text_source('Стоимость Орбиты — 200 рублей.')]
    if reverse:
        sources.reverse()
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectEverything()).answer_with_sources(QUESTION, sources)
    assert answer.insufficient and not answer.sources
    assert 'стоимость' in answer.missing_facts


@pytest.mark.parametrize('reverse', [False, True])
def test_rephrased_question_rejects_conflicting_table_and_pdf(tmp_path, reverse):
    question = 'Какова стоимость прибора Орбита?'
    service = SearchService([_document(tmp_path)])
    sources = service.retrieve(question) + [_text_source('Стоимость Орбиты — 200 рублей.')]
    if reverse:
        sources.reverse()
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectEverything()).answer_with_sources(question, sources)
    assert answer.insufficient and not answer.sources
    assert 'стоимость' in answer.missing_facts


def test_single_text_price_keeps_pdf_metadata():
    source = _text_source('Стоимость Орбиты — 200 рублей.')
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectNothing()).answer_with_sources(QUESTION, [source])
    assert not answer.insufficient and '200' in answer.text
    assert answer.sources == (source,) and source.page == 2 and source.download_url


@pytest.mark.parametrize('reverse', [False, True])
def test_different_text_prices_for_same_subject_conflict(reverse):
    sources = [_text_source('Стоимость Орбиты — 200 рублей.'),
               _text_source('Стоимость Орбиты — 250 рублей.', 'other.pdf')]
    if reverse:
        sources.reverse()
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectNothing()).answer_with_sources(QUESTION, sources)
    assert answer.insufficient and not answer.sources and 'стоимость' in answer.missing_facts


@pytest.mark.parametrize('text', [
    'Стоимость прибора Орбита — 200 рублей.',
    'Стоимость прибора Орбита для сотрудников — 100 рублей.',
])
def test_general_or_other_category_price_does_not_confirm_student_price(text):
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectEverything()).answer_with_sources(
        'Сколько стоит прибор Орбита для студентов?', [_text_source(text)])
    assert answer.insufficient and not answer.sources and 'стоимость' in answer.missing_facts


def test_explicit_student_price_is_supported():
    source = _text_source('Стоимость прибора Орбита для студентов — 100 рублей.')
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectNothing()).answer_with_sources(
        'Сколько стоит прибор Орбита для студентов?', [source])
    assert not answer.insufficient and answer.sources == (source,) and '100' in answer.text


@pytest.mark.parametrize('text', [
    'Цена прибора Орбита для сотрудников 75 рублей, для студентов цена не установлена.',
    'Цена прибора Орбита для сотрудников 75 рублей, студентам 200 рублей.',
    'Цена прибора Орбита для студентов не установлена, цена прибора Вега 100 рублей.',
])
@pytest.mark.parametrize('model', [SelectEverything, SelectNothing])
def test_price_cannot_cross_subject_or_category_clause(text, model):
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model()).answer_with_sources(
        'Сколько стоит прибор Орбита для студентов?', [_text_source(text)])
    assert answer.insufficient and not answer.sources
    assert 'стоимость' in answer.missing_facts


def test_price_does_not_confirm_deposit_but_explicit_absence_does():
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectEverything())
    question = 'Нужен ли залог за прибор Орбита?'
    answer = answerer.answer_with_sources(question, [_text_source('Прибор Орбита стоит 200 рублей.')])
    assert answer.insufficient and not answer.sources and 'условия залога' in answer.missing_facts
    source = _text_source('Залог за прибор Орбита не требуется.')
    answer = answerer.answer_with_sources(question, [source])
    assert not answer.insufficient and answer.sources == (source,)


@pytest.mark.parametrize(('text', 'missing'), [
    ('Стоимость прибора Орбита — 200 рублей.', 'условия залога'),
    ('Залог за прибор Орбита составляет 500 рублей.', 'стоимость'),
])
def test_partial_price_and_deposit_are_kept_with_specific_missing_fact(text, missing):
    source = _text_source(text)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectEverything()).answer_with_sources(
        'Сколько стоит прибор Орбита и какой залог?', [source])
    assert not answer.insufficient and answer.sources == (source,)
    assert missing in answer.missing_facts and missing in answer.notice
