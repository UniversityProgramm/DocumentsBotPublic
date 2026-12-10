import json

import pytest
from docx import Document
from docx.oxml import OxmlElement

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService


def answer_for_table(tmp_path, question, headers, rows):
    doc = Document()
    table = doc.add_table(rows=1, cols=len(headers))
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for values in rows:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    path = tmp_path / 'prices.docx'
    doc.save(path)
    service = SearchService([load_document(path, tmp_path, {'download_url': 'https://example.test/prices.docx'})])

    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            sources = json.loads(messages[1]['content'])['sources']
            ids = [s['id'] for s in sources if s.get('table_cells')][:3]
            return {'choices': [{'message': {'content': json.dumps({'evidence': ids})}}]}

    return RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        question, service.retrieve(question))


def test_price_in_matching_column_is_grounded_with_header_and_original_url(tmp_path):
    answer = answer_for_table(tmp_path, 'Сколько рублей стоит прибор Орбита?',
                              ('Прибор', 'Депозит, рублей', 'Стоимость, рублей'),
                              [('Орбита', '500', '75')])
    assert not answer.insufficient
    assert 'Стоимость, рублей' in answer.text and 'Орбита | 500 | 75' in answer.text
    assert all(s.page is None and s.download_url == 'https://example.test/prices.docx' for s in answer.sources)


@pytest.mark.parametrize('headers,rows,question', [
    (('Прибор', 'Депозит, рублей', 'Стоимость, рублей'), [('Орбита', '500', '')], 'Сколько рублей стоит прибор Орбита?'),
    (('Прибор', 'Стоимость, рублей'), [('Вега', '75')], 'Сколько рублей стоит прибор Орбита?'),
    (('Прибор', 'Стоимость продления, рублей'), [('Орбита', '75')], 'Сколько стоит выдача прибора Орбита?'),
    (('Прибор', 'Стоимость, рублей', 'Цена, рублей'), [('Орбита', '75', '100')], 'Сколько стоит прибор Орбита?'),
    (('Прибор', 'Количество'), [('Орбита', '75')], 'Сколько стоит прибор Орбита?'),
    (('Прибор', 'Стоимость, рублей'), [('Орбита', 'по запросу')], 'Сколько стоит прибор Орбита?'),
])
def test_other_empty_ambiguous_or_unrelated_cells_do_not_supply_price(tmp_path, headers, rows, question):
    answer = answer_for_table(tmp_path, question, headers, rows)
    assert answer.insufficient
    assert not answer.sources


@pytest.mark.parametrize('question,headers,rows', [
    ('Сколько стоит продление аренды Орбита?', ('Услуга', 'Стоимость, руб.'), [('Орбита', '120')]),
    ('Какой штраф за печать Орбита?', ('Событие', 'Штраф, руб.'), [('Орбита', '100')]),
    ('Сколько стоит Орбита для студентов?', ('Категория', 'Стоимость, руб.'), [('Орбита', '200')]),
    ('Сколько стоит Орбита?', ('Название', 'Цена, руб.', 'Условие'), [('Орбита', '300', 'За одно занятие')]),
    ('Сколько стоит печать без обложки?', ('Услуга', 'Цена, руб.'), [('Печать с обложкой', '300')]),
    ('Сколько стоит печать с обложкой?', ('Услуга', 'Цена, руб.'), [('Печать без обложки', '300')]),
    ('Сколько стоит Орбита для студентов?', ('Категория', 'Стоимость, руб.'), [('Не студенты Орбита', '200')]),
    ('Сколько стоит Орбита?', ('Название', 'Цена, руб.', 'Категория'), [('Орбита', '300', 'Только студенты')]),
    ('Сколько стоит Орбита?', ('Название', 'Цена, руб.', 'Период'), [('Орбита', '300', 'За день')]),
])
def test_amount_does_not_confirm_unstated_action_or_condition(tmp_path, question, headers, rows):
    answer = answer_for_table(tmp_path, question, headers, rows)
    assert answer.insufficient and not answer.sources


def test_conflicting_rows_for_same_name_are_not_picked_arbitrarily(tmp_path):
    answer = answer_for_table(tmp_path, 'Сколько стоит Орбита?',
                              ('Название', 'Стоимость, рублей'),
                              [('Орбита', '100'), ('Орбита', '200')])
    assert answer.insufficient and not answer.sources


def test_price_not_inferred_when_conflicting_row_is_beyond_retrieved_context(tmp_path):
    # The retrieval context is bounded; most repeated rows hide the last one.
    # A unique amount among the candidates is not unique in the document.
    rows = [('Орбита', '100')] * 15 + [('Орбита', '200')]
    answer = answer_for_table(tmp_path, 'Сколько стоит Орбита?',
                              ('Название', 'Стоимость, рублей'), rows)
    assert answer.insufficient and not answer.sources


def test_amount_in_table_header_does_not_replace_empty_cell(tmp_path):
    answer = answer_for_table(tmp_path, 'Сколько стоит Орбита?',
                              ('Название', 'Стоимость 500 рублей'), [('Орбита', '')])
    assert answer.insufficient and not answer.sources
