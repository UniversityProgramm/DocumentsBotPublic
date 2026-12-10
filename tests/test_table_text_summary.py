from dataclasses import replace

import pytest
from docx import Document as Word
from docx.oxml import OxmlElement

from documents_bot.ai.table_summary import table_text_candidate
from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService


@pytest.fixture
def text_row(tmp_path):
    doc = Word()
    table = doc.add_table(rows=2, cols=2)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, ('Действие', 'Исполнитель')):
        cell.text = value
    for cell, value in zip(table.rows[1].cells, ('Подтверждение заявки', 'Автор заявки')):
        cell.text = value
    path = tmp_path / 'table.docx'
    doc.save(path)
    document = load_document(path, tmp_path, {'download_url': 'https://example.org/table.docx'})
    return next(source for source in SearchService([document]).retrieve('подтверждение заявки')
                if source.table_cells == ('Подтверждение заявки', 'Автор заявки'))


def test_complete_text_table_retains_headers_and_values(text_row):
    assert table_text_candidate(text_row) == 'Действие: Подтверждение заявки; Исполнитель: Автор заявки'
    assert text_row.page is None
    assert text_row.download_url == 'https://example.org/table.docx'


@pytest.mark.parametrize('change', ['missing_snapshot', 'incomplete', 'outside', 'extra_row', 'no_header',
                                    'mismatched_row', 'mismatched_header', 'numeric', 'partial_excerpt'])
def test_ambiguous_or_incomplete_tables_are_not_candidates(text_row, change):
    snapshot = text_row.table_snapshot
    if change == 'missing_snapshot':
        text_row = replace(text_row, table_snapshot=None)
    elif change == 'incomplete':
        text_row = replace(text_row, table_snapshot=replace(snapshot, complete=False))
    elif change == 'outside':
        text_row = replace(text_row, table_snapshot=replace(snapshot, outside_text=('Только для студентов.',)))
    elif change == 'extra_row':
        text_row = replace(text_row, table_snapshot=replace(snapshot, rows=(*snapshot.rows, ('Исключение', 'Декан'))))
    elif change == 'no_header':
        text_row = replace(text_row, table_snapshot=replace(snapshot, header_rows=0))
    elif change == 'mismatched_row':
        text_row = replace(text_row, table_cells=('Другое', 'Декан'))
    elif change == 'mismatched_header':
        text_row = replace(text_row, table_header_cells=(('Действие', 'Получатель'),))
    elif change == 'numeric':
        headers = ('Действие', 'Срок, дней')
        values = ('Подтверждение заявки', '5')
        text_row = replace(text_row, table_snapshot=replace(snapshot, rows=(headers, values)),
                           table_headers=(' | '.join(headers),), table_header_cells=(headers,),
                           table_cells=values, excerpt=' | '.join(values))
    else:
        text_row = replace(text_row, excerpt='Подтверждение заявки')
    assert table_text_candidate(text_row) is None
