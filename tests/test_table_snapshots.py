from docx import Document as Word
from docx.oxml import OxmlElement
import pytest
import json
import hashlib

from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore


def _make_document(path, *, nested=False, outside=False, price='100'):
    doc = Word()
    if outside:
        doc.add_paragraph('Стоимость действует только для студентов.')
    table = doc.add_table(rows=1, cols=2)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, ('Название', 'Стоимость, рублей')):
        cell.text = value
    for values in [('Орбита', '100')] * 15 + [('', ''), ('Орбита', price)]:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    if nested:
        table.rows[1].cells[0].add_table(rows=1, cols=1).cell(0, 0).text = 'Только для студентов'
    doc.save(path)


def test_snapshot_includes_unretrieved_rows_and_empty_rows(tmp_path):
    path = tmp_path / 'table.docx'
    _make_document(path, price='200')
    doc = load_document(path, tmp_path, {})
    table = doc.table_snapshots[0]
    assert table.complete
    assert table.rows[0] == ('Название', 'Стоимость, рублей')
    assert table.rows[-2:] == (('', ''), ('Орбита', '200'))
    assert table.header_rows == 1
    assert not table.outside_text
    sources = SearchService([doc]).retrieve('Сколько стоит Орбита?')
    row = next(source for source in sources if source.table_cells == ('Орбита', '100'))
    assert row.table_snapshot == table
    assert all(source.table_cells != ('Орбита', '200') for source in sources)


def test_nested_tables_are_marked_incomplete_and_outside_text_is_retained(tmp_path):
    path = tmp_path / 'table.docx'
    _make_document(path, nested=True, outside=True)
    table = load_document(path, tmp_path, {}).table_snapshots[0]
    assert not table.complete
    assert 'Стоимость действует только для студентов.' in table.outside_text


@pytest.mark.parametrize('structure', ['merged', 'field', 'other_table', 'header'])
def test_unhandled_word_structures_are_marked_incomplete(tmp_path, structure):
    path = tmp_path / 'table.docx'
    _make_document(path)
    doc = Word(path)
    table = doc.tables[0]
    if structure == 'merged':
        table.rows[1].cells[0].merge(table.rows[1].cells[1])
    elif structure == 'field':
        table.rows[1].cells[0].paragraphs[0]._p.append(OxmlElement('w:fldSimple'))
    elif structure == 'other_table':
        doc.add_table(rows=1, cols=1).cell(0, 0).text = 'Условие'
    else:
        doc.sections[0].header.paragraphs[0].text = 'Условие'
    doc.save(path)
    assert not load_document(path, tmp_path, {}).table_snapshots[0].complete


def test_snapshots_survive_restart_and_failed_atomic_reimport(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'table.docx'
    _make_document(path, price='200')
    db = tmp_path / 'index.sqlite'
    store = PersistentStore(db, docs)
    assert store.sync().imported == ['table.docx']
    original = store.documents()['table.docx'].table_snapshots
    store.close()
    store = PersistentStore(db, docs)
    assert store.documents()['table.docx'].table_snapshots == original
    _make_document(path, price='300')
    with store.connection:
        store.connection.execute("CREATE TRIGGER reject_snapshot BEFORE INSERT ON table_snapshots BEGIN SELECT RAISE(ABORT, 'snapshot failure'); END")
    assert store.sync().failed == ['table.docx']
    assert store.documents()['table.docx'].table_snapshots == original
    assert any(chunk.table_cells == ('Орбита', '200') for chunk in store.documents()['table.docx'].chunks)
    with store.connection:
        store.connection.execute('DROP TRIGGER reject_snapshot')
    assert store.sync().updated == ['table.docx']
    assert store.documents()['table.docx'].table_snapshots[0].rows[-1] == ('Орбита', '300')
    store.close()


def test_legacy_index_with_missing_snapshot_is_not_treated_as_complete(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    _make_document(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    with store.connection:
        store.connection.execute('DELETE FROM table_snapshots')
    assert store.documents()['table.docx'].table_snapshots is None
    result = SearchService(connection=store.connection, documents_provider=store.documents).retrieve('Орбита')
    assert result and all(source.table_snapshot is None for source in result)
    assert store.sync().updated == ['table.docx']
    assert store.documents()['table.docx'].table_snapshots[0].complete
    store.close()


def test_corrupt_snapshot_is_unknown_until_successful_reimport(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    _make_document(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    with store.connection:
        store.connection.execute("UPDATE table_snapshots SET data='not json'")
    assert store.documents()['table.docx'].table_snapshots is None
    assert store.sync().updated == ['table.docx']
    assert store.documents()['table.docx'].table_snapshots[0].complete
    store.close()


@pytest.mark.parametrize('damage', ['truncated_row', 'changed_cell'])
def test_valid_json_with_corrupted_snapshot_is_unknown(tmp_path, damage):
    docs = tmp_path / 'docs'
    docs.mkdir()
    _make_document(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    data = json.loads(store.connection.execute('SELECT data FROM table_snapshots').fetchone()[0])
    tables = data['tables'] if isinstance(data, dict) else data
    if damage == 'truncated_row':
        tables[0]['rows'][-1].pop()
    else:
        tables[0]['rows'][-1][1] = '999'
    with store.connection:
        store.connection.execute('UPDATE table_snapshots SET data=?', (json.dumps(data, ensure_ascii=False),))
    assert store.documents()['table.docx'].table_snapshots is None
    assert store.sync().updated == ['table.docx']
    assert store.documents()['table.docx'].table_snapshots[0].rows[-1] == ('Орбита', '100')
    store.close()


def test_snapshot_with_valid_checksum_but_inconsistent_width_is_unknown(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    _make_document(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    data = json.loads(store.connection.execute('SELECT data FROM table_snapshots').fetchone()[0])
    data['tables'][0]['rows'][-1].pop()
    payload = json.dumps({'source_digest': data['source_digest'], 'tables': data['tables']},
                         ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    data['sha256'] = hashlib.sha256(payload).hexdigest()
    with store.connection:
        store.connection.execute('UPDATE table_snapshots SET data=?', (json.dumps(data, ensure_ascii=False),))
    assert store.documents()['table.docx'].table_snapshots is None
    store.close()


def test_content_control_table_snapshot_uses_same_document_order(tmp_path):
    doc = Word()
    doc.add_paragraph('beforecondition')
    wrapped = doc.add_table(rows=2, cols=2)
    wrapped.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(wrapped.rows[0].cells, ('Название', 'Стоимость, рублей')):
        cell.text = value
    for cell, value in zip(wrapped.rows[1].cells, ('wrappedcellmarker', '100')):
        cell.text = value
    wrapper = OxmlElement('w:sdt')
    contents = OxmlElement('w:sdtContent')
    wrapped._tbl.addprevious(wrapper)
    contents.append(wrapped._tbl)
    wrapper.append(contents)
    doc.add_paragraph('aftercondition')
    second = doc.add_table(rows=2, cols=2)
    for cell, value in zip(second.rows[0].cells, ('Название', 'Стоимость, рублей')):
        cell.text = value
    for cell, value in zip(second.rows[1].cells, ('plaincellmarker', '200')):
        cell.text = value
    path = tmp_path / 'wrapped.docx'
    doc.save(path)
    loaded = load_document(path, tmp_path, {})
    rows = [chunk for chunk in loaded.chunks if chunk.table_cells and chunk.table_row == 2]
    assert [(row.table_index, row.table_cells[0]) for row in rows] == [(1, 'wrappedcellmarker'), (2, 'plaincellmarker')]
    assert [(table.table_index, table.rows[1][0]) for table in loaded.table_snapshots] == [(1, 'wrappedcellmarker'), (2, 'plaincellmarker')]
    assert all(table.outside_text == ('beforecondition', 'aftercondition') for table in loaded.table_snapshots)
    assert all(not table.complete for table in loaded.table_snapshots)


def test_unknown_content_wrapper_cannot_make_price_snapshot_complete(tmp_path):
    doc = Word()
    hidden = doc.add_paragraph('onlyforspecificusers')
    unsupported = OxmlElement('w:customXml')
    hidden._p.addprevious(unsupported)
    unsupported.append(hidden._p)
    table = doc.add_table(rows=2, cols=2)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(table.rows[0].cells, ('Прибор', 'Стоимость, рублей')):
        cell.text = value
    for cell, value in zip(table.rows[1].cells, ('Орбита', '100')):
        cell.text = value
    path = tmp_path / 'uncertain.docx'
    doc.save(path)
    loaded = load_document(path, tmp_path, {})
    assert loaded.table_snapshots and not loaded.table_snapshots[0].complete
