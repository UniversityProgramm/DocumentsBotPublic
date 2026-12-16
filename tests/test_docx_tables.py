import json
from unittest.mock import patch

from docx import Document as WordDocument
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.importer import load_document
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore


def make_table(path):
    doc = WordDocument()
    table = doc.add_table(rows=3, cols=3)
    head = table.rows[0]
    head._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell, value in zip(head.cells, ('Мастерская', 'Срок, дней', 'Мест')):
        cell.text = value
    for cell, value in zip(table.rows[1].cells, ('Орбита', '', '45')):
        cell.text = value
    for cell, value in zip(table.rows[2].cells, ('Вега', '30', '12')):
        cell.text = value
    doc.save(path)


def test_table_row_header_and_empty_cells_are_separate_grounded_excerpts(tmp_path):
    path = tmp_path / 'workshop.docx'
    make_table(path)
    doc = load_document(path, tmp_path, {'title': 'Регламент', 'download_url': 'https://example.test/workshop.docx'})
    row = next(c for c in doc.chunks if c.table_cells and c.table_cells[0] == 'Орбита')
    assert row.table_cells == ('Орбита', '', '45')
    assert row.table_headers == ('Мастерская | Срок, дней | Мест',)
    assert row.page is None
    service = SearchService([doc])
    question = 'Сколько мест в мастерской Орбита?'
    sources = service.retrieve(question)

    class SelectRow:
        def create_chat_completion(self, *, messages, **kwargs):
            candidates = json.loads(messages[1]['content'])['sources']
            candidate = next(c for c in candidates if 'Орбита' in c['excerpt'])
            assert candidate['table_headers'] == ['Мастерская | Срок, дней | Мест']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [candidate['id']]})}}]}
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectRow()).answer_with_sources(question, sources)
    assert [s.excerpt for s in answer.sources] == ['Орбита | | 45']
    assert answer.sources[0].table_headers == ('Мастерская | Срок, дней | Мест',)
    assert all(s.page is None and s.download_url == 'https://example.test/workshop.docx' for s in answer.sources)


def test_legacy_index_reimports_docx_once_and_failure_preserves_old_data(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    path = docs / 'workshop.docx'
    make_table(path)
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    store.sync()
    with store.connection:
        store.connection.execute('DELETE FROM extraction_versions WHERE document_id=?', ('workshop.docx',))
        store.connection.execute('DELETE FROM chunk_structure WHERE document_id=?', ('workshop.docx',))
    previous = store.connection.execute('SELECT rowid, original FROM chunks ORDER BY rowid').fetchall()
    with patch('documents_bot.core.storage.load_document', side_effect=ValueError('broken')):
        assert store.sync().failed == ['workshop.docx']
    assert store.connection.execute('SELECT rowid, original FROM chunks ORDER BY rowid').fetchall() == previous
    assert store.connection.execute('SELECT version FROM extraction_versions').fetchone() is None
    assert store.sync().updated == ['workshop.docx']
    row = next(c for c in store.documents()['workshop.docx'].chunks if c.table_cells and c.table_cells[0] == 'Орбита')
    assert row.table_cells == ('Орбита', '', '45')
    assert row.table_headers == ('Мастерская | Срок, дней | Мест',)
    with patch('documents_bot.core.storage.load_document', side_effect=AssertionError('reparsed')):
        assert store.sync().unchanged == ['workshop.docx']
    store.close()


def _header(row, value=None):
    marker = OxmlElement('w:tblHeader')
    if value is not None:
        marker.set(qn('w:val'), value)
    row._tr.get_or_add_trPr().append(marker)


def test_two_header_rows_and_unmarked_or_disabled_headers(tmp_path):
    doc = WordDocument()
    table = doc.add_table(rows=4, cols=2)
    for row, values in zip(table.rows, [('Категория', 'Срок'), ('Название', 'Дни'), ('Орбита', '45'), ('Вега', '30')]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    _header(table.rows[0]); _header(table.rows[1])
    plain = doc.add_table(rows=2, cols=2)
    for row, values in zip(plain.rows, [('Шапка', 'Цена'), ('Марс', '20')]):
        for cell, value in zip(row.cells, values):
            cell.text = value
    _header(plain.rows[0], 'false')
    path = tmp_path / 'tables.docx'; doc.save(path)
    loaded = load_document(path, tmp_path, {})
    orbit = next(c for c in loaded.chunks if c.table_cells and c.table_cells[0] == 'Орбита')
    mars = next(c for c in loaded.chunks if c.table_cells and c.table_cells[0] == 'Марс')
    assert orbit.table_headers == ('Категория | Срок', 'Название | Дни')
    assert mars.table_headers == ()
    assert mars.table_cells == ('Марс', '20')


def test_merged_cells_and_long_rows_do_not_assume_column_mapping(tmp_path):
    doc = WordDocument()
    horizontal = doc.add_table(rows=2, cols=3)
    for c, v in zip(horizontal.rows[0].cells, ('Название', 'Мест', 'Срок')): c.text = v
    _header(horizontal.rows[0])
    horizontal.cell(1, 0).text = 'Орбита'
    horizontal.cell(1, 1).merge(horizontal.cell(1, 2)).text = '45'
    vertical = doc.add_table(rows=3, cols=2)
    for c, v in zip(vertical.rows[0].cells, ('Название', 'Срок')): c.text = v
    _header(vertical.rows[0])
    vertical.cell(1, 0).merge(vertical.cell(2, 0)).text = 'Вега'
    vertical.cell(1, 1).text = '12'
    vertical.cell(2, 1).text = '30'
    long = doc.add_table(rows=2, cols=2)
    for c, v in zip(long.rows[0].cells, ('Название', 'Описание')): c.text = v
    _header(long.rows[0])
    long.cell(1, 0).text = 'Длинная'
    long.cell(1, 1).text = 'текст ' * 500
    path = tmp_path / 'tables.docx'; doc.save(path)
    loaded = load_document(path, tmp_path, {})
    data = [c for c in loaded.chunks if c.table_cells and c.table_row != 1]
    assert all(not c.table_headers for c in data)
    assert next(c for c in data if c.table_cells[0] == 'Орбита').table_cells == ('Орбита', '45', '45')
    assert any(c.table_cells[0] == 'Вега' for c in data)
    assert len([c for c in data if c.table_cells[0] == 'Длинная']) > 1
    assert all(len(c.text) <= 1000 for c in data)


def test_identical_rows_in_distinct_tables_keep_their_own_headers_after_reload(tmp_path):
    from documents_bot.ai.rag import _candidate_passages
    doc = WordDocument()
    for heading in ('Стоимость', 'Количество'):
        t = doc.add_table(rows=2, cols=2)
        t.cell(0, 0).text = 'Название'; t.cell(0, 1).text = heading
        _header(t.rows[0])
        t.cell(1, 0).text = 'Орбита'; t.cell(1, 1).text = '45'
    docs = tmp_path / 'docs'; docs.mkdir(); doc.save(docs / 'tables.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs); store.sync()
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    results = service.retrieve('Орбита')
    candidates = _candidate_passages('Орбита', results)
    rows = [c for c in candidates if c.excerpt == 'Орбита | 45']
    assert {tuple(c.table_headers) for c in rows} == {('Название | Стоимость',), ('Название | Количество',)}
    store.close()


def test_basic_format_keeps_header_url_and_no_docx_page(tmp_path):
    from documents_bot.telegram.handlers import format_results
    path = tmp_path / 'workshop.docx'; make_table(path)
    doc = load_document(path, tmp_path, {'title': 'Регламент', 'download_url': 'https://example.test/workshop.docx'})
    found = SearchService([doc]).search('Орбита')
    message = format_results(found)
    assert message.count('Мастерская | Срок, дней | Мест') == 1
    assert 'https://example.test/workshop.docx' in message
    assert 'Страница:' not in message


def test_open_legacy_database_and_migrate_only_docx(tmp_path):
    import sqlite3
    from documents_bot.core.storage import _digest
    docs = tmp_path / 'docs'; docs.mkdir()
    make_table(docs / 'workshop.docx')
    db = tmp_path / 'legacy.sqlite'
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, aliases TEXT NOT NULL, download_url TEXT, digest TEXT NOT NULL)')
    conn.execute('CREATE VIRTUAL TABLE chunks USING fts5(title, aliases, text, document_id UNINDEXED, page UNINDEXED, original UNINDEXED, tokenize="unicode61")')
    conn.execute('INSERT INTO documents VALUES (?, ?, ?, ?, ?)', ('workshop.docx', 'Старый', '[]', None, _digest(docs / 'workshop.docx')))
    conn.execute('INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)', ('старый', '', 'старый текст', 'workshop.docx', None, 'старый текст'))
    conn.commit(); conn.close()
    store = PersistentStore(db, docs)
    assert store.documents()['workshop.docx'].chunks[0].text == 'старый текст'
    assert store.sync().updated == ['workshop.docx']
    assert any(c.table_headers for c in store.documents()['workshop.docx'].chunks)
    store.close()


def test_money_in_another_table_column_is_not_accepted_as_price(tmp_path):
    doc = WordDocument()
    t = doc.add_table(rows=2, cols=3)
    for cell, value in zip(t.rows[0].cells, ('Название', 'Депозит', 'Стоимость')):
        cell.text = value
    _header(t.rows[0])
    for cell, value in zip(t.rows[1].cells, ('Орбита', '45 руб.', '')):
        cell.text = value
    path = tmp_path / 'table.docx'; doc.save(path)
    service = SearchService([load_document(path, tmp_path, {})])
    question = 'Сколько стоит Орбита?'

    class SelectRow:
        def create_chat_completion(self, *, messages, **kwargs):
            candidates = json.loads(messages[1]['content'])['sources']
            number = next(c['id'] for c in candidates if 'Орбита' in c['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [number]})}}]}
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectRow()).answer_with_sources(question, service.retrieve(question))
    assert answer.insufficient
    assert not answer.sources


def test_structured_headers_keep_cell_boundaries_through_index_and_search(tmp_path):
    doc = WordDocument()
    table = doc.add_table(rows=2, cols=3)
    _header(table.rows[0])
    for cell, value in zip(table.rows[0].cells, ('Мастерская', 'Срок | дни', '')):
        cell.text = value
    for cell, value in zip(table.rows[1].cells, ('Орбита', '12', '45')):
        cell.text = value
    docs = tmp_path / 'docs'; docs.mkdir(); doc.save(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    assert store.sync().imported == ['table.docx']
    row = next(c for c in store.documents()['table.docx'].chunks if c.table_row == 2)
    assert row.table_header_cells == (('Мастерская', 'Срок | дни', ''),)
    assert row.table_cells == ('Орбита', '12', '45')
    result = next(r for r in SearchService(connection=store.connection, documents_provider=store.documents).retrieve('Орбита') if r.fragment == row.text)
    assert result.table_header_cells == (('Мастерская', 'Срок | дни', ''),)
    store.close()


def test_merged_table_never_exports_structured_header_mapping(tmp_path):
    doc = WordDocument(); table = doc.add_table(rows=2, cols=3)
    _header(table.rows[0])
    for cell, value in zip(table.rows[0].cells, ('Название', 'Срок', 'Цена')):
        cell.text = value
    table.cell(1, 0).text = 'Орбита'
    table.cell(1, 1).merge(table.cell(1, 2)).text = '45'
    path = tmp_path / 'merged.docx'; doc.save(path)
    row = next(c for c in load_document(path, tmp_path, {}).chunks if c.table_row == 2)
    assert row.table_header_cells == ()


def test_search_uses_one_snapshot_when_table_changes_during_query(tmp_path):
    docs = tmp_path / 'docs'; docs.mkdir(); path = docs / 'table.docx'
    def write_table(heading):
        doc = WordDocument(); table = doc.add_table(rows=2, cols=2)
        _header(table.rows[0]); table.cell(0, 0).text = 'Название'; table.cell(0, 1).text = heading
        table.cell(1, 0).text = 'Орбита'; table.cell(1, 1).text = '45'
        doc.save(path)
    write_table('Стоимость')
    reader = PersistentStore(tmp_path / 'index.sqlite', docs); reader.sync()
    writer = PersistentStore(tmp_path / 'index.sqlite', docs)
    def interleaved_documents():
        snapshot = reader.documents()
        write_table('Залог')
        assert writer.sync().updated == ['table.docx']
        return snapshot
    service = SearchService(connection=reader.connection, documents_provider=interleaved_documents)
    # The old snapshot does not contain "Залог"; returning a row with an old
    # "Стоимость" header for a match from the new index would be misleading.
    assert service.search('Залог') == []
    assert SearchService(connection=reader.connection, documents_provider=reader.documents).search('Залог')
    writer.close(); reader.close()


def test_previous_structure_version_migrates_atomically_after_write_failure(tmp_path):
    docs = tmp_path / 'docs'; docs.mkdir(); make_table(docs / 'table.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs); store.sync()
    with store.connection:
        store.connection.execute('UPDATE extraction_versions SET version=2 WHERE document_id=?', ('table.docx',))
        store.connection.execute("CREATE TRIGGER reject_structure BEFORE INSERT ON chunk_structure BEGIN SELECT RAISE(ABORT, 'disk write failed'); END")
    original_chunks = store.connection.execute('SELECT rowid, * FROM chunks ORDER BY rowid').fetchall()
    original_structure = store.connection.execute('SELECT * FROM chunk_structure ORDER BY chunk_rowid').fetchall()
    assert store.sync().failed == ['table.docx']
    assert store.connection.execute('SELECT rowid, * FROM chunks ORDER BY rowid').fetchall() == original_chunks
    assert store.connection.execute('SELECT * FROM chunk_structure ORDER BY chunk_rowid').fetchall() == original_structure
    assert store.connection.execute('SELECT version FROM extraction_versions').fetchone() == (2,)
    with store.connection:
        store.connection.execute('DROP TRIGGER reject_structure')
    assert store.sync().updated == ['table.docx']
    orbit = next(c for c in store.documents()['table.docx'].chunks if c.table_row == 2)
    assert orbit.table_header_cells == (('Мастерская', 'Срок, дней', 'Мест'),)
    assert store.sync().unchanged == ['table.docx']
    store.close()


def test_equal_rows_keep_distinct_structured_headers_in_model_and_answer(tmp_path):
    doc = WordDocument()
    for heading in (('А | Б', 'В'), ('А', 'Б | В')):
        table = doc.add_table(rows=2, cols=2)
        _header(table.rows[0])
        for cell, value in zip(table.rows[0].cells, heading): cell.text = value
        for cell, value in zip(table.rows[1].cells, ('Орбита', '12')): cell.text = value
    docs = tmp_path / 'docs'; docs.mkdir(); doc.save(docs / 'tables.docx')
    store = PersistentStore(tmp_path / 'index.sqlite', docs); store.sync()
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    class SelectRows:
        def create_chat_completion(self, *, messages, **kwargs):
            rows = [s for s in json.loads(messages[1]['content'])['sources'] if s.get('table_cells') == ['Орбита', '12']]
            assert {tuple(s['table_header_cells'][0]) for s in rows} == {('А | Б', 'В'), ('А', 'Б | В')}
            assert len({s['table_index'] for s in rows}) == 2
            return {'choices': [{'message': {'content': json.dumps({'evidence': [s['id'] for s in rows]})}}]}
    answer = RAGAnswerer('unused', model_factory=lambda **kw: SelectRows()).answer_with_sources('Орбита', service.retrieve('Орбита'))
    assert len(answer.sources) == 2
    assert {s.table_header_cells for s in answer.sources} == {(('А | Б', 'В'),), (('А', 'Б | В'),)}
    assert answer.text.count('Орбита | 12') == 2
    from documents_bot.telegram.handlers import format_results, _source_blocks
    html = format_results(answer.sources)
    assert html.count('Орбита | 12') == 2
    assert all(header in html for header in ('А | Б | В',))
    assert all('Орбита | 12' in _source_blocks(row)[0] for row in answer.sources)
    import asyncio
    from aiogram import Bot
    from aiogram.types import Update
    from documents_bot.telegram.handlers import create_dispatcher
    async def exercise():
        dispatcher = create_dispatcher(service, answerer=RAGAnswerer('unused', model_factory=lambda **kw: SelectRows()), default_mode='rag')
        bot = Bot('123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi')
        messages = []
        async def send(bot, method, **kwargs):
            messages.append(method.text)
            return True
        bot.session.make_request = send
        try:
            update = Update.model_validate({'update_id': 1, 'message': {'from': {'id': 123, 'is_bot': False, 'first_name': 'Test'}, 'message_id': 1, 'date': 1700000000, 'chat': {'id': 123, 'type': 'private'}, 'text': 'Орбита'}})
            await dispatcher.feed_update(bot, update)
        finally:
            await bot.session.close()
        text = '\n'.join(messages)
        assert text.count('А | Б | В') == 2 and text.count('Орбита | 12') == 2
    asyncio.run(exercise())
    store.close()


def _content_control_document(path):
    doc = WordDocument()
    before = doc.add_paragraph('beforemarker')
    wrapped = doc.add_paragraph('wrappedmarker')
    table = doc.add_table(rows=2, cols=2)
    _header(table.rows[0])
    for cell, text in zip(table.rows[0].cells, ('Название', 'Количество')):
        cell.text = text
    for cell, text in zip(table.rows[1].cells, ('cellmarker', '12')):
        cell.text = text
    outer = OxmlElement('w:sdt')
    props = OxmlElement('w:sdtPr')
    alias = OxmlElement('w:alias')
    alias.set(qn('w:val'), 'hiddenpropertymarker')
    props.append(alias)
    outer.append(props)
    contents = OxmlElement('w:sdtContent')
    outer.append(contents)
    contents.append(wrapped._p)
    inner = OxmlElement('w:sdt')
    inner_contents = OxmlElement('w:sdtContent')
    inner_contents.append(table._tbl)
    inner.append(inner_contents)
    contents.append(inner)
    before._p.addnext(outer)
    doc.add_paragraph('aftermarker')
    second = doc.add_table(rows=2, cols=2)
    _header(second.rows[0])
    for cell, text in zip(second.rows[0].cells, ('Категория', 'Срок')):
        cell.text = text
    for cell, text in zip(second.rows[1].cells, ('secondcellmarker', '30')):
        cell.text = text
    doc.save(path)


def test_word_content_controls_are_indexed_in_order(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    _content_control_document(docs / 'wrapped.docx')
    (docs / 'metadata.json').write_text(json.dumps({'wrapped.docx': {'download_url': 'https://example.test/wrapped.docx'}}), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert store.sync().imported == ['wrapped.docx']
        loaded = store.documents()['wrapped.docx']
        text = '\n'.join(chunk.text for chunk in loaded.chunks)
        assert text.index('beforemarker') < text.index('wrappedmarker') < text.index('cellmarker') < text.index('aftermarker') < text.index('secondcellmarker')
        assert 'hiddenpropertymarker' not in text
        first = next(c for c in loaded.chunks if c.table_cells and c.table_cells[0] == 'cellmarker')
        second = next(c for c in loaded.chunks if c.table_cells and c.table_cells[0] == 'secondcellmarker')
        assert (first.table_index, second.table_index) == (1, 2)
        assert first.table_header_cells == (('Название', 'Количество'),)
        assert [(snapshot.table_index, snapshot.rows[1][0]) for snapshot in loaded.table_snapshots] == [(1, 'cellmarker'), (2, 'secondcellmarker')]
        assert all(not snapshot.complete for snapshot in loaded.table_snapshots)
        assert all(snapshot.outside_text == ('beforemarker', 'wrappedmarker', 'aftermarker') for snapshot in loaded.table_snapshots)
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        for marker in ('wrappedmarker', 'cellmarker', 'secondcellmarker'):
            match = service.search(marker)[0]
            assert match.id == 'wrapped.docx' and match.page is None
            assert match.download_url == 'https://example.test/wrapped.docx'
        row = next(item for item in service.retrieve('cellmarker') if item.table_cells)
        assert row.table_index == 1 and row.table_snapshot.table_index == 1
    finally:
        store.close()


def test_word_unknown_content_wrapper_warns_without_quoting_text(tmp_path, caplog):
    doc = WordDocument()
    doc.add_paragraph('ordinarymarker')
    hidden = doc.add_paragraph('privateunhandledmarker')
    wrapper = OxmlElement('w:customXml')
    hidden._p.addprevious(wrapper)
    wrapper.append(hidden._p)
    path = tmp_path / 'unknown.docx'
    doc.save(path)
    loaded = load_document(path, tmp_path, {})
    assert any('ordinarymarker' in c.text for c in loaded.chunks)
    assert 'Пропущен неподдерживаемый элемент DOCX' in caplog.text
    assert 'unknown.docx' not in caplog.text and 'privateunhandledmarker' not in caplog.text


def test_content_control_migration_preserves_old_index_on_failure(tmp_path):
    import hashlib
    from documents_bot.core.storage import WORD_EXTRACTION_VERSION, _encode_table_snapshots
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    docs = tmp_path / 'docs'; docs.mkdir()
    word = WordDocument(); word.add_paragraph('oldwordmarker'); word.save(docs / 'wrapped.docx')
    pdf = PdfWriter(); pdf.add_blank_page(width=300, height=300)
    page = pdf.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): pdf._add_object(font)})})
    content = DecodedStreamObject(); content.set_data(b'BT /F1 12 Tf 20 250 Td (pdfcontentmarker) Tj ET')
    page[NameObject('/Contents')] = pdf._add_object(content)
    with (docs / 'rules.pdf').open('wb') as stream: pdf.write(stream)
    (docs / 'metadata.json').write_text(json.dumps({
        'wrapped.docx': {'download_url': 'https://example.test/wrapped.docx'},
        'rules.pdf': {'download_url': 'https://example.test/rules.pdf'},
    }), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite', docs)
    reader = PersistentStore(tmp_path / 'index.sqlite', docs)
    try:
        assert set(store.sync().imported) == {'wrapped.docx', 'rules.pdf'}
        search = SearchService(connection=reader.connection, documents_provider=reader.documents)
        _content_control_document(docs / 'wrapped.docx')
        digest = hashlib.sha256((docs / 'wrapped.docx').read_bytes()).hexdigest()
        with store.connection:
            store.connection.execute('UPDATE documents SET digest=? WHERE id=?', (digest, 'wrapped.docx'))
            store.connection.execute('UPDATE table_snapshots SET data=? WHERE document_id=?', (_encode_table_snapshots((), digest), 'wrapped.docx'))
            store.connection.execute('UPDATE extraction_versions SET version=? WHERE document_id=?', (WORD_EXTRACTION_VERSION - 1, 'wrapped.docx'))
        with patch('documents_bot.core.storage.load_document', side_effect=ValueError('broken')):
            report = store.sync()
        assert report.failed == ['wrapped.docx'] and report.unchanged == ['rules.pdf']
        old = search.search('oldwordmarker')[0]
        assert old.page is None and old.download_url == 'https://example.test/wrapped.docx'
        assert not search.search('wrappedmarker')
        pdf_result = search.search('pdfcontentmarker')[0]
        assert pdf_result.page == 2 and pdf_result.download_url == 'https://example.test/rules.pdf'
        report = store.sync()
        assert report.updated == ['wrapped.docx'] and report.unchanged == ['rules.pdf']
        new = search.search('wrappedmarker')[0]
        assert new.page is None and new.download_url == 'https://example.test/wrapped.docx'
        assert search.search('cellmarker') and not search.search('oldwordmarker')
        assert set(store.sync().unchanged) == {'wrapped.docx', 'rules.pdf'}
    finally:
        reader.close(); store.close()


def test_unsupported_inline_and_malformed_content_controls_are_reported(tmp_path, caplog):
    doc = WordDocument()
    paragraph = doc.add_paragraph('visiblemarker')
    inline = OxmlElement('w:sdt')
    content = OxmlElement('w:sdtContent')
    run = OxmlElement('w:r'); text = OxmlElement('w:t'); text.text = 'inlinesecretmarker'
    run.append(text); content.append(run); inline.append(content)
    paragraph._p.append(inline)
    malformed = OxmlElement('w:sdt')
    paragraph._p.addnext(malformed)
    path = tmp_path / 'malformed.docx'
    doc.save(path)
    loaded = load_document(path, tmp_path, {})
    assert any('visiblemarker' in chunk.text for chunk in loaded.chunks)
    assert 'Пропущен неподдерживаемый элемент DOCX' in caplog.text
    assert 'malformed.docx' not in caplog.text and 'inlinesecretmarker' not in caplog.text
