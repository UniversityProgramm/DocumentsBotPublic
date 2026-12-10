import json
import logging
import tempfile
import unittest
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from documents_bot.core.importer import load_documents, split_paragraphs
from documents_bot.core.search import SearchService
from documents_bot.telegram.handlers import format_results

ROOT = Path(__file__).resolve().parents[1]


def make_pdf(path, texts):
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=300, height=300)
        if text:
            font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
            page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
            content = DecodedStreamObject()
            content.set_data(f'BT /F1 12 Tf 20 250 Td ({text}) Tj ET'.encode('ascii'))
            page[NameObject('/Contents')] = writer._add_object(content)
    with path.open('wb') as stream:
        writer.write(stream)


class DocumentBotTests(unittest.TestCase):
    def test_chunk_boundaries_and_long_paragraphs(self):
        parts = split_paragraphs(['a' * 350, 'b' * 420, 'c' * 300])
        self.assertEqual(parts, ['a' * 350 + '\n\n' + 'b' * 420, 'c' * 300])
        parts = split_paragraphs(['First sentence. ' + 'word ' * 300 + 'z' * 1100])
        self.assertTrue(all(0 < len(part) <= 1000 for part in parts))
        self.assertTrue('First sentence.' in parts[0])
        self.assertEqual(''.join(''.join(parts).split()), ''.join(('First sentence. ' + 'word ' * 300 + 'z' * 1100).split()))

    def test_mixed_formats_page_aliases_ranking_and_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_pdf(root / 'rules.pdf', ['nothing here', 'internshipmarker pdf unique phrase', ''])
            (root / 'sample.docx').write_bytes((ROOT / 'tests/fixtures/sample.docx').read_bytes())
            (root / 'metadata.json').write_text(json.dumps({
                'rules.pdf': {'title': 'Правила практики', 'aliases': ['академ', 'академа'], 'download_url': 'https://example.org/rules.pdf'},
                'sample.docx': {'title': 'Зачетная книжка', 'aliases': []}
            }, ensure_ascii=False), encoding='utf-8')
            with self.assertLogs('documents_bot.core.importer', level=logging.WARNING) as logs:
                docs = load_documents(root)
            self.assertTrue(any('нет извлекаемого текста' in line.lower() for line in logs.output))
            self.assertTrue(all('rules.pdf' not in line for line in logs.output))
            service = SearchService(docs)
            both = service.search('internshipmarker')
            self.assertEqual({result.id for result in both}, {'rules.pdf', 'sample.docx'})
            pdf = next(result for result in both if result.id == 'rules.pdf')
            docx = next(result for result in both if result.id == 'sample.docx')
            self.assertEqual(pdf.page, 2)
            self.assertIsNone(docx.page)
            self.assertIn('internshipmarker', docx.excerpt)
            self.assertEqual(service.search('как взять академ?')[0].id, 'rules.pdf')
            self.assertEqual(service.search('"зачетная книжка"')[0].id, 'sample.docx')
            self.assertEqual(service.search('pdf unique phrase')[0].id, 'rules.pdf')
            self.assertEqual(service.search('зачетную')[0].id, 'sample.docx')
            message = format_results(both)
            self.assertIn('Страница: 2', message)
            self.assertIn('https://example.org/rules.pdf', message)
            self.assertIn('Ссылка пока недоступна', message)
            self.assertEqual(message.count('Страница:'), 1)
            self.assertEqual(service.search('как где в'), [])
            self.assertEqual(service.search('noresultxyz'), [])
            self.assertIn('уточн', format_results([]).lower())

    def test_mixed_content_search_keeps_both_direct_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_pdf(root / 'rules.pdf', ['unrelated', 'internshipmarker'])
            (root / 'sample.docx').write_bytes((ROOT / 'tests/fixtures/sample.docx').read_bytes())
            urls = {'rules.pdf': 'https://example.org/rules.pdf',
                    'sample.docx': 'https://example.org/sample.docx'}
            (root / 'metadata.json').write_text(json.dumps({
                name: {'download_url': url} for name, url in urls.items()
            }), encoding='utf-8')
            service = SearchService(load_documents(root))
            try:
                results = service.search('internshipmarker')
                self.assertEqual({result.id for result in results}, set(urls))
                self.assertEqual({result.id: result.page for result in results},
                                 {'rules.pdf': 2, 'sample.docx': None})
                self.assertEqual({result.id: result.download_url for result in results}, urls)
                message = format_results(results)
                for url in urls.values():
                    self.assertIn(url, message)
            finally:
                service.connection.close()

    def test_docx_body_order_and_table(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sample.docx').write_bytes((ROOT / 'tests/fixtures/sample.docx').read_bytes())
            doc = load_documents(root)[0]
            text = '\n'.join(chunk.text for chunk in doc.chunks)
            self.assertLess(text.index('деканате'), text.index('internshipmarker'))
            self.assertLess(text.index('internshipmarker'), text.index('заключительный'))
            self.assertTrue(all(chunk.page is None for chunk in doc.chunks))

    def test_limit_and_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from docx import Document
            for i in range(5):
                doc = Document()
                for _ in range(4):
                    doc.add_paragraph(('needle ' + 'padding ' * 100))
                doc.save(root / f'{i}.docx')
            results = SearchService(load_documents(root)).search('needle')
            self.assertEqual(len(results), 3)
            self.assertEqual(len({result.id for result in results}), 3)
            self.assertTrue(all('needle' in result.excerpt for result in results))

    def test_real_pdfs_and_word_content_together(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for source in (ROOT / 'documents').glob('*.pdf'):
                shutil.copyfile(source, root / source.name)
            shutil.copyfile(ROOT / 'tests/fixtures/sample.docx', root / 'sample.docx')
            service = SearchService(load_documents(root))
            results = service.search('нормативные')
            self.assertTrue(any(result.id.endswith('.pdf') for result in results))
            self.assertTrue(any(result.id.endswith('.docx') for result in results))
            for result in results:
                self.assertIn('нормативные', result.excerpt.lower())
                if result.id.endswith('.pdf'):
                    from pypdf import PdfReader
                    page_text = PdfReader(root / result.id).pages[result.page - 1].extract_text()
                    self.assertIn('нормативные', page_text.lower())
                else:
                    self.assertIsNone(result.page)

    def test_excerpt_uses_the_best_fragment_and_escapes_html(self):
        from documents_bot.core.models import Chunk, Document
        doc = Document('one', 'Правила <студента>', (), 'https://example.org/?a=1&b=2', (
            Chunk('one', 'filler ' * 150, 1),
            Chunk('one', 'filler ' * 80 + 'uniqueword' + ' more' * 100, 4),
        ))
        result = SearchService([doc]).search('"uniqueword"!?')[0]
        self.assertEqual(result.page, 4)
        self.assertIn('uniqueword', result.excerpt)
        self.assertLessEqual(len(result.excerpt), 282)
        formatted = format_results([result])
        self.assertIn('Правила &lt;студента&gt;', formatted)
        self.assertIn('a=1&amp;b=2', formatted)

    def test_title_and_alias_weighted_above_body(self):
        from documents_bot.core.models import Chunk, Document
        docs = [
            Document('body', 'Other', (), None, (Chunk('body', 'uniquezz'),)),
            Document('alias', 'Other', ('uniquezz',), None, (Chunk('alias', 'filler'),)),
            Document('title', 'uniquezz', (), None, (Chunk('title', 'filler'),)),
        ]
        self.assertEqual([result.id for result in SearchService(docs).search('uniquezz')], ['title', 'alias', 'body'])

    def test_actual_pdfs_and_content_search(self):
        docs = load_documents(ROOT / 'documents')
        service = SearchService(docs)
        for code, title in (
            ('014', 'Практика ВО · СТО 014–2025'),
            ('020', 'Практика СПО · СТО 020–2025'),
            ('006', 'Оформление учебных документов · СТО 006–2025'),
        ):
            result = service.search(f'СТО {code}')[0]
            self.assertIn(f'СТО {code}', result.id)
            self.assertIn(f'<b>{title}</b>', format_results([result]))
        results = service.search('нормативные документы')
        self.assertTrue(results)
        self.assertTrue(all(result.page is not None for result in results))
        for result in results:
            self.assertIn(result.excerpt.strip('…'), next(chunk.text for doc in docs if doc.id == result.id for chunk in doc.chunks if chunk.page == result.page and result.excerpt.strip('…') in chunk.text))


if __name__ == '__main__':
    unittest.main()


@pytest.fixture(scope='module')
def practice_search():
    service = SearchService(load_documents(ROOT / 'documents'))
    try:
        yield service
    finally:
        service.connection.close()


def test_practice_diary_question_ranks_practice_documents_first(practice_search):
    results = practice_search.search('Что должно быть в дневнике практики?')
    assert ['014' in results[0].id, '020' in results[1].id] == [True, True]
    assert [results[0].page, results[1].page] == [12, 11]
    assert all('дневник' in result.excerpt.lower() for result in results[:2])


def test_real_pdf_recovers_split_words_and_punctuation_from_layout():
    import re
    docs = load_documents(ROOT / 'documents')
    doc = next(doc for doc in docs if '014' in doc.id)
    page = ' '.join(chunk.text for chunk in doc.chunks if chunk.page == 12)
    page = re.sub(r'\s+', ' ', page)
    assert 'Форма дневника практики для обучающихся Медицинского института' in page
    assert '(как отдельный документ).' in page
    assert 'без включения в общую нумерацию страниц' in page
    assert 'выполненных в период практики, все дни' in page


def test_pdf_spacing_repair_requires_unambiguous_matching_layout():
    from documents_bot.core.importer import _repair_pdf_spacing

    plain = 'Он и не ушёл. Это при каз и днев ник. (Текст) .\nВторая строка.'
    layout = 'Он и не ушёл. Это при каз и дневник. (Текст).\nВторая строка.'
    assert _repair_pdf_spacing(plain, layout) == 'Он и не ушёл. Это при каз и дневник. (Текст).\nВторая строка.'
    assert _repair_pdf_spacing('Текст о днев нике здесь.', 'Текст о дневнике иначе.') == 'Текст о днев нике здесь.'
    assert _repair_pdf_spacing('Текст о днев нике здесь.', 'Текст о дневнике здесь. Текст о дневнике здесь.') == 'Текст о днев нике здесь.'
    assert _repair_pdf_spacing('В тексте не более трёх строк.', 'Втексте неболее трёх строк.') == 'В тексте не более трёх строк.'
    assert _repair_pdf_spacing('В то время документ был готов.', 'Вто время документ был готов.') == 'В то время документ был готов.'


def test_pdf_layout_failure_retains_the_original_page(monkeypatch, tmp_path):
    import documents_bot.core.importer as importer

    class Page:
        def extract_text(self, **kwargs):
            if kwargs:
                raise ValueError('layout unavailable')
            return 'Исходный текст страницы.'

    monkeypatch.setattr(importer, 'PdfReader', lambda path: type('Reader', (), {'pages': [Page()]})())
    chunks = list(importer._pdf_chunks(tmp_path / 'document.pdf', 'document.pdf'))
    assert [(chunk.text, chunk.page) for chunk in chunks] == [('Исходный текст страницы.', 1)]


def test_cleaned_pdf_text_reaches_rag_with_source_page_and_url(practice_search):
    from documents_bot.ai.rag import RAGAnswerer

    class Model:
        def create_chat_completion(self, **kwargs):
            payload = json.loads(kwargs['messages'][1]['content'])
            source = next(item for item in payload['sources']
                          if item['page'] == 12 and 'обучающихся Медицинского института' in item['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [source['id']]})}}]}

    question = 'дневник прикладывается к отчёту обучающегося 014'
    sources = practice_search.retrieve(question)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(question, sources)
    assert 'Форма дневника практики для обучающихся Медицинского института' in answer.text
    assert '(как отдельный документ).' in answer.text
    assert len(answer.sources) == 1
    assert answer.sources[0].page == 12
    assert answer.sources[0].download_url


def test_existing_pdf_is_reextracted_once_and_failed_retry_keeps_old_index(tmp_path, monkeypatch):
    import documents_bot.core.storage as storage

    root = tmp_path / 'documents'
    root.mkdir()
    make_pdf(root / 'rules.pdf', ['internshipmarker'])
    (root / 'sample.docx').write_bytes((ROOT / 'tests/fixtures/sample.docx').read_bytes())
    store = storage.PersistentStore(tmp_path / 'index.sqlite3', root)
    try:
        store.sync()
        before = store.documents()['rules.pdf']
        store.connection.execute('DELETE FROM extraction_versions WHERE document_id=?', ('rules.pdf',))
        store.connection.commit()
        with monkeypatch.context() as context:
            context.setattr(storage, 'load_document', lambda *args: (_ for _ in ()).throw(OSError('read failed')))
            failed = store.sync()
        assert failed.failed == ['rules.pdf']
        assert store.documents()['rules.pdf'] == before
        assert store.connection.execute('SELECT version FROM extraction_versions WHERE document_id=?', ('rules.pdf',)).fetchone() is None
        retried = store.sync()
        assert retried.updated == ['rules.pdf']
        assert retried.unchanged == ['sample.docx']
        after = store.documents()['rules.pdf']
        assert [(c.text, c.page) for c in after.chunks] == [(c.text, c.page) for c in before.chunks]
        assert 'rules.pdf' in store.sync().unchanged
    finally:
        store.close()


@pytest.mark.parametrize('query', [
    'шаблон дневника практики',
    'где скачать бланк дневника практики',
    'форма дневника практики',
])
def test_diary_form_returns_both_practice_forms(practice_search, query):
    results = practice_search.search(query)
    assert {('014' if '014' in result.id else '020', result.page) for result in results} == {
        ('014', 22), ('020', 22),
    }
    assert all('Форма дневника практики' in result.fragment for result in results)
    assert all(result.download_url for result in results)


@pytest.mark.parametrize('query', [
    'Где скачать бланк дневника практики СПО и что вносить каждый день?',
    'Найди форму дневника практики СПО. Что записывают в графе содержания?',
])
def test_diary_form_and_content_question_preserve_both_parts(practice_search, query):
    from documents_bot.ai.rag import RAGAnswerer

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            chosen = [p['id'] for p in passages if 'Форма дневника практики' in p['excerpt']]
            assert chosen
            return {'choices': [{'message': {'content': json.dumps({'evidence': chosen})}}]}

    results = practice_search.retrieve(query)
    assert any(p.form_title and p.page == 22 for p in results)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(query, results)
    assert 'Форма дневника практики' in answer.text
    assert 'основные виды деятельности' in answer.text
    if 'каждый день' in query:
        assert 'записи о выполненных работах' in answer.text.lower()
        assert 'все дни периода практики' in answer.text
        assert 'хронологическом порядке' in answer.text
    assert {p.page for p in answer.sources} == {11, 22}
    assert all(p.download_url and 'СТО 020' in p.id for p in answer.sources)


@pytest.mark.parametrize(('query', 'standard'), [
    ('бланк дневника практики для колледжа', '020'),
    ('шаблон дневника практики СПО', '020'),
    ('бланк дневника практики ВО', '014'),
    ('бланк дневника практики во', '014'),
])
def test_diary_form_respects_education_level(practice_search, query, standard):
    results = practice_search.search(query)
    assert len(results) == 1
    assert f'СТО {standard}' in results[0].id
    assert results[0].page == 22


def test_diary_fill_instructions_remain_searchable(practice_search):
    results = practice_search.search('как заполнять дневник практики')
    assert [(result.id.split('СТО ')[1][:3], result.page) for result in results[:2]] == [
        ('014', 12), ('020', 11),
    ]


def test_form_metadata_survives_sync_and_updates_without_reimport(tmp_path):
    import shutil
    from documents_bot.core.storage import PersistentStore

    source = next((ROOT / 'documents').glob('*СТО 020*.pdf'))
    shutil.copyfile(source, tmp_path / source.name)
    shutil.copyfile(ROOT / 'tests/fixtures/sample.docx', tmp_path / 'sample.docx')
    metadata = json.loads((ROOT / 'documents/metadata.json').read_text(encoding='utf-8'))
    from unicodedata import normalize
    metadata = {source.name: next(value for key, value in metadata.items()
                                  if normalize('NFC', key) == normalize('NFC', source.name))}
    metadata_path = tmp_path / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
    store = PersistentStore(tmp_path / 'index.sqlite3', tmp_path)
    try:
        assert len(store.sync().imported) == 2
        service = SearchService(connection=store.connection, documents_provider=store.documents)
        form = service.search('бланк дневника практики СПО')[0]
        assert form.page == 22 and form.download_url == metadata[source.name]['download_url']
        assert 'Страница: 22' in format_results([form])
        word = service.search('internshipmarker')[0]
        assert word.id == 'sample.docx' and word.page is None

        metadata[source.name]['forms'][0]['page'] = 999
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
        assert store.sync().updated == [source.name]
        assert service.search('бланк дневника практики СПО')[0].page != 999

        metadata[source.name]['forms'] = []
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
        assert store.sync().updated == [source.name]
        assert service.documents_provider()[source.name].forms == ()
    finally:
        store.close()


@pytest.mark.parametrize(('query', 'standard', 'page', 'excerpt_phrase'), [
    ('Кто заполняет графу «Замечания руководителя» в дневнике практики?', '020', 11, 'заполняется рукописно'),
    ('Нумеруется ли титульный лист отчёта по практике СПО?', '020', 8, 'не нумеруется'),
    ('Что должен содержать аттестационный лист по практике СПО?', '020', 15, 'профессиональных компетенций'),
    ('Где взять форму аттестационного листа по практике в колледже?', '020', 28, 'форма аттестационного листа'),
    ('Где найти бланк путёвки на практику СПО?', '020', 17, 'форма бланка путевки'),
])
def test_practice_question_returns_relevant_excerpt(practice_search, query, standard, page, excerpt_phrase):
    results = practice_search.search(query)
    assert any(
        f'СТО {standard}' in result.id
        and result.page == page
        and excerpt_phrase in ' '.join(result.excerpt.lower().replace('ё', 'е').split())
        for result in results
    )


def test_unrelated_student_question_returns_no_documents(practice_search):
    assert practice_search.search('Как поменять пароль от вайфая в общежитии?') == []


def test_excerpt_finds_match_after_decomposed_unicode():
    from documents_bot.core.models import Chunk, Document
    text = ('е\u0308 ' * 200) + 'uniquemarker финал'
    doc = Document('unicode.docx', 'Пример', (), None, (Chunk('unicode.docx', text),))
    result = SearchService([doc]).search('uniquemarker')[0]
    assert 'uniquemarker' in result.excerpt
    assert result.excerpt.strip('…') in text

@pytest.mark.parametrize(('query', 'standard', 'page'), [
    ('Мне нужен бланк задания на практику СПО, чтобы распечатать. На какой странице искать?', '020', 19),
    ('Я из Медицинского института, студенческая практика. Скиньте бланк именно нашего дневника.', '014', 34),
    ('Найди мне образец титульного листа для отчёта о лабораторной из СТО 004.', '004', 31),
    ('Где найти бланк путёвки на практику СПО?', '020', 17),
])
def test_verified_form_pages(practice_search, query, standard, page):
    results = practice_search.retrieve(query)
    assert len(results) == 1
    assert standard in results[0].id and results[0].page == page
    assert results[0].form_title and results[0].download_url


@pytest.mark.parametrize(('query', 'standard', 'page', 'phrase'), [
    ('Кто расписывается на титульнике отчёта о практике СПО, если практика была в организации?', '020', 8, 'подписи обучающегося'),
    ('Можно ли по СТО 006 печатать учебную работу с обеих сторон листа?', '006', 27, 'двухсторонняя печать'),
])
def test_retrieve_includes_continuation_of_relevant_rule(practice_search, query, standard, page, phrase):
    results = practice_search.retrieve(query)
    assert any(standard in result.id and result.page == page and phrase in result.fragment.lower() for result in results)

@pytest.mark.parametrize(('query', 'page', 'phrase'), [
    ('По СТО 014 есть обязательный порядок, в котором надо приложить дневник, задание и анкету?', 9, 'очередность элем'),
    ('Куда девать большой кусок исходников программы в курсовой по СТО 006?', 49, 'объёмные фрагменты программного кода'),
])
def test_retrieval_passes_rule_for_conversational_question_to_model(practice_search, query, page, phrase):
    from documents_bot.ai.rag import _candidate_passages
    passages = _candidate_passages(query, practice_search.retrieve(query))
    assert any(p.page == page and phrase in p.excerpt.lower() for p in passages)

def test_medical_institute_qualifier_does_not_turn_other_forms_into_diary(practice_search):
    results = practice_search.retrieve('Нужен бланк задания для Медицинского института')
    assert all(not result.form_title or 'дневник' not in result.form_title.lower() for result in results)


def test_laboratory_form_is_available_at_both_education_levels(practice_search):
    for level in ('ВО', 'СПО'):
        results = practice_search.retrieve(f'образец титульного листа лабораторной работы СТО 004 {level}')
        assert len(results) == 1 and results[0].page == 31 and results[0].form_title

@pytest.mark.parametrize(('query', 'page', 'phrase'), [
    ('По СТО 014 есть обязательный порядок, в котором надо приложить дневник, задание и анкету?', 9, 'очередность элем'),
    ('Кто расписывается на титульнике отчёта о практике СПО, если практика была в организации?', 8, 'подписи обучающегося'),
    ('С какого дня действует новая редакция СТО 006–2025?', 2, '01.03.2026'),
])
def test_important_rule_is_among_first_candidate_passages(practice_search, query, page, phrase):
    from documents_bot.ai.rag import _candidate_passages
    passages = _candidate_passages(query, practice_search.retrieve(query))
    assert any(p.page == page and phrase in p.excerpt.lower() for p in passages[:3])

def test_two_sided_printing_exception_is_prioritized(practice_search):
    from documents_bot.ai.rag import _candidate_passages
    question = 'Можно ли по СТО 006 печатать учебную работу с обеих сторон листа?'
    passages = _candidate_passages(question, practice_search.retrieve(question))
    assert any(p.page == 27 and 'двухсторонняя печать' in p.excerpt.lower() for p in passages[:3])


def test_printing_on_reverse_finds_two_sided_printing_rule(practice_search):
    from documents_bot.ai.rag import _candidate_passages
    question = 'Можно ли распечатать учебную работу с оборотом по СТО 006?'
    passages = _candidate_passages(question, practice_search.retrieve(question))
    assert any(p.page == 27 and 'двухсторонняя печать' in p.excerpt.lower() for p in passages[:3])


def test_turnover_without_printing_does_not_expand_to_two_sided():
    from documents_bot.core.search import expand_query, tokens
    words = tokens('Кто управляет оборотом документов в учебной работе?')
    assert 'двухсторонняя' not in expand_query(words)


def test_retrieve_college_practice_excludes_higher_education_standard(practice_search):
    results = practice_search.retrieve('Чьи подписи нужны на первой странице отчёта колледжа по практике в организации?')
    assert any('СТО 020' in item.id and item.page == 8 for item in results)
    assert all('СТО 014' not in item.id for item in results)


def test_retrieve_comparison_preserves_both_education_levels(practice_search):
    results = practice_search.retrieve('Где хранят отчёты по практике в колледже и в вузе?')
    assert any('СТО 020' in item.id and item.page == 7 for item in results)
    assert any('СТО 014' in item.id and item.page == 8 for item in results)


def test_retrieve_unspecified_standard_does_not_substitute_another_revision(practice_search):
    assert not practice_search.retrieve('СТО 006–2023: какой размер подстрочных сносок?')
    assert not practice_search.retrieve('СТО 999–2025: какой размер подстрочных сносок?')


@pytest.mark.parametrize('question', [
    'По СТО 006 как нумеровать сноски и ставится ли точка после текста сноски?',
    'Сноски имеют общую нумерацию или на каждой странице отдельно? Нужна ли в конце точка? По СТО 006.',
])
def test_footnote_paraphrases_retrieve_both_rules_from_real_standard(practice_search, question):
    from documents_bot.ai.rag import RAGAnswerer

    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        question, practice_search.retrieve(question))
    assert 'Сноски нумеруются в пределах одной страницы' in answer.text
    assert 'В конце сноски ставят точку' in answer.text
    assert 'примечан' not in answer.text.lower()
    assert 'таблиц' not in answer.text.lower()
    assert all(p.page == 45 and p.download_url and 'СТО 006' in p.id for p in answer.sources)


@pytest.mark.parametrize('question', [
    'Разрешено отделить целую часть от дробной точкой? Какие ограничения у разделителя по СТО 006?',
    'По СТО 006 можно ли вместо запятой ставить точку между целой и дробной частью и какие условия?',
    'Какие требования к десятичному разделителю и допустима ли точка в дробях по СТО 006?',
])
def test_decimal_separator_preserves_permission_and_both_conditions(practice_search, question):
    from documents_bot.ai.rag import RAGAnswerer

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            selected = next(p['id'] for p in passages if 'допустимо использовать точку' in p['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [selected]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        question, practice_search.retrieve(question))
    assert 'допустимо использовать точку' in answer.text
    assert 'быть единым внутри всего документа' in answer.text
    assert 'не создавать двусмысленности' in answer.text
    assert 'Округление числовых значений' not in answer.text
    assert all(p.page == 48 and p.download_url and 'СТО 006' in p.id for p in answer.sources)


def test_cross_page_regulation_preserves_both_pages_and_omits_next_clause(practice_search):
    from documents_bot.ai.rag import RAGAnswerer

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            payload = json.loads(messages[1]['content'])
            rule = next(passage for passage in payload['sources'] if passage['excerpt'].startswith('7.8.3'))
            assert rule['page'] == 22
            assert rule['continuation']['page'] == 23
            assert 'расчётными схемами' in rule['continuation']['excerpt']
            assert '7.8.4' not in rule['continuation']['excerpt']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [rule['id']]})}}]}

    query = 'Чем надо пояснять расчёты и представление единиц величин по СТО 006?'
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: Model())
    answer = answerer.answer_with_sources(query, practice_search.retrieve(query))
    assert answer is not None
    assert [source.page for source in answer.sources] == [22, 23]
    assert all(source.download_url and 'СТО 006' in source.id for source in answer.sources)
    assert '7.8.4' not in answer.text


def test_illustration_rule_found_from_continuation_keeps_both_pages(practice_search):
    from documents_bot.ai.rag import _candidate_passages, RAGAnswerer

    query = 'По СТО 004 как оформить название и пояснение к рисунку, который пришлось разбить между несколькими листами, и какие слова писать под частями?'
    passages = _candidate_passages(query, practice_search.retrieve(query))
    rule = next(p for p in passages if p.page == 20 and p.continuation is not None and '8.5.3' in p.excerpt)
    assert rule.continuation.page == 21
    assert 'Рисунок__, лист__' in rule.continuation.text
    assert '8.5.4' not in rule.continuation.text
    assert not any(p.page == 21 and p.excerpt.startswith('из страниц, на которых расположены иллюстрации') for p in passages)

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            items = json.loads(messages[1]['content'])['sources']
            selected = next(p for p in items if p['page'] == 20 and '8.5.3' in p['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [selected['id']]})}}]}

    answer = RAGAnswerer('model', model_factory=lambda **kwargs: Model()).answer_with_sources(query, practice_search.retrieve(query))
    assert [s.page for s in answer.sources] == [20, 21]
    assert all(s.download_url for s in answer.sources)
    assert '8.5.4' not in answer.text


def test_cross_page_match_skips_separate_page_header():
    from documents_bot.core.models import Chunk, Document
    from documents_bot.ai.rag import _candidate_passages

    chunks = (Chunk('d', '8.5.3 Рисунок размещают на первой странице, пояснения – на любой', 20),
              Chunk('d', 'ФГБОУ ВО университет Лист 21 Всего листов 35', 21),
              Chunk('d', 'из страниц; слово «Жирафзебра» пишут внизу. 8.5.4 Другой пункт.', 21))
    search = SearchService([Document('d', 'Документ', (), None, chunks)])
    question = 'Как пишут жирафзебра?'
    passages = _candidate_passages(question, search.retrieve(question))
    rule = next(p for p in passages if p.page == 20 and p.continuation)
    assert rule.continuation.page == 21
    assert 'Жирафзебра' in rule.continuation.text
    assert '8.5.4' not in rule.continuation.text
