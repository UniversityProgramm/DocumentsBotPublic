"""Regression controls for retrieving practice-report page limits."""

import json
from pathlib import Path

import pytest
from docx import Document as WordDocument

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.importer import load_document, load_documents
from documents_bot.core.search import SearchService, normalize


ROOT = Path(__file__).resolve().parents[1]
WORD_URL = 'https://example.org/workshop.docx'


@pytest.fixture(scope='module')
def mixed_search(tmp_path_factory):
    root = tmp_path_factory.mktemp('case217')
    path = root / 'workshop.docx'
    doc = WordDocument()
    doc.add_heading('Регламент учебного центра', 0)
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = 'Бронирование учебной мастерской для пайки'
    table.cell(0, 1).text = (
        'Заявку подают не позднее чем за три рабочих дня через журнал заявок '
        'учебного центра. Подтверждение получает автор заявки.'
    )
    doc.save(path)
    word = load_document(path, root, {'download_url': WORD_URL})
    service = SearchService([*load_documents(ROOT / 'documents'), word])
    try:
        yield service
    finally:
        service.connection.close()


class SelectMatching:
    def __init__(self, predicate):
        self.predicate = predicate
        self.sources = []

    def create_chat_completion(self, *, messages, **kwargs):
        self.sources = json.loads(messages[1]['content'])['sources']
        ids = [p['id'] for p in self.sources if self.predicate(p)]
        return {'choices': [{'message': {'content': json.dumps({'evidence': ids[:1]})}}]}


def contains_limit_rule(passage):
    return 'данным стандартом не устанавливается' in normalize(passage['excerpt'])


@pytest.mark.parametrize('question', [
    'Сколько приложению «Дневник практики» дают страниц максимум по правилам СПО?',
    'Сколько страниц максимум в дневнике практики СПО?',
    'Есть ли предел по количеству страниц дневника практики СПО?',
])
def test_practice_diary_page_limit_reaches_model_and_keeps_source(mixed_search, question):
    model = SelectMatching(lambda p: p['page'] == 7 and contains_limit_rule(p))
    context = mixed_search.retrieve(question)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, context)
    assert any(p['page'] == 7 and contains_limit_rule(p) for p in model.sources)
    assert any('СТО 020' in p.id and p.page == 7 and 'не устанавливается' in normalize(p.fragment or '')
               for p in context)
    assert answer is not None and not answer.insufficient
    assert 'данным стандартом не устанавливается' in normalize(answer.text)
    assert all('СТО 020' in p.id and p.page == 7 and p.download_url for p in answer.sources)


def test_practice_diary_page_limit_survives_empty_model_selection(mixed_search):
    question = 'Сколько приложению «Дневник практики» дают страниц максимум по правилам СПО?'
    model = SelectMatching(lambda p: False)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, mixed_search.retrieve(question))
    assert any(p['page'] == 7 and contains_limit_rule(p) for p in model.sources)
    assert answer and not answer.insufficient
    assert 'данным стандартом не устанавливается' in normalize(answer.text)
    assert all('СТО 020' in p.id and p.page == 7 and p.download_url for p in answer.sources)


def test_page_numbering_question_keeps_diary_rule(mixed_search):
    question = 'Сколько страниц дневника практики СПО нужно включить в общую нумерацию отчёта?'
    model = SelectMatching(lambda p: p['page'] == 11 and 'без включения в общую нумерацию' in normalize(p['excerpt']))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, mixed_search.retrieve(question))
    assert 'без включения в общую нумерацию' in normalize(answer.text)
    assert all('СТО 020' in p.id and p.page == 11 and p.download_url for p in answer.sources)


def test_workshop_page_limit_has_no_practice_report_rule_as_answer(mixed_search):
    question = 'Какое максимальное количество страниц журнала заявок на пайку в учебном центре?'
    model = SelectMatching(lambda p: False)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, mixed_search.retrieve(question))
    assert model.sources and model.sources[0]['title'] == 'workshop'
    assert answer.insufficient and not answer.sources


def test_specific_word_diary_limit_stays_ahead_of_general_practice_standard(tmp_path):
    path = tmp_path / 'diary.docx'
    doc = WordDocument()
    doc.add_paragraph('Дневник практики СПО учебного центра. Максимум страниц дневника практики — 12.')
    doc.save(path)
    word = load_document(path, tmp_path, {
        'title': 'Дневник практики СПО учебного центра', 'download_url': WORD_URL,
    })
    service = SearchService([*load_documents(ROOT / 'documents'), word])
    try:
        question = 'Сколько страниц максимум в дневнике практики СПО учебного центра?'
        for predicate in (lambda p: p['page'] is None and '12' in p['excerpt'], lambda p: False):
            model = SelectMatching(predicate)
            answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
                question, service.retrieve(question))
            assert model.sources and model.sources[0]['title'] == 'Дневник практики СПО учебного центра'
            assert answer and not answer.insufficient
            assert answer.sources[0].id == 'diary.docx' and answer.sources[0].page is None
            assert answer.sources[0].download_url == WORD_URL
            assert '12' in answer.text
    finally:
        service.connection.close()


def test_higher_education_query_excludes_spo_standard_and_preserves_rule(mixed_search):
    question = 'Сколько страниц допускается в отчётности по практике в вузе?'
    context = mixed_search.retrieve(question)
    model = SelectMatching(lambda p: p['page'] == 8 and contains_limit_rule(p))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, context)
    assert all('СТО 020' not in p.id for p in context)
    assert any(p['page'] == 8 and contains_limit_rule(p) for p in model.sources)
    assert answer and not answer.insufficient
    assert all('СТО 014' in p.id and p.page == 8 and p.download_url for p in answer.sources)


def test_missing_old_standard_revision_is_not_replaced(mixed_search):
    assert not mixed_search.retrieve('СТО 006–2022: сколько страниц должно быть в курсовой?')


@pytest.fixture(scope='module')
def mixed_with_private_diary(tmp_path_factory):
    root = tmp_path_factory.mktemp('private-diary')
    path = root / 'diary.docx'
    doc = WordDocument()
    doc.add_paragraph('Дневник практики СПО учебного центра. Максимум страниц дневника практики — 12.')
    doc.save(path)
    word = load_document(path, root, {
        'title': 'Дневник практики СПО учебного центра', 'download_url': WORD_URL,
    })
    service = SearchService([*load_documents(ROOT / 'documents'), word])
    try:
        yield service
    finally:
        service.connection.close()


@pytest.mark.parametrize('question', [
    'Сколько приложению «Дневник практики» дают страниц максимум по правилам СПО?',
    'Какой предел страниц у дневника практики СПО?',
    'Есть ли предел по количеству страниц дневника практики СПО?',
])
@pytest.mark.parametrize('private_selected', [True, False])
def test_general_limit_never_adopts_private_docx_rule(mixed_with_private_diary, question, private_selected):
    model = SelectMatching(lambda p: private_selected and p['page'] is None and '12' in p['excerpt'])
    context = mixed_with_private_diary.retrieve(question)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, context)
    assert any(p['page'] == 7 and contains_limit_rule(p) for p in model.sources)
    assert answer and not answer.insufficient
    assert 'данным стандартом не устанавливается' in normalize(answer.text)
    assert all(p.id != 'diary.docx' for p in answer.sources)
    assert any('СТО 020' in p.id and p.page == 7 and p.download_url for p in answer.sources)


def test_compound_diary_form_and_daily_entries_exclude_selected_private_limit(mixed_with_private_diary):
    question = 'Где скачать бланк дневника практики СПО и что вносить каждый день?'
    model = SelectMatching(lambda p: p['page'] is None and '12' in p['excerpt'])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, mixed_with_private_diary.retrieve(question))
    assert any(p['page'] is None and '12' in p['excerpt'] for p in model.sources)
    assert answer and not answer.insufficient
    assert any(p.page == 22 and p.download_url for p in answer.sources)
    assert any(p.page == 11 and 'ежедневно' in normalize(p.excerpt) for p in answer.sources)
    assert all(p.id != 'diary.docx' for p in answer.sources)


def test_diary_form_without_practice_word_keeps_form_and_reports_missing_password(mixed_search):
    question = 'Где скачать форму дневника СПО и как оформить пароль для доступа к ней?'
    model = SelectMatching(lambda p: False)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, mixed_search.retrieve(question))
    assert answer is not None
    assert 'Форма дневника практики' in answer.text
    assert 'Недостаточно данных' in answer.text
    assert len(answer.sources) == 1
    assert 'СТО 020' in answer.sources[0].id
    assert answer.sources[0].page == 22 and answer.sources[0].download_url


@pytest.mark.parametrize('question', [
    'Где скачать форму дневника наблюдений СПО и как оформить пароль?',
    'Где скачать форму личного дневника СПО и как оформить пароль?',
    'Где скачать форму дневника СПО и дневника наблюдений?',
    'Где скачать форму дневника СПО, дневника наблюдений?',
    'Где скачать форму дневника СПО? Дневника наблюдений.',
    'Где скачать форму дневника СПО? Пароль нужен?',
])
def test_other_diaries_do_not_get_practice_form(mixed_search, question):
    assert not any(result.form_title == 'Форма дневника практики'
                   for result in mixed_search.retrieve(question))


def test_ambiguous_diary_form_is_not_inferred():
    from documents_bot.core.models import Chunk, Document, Form

    docs = [Document('forms.pdf', 'Формы СПО', (), 'https://example.org/forms.pdf', (
        Chunk('forms.pdf', 'Форма дневника практики', 22),
        Chunk('forms.pdf', 'Форма дневника наблюдений', 23),
    ), (
        Form('Форма дневника практики', ('дневника практики',), 22, 'СПО'),
        Form('Форма дневника наблюдений', ('дневника наблюдений',), 23, 'СПО'),
    ))]
    service = SearchService(docs)
    try:
        assert not any(result.form_title for result in service.retrieve(
            'Где скачать форму дневника СПО и как оформить пароль?'))
    finally:
        service.connection.close()


@pytest.fixture(scope='module')
def two_local_diaries(tmp_path_factory):
    root = tmp_path_factory.mktemp('two-local-diaries')
    locals_ = []
    for name, title, rule, url in [
        ('centre.docx', 'Дневник практики СПО учебного центра',
         'Дневник практики СПО учебного центра. Максимум страниц дневника практики — 12.',
         'https://example.org/centre.docx'),
        ('faculty.docx', 'Дневник практики СПО физического факультета',
         'Дневник практики СПО физического факультета. Максимум дневника практики — 14 листов.',
         'https://example.org/faculty.docx'),
    ]:
        path = root / name
        doc = WordDocument()
        doc.add_paragraph(rule)
        doc.save(path)
        locals_.append(load_document(path, root, {'title': title, 'download_url': url}))
    service = SearchService([*load_documents(ROOT / 'documents'), *locals_])
    try:
        yield service
    finally:
        service.connection.close()


@pytest.mark.parametrize('question', [
    'Сколько приложению «Дневник практики» дают страниц максимум по правилам СПО?',
    'Сколько листов максимум в дневнике практики СПО?',
    'Какой допустимый объём дневника практики СПО?',
])
@pytest.mark.parametrize('private_selected', [True, False])
def test_general_limit_ignores_two_organizations(two_local_diaries, question, private_selected):
    model = SelectMatching(lambda p: private_selected and p['page'] is None and ('12' in p['excerpt'] or '14' in p['excerpt']))
    context = two_local_diaries.retrieve(question)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, context)
    assert any(p['page'] == 7 and contains_limit_rule(p) for p in model.sources)
    assert answer and not answer.insufficient
    assert 'данным стандартом не устанавливается' in normalize(answer.text)
    assert all(p.id not in ('centre.docx', 'faculty.docx') for p in answer.sources)
    assert any('СТО 020' in p.id and p.page == 7 and p.download_url for p in answer.sources)


@pytest.mark.parametrize(('organization', 'filename', 'value'), [
    ('учебного центра', 'centre.docx', '12'),
    ('физического факультета', 'faculty.docx', '14'),
])
@pytest.mark.parametrize('select', [True, False])
def test_local_limit_is_restricted_to_named_organization(two_local_diaries, organization, filename, value, select):
    question = f'Сколько листов максимум в дневнике практики СПО {organization}?'
    model = SelectMatching(lambda p: select and p['page'] is None and value in p['excerpt'])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(
        question, two_local_diaries.retrieve(question))
    assert answer and not answer.insufficient and value in answer.text
    assert all(p.id == filename and p.page is None and p.download_url for p in answer.sources)


def test_general_limit_completion_filters_local_candidate(two_local_diaries):
    question = 'Сколько страниц максимум в дневнике практики СПО?'
    general = two_local_diaries.retrieve(question)
    local = two_local_diaries.retrieve('Сколько страниц максимум в дневнике практики СПО физического факультета?')
    local = [p for p in local if p.id == 'faculty.docx']
    assert local
    model = SelectMatching(lambda p: p['page'] is None and '14' in p['excerpt'])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, local + general)
    assert answer and not answer.insufficient
    assert 'данным стандартом не устанавливается' in normalize(answer.text)
    assert all(p.id != 'faculty.docx' for p in answer.sources)
