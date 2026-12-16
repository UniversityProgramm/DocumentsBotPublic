import pytest

from documents_bot.core.models import Chunk, Document
from documents_bot.core.search import SearchService


@pytest.fixture
def service():
    documents = [
        Document('rules.pdf', 'Положение об отчислении', (), 'https://example.test/expulsion', (
            Chunk('rules.pdf', 'Университет расторгает договор проживания в общежитии после отчисления.', 9),
            Chunk('rules.pdf', 'Иные документы студента выдаются в деканате.', 11),
        )),
        Document('format.pdf', 'Оформление учебных документов', (), 'https://example.test/format', (
            Chunk('format.pdf', 'Курсовую работу оформляют по общим требованиям.', 4),
            Chunk('format.pdf', 'Аннотация содержит сведения об объекте исследования.', 7),
        )),
        Document('leave.pdf', 'Академический отпуск', (), 'https://example.test/leave', (
            Chunk('leave.pdf', 'Содержание\n\n1 Количество академических отпусков 5', 3),
            Chunk('leave.pdf', '2.4 Количество академических отпусков не ограничено.', 5),
        )),
        Document('rental.docx', 'Оборудование', (), 'https://example.test/rental', (
            Chunk('rental.docx', 'Заявку для бронирования студии звукозаписи подают за 48 часов.'),
        )),
    ]
    search = SearchService(documents)
    try:
        yield search
    finally:
        search.connection.close()


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
@pytest.mark.parametrize('query', [
    'Как поменять пароль от вайфая в общежитии?',
    'Какие документы нужны для получения загранпаспорта?',
    'Можно ли заново сдать курсовую?',
    'Как оплатить проживание в общежитии?',
])
def test_lexical_overlap_alone_is_insufficient(service, operation, query):
    assert getattr(service, operation)(query) == []


@pytest.mark.parametrize(('query', 'doc_id', 'page', 'url'), [
    ('Какие сведения включает аннотация?', 'format.pdf', 7, 'https://example.test/format'),
    ('За сколько часов нужно бронировать студию звукозаписи?', 'rental.docx', None, 'https://example.test/rental'),
    ('Сколько раз можно брать академ?', 'leave.pdf', 5, 'https://example.test/leave'),
])
@pytest.mark.parametrize('operation', ['search', 'retrieve'])
def test_question_matches_substantive_text(service, operation, query, doc_id, page, url):
    result = getattr(service, operation)(query)[0]
    assert (result.id, result.page, result.download_url) == (doc_id, page, url)


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
def test_transfer_of_university_grades_does_not_cover_school_exam_scores(operation):
    pdf = Document('schedule.pdf', 'Расписание', (), 'https://example.test/schedule', (
        Chunk('schedule.pdf', 'Выписку оценок для перевода заверяет декан.', 5),
    ))
    search = SearchService([pdf])
    try:
        assert getattr(search, operation)('Как заказать выписку с баллами ЕГЭ для перевода?') == []
    finally:
        search.connection.close()


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
def test_search_prefers_the_page_that_supplies_details_missing_from_the_title(operation):
    doc = Document('minutes.pdf', 'Комиссия по зачислению', (), 'https://example.test/minutes', (
        Chunk('minutes.pdf', 'Содержание\n\n1 Комиссия по зачислению и протоколы 3', 2),
        Chunk('minutes.pdf', 'Комиссия по зачислению утверждает каждый протокол на заседании.', 3),
        Chunk('minutes.pdf', 'Протоколы хранятся у секретаря комиссии пять лет.', 4),
    ))
    search = SearchService([doc])
    try:
        result = getattr(search, operation)('Сколько лет хранятся протоколы комиссии по зачислению?')[0]
        assert result.page == 4
        assert 'хранятся у секретаря комиссии пять лет' in result.fragment
    finally:
        search.connection.close()


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
def test_search_matches_colloquial_compound_and_inflected_action(operation):
    doc = Document('council.pdf', 'Академический отпуск', (), 'https://example.test/council', (
        Chunk('council.pdf', 'Совет принимает заявления об академическом отпуске.', 4),
        Chunk('council.pdf',
              'Совет правомочен принимать решение в присутствии не менее трёх членов совета.', 6),
    ))
    search = SearchService([doc])
    try:
        results = getattr(search, operation)(
            'Чтобы совет по академотпуску мог принять решение, сколько его членов должно присутствовать?')
        assert results[0].page == 6
        assert 'в присутствии не менее трёх членов' in results[0].fragment
    finally:
        search.connection.close()


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
def test_search_can_find_spo_rule_despite_vuz_in_search_alias(operation):
    doc = Document('transfer.pdf', 'Правила перевода', ('перевод в другой вуз',),
                   'https://example.test/transfer', (
        Chunk('transfer.pdf', 'По программам ВО документы для перевода оценивают за 1 день.', 5),
        Chunk('transfer.pdf', 'По программам СПО документы для перевода оценивают за 3 дня.', 8),
    ))
    search = SearchService([doc])
    try:
        results = getattr(search, operation)(
            'Сколько времени будут проверять документы на перевод, если я в колледже, а не в вузе?')
        assert results[0].page == 8
        assert results[0].download_url == 'https://example.test/transfer'
        assert 'за 3 дня' in results[0].fragment
    finally:
        search.connection.close()


def test_search_prefers_details_joined_in_one_clause():
    doc = Document('schedule.pdf', 'Порядок стажировки', (), 'https://example.test/schedule', (
        Chunk('schedule.pdf',
              '2.1 — За освоение материала несёт ответственность слушатель. '
              '2.2 — Выполнение плана стажировки проверяет комиссия.', 3),
        Chunk('schedule.pdf', '3.1 Ответственность за выполнение плана стажировки лежит на наставнике.', 5),
    ))
    search = SearchService([doc])
    try:
        assert search.search('Кто несёт ответственность за выполнение плана стажировки?')[0].page == 5
    finally:
        search.connection.close()


@pytest.mark.parametrize('operation', ['search', 'retrieve'])
@pytest.mark.parametrize(('query', 'contact'), [
    ('Назовите адрес электронной почты архивной комиссии.', 'arch@example.test'),
    ('Пришлите e-mail архивной комиссии.', 'arch@example.test'),
    ('Где взять ссылку на вебинар архивной комиссии?', 'https://events.example.test/archive'),
    ('Дайте ссылку на вебинар архивной комиссии.', 'https://events.example.test/archive'),
])
def test_contact_request_requires_matching_contact_in_the_source(operation, query, contact):
    unrelated = (
        'Вебинар приёмной комиссии начинается в 9 часов. '
        'Электронная почта приёмной комиссии inbox@example.test. '
        'Ссылка на вебинар приёмной комиссии https://events.example.test/admission.'
    )
    chunks = (
        Chunk('guide.pdf', 'Архивная комиссия собирается на вебинар по вторникам.', 2),
        Chunk('guide.pdf', unrelated, 3),
    )
    source = 'https://example.test/guide'
    actual_contact = Chunk('guide.pdf', f'Для вебинара архивной комиссии используйте {contact}.', 4)
    for book_chunks, expected_pages in ((chunks, []), ((*chunks, actual_contact), [4])):
        search = SearchService([Document('guide.pdf', 'Положение о комиссиях', (), source, book_chunks)])
        try:
            results = getattr(search, operation)(query)
            assert [result.page for result in results] == expected_pages
            assert all(result.download_url == source and contact in result.fragment for result in results)
        finally:
            search.connection.close()
