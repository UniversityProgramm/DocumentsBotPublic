"""Controls for source selection around illustrations and tables."""
import json

import pytest

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import Chunk, SearchResult


URL = 'https://example.test/standard.pdf'


class SelectAll:
    def create_chat_completion(self, *, messages, **kwargs):
        passages = json.loads(messages[1]['content'])['sources']
        return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages[:3]]})}}]}


def answer(question, excerpts):
    return RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(question, excerpts)


def illustration():
    return SearchResult('rules.pdf', 'Стандарт',
                        '8.5.3 Если иллюстрация не умещается на одной странице, название помещают на первой, пояснения на любой',
                        20, URL, continuation=Chunk('rules.pdf', 'странице; под каждой частью пишут «Рисунок, лист».', 21))


def test_illustration_answer_excludes_unrelated_table_rule_and_keeps_both_pages():
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert {source.page for source in result.sources} == {20, 21}
    assert all(source.download_url == URL for source in result.sources)


def test_combined_question_keeps_table_rule_and_illustration_continuation():
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    result = answer('Как оформить рисунок на нескольких листах и заголовок таблицы при переносе?', sources)
    assert {source.page for source in result.sources} == {20, 21, 22}


def test_ambiguous_header_question_keeps_selected_table_rule():
    # The second part does not identify which object's header is meant.
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    result = answer('Как оформить рисунок на нескольких листах и заголовок при переносе?', sources)
    assert {source.page for source in result.sources} == {20, 21, 22}


def test_question_about_illustration_of_table_keeps_example():
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт',
               'Пример оформления таблицы приведен на рисунке 1.', 22, URL)]
    result = answer('Где находится рисунок с примером оформления таблицы?', sources)
    assert any('Пример оформления таблицы' in source.excerpt for source in result.sources)


def test_illustration_rule_preserves_table_condition_in_same_passage():
    sources = [SearchResult('rules.pdf', 'Стандарт',
               '8.5.3 Рисунок размещают на первой странице. Для иллюстрации таблицы подпись приводят под рисунком.', 20, URL)]
    result = answer('Как оформить рисунок на нескольких страницах?', sources)
    assert any('таблицы' in source.excerpt for source in result.sources)


@pytest.mark.parametrize('extra', [
    ' и пример?', ' и заголовок?', ' и подпись таблицы?',
    ' А как оформить шапку?', ' и что писать на обложке?',
    ' и что писать на листах?',
])
def test_additional_or_implicit_question_keeps_selected_table_rule(extra):
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    question = 'Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями' + extra
    result = answer(question, sources)
    assert {source.page for source in result.sources} == {20, 21, 22}


@pytest.mark.parametrize('extra', [
    'Пример оформления таблицы приведен на рисунке 1.',
    'Таблица _________ – _________________ номер название таблицы ________________________________________ продолжение названия таблицы',
])
def test_illustration_question_excludes_separate_table_examples(extra):
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт', extra, 22, URL)]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert {source.page for source in result.sources} == {20, 21}


def test_table_is_not_removed_without_complete_illustration_rule():
    sources = [SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert result.sources


def test_table_example_linked_to_illustration_context_is_not_discarded():
    text = ('Пример оформления таблицы приведен на рисунке 1. '
            'Для частей рисунка в указанном примере применяют отдельные подписи.')
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт', text, 22, URL, fragment=text)]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert any('Пример оформления таблицы' in source.excerpt for source in result.sources)


def test_incomplete_illustration_rule_does_not_remove_table_source():
    incomplete = SearchResult('rules.pdf', 'Стандарт',
                              '8.5.3 Название и пояснение к иллюстрации переносят по частям на другую',
                              20, URL, continuation=Chunk('rules.pdf', 'страницу.', 21))
    sources = [incomplete, SearchResult('rules.pdf', 'Стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22, URL)]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert any(source.page == 22 for source in result.sources)


def test_table_source_from_another_document_is_not_discarded():
    sources = [illustration(), SearchResult('other.pdf', 'Другой стандарт',
               'При переносе таблицы на другую страницу заголовок помещают только над ее первой частью.', 22,
               'https://example.test/other.pdf')]
    result = answer('Как оформить название и пояснение к рисунку на нескольких листах и что писать под частями?', sources)
    assert any(source.id == 'other.pdf' for source in result.sources)


def test_illustration_question_excludes_formula_explanation_from_its_clause():
    text = 'Первая строка пояснения должна начинаться с абзаца со слова «где» без двоеточия после него.'
    fragment = ('8.4.1 Уравнения и формулы следует выделять в отдельную строку. '
                '8.4.2 Пояснение значений символов приводят под формулой. ' + text)
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт', text, 18, URL, fragment=fragment)]
    question = 'На какой странице располагают название рисунка на другом листе и где размещают пояснение?'
    result = answer(question, sources)
    assert {source.page for source in result.sources} == {20, 21}
    assert all(source.download_url == URL for source in result.sources)


def test_explicit_formula_question_keeps_formula_explanation():
    text = 'Первая строка пояснения должна начинаться с абзаца.'
    fragment = '8.4.2 Пояснение символов приводят под формулой. ' + text
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт', text, 18, URL, fragment=fragment)]
    question = 'Где название рисунка и пояснение к рисунку и как оформить пояснение к формуле?'
    assert any(source.page == 18 for source in answer(question, sources).sources)


def test_formula_clause_keeps_later_condition_about_illustration():
    from documents_bot.ai.rag import GroundedAnswer, _remove_unrelated_passages
    text = 'Пояснение приводят непосредственно под формулой.'
    fragment = ('8.4.2 Пояснение символов приводят под формулой. ' + text +
                ' Для иллюстраций это условие также обязательно. 8.4.3 Другие требования.')
    sources = [illustration(), SearchResult('rules.pdf', 'Стандарт', text, 18, URL, fragment=fragment)]
    question = 'На какой странице название рисунка и где пояснение к нему?'
    result = _remove_unrelated_passages(question, GroundedAnswer('', tuple(sources)))
    assert any(source.page == 18 for source in result.sources)
