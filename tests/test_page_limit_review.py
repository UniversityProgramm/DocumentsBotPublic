"""The limit must count pages or sheets, not another unit."""

import pytest

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult


QUESTION = 'Сколько страниц максимум в дневнике практики СПО?'


@pytest.mark.parametrize('excerpt', [
    'Максимум дневника практики — 14 баллов.',
    'Максимальный объём отчёта по практике — 12 мегабайт.',
])
def test_other_units_do_not_confirm_a_page_limit(excerpt):
    fact = next(f for f in requested_facts(QUESTION) if f.label == 'предельный объём отчётности по практике')
    assert not fact.matches(excerpt)


@pytest.mark.parametrize('excerpt', [
    'Максимум дневника практики — 14 баллов.',
    'Максимальный объём отчёта по практике — 12 мегабайт.',
])
def test_other_units_are_not_returned_as_answer_to_page_limit(excerpt):
    class EmptySelection:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}

    source = SearchResult('rules.docx', 'Дневник практики СПО', excerpt, None, 'https://example.org/rules.docx')
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: EmptySelection()).answer_with_sources(QUESTION, [source])
    assert answer.insufficient and not answer.sources


def test_grade_and_page_mention_do_not_confirm_a_page_limit():
    fact = next(f for f in requested_facts(QUESTION) if f.label == 'предельный объём отчётности по практике')
    assert not fact.matches('Максимум дневника практики — 14 баллов и 2 страницы.')
