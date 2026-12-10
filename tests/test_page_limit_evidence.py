"""Page-limit evidence must bind the limit and number to pages."""

import json

import pytest

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult


QUESTION = 'Сколько страниц максимум в дневнике практики СПО?'


@pytest.mark.parametrize('excerpt', [
    'Дневник практики размещают на отдельных страницах. Максимальная оценка за отчёт — 12 баллов.',
    'Отчёт по практике содержит 10 страниц. Максимальная оценка составляет 12 баллов.',
    'Отчёт по практике содержит 10 страниц, максимальная оценка составляет 12 баллов.',
    'Максимальное количество баллов за отчёт по практике — 12, работа включает 10 страниц.',
])
def test_page_limit_does_not_use_number_from_unrelated_sentence(excerpt):
    fact = next(f for f in requested_facts(QUESTION) if f.label == 'предельный объём отчётности по практике')
    assert not fact.matches(excerpt)


@pytest.mark.parametrize('excerpt', [
    'Дневник практики СПО учебного центра. Максимум страниц дневника практики — 12.',
    'Отчёт по практике должен содержать не более 12 страниц.',
    'Максимальный объём отчёта по практике — 12 страниц.',
    'Объём (количество страниц) отчётности по практике обучающегося данным стандартом не устанавливается.',
])
def test_page_limit_accepts_explicit_page_rules(excerpt):
    fact = next(f for f in requested_facts(QUESTION) if f.label == 'предельный объём отчётности по практике')
    assert fact.matches(excerpt)


def test_page_limit_answer_rejects_selected_grade_as_page_rule():
    excerpt = 'Дневник практики размещают на отдельных страницах. Максимальная оценка за отчёт — 12 баллов.'
    source = SearchResult('rules.docx', 'Правила практики', excerpt, None, 'https://example.org/rules.docx')

    class SelectFirst:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': json.dumps({'evidence': [1]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectFirst()).answer_with_sources(QUESTION, [source])
    assert answer.insufficient and not answer.sources
