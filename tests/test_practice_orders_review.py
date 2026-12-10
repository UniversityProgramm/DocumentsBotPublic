"""Regressions for identifying practice-order roles and requested levels."""

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import SearchResult
from documents_bot.core.search import practice_order_question, tokens


class EmptySelection:
    def create_chat_completion(self, **kwargs):
        return {'choices': [{'message': {'content': '{"evidence":[]}'}}]}


def test_order_question_recognizes_possessive_and_finite_verb():
    assert practice_order_question(tokens('Чьи приказы направляют на практику студентов ВО и СПО?'))
    assert not practice_order_question(tokens('Чьи отчёты направляют на практику студентов?'))


def test_preposition_vo_does_not_add_higher_education_to_college_question():
    question = 'Кто издаёт приказ о направлении студентов колледжа на практику во время сессии?'
    facts = requested_facts(question)
    assert {fact.level for fact in facts} == {'СПО'}


def test_order_without_issuer_does_not_answer_who_issues_it():
    question = 'Кто издаёт приказ о направлении студентов колледжа на практику?'
    source = SearchResult('rules.pdf', 'Практика СПО',
                          'Направление студентов на практику оформляется приказом.',
                          1, 'https://example.org/rules.pdf')
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: EmptySelection()).answer_with_sources(
        question, [source])
    assert answer.insufficient
    assert not answer.sources


def test_other_preposition_vo_does_not_add_higher_education():
    question = 'Кто издаёт приказ о направлении студентов колледжа на практику во втором семестре?'
    assert {fact.level for fact in requested_facts(question)} == {'СПО'}
