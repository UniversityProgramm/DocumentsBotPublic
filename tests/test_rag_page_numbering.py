import json
from pathlib import Path

import pytest

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.search import SearchService, normalize
from documents_bot.core.storage import PersistentStore

ROOT = Path(__file__).resolve().parents[1]
WITH = 'Где проставляют номер страницы на листе с рамкой по СТО 006?'
WITHOUT = 'Где проставляют номер страницы на листе без рамки по СТО 006?'
BOTH = 'Где проставляют номер страницы на листах с рамкой и без рамки по СТО 006?'
MARKERS = {28: 'в центре нижней части листа', 29: 'в специально отведенной графе'}


@pytest.fixture(scope='module')
def search(tmp_path_factory):
    store = PersistentStore(tmp_path_factory.mktemp('page_numbering') / 'index.sqlite', ROOT / 'documents')
    report = store.sync()
    assert not report.failed
    service = SearchService(connection=store.connection, documents_provider=store.documents)
    yield service
    store.close()


class SelectRules:
    def __init__(self):
        self.sources = []
        self.selected = []

    def create_chat_completion(self, *, messages, **kwargs):
        self.sources = json.loads(messages[1]['content'])['sources']
        for page, marker in MARKERS.items():
            match = next((p for p in self.sources if p['page'] == page and marker in normalize(p['excerpt'])), None)
            if match:
                self.selected.append(match)
        return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in self.selected]})}}]}


def answer(search, question, *, omit_page=None):
    model = SelectRules()
    context = [p for p in search.retrieve(question) if p.page != omit_page]
    result = RAGAnswerer('unused', model_factory=lambda **kwargs: model).answer_with_sources(question, context)
    return result, model, context


def check_pages(result, context, pages):
    assert {s.page for s in result.sources} == pages
    url = next(s.download_url for s in context if 'СТО 006' in s.title and s.download_url)
    assert all(s.download_url == url for s in result.sources)


def test_frame_rule_retains_selected_page_29(search):
    result, model, context = answer(search, WITH)
    assert any(p['page'] == 29 for p in model.selected)
    assert MARKERS[29] in normalize(result.text)
    assert MARKERS[28] not in normalize(result.text)
    check_pages(result, context, {29})


def test_unframed_rule_retains_page_28(search):
    result, model, context = answer(search, WITHOUT)
    assert any(p['page'] == 28 for p in model.selected)
    assert MARKERS[28] in normalize(result.text) and 'без точки' in normalize(result.text)
    assert MARKERS[29] not in normalize(result.text)
    check_pages(result, context, {28})


def test_comparison_keeps_both_rules(search):
    result, model, context = answer(search, BOTH)
    assert {p['page'] for p in model.selected} == {28, 29}
    assert all(marker in normalize(result.text) for marker in MARKERS.values())
    check_pages(result, context, {28, 29})


def test_comparison_reports_missing_frame_rule(search):
    result, model, context = answer(search, BOTH, omit_page=29)
    assert MARKERS[28] in normalize(result.text)
    assert 'не удалось найти' in normalize(result.text) and 'с рамкой' in normalize(result.text)
    check_pages(result, context, {28})


def test_frame_question_does_not_answer_with_unframed_rule(search):
    result, _, _ = answer(search, WITH, omit_page=29)
    assert result.insufficient and not result.sources
    assert MARKERS[28] not in normalize(result.text)


def test_frame_question_does_not_request_unframed_dot_rule():
    facts = requested_facts('Ставят ли точку после номера страницы на листе с рамкой?')
    assert not any('точка после номера' in fact.label for fact in facts)


def test_evidence_conditions_cannot_be_borrowed_from_other_rule():
    facts = requested_facts(WITH)
    assert facts
    excerpt = ('На листе с рамкой обозначают раздел. На листе без рамки номер страницы '
               'указывают в специально отведенной графе.')
    assert not any(fact.matches(excerpt) for fact in facts)


def test_frame_evidence_rejects_rule_for_unframed_sheet_in_same_sentence():
    fact = requested_facts(WITH)[0]
    excerpt = ('На листах с рамкой применяют основную надпись, а на листах без рамки '
               'номер страницы проставляют в специально отведенной графе.')
    assert not fact.matches(excerpt)


def test_frame_evidence_rejects_other_condition_after_page_number():
    fact = requested_facts(WITH)[0]
    assert not fact.matches('На листе с рамкой номер страницы для листа без рамки указывают в специально отведенной графе.')
