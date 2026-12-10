"""The experimental schema is adapted only at the diagnostic boundary."""

import json

import pytest

from documents_bot.ai import rag
from documents_bot.core.models import SearchResult
from scripts.evaluate_selection_20261204 import Recorder


# Actual response for question 2 in selection-20261204-partial-9b-run2.
HISTORICAL_RESPONSE = '{"evidence": [1, 3], "missing": []}'


class StubModel:
    def __init__(self, content):
        self.content = content

    def tokenize(self, *args, **kwargs):
        return []

    def create_chat_completion(self, **kwargs):
        return {'choices': [{'message': {'content': self.content}}]}


def recorder_for(variant, content):
    recorder = Recorder('unused', 0, None)
    recorder.partial = variant in ('partial', 'combined')
    recorder.model = StubModel(content)
    recorder.answerer._model = recorder
    return recorder


@pytest.mark.parametrize('variant', ['partial', 'combined'])
def test_historical_success_and_original_response_are_preserved(variant):
    recorder = recorder_for(variant, HISTORICAL_RESPONSE)
    sources = [SearchResult(str(i), f'Документ {i}', f'Марципан хранится в ящике {i}.',
                            i, f'https://example.test/{i}') for i in range(1, 4)]
    answer = recorder.answer_with_sources('Где хранится марципан?', sources)
    assert answer is not None and len(answer.sources) == 2
    assert recorder.row['model_response']['choices'][0]['message']['content'] == HISTORICAL_RESPONSE
    assert recorder.row['accepted_missing'] == []
    assert rag._verified_answer(HISTORICAL_RESPONSE, sources) is None


@pytest.mark.parametrize('variant', ['partial', 'combined'])
@pytest.mark.parametrize('missing', ['строка', [1], [None], ['a', 'b', 'c', 'd']])
def test_malformed_missing_never_enters_production_selection(variant, missing):
    recorder = recorder_for(variant, json.dumps({'evidence': [1], 'missing': missing}))
    sources = [SearchResult('1', 'Документ', 'Марципан хранится в ящике.', 1, None)]
    answer = recorder.answer_with_sources('Где хранится марципан?', sources)
    assert answer is None or answer.failed
    assert recorder.row['accepted_missing'] == []


@pytest.mark.parametrize('variant', ['partial', 'combined'])
def test_missing_required_key_does_not_fall_through_to_working_schema(variant):
    recorder = recorder_for(variant, '{"evidence":[1]}')
    source = SearchResult('1', 'Документ', 'Марципан хранится в ящике.', 1, None)
    answer = recorder.answer_with_sources('Где хранится марципан?', [source])
    assert answer is None or answer.failed
    assert recorder.row['model_response']['choices'][0]['message']['content'] == '{"evidence":[1]}'


@pytest.mark.parametrize('variant', ['partial', 'combined'])
def test_missing_keeps_only_distinct_literal_question_fragments(variant):
    content = json.dumps({'evidence': [1], 'missing': ['цвет марципана', 'цвет марципана', 'выдумка']},
                         ensure_ascii=False)
    recorder = recorder_for(variant, content)
    source = SearchResult('1', 'Документ', 'Марципан хранится в ящике.', 1, None)
    answer = recorder.answer_with_sources('Где хранится марципан и какой цвет марципана?', [source])
    assert answer and answer.sources
    assert recorder.row['accepted_missing'] == ['цвет марципана']
    assert 'Не удалось подтвердить: цвет марципана.' in answer.text
