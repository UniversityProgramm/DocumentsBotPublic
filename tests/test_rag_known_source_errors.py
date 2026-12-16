"""Recorded source-selection regressions, kept visible until a safe fix exists.

These are not a model-quality benchmark: they replay the exact saved model
response only after asserting that the complete model input still matches.
"""
import gzip
import json
from pathlib import Path

import pytest

from documents_bot.ai.rag import RAGAnswerer
from documents_bot.core.models import Chunk, SearchResult


RUNS = Path(__file__).resolve().parent / 'fixtures'


def _source(data):
    data = dict(data)
    if data['continuation'] is not None:
        data['continuation'] = Chunk(**data['continuation'])
    return SearchResult(**data)


@pytest.mark.parametrize(('file_name', 'number'), [
    ('iteration-joined-7b.jsonl.gz', 210),
    ('iteration-106-1.5b.jsonl.gz', 106),
    pytest.param('iteration-regressions-1.5b.jsonl.gz', 43,
                 marks=pytest.mark.skip(reason='Разделение сносок изменило вход модели и номера кандидатов; старая запись несовместима.')),
])
def test_known_excess_sources_on_exact_recorded_model_input(file_name, number):
    with gzip.open(RUNS / file_name, 'rt', encoding='utf-8') as stream:
        row = next(item for item in map(json.loads, stream) if item['number'] == number)

    class RecordedModel:
        def tokenize(self, *args, **kwargs):
            return []

        def create_chat_completion(self, **kwargs):
            # Never reuse a response after retrieval or prompt changes.
            assert kwargs == row['model_input']
            return row['model_response']

    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: RecordedModel())
    answer = answerer.answer_with_sources(row['question'], list(map(_source, row['context'])))
    assert answer is not None
    if number == 210:
        assert any(p.page == 20 and '8.5.3' in p.excerpt for p in answer.sources)
        assert any(p.page == 21 and 'лист' in p.excerpt for p in answer.sources)
        extras = [p for p in answer.sources if 'таблиц' in p.excerpt.lower()]
    elif number == 106:
        assert any(p.page == 22 and '7.8.3' in p.excerpt for p in answer.sources)
        assert any(p.page == 23 and 'расчётными' in p.excerpt for p in answer.sources)
        extras = [p for p in answer.sources if p.page == 9]
    else:
        assert any(p.page is None and 'три рабочих дня' in p.excerpt for p in answer.sources)
        extras = [p for p in answer.sources if p.page is not None or 'очки' in p.excerpt.lower()]
    assert not extras


@pytest.mark.parametrize(('question', 'main', 'extra'), [
    ('На какой странице располагают название рисунка, продолжающегося на другом листе, и где размещают пояснение по СТО 004?',
     SearchResult('rules.pdf', 'СТО 004', '8.5.3 Если иллюстрация не умещается на одной странице, название помещают на первой, пояснения на любой',
                  20, 'https://example.test/rules', continuation=Chunk('rules.pdf', 'странице; под каждой частью пишут «Рисунок, лист».', 21)),
     SearchResult('rules.pdf', 'СТО 004', 'При переносе формулы знак умножения повторяют в начале строки.', 18, 'https://example.test/rules')),
    ('Чем надо пояснять расчёты и представление единиц величин по СТО 006?',
     SearchResult('rules.pdf', 'СТО 006', '7.8.3 Представление единиц величин выполняется в соответствии с ГОСТ 8.417. Расчёты поясняют',
                  22, 'https://example.test/rules', continuation=Chunk('rules.pdf', 'расчётными схемами и эскизами.', 23)),
     SearchResult('rules.pdf', 'СТО 006', 'Гриф утверждения помещают на титульном листе.', 9, 'https://example.test/rules')),
])
def test_complete_rule_excludes_unrelated_selected_passage(question, main, extra):
    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(question, [main, extra])
    assert {source.page for source in answer.sources} == {main.page, main.continuation.page}
    assert all(source.download_url == 'https://example.test/rules' for source in answer.sources)


def test_recognized_fact_does_not_discard_other_selected_answer():
    # Искусственный пример: он не утверждает правил реального стандарта.
    class Model:
        def create_chat_completion(self, **kwargs):
            return {'choices': [{'message': {'content': '{"evidence":[1,2]}'}}]}

    sources = [
        SearchResult('one.pdf', 'СТО 006', 'Введён в действие с 01.03.2026.', 2, None),
        SearchResult('two.pdf', 'Правила', 'Сдают два экземпляра отчёта.', 3, None),
    ]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        'С какого числа введён в действие СТО 006 и сколько экземпляров отчёта сдают?', sources)
    assert '01.03.2026' in answer.text
    assert 'два экземпляра' in answer.text


def test_booking_answer_keeps_separately_requested_equipment():
    class SelectAll:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    sources = [SearchResult('rules.docx', 'Правила',
                            'Бронирование учебной мастерской: заявку подают за три рабочих дня.', None, None),
               SearchResult('rules.docx', 'Правила', 'Защитные очки выдают на пять рабочих дней.', None, None)]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: SelectAll()).answer_with_sources(
        'За сколько дней надо застолбить место в учебной мастерской и на сколько выдают защитные очки?', sources)
    assert any('три рабочих дня' in source.excerpt for source in answer.sources)
    assert any('очки' in source.excerpt for source in answer.sources)


def test_illustration_filter_retains_shared_condition_and_excludes_table_only():
    from documents_bot.ai.rag import _grounded_passages, _remove_unrelated_passages

    question = 'Как оформить название и пояснение к рисунку на нескольких листах?'
    url = 'https://example.test/rules'
    primary = SearchResult('rules.pdf', 'СТО 004',
        '8.5.3 Если иллюстрация не умещается на одной странице, название помещают на первой, пояснения на любой',
        20, url, continuation=Chunk('rules.pdf', 'странице; под каждой частью пишут «Рисунок, лист».', 21))
    shared = SearchResult('rules.pdf', 'СТО 004',
        'Рисунки и таблицы должны иметь сквозную нумерацию.', 21, url)
    table = SearchResult('rules.pdf', 'СТО 004',
        'Пример оформления таблицы приведен на рисунке 1.', 21, url,
        fragment='Под каждой частью рисунка пишут обозначение. Пример оформления таблицы приведен на рисунке 1.')
    answer = _remove_unrelated_passages(question, _grounded_passages([primary, shared, table]))
    assert shared in answer.sources
    assert table not in answer.sources
