import pytest

from documents_bot.ai.evidence import requested_facts


@pytest.mark.parametrize('question', [
    'Содержание дневника практики',
    'Что содержит дневник практики?',
    'Что должно быть в дневнике практики?',
])
def test_diary_content_question_requires_content_not_frequency(question):
    facts = {fact.label: fact for fact in requested_facts(question)}
    fact = facts['содержание записей дневника']
    assert fact.matches('Вторая графа «Содержание/результаты работы» содержит основные виды деятельности обучающегося.')
    assert not fact.matches('Записи о выполненных работах делаются ежедневно.')
    assert 'ежедневные записи дневника' not in facts
