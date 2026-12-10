from documents_bot.ai.rag import _candidate_passages, _deduplicate_selected, _grounded_passages, _include_title_page_reference
from documents_bot.core.models import SearchResult


def test_identical_excerpts_from_same_standard_are_shown_once():
    passages = [
        SearchResult('a.pdf', 'СТО 006–2025', 'Страница не нумеруется.', 1, None),
        SearchResult('b.pdf', 'СТО 006–2025', 'Страница не нумеруется.', 2, None),
    ]
    answer = _deduplicate_selected('Как нумеровать страницу?', _grounded_passages(passages))
    assert len(answer.sources) == 1
    assert answer.text.count('Страница не нумеруется.') == 1


def test_comparison_and_different_revisions_preserve_sources():
    first = SearchResult('a.pdf', 'СТО 006–2025', 'Страница не нумеруется.', 1, None)
    second = SearchResult('b.pdf', 'СТО 006–2025', 'Страница не нумеруется.', 2, None)
    other = SearchResult('c.pdf', 'СТО 006–2022', 'Страница не нумеруется.', 3, None)
    assert len(_deduplicate_selected('Сравни стандарты', _grounded_passages([first, second])).sources) == 2
    assert len(_deduplicate_selected('Как нумеровать страницу?', _grounded_passages([first, other])).sources) == 2


def test_footnote_marker_does_not_duplicate_same_rule_or_hide_numbers():
    first = SearchResult('a.pdf', 'СТО 006–2025', '*Титульный лист без рамки.', 1, None)
    second = SearchResult('b.pdf', 'СТО 006–2025', 'Титульный лист без рамки.', 2, None)
    assert len(_deduplicate_selected('Как оформить?', _grounded_passages([first, second])).sources) == 1
    numbered = SearchResult('a.pdf', 'СТО 006–2025', '2 дня на проверку.', 1, None)
    different = SearchResult('b.pdf', 'СТО 006–2025', 'дня на проверку.', 2, None)
    assert len(_deduplicate_selected('Сколько времени?', _grounded_passages([numbered, different])).sources) == 2


def test_title_page_reference_is_added_for_matching_practice_level():
    selected = SearchResult('a.pdf', 'Практика СПО', 'Титульный лист не нумеруется.', 9, None)
    reference = SearchResult('a.pdf', 'Практика СПО', 'Титульный лист оформляется в соответствии с приложением В.', 8, None)
    answer = _grounded_passages([selected])
    result = _include_title_page_reference('Как оформить титульный лист для практики СПО?', answer, [reference])
    assert result.sources == (selected, reference)
    assert 'приложением В' in result.text
    assert _include_title_page_reference('Как оформить титульный лист практики ВО?', answer, [reference]) == answer


def test_numbered_footnote_starts_new_candidate_without_losing_previous_sentence():
    text = 'Коды филиалов 05121346 и 51151189. 2 титульный лист оформляют без рамки.'
    source = SearchResult('rules.pdf', 'Практика СПО', text, 9, None, fragment=text)
    passages = _candidate_passages('Как оформить титульный лист практики СПО?', [source])
    assert any('титульный лист' in item.excerpt and '05121346' not in item.excerpt for item in passages)
    assert any('05121346' in item.excerpt for item in passages)
