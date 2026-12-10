"""The selected exception must belong to the selected frame requirement."""

from documents_bot.ai.evidence import requested_facts
from documents_bot.ai.rag import GroundedAnswer, _complete_facts
from documents_bot.core.models import SearchResult


def test_frame_exception_must_link_to_selected_requirement():
    question = ('Отчёт о практике колледжа: какие поля слева и справа и есть ли '
                'исключения из требования рамки для технических специальностей?')

    def passage(doc, text):
        return SearchResult(doc, 'Практика СПО', text, 9, 'https://example.org/' + doc)

    requirement = ('Обучающиеся технических специальностей выполняют отчёт на листах '
                   'с ограничительной рамкой 2 и основной надписью.')
    exception = ('2 Титульный лист, задание на практику, дневник по практике '
                 'оформляются на листах без рамки.')
    result = _complete_facts(GroundedAnswer(''), [passage('a.pdf', requirement),
                             passage('b.pdf', requirement), passage('b.pdf', exception)],
                             requested_facts(question), question)
    requirements = [source for source in result.sources if 'ограничительной рамкой' in source.excerpt]
    exceptions = [source for source in result.sources if 'без рамки' in source.excerpt]
    assert requirements and (not exceptions or exceptions[0].id == requirements[0].id)
    if not exceptions:
        assert 'не удалось найти' in result.text
