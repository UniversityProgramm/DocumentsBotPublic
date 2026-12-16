import json

import pytest

from documents_bot.core.models import Chunk, SearchResult
from documents_bot.ai.rag import RAGAnswerer


def test_model_loader_disables_optional_thinking_in_chat_template(monkeypatch):
    llama_cpp = pytest.importorskip('llama_cpp')
    import llama_cpp.llama_chat_format
    from documents_bot.ai.rag import _load_llama

    class Model:
        metadata = {'tokenizer.chat_template': '{{ enable_thinking }}'}
        chat_handler = None

        def token_eos(self):
            return 2

        def token_bos(self):
            return 1

        def detokenize(self, tokens, special=False):
            return {1: b'<bos>', 2: b'<eos>'}[tokens[0]]

    captured = {}
    class Formatter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def to_chat_handler(self):
            return 'non-thinking-handler'

    monkeypatch.setattr(llama_cpp, 'Llama', lambda **kwargs: Model())
    monkeypatch.setattr(llama_cpp.llama_chat_format, 'Jinja2ChatFormatter', Formatter)
    model = _load_llama(model_path='model.gguf')
    assert model.chat_handler == 'non-thinking-handler'
    assert captured['template'] == '{% set enable_thinking = false %}{{ enable_thinking }}'
    assert captured['stop_token_ids'] == [2]


def test_model_loader_leaves_other_chat_templates_unchanged(monkeypatch):
    llama_cpp = pytest.importorskip('llama_cpp')
    from documents_bot.ai.rag import _load_llama

    class Model:
        metadata = {'tokenizer.chat_template': '{{ messages }}'}
        chat_handler = 'original'

    monkeypatch.setattr(llama_cpp, 'Llama', lambda **kwargs: Model())
    assert _load_llama(model_path='other.gguf').chat_handler == 'original'


class RecordingModel:
    def __init__(self, response=None, exception=None):
        self.response = response
        self.exception = exception
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self.exception:
            raise self.exception
        if self.response is not None:
            return self.response
        source = json.loads(kwargs['messages'][1]['content'])['sources'][0]
        content = json.dumps({'evidence': [source['id']]})
        return {'choices': [{'message': {'content': content}}]}


def _summary_model(evidence, summary):
    class SummaryModel(RecordingModel):
        def create_chat_completion(self, **kwargs):
            self.calls.append(kwargs)
            content = {'evidence': evidence} if len(self.calls) == 1 else {'summary': summary}
            return {'choices': [{'message': {'content': json.dumps(content, ensure_ascii=False)}}]}
    return SummaryModel()


def test_summary_keeps_numbered_rule_and_its_exception():
    from documents_bot.ai.rag import _summary_candidates
    source = SearchResult('one.pdf', 'Правила',
                          '6.1 Записи ведутся ежедневно. В случае рассредоточенной практики указывают период.',
                          11, 'https://example.org/one.pdf')
    assert _summary_candidates([source]) == [(source, 'Записи ведутся ежедневно. В случае рассредоточенной практики указывают период.')]


@pytest.mark.parametrize('qualification', ['Если практика рассредоточенная, указывают период.',
                                            'При рассредоточенной практике указывают период.',
                                            'Правило не распространяется на заочную форму.'])
def test_summary_does_not_drop_qualification_from_long_excerpt(qualification):
    from documents_bot.ai.rag import _summary_candidates
    source = SearchResult('one.pdf', 'Правила', 'Записи ведутся ежедневно. Дополнительные материалы ' +
                          'очень подробные ' * 25 + 'прилагаются. ' + qualification, 11, None)
    assert _summary_candidates([source]) == []


def test_summary_fallback_requires_confirmed_fact_and_technical_failure():
    from documents_bot.ai.evidence import Fact
    from documents_bot.ai.rag import GroundedAnswer
    source = SearchResult('one.pdf', 'Правила', 'Записи ведутся ежедневно.', 11, None)
    answer = GroundedAnswer(source.excerpt, (source,))
    answerer = RAGAnswerer('unused', include_summary=True)
    answerer._model = RecordingModel(exception=RuntimeError('unavailable'))
    fact = Fact('периодичность', '', r'ежедневн')
    assert answerer._summarize_answer('Как часто?', answer, (fact,)).summary == source.excerpt
    assert answerer._summarize_answer('Как часто?', answer, ()).summary is None
    answerer._model = RecordingModel(response={'choices': [{'message': {'content': '{"summary":[]}'}}]})
    assert answerer._summarize_answer('Как часто?', answer, (fact,)).summary is None


def test_first_stage_failure_recovers_only_a_single_recognized_fact(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one.pdf', 'Практика СПО',
                          'Вторая графа содержит основные виды деятельности.', 11,
                          'https://example.org/one.pdf')
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: list(sources))
    model = RecordingModel(exception=RuntimeError('unavailable'))
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
    answer = answerer.answer_with_sources('Содержание дневника практики?', [source])
    assert answer.summary == source.excerpt
    assert answer.sources == (source,)
    assert answerer.answer_with_sources('Содержание дневника практики? Где его сдать?', [source]) is None
    assert answerer.answer_with_sources('Содержание дневника практики?', [source, source]) is None


def test_summary_uses_only_final_grounded_passages(monkeypatch):
    import documents_bot.ai.rag as rag
    passage = SearchResult('one.pdf', 'Rules', 'First complete sentence.', 1,
                           'https://example.org/one.pdf',
                           continuation=Chunk('one.pdf', 'Second complete sentence.', 2))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [passage])
    model = _summary_model([1], [2])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources('Question?', [passage])
    payload = json.loads(model.calls[1]['messages'][1]['content'])
    assert payload['sentences'][1]['page'] == 2
    assert answer.summary == 'Second complete sentence.'
    assert answer.sources[1].download_url == 'https://example.org/one.pdf'


def test_summary_deduplicates_identical_text_but_keeps_both_sources(monkeypatch):
    import documents_bot.ai.rag as rag
    text = 'Вторая графа содержит основные виды деятельности обучающегося.'
    sources = [SearchResult('spo.pdf', 'Практика СПО', text, 11, 'https://example.org/spo'),
               SearchResult('vo.pdf', 'Практика ВО', text, 12, 'https://example.org/vo')]
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, results: sources)
    model = _summary_model([1, 2], [1, 2])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Какие правила?', sources)
    assert answer.summary == text
    assert [(source.page, source.download_url) for source in answer.sources] == [
        (11, 'https://example.org/spo'), (12, 'https://example.org/vo')]
    assert answer.summary_sources == tuple(sources)


def test_summary_requires_all_requested_facts():
    from documents_bot.ai.evidence import Fact
    from documents_bot.ai.rag import GroundedAnswer
    first = SearchResult('one.pdf', 'Правила', 'Записи ведут ежедневно.', 1, None)
    second = SearchResult('one.pdf', 'Правила', 'Отчёт подают до пятницы.', 2, None)
    answer = GroundedAnswer('Выдержки', (first, second))
    facts = (Fact('периодичность', '', r'ежедневн'), Fact('срок', '', r'пятниц'))
    answerer = RAGAnswerer('unused', include_summary=True)
    answerer._model = RecordingModel(response={'choices': [{'message': {'content': '{"summary":[1]}'}}]})
    assert answerer._summarize_answer('Как часто и когда?', answer, facts).summary is None
    answerer._model = RecordingModel(response={'choices': [{'message': {'content': '{"summary":[1,2]}'}}]})
    selected = answerer._summarize_answer('Как часто и когда?', answer, facts)
    assert selected.summary == first.excerpt + ' ' + second.excerpt
    assert selected.summary_sources == (first, second)


def test_summary_requires_separate_evidence_for_each_education_level():
    from documents_bot.ai.evidence import Fact
    from documents_bot.ai.rag import GroundedAnswer
    spo = SearchResult('spo.pdf', 'СПО', 'Практика оформляется приказом директора.', 1, None, education_scope=('СПО',))
    vo = SearchResult('vo.pdf', 'ВО', 'Практика оформляется приказом проректора.', 1, None, education_scope=('ВО',))
    facts = (Fact('приказ ВО', '', r'приказ', 'ВО'), Fact('приказ СПО', '', r'приказ', 'СПО'))
    answerer = RAGAnswerer('unused', include_summary=True)
    answerer._model = RecordingModel(response={'choices': [{'message': {'content': '{"summary":[1]}'}}]})
    assert answerer._summarize_answer('ВО и СПО?', GroundedAnswer('Выдержки', (spo, vo)), facts).summary is None


def test_summary_rejects_mixed_numbered_sections():
    from documents_bot.ai.rag import _summary_candidates
    source = SearchResult('one.pdf', 'Правила', 'Записи ведут ежедневно. 6.2 Дневник прилагают отдельно.', 1, None)
    assert _summary_candidates([source]) == []


def test_summary_recovers_complete_numbered_clause_from_fragment():
    from documents_bot.ai.rag import _summary_candidates
    fragment = ('6.1 Записи ведут ежедневно. 6.2 Форма указана в приложении. '
                '6.3 Дневник прилагают отдельно. Правило не распространяется на заочную форму. '
                '6.4 Отчёт подписывает руководитель.')
    source = SearchResult('one.pdf', 'Правила',
                          'Записи ведут ежедневно. 6.2 Форма указана в приложении. '
                          '6.3 Дневник прилагают отдельно.', 11, None, fragment=fragment)
    candidates = _summary_candidates([source])
    assert candidates[0][1] == ('Дневник прилагают отдельно. '
                                'Правило не распространяется на заочную форму.')
    assert candidates[0][0].excerpt == '6.3 ' + candidates[0][1]
    assert candidates[0][0].page == 11


def test_summary_never_extracts_clause_without_closing_boundary():
    from documents_bot.ai.rag import _summary_candidates
    excerpt = 'Записи ведут ежедневно. 6.2 Форма указана в приложении и изменяется в зависимости от'
    source = SearchResult('one.pdf', 'Правила', excerpt, 11, None, fragment=excerpt)
    assert _summary_candidates([source]) == []


@pytest.mark.parametrize('number,page,opening,fact,closing', [
    (1, 8, '– решение Комиссии. Секретарь Комиссии оформляет протоколы Комиссии. '
     'Протоколы подписываются председательствующим и секретарем Комиссии. ',
     'Протоколы хранятся у секретаря Комиссии 5 лет.',
     ' 4.8 Решение Комиссии доводится до сведения обучающегося.'),
    (9, 14, '4.7 При восстановлении в состав обучающихся общая продолжительность обучения обучающегося '
     'на бесплатной основе не должна превышать срока, установленного учебным планом освоения '
     'образовательной программы (с учетом формы обучения), более, чем на 1 учебный год. 4.8 ',
     'Заявление о восстановлении, поданное в деканат факультета / дирекцию института (филиала) / '
     'Многопрофильного колледжа, рассматривается аттестационной комиссией факультета/института '
     '(филиала)/Многопрофильного колледжа в недельный срок.',
     ' При этом выполняющим обязанности заместителя декана факультета / директора института (филиала) '
     'по учебной работе / заместителем директора по учебной работе Многопрофильного колледжа устанавливаются '
     'курс обучения, академическая разница в учебных планах и сроки ее ликвидации, а также основа обучения '
     '(платная/бесплатная), о чем делается соответствующая запись на заявлении восстанавливающегося.'),
    (12, 9, '2.21 Обучающийся по индивидуальному учебному плану обязан добросовестно осваивать '
     'образовательную программу, ВЫПОЛНЯТЬ индивидуальный учебный план, в том числе выполнять задания, '
     'посещать предусмотренные рейтинг-планом учебные занятия, осуществлять самостоятельную подготовку к занятиям. '
     '2.22 Ответственность за выполнение индивидуального учебного плана лежит на обучающемся. 2.23 ',
     'Контроль за выполнением обучающимся индивидуального учебного плана осуществляют деканы факультетов '
     '(директора институтов).', ''),
], ids=['protocols', 'readmission', 'plan-control'])
def test_summary_preserves_confirmed_pdf_fact(monkeypatch, number, page, opening, fact, closing):
    import asyncio

    import documents_bot.ai.rag as rag
    from documents_bot.core.scenario import select_answer
    from scripts.evaluate_corpus_quality import CASE_EVIDENCE, CASES

    question, document, _ = CASES[number - 1]
    fragment = opening + fact + closing
    excerpt = fact + closing if number == 1 else opening + fact
    source = SearchResult(document + '.pdf', document, excerpt, page,
                          'https://example.org/' + document + '.pdf', fragment=fragment)
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: list(sources))

    class Model(RecordingModel):
        def create_chat_completion(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                content = {'evidence': [1]}
            else:
                sentences = json.loads(kwargs['messages'][1]['content'])['sentences']
                content = {'summary': [sentence['id'] for sentence in sentences if sentence['text'] == fact]}
            return {'choices': [{'message': {'content': json.dumps(content, ensure_ascii=False)}}]}

    class Queue:
        async def run(self, generate, *args):
            return generate(*args)

    model = Model()
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
    selection = asyncio.run(select_answer(question, [source], 'rag_summary', answerer, Queue()))
    assert len(model.calls) == 2
    assert all(marker in selection.summary.casefold() for marker in CASE_EVIDENCE[number])
    assert selection.summary == fact
    assert any(fact in item.excerpt for item in selection.sources)
    assert [(item.page, item.download_url) for item in selection.summary_sources] == [(page, source.download_url)]


@pytest.mark.parametrize('qualifier', [
    'При этом подача без согласия не допускается.',
    'При повторной подаче потребуется письменное согласие.',
    'Для заочной формы срок применяется только при повторной подаче.',
])
def test_summary_does_not_extract_first_sentence_without_later_qualification(qualifier):
    from documents_bot.ai.rag import _summary_candidates

    first = '6.2 Заявление рассматривают в течение десяти дней.'
    excerpt = '6.1 Общий порядок действует с начала семестра. ' + first
    fragment = excerpt + ' ' + qualifier + ' ' + 'Подробный перечень документов ' * 10 + 'изложен далее.'
    source = SearchResult('one.pdf', 'Правила', excerpt, 11, None, fragment=fragment)
    assert all(first[4:] not in text for _, text in _summary_candidates([source]))


def test_summary_recovers_complete_opening_block_before_numbered_clause():
    from documents_bot.ai.rag import _summary_candidates
    opening = ('При оформлении документа допускается перенос в словах, кроме заголовков. '
               'В целях экономии бумаги допускается двухсторонняя печать листа.')
    fragment = opening + ' 8.1.3 Полужирный шрифт применяют для заголовков.'
    excerpt = ('В целях экономии бумаги допускается двухсторонняя печать листа. '
               '8.1.3 Полужирный шрифт применяют для заголовков.')
    source = SearchResult('one.pdf', 'Правила', excerpt, 27, 'https://example.org/one.pdf', fragment=fragment)
    selected, text = _summary_candidates([source])[0]
    assert text == opening
    assert selected.excerpt == opening
    assert (selected.page, selected.download_url) == (27, source.download_url)


def test_summary_opening_block_keeps_following_exception():
    from documents_bot.ai.rag import _summary_candidates
    opening = 'При оформлении документа допускается перенос слов. Двусторонняя печать разрешена.'
    fragment = opening + ' 8.1.3 Заочная форма исключена.'
    source = SearchResult('one.pdf', 'Правила', fragment, 27, None, fragment=fragment)
    assert not _summary_candidates([source])


@pytest.mark.parametrize('ending', ['Исключение: заочная форма запрещена.',
                                     'Правило не распространяется на заочную форму.',
                                     'Заочная форма исключена.',
                                     'Применяется общий порядок. Для заочной формы данный порядок не действует.'])
def test_summary_does_not_drop_exception_in_next_numbered_clause(ending):
    from documents_bot.ai.rag import _summary_candidates
    excerpt = ('6.1 Общие сведения. 6.2 Подача разрешена. 6.3 ' + ending +
               ' 6.4 Порядок подачи.')
    source = SearchResult('one.pdf', 'Правила', excerpt, 11, None, fragment=excerpt)
    assert 'Подача разрешена.' not in [text for _, text in _summary_candidates([source])]


def test_summary_shows_expanded_clause_with_its_source():
    from documents_bot.ai.rag import GroundedAnswer
    fragment = ('6.1 Записи ведут ежедневно. 6.2 Форма указана в приложении. '
                '6.3 Дневник прилагают отдельно. Правило не распространяется на заочную форму. '
                '6.4 Отчёт подписывает руководитель.')
    source = SearchResult('one.pdf', 'Правила',
                          'Записи ведут ежедневно. 6.2 Форма указана в приложении. '
                          '6.3 Дневник прилагают отдельно.', 11,
                          'https://example.org/one.pdf', fragment=fragment)
    answerer = RAGAnswerer('unused', include_summary=True)
    answerer._model = RecordingModel(response={'choices': [{'message': {'content': '{"summary":[1]}'}}]})
    answer = answerer._summarize_answer('Как прикладывают дневник?', GroundedAnswer(source.excerpt, (source,)), ())
    assert answer.summary == 'Дневник прилагают отдельно. Правило не распространяется на заочную форму.'
    assert answer.summary_sources[0] in answer.sources
    assert answer.summary in answer.summary_sources[0].excerpt
    assert answer.summary_sources[0].page == 11
    assert answer.summary_sources[0].download_url == source.download_url


def test_summary_technical_fallback_shows_expanded_source(monkeypatch):
    import documents_bot.ai.rag as rag
    from documents_bot.ai.evidence import Fact
    fragment = ('6.1 Записи ведут ежедневно. 6.2 ' + 'Подробные правила ' * 25 +
                'применяются. 6.3 Дневник прилагают отдельно. '
                'Заочная форма освобождена. 6.4 Отчёт подписывают.')
    excerpt = ('Записи ведут ежедневно. 6.2 ' + 'Подробные правила ' * 25 +
               'применяются. 6.3 Дневник прилагают отдельно.')
    source = SearchResult('one.pdf', 'Правила', excerpt, 11, None, fragment=fragment)
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: list(sources))
    monkeypatch.setattr(rag, 'requested_facts', lambda question: (Fact('дневник', '', r'дневник'),))
    monkeypatch.setattr(rag, '_complete_facts', lambda *args: rag.GroundedAnswer(excerpt, (source,)))
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: RecordingModel(exception=RuntimeError()),
                           include_summary=True)
    answer = answerer.answer_with_sources('Как прикладывают дневник?', [source])
    assert answer.summary == 'Дневник прилагают отдельно. Заочная форма освобождена.'
    assert answer.summary_sources[0] in answer.sources
    assert answer.summary in answer.summary_sources[0].excerpt


@pytest.mark.parametrize('text', [
    'Введён в действие приказом ФГБОУ ВО «МГУ им.',
    'Введён в действие приказом МГУ им.',
    'Введён в действие приказом МГУ им. Н.П.',
    'Документ действует с 2026 года (по приказу.',
])
def test_summary_rejects_truncated_abbreviation_and_unbalanced_punctuation(text):
    from documents_bot.ai.rag import _summary_candidates
    source = SearchResult('one.pdf', 'Правила', text, 1, None)
    assert _summary_candidates([source]) == []


def test_requested_facts_recognize_revision_and_orders_wording():
    from documents_bot.ai.evidence import requested_facts
    revision = requested_facts('С какого дня действует СТО 006–2025 и вместо какой редакции он введён?')
    orders = requested_facts('Чьи приказы направляют на практику студентов ВО и СПО?')
    assert {fact.label for fact in revision} >= {'дата введения в действие', 'заменённая редакция'}
    assert {fact.level for fact in orders} >= {'ВО', 'СПО'}


@pytest.mark.parametrize('summary', [
    [{'text': 'Подайте заявку за три рабочих дня.', 'supports': [{'id': 2, 'quote': 'не позднее чем за три рабочих дня'}]}],
    [{'text': 'Подайте заявку за три рабочих дня.', 'supports': [{'id': 1, 'quote': 'выдуманная выдержка'}]}],
    [{'text': 'Подайте заявку за три рабочих дня.', 'supports': [{'id': True, 'quote': 'не позднее чем за три рабочих дня'}]}],
    [{'text': 'Подайте заявку за пять рабочих дней.', 'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}]}],
    [{'text': 'Подайте заявку за три календарных дня.', 'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}]}],
    [{'text': 'Подайте заявку за три рабочих дня.', 'supports': [{'id': 1, 'quote': 'не позднее … рабочих дня'}]}],
    [{'text': 'Заявку подают.', 'supports': [{'id': 1, 'quote': 'Заявку'}]}],
    [{'text': 'Заявку подают.', 'supports': [{'id': 1, 'quote': 'а' * 161}]}],
    [{'text': 'Подайте заявку за три рабочих дня.', 'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}, {'id': 1, 'quote': 'выдуманная выдержка'}]}],
    'неверный тип',
])
def test_invalid_summary_preserves_verified_excerpt(summary):
    source = SearchResult('one', 'Регламент', 'Заявку подают не позднее чем за три рабочих дня.', 1, None)
    model = _summary_model([1], summary)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Когда подать заявку?', [source])
    assert answer.summary is None
    assert answer.text == source.excerpt
    assert answer.sources[0].page == 1


@pytest.mark.parametrize('bad_response', [
    RuntimeError('недоступно'),
    {'choices': [{'message': {'content': ''}}]},
    {'choices': [{'message': {'content': '{не JSON'}}]},
    {'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]},
    {'choices': [{'message': {'content': '{"summary":[],"summary":[]}'}}]},
    {'choices': [{'message': {'content': '{"summary":[{"text":"A","text":"B","supports":[]}]}'}}]},
])
def test_summary_second_stage_failure_preserves_evidence(bad_response):
    source = SearchResult('one', 'Регламент', 'Заявку подают не позднее чем за три рабочих дня.', 1, None)
    class Model(RecordingModel):
        def create_chat_completion(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return {'choices': [{'message': {'content': '{"evidence":[1]}'}}]}
            if isinstance(bad_response, Exception):
                raise bad_response
            return bad_response
    model = Model()
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Когда подать заявку?', [source])
    assert len(model.calls) == 2
    assert answer.summary is None
    assert answer.text == source.excerpt
    assert answer.sources == (source,)


def test_summary_rejects_any_page_changed_to_every_page(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one.pdf', 'Правила', 'Подпись можно разместить на любой из страниц документа.', 3, None)
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    model = _summary_model([1], [{'text': 'Подпись размещают на каждой странице документа.',
                                  'supports': [{'id': 1, 'quote': 'на любой из страниц документа'}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Где можно разместить подпись?', [source])
    assert answer.summary is None
    assert answer.sources == (source,)


def test_summary_rejects_misattributed_illustration_caption_rule(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one.pdf', 'СТО 004',
        'При этом наименование помещают на той странице, с которой начинаются иллюстрации, поясняющие данные – на любой', 20, None,
        continuation=Chunk('one.pdf', 'из страниц, на которых расположены иллюстрации, а под ними или непосредственно под иллюстрацией на каждой из страниц, на которых распложены данные иллюстрации, указывают «Рисунок__, лист__».', 21))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    model = _summary_model([1], [{'text': 'Название рисунка располагают на странице, с которой начинаются иллюстрации, а пояснение размещают непосредственно под иллюстрацией на каждой странице.',
        'supports': [{'id': 1, 'quote': 'При этом наименование помещают на той странице, с которой начинаются иллюстрации, поясняющие данные – на любой'},
                     {'id': 2, 'quote': 'а под ними или непосредственно под иллюстрацией на каждой из страниц, на которых распложены данные иллюстрации, указывают «Рисунок__, лист__».'}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'На какой странице название рисунка и где пояснение?', [source])
    assert answer.summary is None
    assert [item.page for item in answer.sources] == [20, 21]


def test_summary_docx_has_no_page_and_uses_visible_excerpt(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one.docx', 'Правила', 'Заявку подают не позднее чем за три рабочих дня.', None, None)
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    model = _summary_model([1], [1])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Когда подать заявку?', [source])
    payload = json.loads(model.calls[1]['messages'][1]['content'])
    assert payload['sentences'] == [{'id': 1, 'title': source.title, 'page': None, 'text': source.excerpt}]
    assert answer.summary == source.excerpt


def test_summary_rejects_quote_joining_different_pages(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one.pdf', 'Правила', 'Заявку подают не позднее чем', 1, None,
                          continuation=Chunk('one.pdf', 'за три рабочих дня до начала.', 2))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    model = _summary_model([1], [{'text': 'Заявку подают за три рабочих дня.',
                                  'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Когда подать заявку?', [source])
    assert answer.summary is None
    assert [item.page for item in answer.sources] == [1, 2]


def test_summary_small_token_budget_retains_old_schema():
    model = RecordingModel()
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model,
                           include_summary=True, max_tokens=383)
    assert not answerer.summary_enabled
    answerer.answer('Вопрос', [SearchResult('one', 'A', 'Содержимое документа.', 1, None)])
    assert set(model.calls[0]['response_format']['schema']['properties']) == {'evidence'}


@pytest.mark.parametrize(('doc_id', 'page', 'excerpt'), [
    ('one', 2, 'Заявку подают не позднее чем за три рабочих дня.'),
    ('other', 1, 'Заявку подают не позднее чем за три рабочих дня.'),
    ('one', 1, 'Другая проверенная выдержка.'),
])
def test_summary_is_removed_when_postprocessing_loses_support(monkeypatch, doc_id, page, excerpt):
    import documents_bot.ai.rag as rag
    source = SearchResult('one', 'Регламент', 'Заявку подают не позднее чем за три рабочих дня.', 1, None)
    replacement = SearchResult(doc_id, 'Регламент', excerpt, page, None)
    model = _summary_model([1], [{'text': 'Подайте заявку за три рабочих дня.',
                                  'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}]}])
    monkeypatch.setattr(rag, 'requested_facts', lambda question: (object(),))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    monkeypatch.setattr(rag, '_complete_facts', lambda *args: rag._grounded_passages([replacement]))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Вопрос', [source])
    assert answer.summary is None
    assert answer.text == replacement.excerpt


def test_summary_survives_removal_of_unrelated_excerpt(monkeypatch):
    import documents_bot.ai.rag as rag
    question = 'Где проставляют номер страницы на листе без рамки по СТО 006 и ставят ли после него точку?'
    source = SearchResult('sto.pdf', 'СТО 006', 'На листе без рамки номер страницы проставляют в центре нижней части листа без точки.', 28, 'https://example.org/sto.pdf')
    extra = SearchResult('sto.pdf', 'СТО 006', 'Оформление следующего раздела документа.', 29, 'https://example.org/sto.pdf')
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source, extra])
    model = _summary_model([1, 2], [1])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(question, [source, extra])
    assert len(model.calls) == 2
    assert [item['page'] for item in json.loads(model.calls[1]['messages'][1]['content'])['sentences']] == [28]
    assert set(model.calls[0]['response_format']['schema']['properties']) == {'evidence'}
    assert answer.summary == source.excerpt
    assert [(s.page, s.download_url) for s in answer.sources] == [(28, 'https://example.org/sto.pdf')]


def test_summary_survives_reordering(monkeypatch):
    from types import SimpleNamespace
    import documents_bot.ai.rag as rag
    source = SearchResult('one', 'Регламент', 'Заявку подают не позднее чем за три рабочих дня.', 1, None)
    other = SearchResult('two', 'Правила', 'Приём заявок осуществляется ежедневно.', 2, None)
    model = _summary_model([1, 2], [2])
    monkeypatch.setattr(rag, 'requested_facts', lambda question: (SimpleNamespace(label='срок подачи'),))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source, other])
    monkeypatch.setattr(rag, '_complete_facts', lambda *args: rag._grounded_passages([other, source]))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources('Вопрос', [source, other])
    assert answer.summary == source.excerpt
    assert answer.sources == (other, source)


def test_summary_is_removed_when_postprocessing_drops_its_source(monkeypatch):
    import documents_bot.ai.rag as rag
    dropped = SearchResult('one', 'Регламент', 'Заявку подают не позднее чем за три рабочих дня.', 1, None)
    kept = SearchResult('two', 'Правила', 'Приём заявок осуществляется ежедневно.', 2, None)
    model = _summary_model([1, 2], [{'text': 'Подайте заявку за три рабочих дня.',
                                     'supports': [{'id': 1, 'quote': 'не позднее чем за три рабочих дня'}]}])
    monkeypatch.setattr(rag, 'requested_facts', lambda question: (object(),))
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [dropped, kept])
    monkeypatch.setattr(rag, '_complete_facts', lambda *args: rag._grounded_passages([kept]))
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Вопрос', [dropped, kept])
    assert answer.summary is None
    assert answer.sources == (kept,)
    assert answer.text == kept.excerpt


@pytest.mark.parametrize('content', [
    '{"evidence":[1],"summary":[],"unknown":true}',
    '{"evidence":[true],"summary":[]}',
])
def test_summary_protocol_rejects_duplicate_unknown_and_invalid_evidence(content):
    source = SearchResult('one', 'Документ', 'Проверенная выдержка документа.', 1, None)
    model = RecordingModel(response={'choices': [{'message': {'content': content}}]})
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
    assert answerer.answer_with_sources('Вопрос', [source]) is None


def test_truncated_summary_protocol_uses_technical_fallback():
    source = SearchResult('one', 'Документ', 'Проверенная выдержка документа.', 1, None)
    model = RecordingModel(response={'choices': [{'finish_reason': 'length',
                                               'message': {'content': '{"evidence":[1],"summary":['}}]})
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True)
    assert answerer.answer_with_sources('Вопрос', [source]) is None


def test_empty_summary_selection_can_restore_fact_without_summary():
    source = SearchResult('practice.pdf', 'Практика СПО', 'Абзацный отступ равен 1,25 см.', 9, None)
    model = _summary_model([], [{'text': 'Абзацный отступ равен 1,25 см.',
                                 'supports': [{'id': 1, 'quote': source.excerpt}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Какой абзацный отступ?', [source])
    assert answer.summary is None
    assert len(model.calls) == 1
    assert answer.text == source.excerpt
    assert answer.sources[0].page == 9


def test_partial_summary_answer_keeps_excerpt_and_missing_fact_notice():
    source = SearchResult('practice.pdf', 'Практика СПО', 'Абзацный отступ равен 1,25 см.', 9, None)
    model = _summary_model([1], [{'text': 'Абзацный отступ равен 1,25 см.',
                                  'supports': [{'id': 1, 'quote': source.excerpt}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Какой абзацный отступ и какой кегль для таблиц?', [source])
    assert answer.summary is None
    assert len(model.calls) == 1
    assert source.excerpt in answer.text
    assert 'размер шрифта в таблицах' in answer.text.lower()
    assert 'размер шрифта в таблицах' in answer.missing_facts
    assert answer.sources[0].page == 9


def test_summary_rejects_wrong_punctuation_rule(monkeypatch):
    import documents_bot.ai.rag as rag
    source = SearchResult('one', 'Стандарт',
                          'На листе без рамки номер страницы указывают внизу без точки.', 28, None)
    model = _summary_model([1], [{'text': 'Ставьте точку после номера.',
                                  'supports': [{'id': 1, 'quote': 'номер страницы указывают внизу без точки'}]}])
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [source])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources(
        'Где номер страницы на листе без рамки и ставят ли после него точку?', [source])
    assert answer.summary is None
    assert answer.sources


def test_answer_receives_question_and_matching_document_sources():
    model = RecordingModel()
    loaded = []
    def factory(**kwargs):
        loaded.append(kwargs)
        return model
    answerer = RAGAnswerer('/tmp/model.gguf', model_factory=factory)
    sources = [
        SearchResult('one.pdf', 'Стандарт', 'Записи делаются ежедневно.', 12, 'https://example.org/standard.pdf'),
        SearchResult('two.docx', 'Правила', 'Таблица с результатами.', None, None),
    ]
    assert not loaded
    assert answerer.answer('Что писать в дневнике?', sources) == 'Записи делаются ежедневно.'
    assert loaded[0]['model_path'] == '/tmp/model.gguf'
    request = model.calls[0]
    assert request['temperature'] == 0
    messages = request['messages']
    system = next(message['content'] for message in messages if message['role'] == 'system').lower()
    assert 'отрыв' in system and 'не придумы' in system
    assert 'недостаточно' in system or 'не содержит нужных данных' in system
    user = json.loads(next(message['content'] for message in messages if message['role'] == 'user'))
    assert user['question'] == 'Что писать в дневнике?'
    assert user['sources'] == [
        {'id': 1, 'title': 'Стандарт', 'page': 12, 'excerpt': 'Записи делаются ежедневно.'},
        {'id': 2, 'title': 'Правила', 'page': None, 'excerpt': 'Таблица с результатами.'},
    ]
    assert answerer.answer('Повторный запрос', sources)
    assert len(loaded) == 1


def test_no_sources_reports_insufficient_data_without_loading_model():
    def factory(**kwargs):
        raise AssertionError('Модель не должна загружаться')
    result = RAGAnswerer('/tmp/model.gguf', model_factory=factory).answer('Вопрос', [])
    assert 'недостаточно' in result.lower()


@pytest.mark.parametrize('response', [
    {'choices': [{'message': {'role': 'assistant', 'content': ''}}]},
    {'choices': [{'message': {'role': 'assistant', 'content': '   '}}]},
    {'choices': []},
    {'choices': [{'message': {'role': 'assistant', 'content': None}}]},
])
def test_empty_or_malformed_model_output_preserves_fallback(response):
    model = RecordingModel(response=response)
    answerer = RAGAnswerer('/tmp/model.gguf', model_factory=lambda **kwargs: model)
    assert answerer.answer('Вопрос', [SearchResult('a', 'A', 'Текст', 1, None)]) is None


def test_failure_loading_or_generating_model_preserves_fallback():
    def failed_factory(**kwargs):
        raise RuntimeError('модель недоступна')
    source = [SearchResult('a', 'A', 'Текст', 1, None)]
    assert RAGAnswerer('/tmp/model.gguf', model_factory=failed_factory).answer('Вопрос', source) is None
    model = RecordingModel(exception=RuntimeError('сбой генерации'))
    assert RAGAnswerer('/tmp/model.gguf', model_factory=lambda **kwargs: model).answer('Вопрос', source) is None


def test_model_can_report_insufficient_evidence():
    model = RecordingModel(response={'choices': [{'message': {'role': 'assistant', 'content': '{"evidence":[]}'}}]})
    answerer = RAGAnswerer('/tmp/model.gguf', model_factory=lambda **kwargs: model)
    assert 'недостаточно' in answerer.answer('Сроки?', [SearchResult('a', 'A', 'Название', None, None)]).lower()


@pytest.mark.parametrize('content', [
    '{', '[]', '{}', '{"evidence":[1],"evidence":[]}', '{"evidence":[],"evidence":[1]}', '{"evidence": null}', '{"evidence": [true]}',
    '{"evidence": [0]}', '{"evidence": [2]}', '{"evidence": [1, 2]}',
    '{"evidence": [], "extra": 1}',
])
def test_invalid_evidence_response_uses_technical_fallback(content):
    model = RecordingModel(response={'choices': [{'message': {'content': content}}]})
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model)
    assert answerer.answer_with_sources('Вопрос', [SearchResult('a', 'A', 'Текст', 1, None)]) is None


def test_answer_receives_full_fragment_instead_of_short_excerpt():
    model = RecordingModel()
    answerer = RAGAnswerer('/tmp/model.gguf', model_factory=lambda **kwargs: model)
    source = SearchResult('full.pdf', 'Правила', 'Короткая выдержка.', 7, None,
                          fragment='Короткая выдержка. Подробности доступны в полном фрагменте.')
    assert answerer.answer('Вопрос', [source])
    user_payload = json.loads(model.calls[0]['messages'][1]['content'])
    assert [item['excerpt'] for item in user_payload['sources']] == [
        'Короткая выдержка.', 'Подробности доступны в полном фрагменте.',
    ]


def test_truncated_generation_falls_back_to_sources():
    model = RecordingModel(response={'choices': [{'finish_reason': 'length', 'message': {'role': 'assistant', 'content': 'Незавершённый ответ'}}]})
    answerer = RAGAnswerer('/tmp/model.gguf', model_factory=lambda **kwargs: model)
    assert answerer.answer('Вопрос', [SearchResult('a', 'A', 'Текст', 1, None)]) is None


def test_configured_context_and_answer_limits_reach_model():
    model = RecordingModel()
    model_settings = []
    def factory(**kwargs):
        model_settings.append(kwargs)
        return model
    answerer = RAGAnswerer('model.gguf', model_factory=factory, context_size=6144, max_tokens=640)
    source = SearchResult('one', 'Правила', 'Текст', 1, None)
    assert answerer.answer('Вопрос', [source])
    assert model_settings[0]['n_ctx'] == 6144
    assert model.calls[0]['max_tokens'] == 640


@pytest.mark.parametrize(('context_size', 'max_tokens'), [(0, 1), (1000, 0), (1000, -1), (1000, 1000), (1000, 1001)])
def test_invalid_token_budgets_fail_before_loading_model(context_size, max_tokens):
    with pytest.raises(ValueError):
        RAGAnswerer('model.gguf', context_size=context_size, max_tokens=max_tokens)


def test_question_follows_long_source_content_in_model_prompt():
    model = RecordingModel()
    source = SearchResult('a.pdf', 'Положение', 'Выдержка', 1, None, fragment='Текст документа. ' * 50)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: model)
    answerer.answer('Сколько платят?', [source])
    prompt = model.calls[0]['messages'][1]['content']
    assert prompt.index('Текст документа.') < prompt.index('Сколько платят?')


@pytest.mark.parametrize('content', [
    '{"evidence":[{"source":1,"quote":"Пересдача стоит 5000 рублей."}]}',
    '{"evidence":[2]}',
    '{"evidence":[true]}',
    'Пересдача стоит 5000 рублей.',
])
def test_unverified_generation_is_never_displayed(content):
    model = RecordingModel(response={'choices': [{'message': {'content': content}}]})
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: model)
    answer = answerer.answer('Назови сумму', [SearchResult('rules.pdf', 'Правила', 'Сроки устанавливает кафедра.', 3, None)])
    assert answer is None


def test_grounded_answer_returns_exact_passage_and_its_original_page():
    model = RecordingModel(response={'choices': [{'message': {'content': '{"evidence":[1]}'}}]})
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: model)
    result = answerer.answer_with_sources('Какой срок?', [
        SearchResult('one.docx', 'Другой документ', 'Общие сведения.', None, None),
        SearchResult('two.pdf', 'Правила', 'Выдержка', 11, 'https://example.org/rules.pdf', fragment='Срок — 30\nдней. Затем прохождение процедуры.'),
    ])
    assert result.text == 'Срок — 30 дней.'
    assert [(s.id, s.page, s.download_url) for s in result.sources] == [('two.pdf', 11, 'https://example.org/rules.pdf')]


def test_gpu_layers_reach_model_factory():
    loaded = []
    def factory(**kwargs):
        loaded.append(kwargs)
        return RecordingModel()
    answerer = RAGAnswerer('model.gguf', model_factory=factory, gpu_layers=-1)
    assert answerer.answer('Вопрос', [SearchResult('one.docx', 'Документ', 'Правило.', None, None)])
    assert loaded[0]['n_gpu_layers'] == -1


def test_docx_page_count_does_not_remove_substantive_text():
    source = SearchResult('one.docx', 'Документ', 'Срок подачи — 14 дней. Всего листов 3. Подпись обязательна.', None, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    assert 'Срок подачи — 14 дней.' in answerer.answer('Какой срок подачи?', [source])


def test_context_budget_drops_lower_priority_passages_before_model_call():
    class TokenCountingModel(RecordingModel):
        def tokenize(self, text, **kwargs):
            return list(text)

    model = TokenCountingModel()
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: model,
                            context_size=1250, max_tokens=100)
    sources = [
        SearchResult('one.docx', 'Документ', 'Срок подачи — 30 дней.', None, None),
        SearchResult('two.docx', 'Таблица', 'ABC123 ' * 140, None, None),
    ]
    assert answerer.answer('Какой срок подачи?', sources) == 'Срок подачи — 30 дней.'
    payload = json.loads(model.calls[0]['messages'][1]['content'])
    assert len(payload['sources']) == 1


def test_docx_table_passage_keeps_the_booking_channel_and_deadline_together():
    source = SearchResult('one.docx', 'Документ', 'Студия | Заявку подают онлайн. Минимальный срок — 48 часов.', None, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    assert answerer.answer('Как подать заявку в студию и какой срок?', [source]) == source.excerpt

@pytest.mark.parametrize(('question', 'unrelated', 'supported'), [
    ('Нужно внести залог за термоковрик?', 'Термоковрик возвращают лаборанту.', 'Залог за термоковрик составляет 500 рублей.'),
    ('Подтверди, что пересдача стоит 3800 рублей.', 'В таблице ставят прочерк.', 'Стоимость пересдачи составляет 1000 рублей.'),
])
def test_money_question_requires_a_passage_about_the_asked_financial_fact(question, unrelated, supported):
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    assert 'недостаточно' in answerer.answer(question, [SearchResult('rules.docx', 'Правила', unrelated, None, None)]).lower()
    assert answerer.answer(question, [SearchResult('rules.docx', 'Правила', supported, None, None)]) == supported


def test_required_facts_are_independently_preserved_in_answer():
    sources = [
        SearchResult('practice.pdf', 'Практика СПО', 'Абзацный отступ равен 1,25 см.', 9, None),
        SearchResult('practice.pdf', 'Практика СПО', 'Размер шрифта в таблицах — 12 пт.', 9, None),
        SearchResult('practice.pdf', 'Практика СПО', 'Каждый раздел начинается с новой страницы.', 9, None),
    ]
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer_with_sources('Какой абзацный отступ и какой кегль для таблиц?', sources)
    assert '1,25 см' in answer.text
    assert '12 пт' in answer.text
    assert 'Каждый раздел' not in answer.text


def test_partial_answer_identifies_the_missing_fact():
    source = SearchResult('practice.pdf', 'Практика СПО', 'Абзацный отступ равен 1,25 см.', 9, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer_with_sources('Какой абзацный отступ и какой кегль для таблиц?', [source])
    assert '1,25 см' in answer.text
    assert 'не удалось найти' in answer.text.lower()
    assert 'размер шрифта в таблицах' in answer.text.lower()
    assert answer.sources[0].page == 9


def test_transfer_extract_requires_ege_results_even_with_nearby_vocabulary():
    query = 'Как заказать выписку с баллами ЕГЭ для перевода?'
    unrelated = SearchResult('rules.pdf', 'Правила', 'Выписку оценок для перевода заверяет декан.', 3, None)
    relevant = SearchResult('guide.docx', 'Справка', 'Выписку с результатами ЕГЭ заказывают в приёмной комиссии.', None, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    rejected = answerer.answer_with_sources(query, [unrelated])
    assert 'недостаточно' in rejected.text.lower() and not rejected.sources
    accepted = answerer.answer_with_sources(query, [unrelated, relevant])
    assert 'приёмной комиссии' in accepted.text
    assert [(source.id, source.page) for source in accepted.sources] == [('guide.docx', None)]


def test_table_footnote_candidate_excludes_rule_for_ordinary_footnotes():
    query = 'Где оставлять примечание в виде сноски к ячейке таблицы?'
    sources = [
        SearchResult('rules.pdf', 'Стандарт', 'Сноску помещают в конце страницы.', 44, None),
        SearchResult('rules.pdf', 'Стандарт', 'Сноску к данным таблицы помещают над нижней линией таблицы.', 44, None),
    ]
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer(query, sources)
    assert 'над нижней линией' in answer
    assert 'в конце страницы' not in answer


@pytest.mark.parametrize('question', [
    'В курсовой по СТО 006 сносок несколько. Нумерация сквозная по всей работе и нужна ли точка в конце сноски?',
    'По СТО 006 как нумеровать сноски и ставится ли точка после текста сноски?',
    'Сноски имеют общую нумерацию или на каждой странице отдельно? Нужна ли в конце точка?',
])
def test_footnote_numbering_and_punctuation_reject_unrelated_selections(question):
    url = 'https://example.org/sto006.pdf'
    sources = [
        SearchResult('sto006.pdf', 'СТО 006', 'В конце сноски ставят точку.', 45, url),
        SearchResult('sto006.pdf', 'СТО 006', 'Сноски нумеруются в пределах одной страницы.', 45, url),
        SearchResult('sto006.pdf', 'СТО 006', 'Несколько примечаний нумеруют арабскими цифрами без точки.', 44, url),
        SearchResult('sto006.pdf', 'СТО 006', 'Сноску, относящуюся к данным таблицы, располагают в конце таблицы.', 44, url),
    ]
    class WrongSelection:
        def create_chat_completion(self, **kwargs):
            passages = json.loads(kwargs['messages'][1]['content'])['sources']
            ids = [p['id'] for p in passages if 'примечаний' in p['excerpt'] or 'таблицы' in p['excerpt']]
            return {'choices': [{'message': {'content': json.dumps({'evidence': ids})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: WrongSelection()).answer_with_sources(question, sources)
    assert 'Сноски нумеруются в пределах одной страницы' in answer.text
    assert 'В конце сноски ставят точку' in answer.text
    assert 'примечан' not in answer.text.lower()
    assert 'таблиц' not in answer.text.lower()
    assert all(p.page == 45 and p.download_url == url and p.id == 'sto006.pdf' for p in answer.sources)


@pytest.mark.parametrize(('question', 'excerpts'), [
    ('Как нумеровать сноски и какой размер шрифта?',
     ['Сноски нумеруются в пределах одной страницы.', 'Размер шрифта сноски 12 пт.']),
    ('Какими цифрами нумеровать сноски?',
     ['Сноски нумеруются в пределах одной страницы.', 'Знак сноски указывается надстрочно арабскими цифрами.']),
    ('Ставят ли точку после номера сноски?',
     ['В примере после номера сноски точку не ставят.']),
])
def test_footnote_other_questions_keep_model_selected_rules(question, excerpts):
    class Selected:
        def create_chat_completion(self, **kwargs):
            passages = json.loads(kwargs['messages'][1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    sources = [SearchResult('rules.pdf', 'СТО 006', text, 44, None) for text in excerpts]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Selected()).answer_with_sources(question, sources)
    for text in excerpts:
        assert text in answer.text


def test_point_after_footnote_number_is_not_replaced_by_point_at_end():
    class Selected:
        def create_chat_completion(self, **kwargs):
            passages = json.loads(kwargs['messages'][1]['content'])['sources']
            chosen = next(p['id'] for p in passages if 'после номера' in p['excerpt'])
            return {'choices': [{'message': {'content': json.dumps({'evidence': [chosen]})}}]}

    sources = [
        SearchResult('rules.pdf', 'СТО 006', 'В примере после номера сноски точку не ставят.', 44, None),
        SearchResult('rules.pdf', 'СТО 006', 'В конце сноски ставят точку.', 45, None),
    ]
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Selected()).answer_with_sources(
        'Ставят ли точку после номера сноски?', sources)
    assert 'после номера сноски точку не ставят' in answer.text
    assert 'В конце сноски ставят точку' not in answer.text
    assert 'не удалось найти' not in answer.text.lower()


def test_note_punctuation_is_not_evidence_for_end_of_footnote():
    source = SearchResult('rules.pdf', 'СТО 006',
                          'Примечания к сноскам нумеруют без точки в конце страницы.', 44, None)
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: RecordingModel()).answer_with_sources(
        'Нужна ли точка в конце сноски?', [source])
    assert answer.insufficient and not answer.sources


@pytest.mark.parametrize('question', [
    'Как округлять значения до десятичного знака по СТО 006?',
    'Допустима ли точка в десятичных дробях и как округлять числовые значения?',
])
def test_rounding_question_keeps_selected_rounding_rule(question):
    sources = [
        SearchResult('rules.pdf', 'СТО 006', 'При записи десятичных дробей допустимо использовать точку.', 48, None),
        SearchResult('rules.pdf', 'СТО 006', 'Выбор знака должен быть единым внутри всего документа и не создавать двусмысленности.', 48, None),
        SearchResult('rules.pdf', 'СТО 006', 'Округление числовых значений до десятичного знака для одного параметра должно быть одинаковым.', 48, None),
    ]

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            selected = [p['id'] for p in passages if 'Округление' in p['excerpt']]
            return {'choices': [{'message': {'content': json.dumps({'evidence': selected})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(question, sources)
    assert 'Округление числовых значений' in answer.text


def test_decimal_separator_and_footnote_font_question_keeps_both_selected_topics():
    sources = [
        SearchResult('rules.pdf', 'СТО 006', 'При записи десятичных дробей допустимо использовать точку.', 48, None),
        SearchResult('rules.pdf', 'СТО 006', 'Выбор знака должен быть единым внутри всего документа и не создавать двусмысленности.', 48, None),
        SearchResult('rules.pdf', 'СТО 006', 'Размер шрифта сноски 12 пт.', 45, None),
    ]

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(
        'Можно ли десятичные дроби записывать с точкой и какого размера шрифт сноски?', sources)
    assert 'допустимо использовать точку' in answer.text
    assert 'не создавать двусмысленности' in answer.text
    assert 'Размер шрифта сноски 12 пт' in answer.text


@pytest.mark.parametrize('question', [
    'С какого числа введён в действие СТО 006 и сколько экземпляров отчёта сдают?',
    'Когда вступил в действие СТО 006? Сколько экземпляров отчёта нужно сдать?',
])
def test_recognized_date_keeps_other_selected_answer_but_not_unrelated_quote(question):
    sources = [
        SearchResult('rules.pdf', 'СТО 006', 'Введён в действие с 01.03.2026.', 2, None),
        SearchResult('rules.pdf', 'СТО 006', 'Сдают два экземпляра отчёта.', 3, None),
        SearchResult('rules.pdf', 'СТО 006', 'Штраф за парковку составляет 900 рублей.', 4, None),
    ]

    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            passages = json.loads(messages[1]['content'])['sources']
            return {'choices': [{'message': {'content': json.dumps({'evidence': [p['id'] for p in passages]})}}]}

    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: Model()).answer_with_sources(question, sources)
    assert '01.03.2026' in answer.text
    assert 'два экземпляра отчёта' in answer.text
    assert 'штраф' not in answer.text.lower()


def test_currency_abbreviation_does_not_confirm_a_fee():
    source = SearchResult('glossary.pdf', 'Словарь', 'Сокращения: таблица — табл., рубль — руб.', 8, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer_with_sources('Пересдача отчёта стоит 3800 рублей?', [source])
    assert answer.insufficient and not answer.sources


def test_penalty_amount_rejects_unrelated_currency_example():
    unrelated = SearchResult('rules.pdf', 'СТО 006',
                             'Пример записи числа: один рубль (1 руб.).', 88, None)
    unrelated_penalty = SearchResult('rules.pdf', 'СТО 006',
                                     'Штраф за парковку составляет 900 рублей.', 7, None)
    supported = SearchResult('rules.pdf', 'СТО 006',
                             'Штраф за двустороннюю печать составляет 500 рублей.', 7, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    question = 'Сколько рублей штраф за печать учебной работы с оборотом по СТО 006?'
    rejected = answerer.answer_with_sources(question, [unrelated])
    wrong_subject = answerer.answer_with_sources(question, [unrelated_penalty])
    accepted = answerer.answer_with_sources(question, [supported])
    assert rejected.insufficient and not rejected.sources
    assert wrong_subject.insufficient and not wrong_subject.sources
    assert accepted.sources == (supported,)


def test_formula_wrap_preserves_both_the_repeated_sign_and_its_shape():
    sources = [
        SearchResult('rules.pdf', 'Стандарт', 'При переносе формулы знак в начале следующей строки повторяют.', 41, None),
        SearchResult('rules.pdf', 'Стандарт', 'При переносе формулы на знаке умножения применяют знак «X».', 41, None),
    ]
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer('Формула не влезает. Если переношу на умножении, что писать на следующей строке?', sources)
    assert 'знак в начале следующей строки повторяют' in answer
    assert 'применяют знак «X»' in answer


def test_fact_prefers_applicable_standard_over_the_model_selection():
    class Model:
        def create_chat_completion(self, *, messages, **kwargs):
            payload = json.loads(messages[1]['content'])
            generic = next(passage['id'] for passage in payload['sources'] if passage['title'] == 'Общие правила')
            return {'choices': [{'message': {'content': json.dumps({'evidence': [generic]})}}]}

    sources = [
        SearchResult('general.pdf', 'Общие правила', 'Размер шрифта в таблицах — 12 пт.', 27, None),
        SearchResult('practice.pdf', 'Практика СПО', 'Рекомендуемый размер шрифта в таблицах — 12 пт.', 9, None),
    ]
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: Model())
    answer = answerer.answer_with_sources('Какой кегль таблиц в отчёте о практике СПО?', sources)
    assert [(source.id, source.page) for source in answer.sources] == [('practice.pdf', 9)]


def test_heading_rewording_does_not_replace_selected_quote_with_old_standard():
    model = RecordingModel(response={'choices': [{'message': {'content': '{"evidence":[1]}'}}]})
    sources = [
        SearchResult('006.pdf', 'СТО 006', 'Сокращать заголовки или заменять их формулировки не допускается.', 21, None),
        SearchResult('006.pdf', 'СТО 006', 'Введен взамен СМК СТО 006–2022.', 2, None),
    ]
    result = RAGAnswerer('model', model_factory=lambda **kwargs: model).answer_with_sources(
        'Можно ли сокращать заголовки подразделов или заменять их формулировки? СТО 006.', sources)
    assert [source.page for source in result.sources] == [21]


@pytest.mark.parametrize('question', [
    'Согласно стандарту СТО 006 можно заменять формулировки заголовков?',
    'Можно ли заменять стандартные формулировки заголовков по СТО 006?',
    'Что написать взамен заголовка в содержании по СТО 006?',
])
def test_rewording_question_does_not_request_a_replaced_standard(question):
    from documents_bot.ai.evidence import requested_facts
    assert 'заменённая редакция' not in [f.label for f in requested_facts(question)]


@pytest.mark.parametrize('question', [
    'С какого числа ввели СТО 006–2025 и какой стандарт он заменил?',
    'Какой СТО он заменил?',
    'Взамен какого стандарта введён СТО 006?',
])
def test_replaced_standard_question_is_recognized(question):
    from documents_bot.ai.evidence import requested_facts
    assert 'заменённая редакция' in [f.label for f in requested_facts(question)]


def test_which_penalty_rejects_printing_irrelevant_passages():
    unrelated = SearchResult('rules.pdf', 'СТО 006', 'Штраф за парковку составляет 900 рублей.', 7, None)
    answerer = RAGAnswerer('model.gguf', model_factory=lambda **kwargs: RecordingModel())
    answer = answerer.answer_with_sources('Какой штраф за печать работы по СТО 006?', [unrelated])
    assert answer.insufficient and not answer.sources


def test_context_budget_skips_oversized_first_candidate():
    class CountingModel(RecordingModel):
        def tokenize(self, text, **kwargs):
            return list(text)
    model = CountingModel()
    answerer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, context_size=1250, max_tokens=100)
    long = SearchResult('long', 'Long', 'ABC ' * 500, None, None)
    short = SearchResult('short', 'Short', 'Точный текст.', 2, 'https://example.test/short')
    prepared = ([], [long, short])
    answer = answerer.answer_prepared('Вопрос', [long, short], prepared)
    payload = json.loads(model.calls[0]['messages'][1]['content'])
    assert len(model.calls) == 1 and payload['sources'][0]['id'] == 1
    assert len(payload['sources']) == 1 and answer.sources[0].id == 'short'
    assert answer.sources[0].page == 2 and answer.sources[0].download_url == short.download_url
    assert prepared[1] == [long, short]


def test_summary_never_uses_model_prohibition_with_permitting_quote(monkeypatch):
    import documents_bot.ai.rag as rag
    passage = SearchResult('one.pdf', 'Регламент', 'Студент может подать заявление лично.', 3, 'https://example.org/one.pdf')
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [passage])
    model = _summary_model([1], [{'text': 'Студенту запрещено подавать заявление лично.',
                                  'supports': [{'id': 1, 'quote': 'Студент может подать заявление лично.'}]}])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources('Можно ли подать заявление лично?', [passage])
    assert answer.summary is None or answer.summary == passage.excerpt
    assert answer.sources[0].page == 3
    assert answer.sources[0].download_url == 'https://example.org/one.pdf'


def test_summary_selects_source_sentence_by_id(monkeypatch):
    import documents_bot.ai.rag as rag
    passage = SearchResult('one.pdf', 'Регламент', 'Студент может подать заявление лично.', 3, 'https://example.org/one.pdf')
    monkeypatch.setattr(rag, '_candidate_passages', lambda question, sources: [passage])
    model = _summary_model([1], [1])
    answer = RAGAnswerer('unused', model_factory=lambda **kwargs: model, include_summary=True).answer_with_sources('Можно ли подать заявление лично?', [passage])
    assert answer.summary == passage.excerpt
    assert answer.sources[0].page == 3
    assert answer.sources[0].download_url == 'https://example.org/one.pdf'


def test_footnote_point_question_drops_only_unrequested_font_rule():
    from documents_bot.ai.rag import _grounded_passages, _trim_unrequested_footnote_font
    source = SearchResult('one.pdf', 'СТО', 'Тип сносок един. 8.10.7 Сноску выделяют уменьшенным размером шрифта (шрифт Times New Roman, размер 12 пт). 8.10.8 В конце сноски ставят точку.', 45, 'https://example.org/one.pdf')
    answer = _trim_unrequested_footnote_font('Нужна ли точка в конце сноски?', _grounded_passages([source]))
    assert '8.10.8' in answer.text and 'Times New Roman' not in answer.text
    assert answer.sources[0].page == 45 and answer.sources[0].download_url == source.download_url
    assert _trim_unrequested_footnote_font('Какой шрифт сноски и нужна ли точка?', _grounded_passages([source])).text == source.excerpt
