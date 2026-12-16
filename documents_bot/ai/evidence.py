"""Recognize requested facts that can be checked in extractive evidence."""

import re
from dataclasses import dataclass

import snowballstemmer

from ..core.search import PRACTICE_LIMIT_RULE, PRACTICE_ORDER_RULE, PRACTICE_PAGE_LIMIT, education_levels, normalize


def _all(*patterns: str) -> str:
    """Match all signals within one excerpt, irrespective of their order."""
    return ''.join(f'(?=.*(?:{pattern}))' for pattern in patterns)


@dataclass(frozen=True)
class Fact:
    label: str
    question: str
    evidence: str
    level: str | None = None

    def matches(self, excerpt: str) -> bool:
        return bool(re.search(self.evidence, normalize(excerpt)))


PAGE_NUMBER = _all(r'\b(?:лист|страниц)', r'\b(?:номер|цифр|нумер)', r'\bрамк')
PAGE_WITH_FRAME = _all(PAGE_NUMBER, r'\bс\s+рамк')
PAGE_WITHOUT_FRAME = _all(PAGE_NUMBER, r'\bбез\s+рамк')
DECIMAL_POINT = _all(
    r'(?:\bдес[яе]тичн|(?=.*\bцел\w*)(?=.*\bдроб\w*)(?=.*\bчаст))',
    r'\b(?:точк|разделител|запят)',
)
FORMULA_WRAP = _all(r'\bформул', r'\bумножен', r'\bперено[сш]')
FOOTNOTE_SCOPE = r'^(?!.*\b(?:шрифт|кегл|цифр|знак))(?!.*\bпосле\s+номер)'
DIARY_CONTENT = _all(r'\bдневник', r'\bчто\b', r'\b(?:внос|запис|пиш|писа)',
                     r'(?:\bграф\w*\s+содержан|\bкажд\w*\s+день|\bежедневн)')
DIARY_CONTENT_QUESTION = _all(
    r'\bдневник',
    r'(?:\bсодержани\w*|\bсодержит\w*|\bсодержать\b|\bчто\s+(?:входит|должн\w*\s+быть))',
)
COST = r'\b(?:стоимост|тариф|рубл|цен[аыуеой]\b)|\bсколько\b.*\bстоит\b'
MONEY = r'\b\d[\d ]*\s*(?:руб\w*|₽)|\b(?:бесплатно|плат\w*\s+не взима\w*)'
DEPOSIT = r'\b(?:залог|депозит)'

# Money must be tied to the requested subject and to any explicit operation or
# category.  These checks deliberately fail closed when the wording does not
# provide enough structure to identify a subject.
_STEMMER = snowballstemmer.stemmer('russian')
_MONEY_OPERATION = {
    'аренда': r'\b(?:аренд|прокат)',
    'покупка': r'\b(?:покуп|приобрет)',
    'продление': r'\bпродлен',
    'печать': r'\b(?:печат|распечат|напечат)',
}
_MONEY_IGNORED = frozenset('какой какая сколько рублей рубль руб стоит стоимость цена размер сумма залог депозит прибор оборудование нужно нужен нужна необходимо ли внести требуется составляет подтвердить что за на по и или каков какова какой стоимость штраф пожалуйста для без с его ее какой какой то это учебный работа сто'.split())
_MONEY_IGNORED_STEMS = set(_STEMMER.stemWords(list(_MONEY_IGNORED)))
_MONEY_CONDITION_EQUIVALENTS = {'двусторон': 'оборот'}


def _money_stems(text: str) -> set[str]:
    words = re.findall(r'[а-яa-z]+', normalize(text))
    stems = set(_STEMMER.stemWords([word for word in words if len(word) >= 3])) - _MONEY_IGNORED_STEMS
    return {_MONEY_CONDITION_EQUIVALENTS.get(stem, stem) for stem in stems}


def _money_subject(question: str) -> set[str]:
    query = normalize(question)
    # Restrict the subject to the money clause; later independent parts must
    # not accidentally become requirements on the monetary source.
    query = re.split(r'\s+и\s+(?=(?:како\w*|сколько|где|как|залог|депозит)\b)|[?!]', query)[0]
    query = re.sub(r'\bдля\s+\w+|\b(?:без|с)\s+\w+', '', query)
    query = re.sub(r'\b(?:стоит|стоимост\w*|цен[аыуеой]|штраф\w*|залог\w*|депозит\w*|аренд\w*|прокат\w*|покуп\w*|продлен\w*)', ' ', query)
    return _money_stems(query)


def money_mentions_subject(question: str, text: str) -> bool:
    """Check all identifiable subject terms without inferring an amount."""
    subject = _money_subject(question)
    return bool(subject and subject <= _money_stems(text))


def money_matches(question: str, label: str, excerpt: str) -> bool:
    """Whether one unbroken statement binds this monetary fact to its scope."""
    query, text = normalize(question), normalize(excerpt)
    subject = _money_subject(query)
    if not subject:
        return False
    # Returning the whole excerpt would expose other amounts as if they were
    # part of the same answer; retain no amount when the binding is ambiguous.
    if len(re.findall(MONEY, text)) > 1:
        return False
    operation = 'залог' if label == 'условия залога' else 'штраф' if label.startswith('размер штрафа') else 'цена'
    operations = [pattern for pattern in _MONEY_OPERATION.values() if re.search(pattern, query)]
    categories = re.findall(r'\b(?:для|без|с)\s+([а-яa-z]{3,})', query)
    # Split sentences and semicolon-delimited statements, preserving decimal
    # amounts and abbreviations. A subject in a different sentence is not a
    # sufficient binding for an amount.
    # A comma may introduce a different subject, category or amount. Keeping
    # each clause intact prevents an unrelated amount from being attributed to
    # the subject or category named in another clause. Decimal commas remain.
    for statement in re.split(r'(?<=[!?;])\s*|(?<!\d)\.\s+(?=[а-яa-z])|,(?!\d)', text):
        words = _money_stems(statement)
        if not subject <= words or any(not re.search(pattern, statement) for pattern in operations):
            continue
        if any(not _money_stems(category) <= words for category in categories):
            continue
        if re.search(r'\b(?:не\s+(?:установлен|определен|указан|известен)|'
                     r'не\s+(?:установлена|определена|указана|известна))', statement):
            continue
        if categories and re.search(r'\bне\s+(?:для\s+)?(?:студент|сотрудник|работник)', statement):
            continue
        # Opposite modifiers do not establish the requested conditions.
        if re.search(r'\bбез\s+\w+', query) and re.search(r'\bс\s+\w+', statement):
            continue
        if re.search(r'\bс\s+\w+', query) and re.search(r'\bбез\s+\w+', statement):
            continue
        if operation == 'залог':
            if not re.search(DEPOSIT, statement) or not re.search(MONEY + r'|\b(?:не\s+(?:требу|предусмотр|взима)|отсутству)', statement):
                continue
        elif operation == 'штраф':
            if not re.search(r'\bштраф', statement) or not re.search(MONEY, statement):
                continue
        elif (not re.search(r'\b(?:стоимост|стоит|цен[аыуеой]\b|тариф|бесплатно)', statement)
              or not re.search(MONEY, statement)
              or re.search(DEPOSIT + r'|\bштраф', statement)):
            continue
        # A category or transaction present only in the source changes the
        # applicability of the price and cannot establish an unconditional one.
        if operation == 'цена' and not categories and re.search(r'\b(?:для|только)\s+(?:студент|сотрудник|работник)', statement):
            continue
        if operation == 'цена' and not operations and any(re.search(pattern, statement) for pattern in _MONEY_OPERATION.values()):
            continue
        return True
    return False
PRACTICE_REPORT_FRAME = _all(r'\bпрактик', r'\bотчет', r'\b(?:спо\b|колледж\w*|средн\w* профессиональн)', r'\bрамк')
PRACTICE_ORDER = _all(r'\bпрактик', r'\b(?:направлен|направля)', r'\bприказ', r'\b(?:кто|чь[иея]|изда|подпис|утвержда)')
FACTS = (
    Fact('поля отчёта о практике СПО', _all(PRACTICE_REPORT_FRAME, r'\bпол'),
         _all(r'\bпрактик', r'\bлевое\s*[–—:-]?\s*\d+\s*мм', r'\bправое\s*[–—:-]?\s*\d+\s*мм'), 'СПО'),
    Fact('рамка для технических специальностей СПО', _all(PRACTICE_REPORT_FRAME, r'\bтехническ'),
         _all(r'\bобучающ\w*\s+техническ\w*\s+специальност', r'\b(?:выполня\w*|оформля\w*)', r'\bотчет', r'\bс\s+ограничительн\w*\s+рамк'), 'СПО'),
    Fact('исключения из требования рамки СПО', _all(PRACTICE_REPORT_FRAME, r'\bисключен'),
         _all(r'\bтитульн\w*\s+лист', r'\bзадани\w*\s+на\s+практик', r'\bдневник', r'\bбез\s+рамк'), 'СПО'),
    Fact('приказ о направлении на практику ВО',
         _all(PRACTICE_ORDER, r'\b(?:во\b(?!\s+время\b)|вуз\w*|высш\w* образовани\w*)'), PRACTICE_ORDER_RULE.pattern, 'ВО'),
    Fact('приказ о направлении на практику СПО',
         _all(PRACTICE_ORDER, r'\b(?:спо\b|колледж\w*|средн\w* профессиональн\w* образовани\w*)'), PRACTICE_ORDER_RULE.pattern, 'СПО'),
    Fact('включение дневника в нумерацию', _all(r'\bдневник', r'\bнумер'),
         _all(r'\bдневник', r'\bнумер', r'\b(?:без включения|отдельн\w* документ)')),
    Fact('содержание записей дневника', f'(?:{DIARY_CONTENT}|{DIARY_CONTENT_QUESTION})',
         _all(r'\bвтора\w* граф', r'\bосновн\w* виды деятельности')),
    Fact('ежедневные записи дневника', _all(DIARY_CONTENT, r'(?:\bкажд\w*\s+день|\bежедневн)'),
         _all(r'\bзаписи о выполненн\w* работах', r'\bежедневно')),
    Fact('даты в дневнике', _all(DIARY_CONTENT, r'(?:\bкажд\w*\s+день|\bежедневн)'),
         _all(r'\bвсе дни периода практики', r'\bперв\w* граф', r'\bхронологическ')),
    Fact('предельный объём отчётности по практике', PRACTICE_PAGE_LIMIT,
         _all(r'\bпрактик', PRACTICE_LIMIT_RULE.pattern)),
    Fact('подписанты титульного листа',
         _all(r'\b(?:подпис|расписыва)', r'\b(?:титульн|перв\w* страниц)'),
         _all(r'\bподпис', r'\bруководител', r'\b(?:рукопис|обуча\w*)')),
    Fact('абзацный отступ', r'\bабзацн\w* отступ', _all(r'\bабзацн\w* отступ', r'\d[.,]\d+\s*см\b')),
    Fact('размер шрифта в таблицах', _all(r'\bтаблиц', r'\b(?:кегл|шрифт)'),
         _all(r'\bтаблиц', r'\b(?:шрифт|кегл)', r'\d+\s*пт\b')),
    Fact('ссылка на электронную анкету', _all(r'\bанкет', r'\b(?:яндекс|адрес|ссылк)'),
         _all(r'\b(?:анкет|опрос|форм)', r'https?://\S+')),
    Fact('дата введения в действие',
         _all(r'\bсто\b', r'\b(?:с как\w* (?:дня|числа|дат\w*)|когда|дата)', r'\b(?:действ|вступ|ввел|ввод|введ)'),
         r'\bввед[её]н\w* в действие\s*\(?\s*(?:с\s+)?\d{1,2}\.\d{1,2}\.\d{4}\b'),
    Fact('заменённая редакция', _all(r'\bсто\b', r'\b(?:действовал\w* ранее|(?:взамен|вместо|замен\w*)\s+(?:(?:как\w*|предыдущ\w*|стар\w*)\s+)?(?:сто\b|стандарт(?:а|у|ом|е)?\b|редакци\w*\b)|како\w*\s+(?:сто\b|стандарт(?:а|у|ом|е)?\b|редакци\w*\b)(?:\s+\w+){0,3}\s+замен\w*)'),
         r'\bввед[её]н\w* взамен\s+(?:смк\s+)?сто\s+\d{3}'),
    Fact('место номера страницы на листе с рамкой', PAGE_WITH_FRAME,
         r'\b(?:на\s+)?лист\w*\s+с\s+рамк\w*(?:(?!\bлист\w*\s+без\s+рамк)[^.!?;])*\bномер\s+страниц\w*(?:(?!\bлист\w*\s+без\s+рамк)[^.!?;])*\bв\s+специально\s+отведенн\w*\s+граф\w*'),
    Fact('место номера страницы на листе без рамки', PAGE_WITHOUT_FRAME,
         r'\b(?:на\s+)?лист\w*\s+без\s+рамк\w*(?:(?!\bлист\w*\s+с\s+рамк)[^.!?;])*\bномер\s+страниц\w*(?:(?!\bлист\w*\s+с\s+рамк)[^.!?;])*\b(?:в центре|по центру|внизу)'),
    Fact('точка после номера страницы на листе без рамки', _all(PAGE_WITHOUT_FRAME, r'\bточк'),
         r'\b(?:на\s+)?лист\w*\s+без\s+рамк\w*(?:(?!\bлист\w*\s+с\s+рамк)[^.!?;])*\bномер\s+страниц\w*(?:(?!\bлист\w*\s+с\s+рамк)[^.!?;])*\b(?:без точки|точку не ставят)'),
    Fact('повтор знака в новой строке', FORMULA_WRAP,
         _all(r'\bзнак', r'\bв начале следующей строки', r'\bповтор')),
    Fact('знак умножения при переносе', FORMULA_WRAP,
         _all(r'\bперенос', r'\bумножен', r'\b(?:применя\w*|использу\w*) знак')),
    Fact('нумерация сносок', FOOTNOTE_SCOPE + _all(r'\bснос(?:к|ок)', r'\bнумер'),
         r'\b(?:снос(?:к\w*|ок)\s+нумер\w*|нумер\w*(?:\s+\w+){0,3}\s+снос(?:к\w*|ок))'),
    Fact('точка в конце сноски', FOOTNOTE_SCOPE + _all(r'\bснос(?:к|ок)', r'\bточк'),
         r'\b(?:(?:в конце|после текста)\s+(?:текста\s+)?сноск\w*[^.!?]{0,80}\bточк|'
         r'точк\w*[^.!?]{0,80}\bв конце\s+(?:текста\s+)?сноск\w*)'),
    Fact('место сноски к данным таблицы', _all(r'\bсноск', r'\b(?:таблиц|ячейк)', r'\b(?:где|куда|вынес|вынест|остав|подвал|размест)'),
         _all(r'\bсноск\w*.{0,55}\b(?:данным таблицы|ячейк)', r'\b(?:в конце таблицы|под таблицей|над (?:нижней )?линией)')),
    Fact('десятичная точка', DECIMAL_POINT, _all(r'\bдесятичн\w* дроб', r'\b(?:можно|допустим\w*|разрешен\w*)\s+использовать точк')),
    Fact('единообразие разделителя', DECIMAL_POINT, r'\bвыбор знака\b.*\bедин\w* внутри всего документа'),
    Fact('однозначность разделителя', DECIMAL_POINT, r'\bвыбор знака\b.*\bне создава\w* двусмысленност'),
    Fact('размещение объёмного программного кода',
         _all(r'\b(?:код|исходник)', r'\b(?:программ|исходник|курсов)', r'\b(?:больш|много|объемн)'),
         _all(r'\bобъемн\w* фрагмент', r'\bпрограммного кода', r'\b(?:приложени|основн\w* текст)')),
    Fact('математическая обработка измерений', _all(r'\bизмерен', r'\b(?:математическ|обработ)'),
         _all(r'\bэкспериментальн\w* данн', r'\bматематически обработ')),
    Fact('порядок получения выписки с результатами ЕГЭ',
         _all(r'\bвыписк', r'\bегэ\b'),
         _all(r'\bвыписк', r'\bегэ\b', r'\b(?:выда|получ|заказ|заяв|оформ)')),
    Fact('порядок оформления академического отпуска',
         r'\b(?:как\s+(?:оформ\w*|получ\w*|брать|взять)|(?:порядок|правила)\s+'
         r'(?:предоставлен\w*|оформлен\w*|получен\w*))\s+(?:себе\s+)?(?:академ\b|академическ\w* отпуск)',
         _all(r'\bакадемическ\w* отпуск', r'\b(?:заявлен|предоставл|оформл)')),
    Fact('срок рассмотрения заявления на академический отпуск',
         _all(r'\b(?:академ\b|академическ\w* отпуск)', r'срок рассмотрения'),
         _all(r'\bакадемическ\w* отпуск', r'\bрассмотр', r'\b\d+\s+\w*\s*(?:дн|час|недел)')),
    Fact('кабинет сдачи отчёта', _all(r'\bкабинет', r'\bотчет', r'\b(?:принима|сда[чт]|провер)'),
         _all(r'\b(?:кабинет\w*|каб\.|аудитори\w*)\s*(?:№\s*)?\d+', r'\bотчет')),
    Fact('место сдачи отчёта', _all(r'\bкорпус', r'\bотчет', r'\b(?:принима|сда[чт]|провер)'),
         _all(r'\bкорпус\w*\s*(?:№\s*)?\d+', r'\bотчет')),
    Fact('расписание сдачи отчёта', _all(r'\b(?:пятниц|расписани)', r'\bотчет', r'\b(?:принима|сда[чт]|провер)'),
         _all(r'\b(?:пятниц|\d{1,2}:\d{2})', r'\b(?:принима|сда[чт]|провер)', r'\bотчет')),
    Fact('срок выдачи', _all(r'\b(?:срок|сколько\s+дней)', r'\bвыда\w*', COST),
         _all(r'\bвыда\w*', r'\b(?:\d+|один|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять)\s+(?:рабоч\w*\s+)?(?:дн|час|сут|недел)')),
    Fact('стоимость', _all(COST, r'\bпересдач'), _all(MONEY, r'\bпересдач')),
    Fact('стоимость', _all(COST, r'\bстипенди'), _all(MONEY, r'\bстипенди')),
    Fact('стоимость', _all(COST, r'\bпродлен'), _all(MONEY, r'\bпродлен')),
    Fact('размер штрафа за печать', _all(r'\bштраф', r'\b(?:печат|распечат|напечат)',
                                       r'(?:' + COST + r'|\b(?:размер|сумм|сколько|како\w*\s+штраф))'),
         _all(r'\bштраф', r'\b(?:печат|распечат|напечат)', MONEY)),
    Fact('размер штрафа', r'^(?!.*\b(?:печат|распечат|напечат))' +
         _all(r'\bштраф', r'(?:' + COST + r'|\b(?:размер|сумм|сколько|како\w*\s+штраф))'),
         _all(r'\bштраф', MONEY)),
    Fact('стоимость', r'^(?!.*\b(?:пересдач|стипенди|продлен|штраф))(?=.*(?:' + COST + '))', MONEY),
    Fact('условия залога', DEPOSIT,
         _all(r'\b(?:залог|депозит|обеспечительн)', MONEY + r'|\b(?:внос|составля|не предусмотрен|не взима|не требу|возвраща)')),
)


def requested_facts(question: str) -> tuple[Fact, ...]:
    query = normalize(question)
    facts = tuple(fact for fact in FACTS if re.search(fact.question, query))
    levels = education_levels(question)
    facts = tuple(fact for fact in facts if not fact.label.startswith('приказ о направлении на практику')
                  or fact.level in levels)
    decimal_labels = {'десятичная точка', 'единообразие разделителя', 'однозначность разделителя'}
    if any(fact.label in decimal_labels for fact in facts) and (
            re.search(r'\b(?:округл|снос(?:к|ок))', query)
            or any(fact.label not in decimal_labels for fact in facts)):
        # Completion rebuilds the answer from recognized facts; leave mixed
        # topics to the model until it can preserve other selected evidence.
        return ()
    return facts
