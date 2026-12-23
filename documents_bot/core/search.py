import logging
import re
import sqlite3
import unicodedata
from collections import Counter
from functools import lru_cache
from math import log1p
from threading import Lock

import snowballstemmer

from .models import Chunk, Document, SearchResult

logger = logging.getLogger(__name__)
STOP_WORDS = frozenset('а без бы быть должно должны должен должна в во вот где да для до же за и из или к как ко ли на над не но о об от по под при про с со у что это я какои какая какое какие взять'.split())
FORM_WORDS = frozenset('шаблон шаблона шаблонов бланк бланка бланки форма формы форму форм образец образца образцы'.split())
QUESTION_WORDS = frozenset(
    'взять мне мой можно надо нужно нужен нужна сколько кто когда чем если хочу уже вообще писать ставить'
    ' делать найду найти скачать подскажите скажите пожалуйста страница странице'.split()
)
RELEVANCE_FILLERS = frozenset(
    'брать весь вообще вопрос другой именно иметь интересовать каковой который какой может '
    'например наш после себя свой сначала самый сколько такой требоваться узнать '
    'будет будут был мог могла могли его ее кого тогда тем это чтобы искать назвать назовите'.split()
)
RELEVANCE_GENERIC = frozenset(
    'год день документ информация курсовой материал писать работа раздел сделать сказать студент '
    'университет учебный учиться человек время обращение учеба'.split()
)
ACADEMIC_LEAVE_TERMS = ('академический', 'отпуск')
ACADEMIC_LEAVE_SHORT = re.compile(r'^академ(?:отпуск)?(?:а|е|ом|у|ы|ов|ах|ами)?$')
CONTENTS_HEADING = re.compile(r'^\s*(?:содержание|оглавление)[ \t]*\n', re.IGNORECASE)
CONTENTS_ENTRY = re.compile(r'(?:\.\s*){4,}\d+\b')
RELEVANCE_SCOPE = re.compile(
    r'\b(?:по\s+|для\s+(?:(?:получени|оформлени|выдач)\w*\s+)?)([а-я][^.!?;,]*)',
)
RELEVANCE_WORD_FAMILIES = (
    (('включа', 'включен', 'включи', 'содерж'), 'состав'),
    (('нумер',), 'нумерация'),
    (('сносок', 'сноск'), 'сноска'),
    (('брониров', 'резервир', 'зарезервир'), 'бронирование'),
    (('превыш', 'превыс'), 'превышение'),
    (('восстанов',), 'восстановление'),
    (('выполня', 'выполнен'), 'выполнение'),
    (('голосован', 'голосу', 'проголос'), 'голосование'),
    (('дистанцион', 'онлайн'), 'дистанционно'),
    (('контрол', 'следи'), 'контроль'),
    (('свободн', 'вакантн'), 'вакантный'),
    (('принят', 'принима'), 'принятие'),
    (('провер', 'оценив', 'оценит', 'оценк'), 'проверка'),
    (('предмет', 'дисциплин'), 'дисциплина'),
    (('перечен', 'перечн', 'список', 'списк'), 'перечень'),
)
RELEVANCE_PHRASES = {
    'сессия': ('промежуточная', 'аттестация'),
    'фио': ('фамилия', 'имя', 'отчество'),
}
STANDARD_NUMBER = re.compile(r'\bсто\s*(?:№\s*)?(\d{3})(?:\s*[-‐‑‒–—−]\s*(\d{4}))?\b', re.IGNORECASE)
STANDARD_CHOICE = re.compile(r'\s*(?:или|и|,)\s*(?:сто\s*(?:№\s*)?)?(\d{3})(?:\s*[-‐‑‒–—−]\s*(\d{4}))?\b', re.IGNORECASE)
PAGE_HEADER = re.compile(
    r'^\s*фгбоу\s+во\b(?:.{0,440}?\bлист\s+\d+\s+всего листов\s+\d+\b'
    r'|\s+положение\s+лист\s*\d+\b.{0,200}?\bвсего листов\s+\d+\b'
    r'.{0,110}?(?=\b\d{1,2}\.\d{1,2}\s+[а-яё]))',
    re.DOTALL | re.IGNORECASE,
)
CLAUSE_NUMBER = re.compile(r'(?<![\w.])\d{1,2}(?:\.\d{1,2})+(?![.\d])\s+(?=[А-ЯЁ])')
NUMBERED_RULE = re.compile(r'(?<![\w.])(\d{1,2}(?:\.\d{1,2})+)\.?\s+(?=[А-ЯЁ])')
NUMBER_REFERENCE = re.compile(
    r'\b(?:пп?|пункт\w*|подпункт\w*|раздел\w*|рис\.?|рисун\w*|табл\.?|таблиц\w*|'
    r'формул\w*|пример\w*|гост)\.?\s*$', re.IGNORECASE)
LIST_ITEM = re.compile(r'^(?:[—–•●▪_\uf02d\uf0b7-]|\(?[а-я0-9]{1,2}\))\s+', re.IGNORECASE)
LINKED_CONDITION = re.compile(r'^(?:при этом|в этом случае|в противном случае|за исключением|однако)\b',
                              re.IGNORECASE)
FOOTNOTE = re.compile(r'\n\s*\n\s*[*\uf02a]')
SENTENCE_END = re.compile(r'[.!?][»")]*(?=\s+|$)')
RULE_BOUNDARY = re.compile(
    r'[.!?;]\s+(?=[А-ЯЁ])|(?<![\w.])\d{1,2}(?:\.\d{1,2})+\.?\s+(?=(?:[—–-]\s*)?[А-ЯЁ])'
)
DURATION_QUESTION = re.compile(
    r'\b(?:в\s+како\w*\s+срок|как\s+долго|(?:за|через)\s+сколько|'
    r'сколько\s+(?:времен\w*|ждат\w*|(?:\w+\s+)?(?:дн\w*|лет|год\w*|недел\w*|месяц\w*)))\b'
)
NUMBERED_DURATION = re.compile(
    r'\b(?:\d+|одн\w*|два|две|двух|три|трех|четыр\w*|пят\w*|шест\w*|сем\w*|восем\w*|'
    r'девят\w*|десят\w*)\s+(?:(?:рабоч\w*|учебн\w*|календарн\w*)\s+)?'
    r'(?:день|дн\w*|лет|год\w*|недел\w*|месяц\w*|час\w*)\b'
    r'|\b(?:дневн\w*|недельн\w*|месячн\w*)\s+срок\w*\b'
)
EMAIL_REQUEST = re.compile(
    r'\b(?:адрес|како\w*\s+адрес\w*|како\w*|назови\w*|подскажи\w*|дайте|пришлите|где\s+найти)\s+'
    r'(?:email|e-mail|имейл\w*|электронн\w*\s+почт\w*)\b'
)
LINK_REQUEST = re.compile(r'\bссылк\w*\s+(?:на|для)\s+\w+')
EMAIL_ADDRESS = re.compile(r'(?<![\w.@+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b')
WEB_ADDRESS = re.compile(r'\b(?:https?://|www\.)\S+', re.IGNORECASE)
EDUCATION_NEGATION = re.compile(
    r'\bне\s+(?:(?:в|по|для)\s+)?(?:программ\w*\s+)?'
    r'(?:колледж\w*|вуз\w*|спо|во(?=\s*[?!.]*\s*$)|(?:высш\w*|средн\w*\s+профессиональн\w*)\s+образовани\w*)\b',
    re.IGNORECASE,
)
CONTEXT_MATCHES = 5
CONTEXT_LIMIT = 17
ANSWER_CONTEXT_LIMIT = 20
ANSWER_FTS_WINDOW = 150
FORM_HEADING = re.compile(r'^(?:форм[аы]|образ(?:ец|цы)|бланк(?:и)?|шаблон(?:ы)?|пример(?:ы)?)\b', re.I)
APPENDIX_HEADING = re.compile(
    r'^(?P<label>(?:приложение|(?:продолжение|окончание)\s+приложения)\s+(?:№\s*)?'
    r'(?P<code>(?-i:[А-ЯЁA-Z])(?:[.-]\d+)?|\d+(?:[.-]\d+)*)(?![\w-]))'
    r'(?:\s*\((?P<status>обязательное|рекомендуемое|справочное)\))?', re.I,
)
UNNUMBERED_APPENDIX = re.compile(
    r'^приложение(?:[ \t]*\((?:обязательное|рекомендуемое|справочное)\)|[ \t]+к[ \t]+[^\n]+)?[ \t]*(?=\n|$)',
    re.I,
)
APPENDIX_REQUEST = re.compile(r'\b(?i:приложени[еяюи])\s+(?:№\s*)?([А-ЯЁA-Z](?:[.-]\d+)?|\d+(?:[.-]\d+)*)(?!\w)')
FORM_FOLLOWUP = re.compile(
    r'(?:[.?!;]\s*|\bи\s+|\bа также\s+)(?=(?:что|кто|кем|кому|как\w*|где|куда|когда|сколько|нужно ли)\b)',
    re.I,
)
FORM_NAVIGATION = re.compile(
    r'\b(?:где\s+(?:можно\s+)?(?:взять|найти|скачать|открыть|получить|посмотреть|искать|находится)'
    r'|скача\w*|скинь\w*|пришли\w*|покаж\w*|найди\w*|дайте|нуж(?:ен|на|но|ны))\b', re.I,
)
FORM_FIELDS = re.compile(
    r'\b(?:Министерство\s+[а-яё]+\s+и\s+[а-яё]+|Проректору\b|Директору\b|'
    r'(?:ФИО|Фамилия|Имя|Подпись|Дата|Адрес|Телефон)\s*(?=[:_])|Прошу\b)|_{2,}'
)
FORM_STATEMENT = re.compile(r'\b(?:приведен\w*|представлен\w*|заполня\w*|оформля\w*|'
                            r'следует|долж\w*|содержит|указан\w*|использу\w*)\b', re.I)
FORM_IGNORED = frozenset(
    'пример примеры примера оформления оформление оформлении студент студентов студента студенты '
    'обучающийся обучающегося обучающихся обучающимся студенческая студенческий во спо колледжа колледже '
    'колледж сто именно нашего нашей наш мне нужен нужна нужны нужной можно найди найдите найти '
    'скиньте скинь пришлите пришли покажите покажи дайте скачайте скачать открывать открыть '
    'искать посмотреть находится получу получить страница странице страниц чтобы распечатать какой '
    'положение положении стандарте документ документа сам саму'.split()
)


def normalize(text: str) -> str:
    return unicodedata.normalize('NFC', text).lower().replace('ё', 'е')


def tokens(text: str) -> list[str]:
    words = re.findall(r'[^\W_]+', normalize(text))
    return list(dict.fromkeys('лабораторная' if re.fullmatch(r'лаб(?:а|е|у|ой|ы|ах|ам)', word) else word
                              for word in words if word not in STOP_WORDS))


def education_levels(text: str) -> set[str]:
    normalized = normalize(text)
    levels = set()
    if re.search(r'\b(?:спо|колледж\w*|средн\w* профессиональн\w* образовани\w*)\b', normalized):
        levels.add('СПО')
    if (re.search(r'\bВО\b', text)
            or re.search(r'\b(?:вуз\w*|высш\w* образовани\w*)\b|\bво(?=\s*[?!.]*\s*$)', normalized)):
        levels.add('ВО')
    return levels


def source_education_levels(text: str) -> set[str]:
    # The legal name of a higher-education institution is not the scope of
    # a document about its college or other programs.
    scope = re.sub(r'\b(?:фгбоу|фгаоу|гбоу|гаоу|фгбоу\s+во)\s+(?:в[оп]|во)\b', '', text,
                   flags=re.IGNORECASE)
    return education_levels(scope)


def document_education_levels(doc: Document) -> set[str]:
    declared = source_education_levels(doc.title)
    for alias in doc.aliases:
        # A colloquial search alias can mention the origin or destination of
        # a procedure. Require an educational program label in aliases.
        declared.update(source_education_levels(re.sub(r'\b(?:колледж|вуз)\w*', '', alias, flags=re.IGNORECASE)))
    if declared or not doc.chunks:
        return declared
    # Only the opening identification can supply a missing scope. Later
    # mentions can describe another program and do not define the document.
    opening = doc.chunks[0].text.strip()
    if doc.chunks[0].page is not None:
        opening = PAGE_HEADER.sub('', opening).strip()
    heading = re.split(r'[.!?\n]', opening, maxsplit=1)[0].strip()
    if re.match(r'^(?:практик\w*|(?:положени\w*|регламент\w*|правил\w*)\s+(?:о|по)\s+практик\w*)\b',
                heading, re.IGNORECASE):
        return source_education_levels(heading)
    return set()


def passage_education_levels(passage: SearchResult) -> set[str]:
    if passage.education_scope is not None:
        return set(passage.education_scope)
    return source_education_levels(passage.title)


def standard_revisions(text: str) -> set[tuple[str, str]]:
    """Keep the edition attached to each standard in a comparison."""
    result = set()
    for match in STANDARD_NUMBER.finditer(text):
        result.add((match.group(1), match.group(2) or ''))
        end = match.end()
        while choice := STANDARD_CHOICE.match(text, end):
            result.add((choice.group(1), choice.group(2) or ''))
            end = choice.end()
    return result


def document_standards(doc: Document) -> set[tuple[str, str]]:
    declared = set(STANDARD_NUMBER.findall(' '.join((doc.id, doc.title, *doc.aliases))))
    if not declared and doc.chunks and doc.chunks[0].page is None:
        # A Word document may begin with its own identification line. A
        # reference buried in its body does not identify that document.
        first = doc.chunks[0].text.strip().splitlines()[0].strip()
        identity = re.match(r'^(?:смк\s+)?' + STANDARD_NUMBER.pattern, first, re.IGNORECASE)
        if identity:
            declared.add((identity.group(1), identity.group(2) or ''))
    return declared


PRACTICE_ORDER_RULE = re.compile(
    r'\bнаправлени\w*\s+(?:обучающ\w*|студент\w*)\s+на\s+практик\w*'
    r'[^.!?;]{0,100}\bоформля\w*\s+приказ\w*\s+'
    r'(?:проректор\w*|ректор\w*|директор\w*|руководител\w*|декан\w*|начальник\w*)', re.IGNORECASE)


def practice_order_question(words: list[str]) -> bool:
    return (any(word.startswith('практик') for word in words)
            and any(word.startswith(('направлен', 'направля')) for word in words)
            and any(word.startswith('приказ') for word in words)
            and any(word.startswith(('кто', 'чей', 'чья', 'чье', 'чьи', 'изда', 'подпис', 'утвержда')) for word in words))


# One definition is shared by retrieval and answer verification.
PRACTICE_PAGE_LIMIT = (r'^(?!.*\bнумерац)(?=.*\bпрактик)(?=.*\b(?:дневник|отчет))'
                       r'(?=.*\b(?:максим|предел|лимит|количеств|объем|ограничен|допуска))'
                       r'(?=.*\b(?:страниц|лист|объем))')
PRACTICE_LIMIT_RULE = re.compile(
    r'(?:\bстраниц\w*[^.!?;]{0,120}\bданным стандартом не устанавливается|'
    r'\b(?:не более(?:\s+чем)?|не больше|максимум)\s+\d+\s+(?:страниц|лист)\w*|'
    r'(?=[^.!?;]{0,160}\b(?:страниц|лист)\w*)'
    r'\b(?:максимум|предел\w*|максимальн\w*\s+(?:объем\w*|количеств\w*))'
    r'(?:\s+(?:страниц\w*|лист\w*|дневник\w*|отчет\w*|практик\w*|по|учебн\w*|центр\w*|физическ\w*|факультет\w*|спо)){0,10}'
    r'\s*(?:—|–|-|:|составля\w*|рав\w*)\s*\d+(?!\d)'
    r'(?:\s+(?:страниц|лист)\w*|(?!\s+[а-яё]))(?:\b|(?=\W|$)))', re.IGNORECASE)
_LOCAL_PRACTICE_SCOPES = {
    'учебный центр': re.compile(r'\bучебн\w*\s+центр\w*', re.IGNORECASE),
    'физический факультет': re.compile(r'\bфизическ\w*\s+факультет\w*', re.IGNORECASE),
}


def practice_limit_scopes(text: str) -> set[str]:
    return {name for name, pattern in _LOCAL_PRACTICE_SCOPES.items() if pattern.search(normalize(text))}


def practice_limit_applies(question: str, title: str, excerpt: str) -> bool:
    requested = practice_limit_scopes(question)
    declared = practice_limit_scopes(title + ' ' + excerpt)
    return bool(requested.intersection(declared)) if requested else not declared


def _practice_page_limit(words: list[str]) -> bool:
    return bool(re.search(PRACTICE_PAGE_LIMIT, ' '.join(words)))


def expand_query(words: list[str]) -> list[str]:
    """Bridge common student terms to terminology used in regulations."""
    expanded = list(words)
    if any(word.startswith(('порядок', 'очередност')) for word in words):
        expanded.append('очередность')
    if any(word.startswith(('исходник', 'программ', 'код')) for word in words):
        expanded.extend(('программного', 'кода'))
    if any(word.startswith(('расписыва', 'подписыва')) for word in words):
        expanded.append('подписи')
    if any(word.startswith(('действу', 'вступа')) for word in words):
        expanded.append('введен')
    if any(word.startswith(('обеих', 'двух')) for word in words) and any(word.startswith('сторон') for word in words):
        expanded.append('двухсторонняя')
    if ('оборотом' in words
            and any(word.startswith(('печат', 'распечат', 'напечат')) for word in words)
            and any(word.startswith(('лист', 'бумаг', 'страниц', 'работ', 'документ')) for word in words)):
        expanded.append('двухсторонняя')
    return list(dict.fromkeys(expanded))


@lru_cache(maxsize=16384)
def _relevance_stem(word: str) -> str:
    # A complete stem is stricter than the prefix used for broad retrieval.
    for prefixes, representative in RELEVANCE_WORD_FAMILIES:
        if word.startswith(prefixes):
            word = representative
            break
    return snowballstemmer.stemmer('russian').stemWord(word)


def _relevance_stems(words) -> set[str]:
    return {_relevance_stem(word) for word in words}


def _academic_terms(words: list[str]) -> list[str]:
    if not any(ACADEMIC_LEAVE_SHORT.fullmatch(word) for word in words):
        return []
    expanded = list(ACADEMIC_LEAVE_TERMS)
    if 'сколько' in words and 'раз' in words:
        expanded.append('количество')
    return expanded


def _contents_only(text: str) -> bool:
    return bool(CONTENTS_HEADING.match(text) or len(CONTENTS_ENTRY.findall(text)) >= 2)


class _DocumentRelevance:
    def __init__(self, query: str, words: list[str], academic: list[str]):
        if (positive_query := EDUCATION_NEGATION.sub('', query)) != query:
            words = tokens(positive_query)
        normalized = normalize(positive_query)
        self.levels = education_levels(positive_query)
        self.duration = bool(DURATION_QUESTION.search(normalized))
        self.when = bool(re.search(r'\bкогда\b(?!\s+(?:возможн|допуска|разреш)\w*)', normalized))
        self.contact = None
        if EMAIL_REQUEST.search(normalized):
            self.contact = EMAIL_ADDRESS
        elif LINK_REQUEST.search(normalized) and re.search(r'\b(?:где|дайте|пришлите|найти|получить|взять)\b', normalized):
            self.contact = WEB_ADDRESS
        without_fillers = _relevance_stems(QUESTION_WORDS | RELEVANCE_FILLERS)
        if self.duration:
            without_fillers.update(_relevance_stems(('долго', 'время', 'времени', 'ждать')))
        if self.contact:
            without_fillers.update(_relevance_stems(('дайте', 'пришлите', 'получить')))
        if self.contact is EMAIL_ADDRESS:
            without_fillers.update(_relevance_stems(('адрес', 'электронный', 'почта', 'email', 'e', 'mail', 'имейл')))
        elif self.contact is WEB_ADDRESS:
            without_fillers.add(_relevance_stem('ссылка'))
        concepts = _relevance_stems(words) - without_fillers
        # A multiword expansion is one concept. It may add candidates but
        # cannot manufacture extra evidence towards the acceptance cutoff.
        self.alternatives = {stem: {stem} for stem in concepts}
        self.academic = set()
        if academic:
            self.academic = _relevance_stems(ACADEMIC_LEAVE_TERMS)
            for word in words:
                if ACADEMIC_LEAVE_SHORT.fullmatch(word):
                    self.alternatives[_relevance_stem(word)].update(self.academic)
            if 'количество' in academic:
                self.alternatives[_relevance_stem('раз')].add(_relevance_stem('количество'))
        self.level_aliases = {
            _relevance_stem(word): 'СПО' if word.startswith(('колледж', 'спо')) else 'ВО'
            for word in words if word.startswith(('колледж', 'вуз')) or word in {'спо', 'во'}
        }
        generic = _relevance_stems(RELEVANCE_GENERIC)
        self.specific = concepts - generic
        self.phrase_stems = {stem: _relevance_stems(phrase) for word, phrase in RELEVANCE_PHRASES.items()
                             if (stem := _relevance_stem(word)) in concepts}
        self.needed_specific = min(3, len(self.specific))
        self.weights = {stem: 1.0 if stem in self.specific else 0.35 for stem in concepts}
        self.total = sum(self.weights.values())
        # Preserve simple keyword lookups, including aliases and markers.
        # Questions have to supply evidence for both topic and restriction.
        self.check_required = bool(
            self.contact or '?' in query or len(concepts) > 2
            or re.match(r'^\s*(?:кто|что|как|где|куда|когда|сколько|зачем|почему|можно)\b', normalized)
            or set(words) & {'когда', 'сколько', 'можно', 'нужно', 'кто', 'чем'}
        )
        self.minimum = min(2, len(concepts))
        self.scopes = [
            terms for match in RELEVANCE_SCOPE.finditer(normalized)
            if (terms := _relevance_stems(tokens(match[1])) & self.specific)
        ]

    def _matching(self, stems: set[str]) -> set[str]:
        stems = stems | {stem for stem, phrase in self.phrase_stems.items() if phrase <= stems}
        matches = set()
        for key, alternatives in self.alternatives.items():
            if key in stems or (alternatives - self.academic) & stems:
                matches.add(key)
            elif alternatives & self.academic and self.academic <= stems:
                matches.add(key)
        return matches

    def expanded_prefixes(self, words) -> set[str]:
        prefixes = {_relevance_stem(word) for word in words}
        for phrase in self.phrase_stems.values():
            prefixes.update(phrase)
        return {prefix for prefix in prefixes if re.fullmatch('[а-я]{4,}', prefix)}

    def body_matches(self, text: str) -> set[str]:
        hits = self._matching(_relevance_stems(tokens(text)))
        if self.level_aliases:
            levels = source_education_levels(text)
            hits.update(stem for stem, level in self.level_aliases.items() if level in levels)
        return hits

    def _weight(self, matches) -> float:
        return sum(self.weights[stem] for stem in sorted(matches))

    def _unit_priority(self, unit, hits, title_hits):
        details = hits - title_hits
        markers = (self.duration or self.when) and NUMBERED_DURATION.search(normalize(unit))
        # A duration near the requested subject is more informative than a
        # deadline elsewhere on the page, or a reference to the word “срок”.
        duration = self._weight(details) if markers else 0
        unit_levels = source_education_levels(unit) if duration and self.levels else set()
        if unit_levels and unit_levels.isdisjoint(self.levels):
            duration = 0
        return duration, self._weight(details), self._weight(hits)

    def supporting_rows(self, rows, documents, indexed_chunk) -> dict:
        if not self.check_required or not self.alternatives:
            return {}
        metadata = {}
        priorities = {}
        supported = {}
        for rowid, doc_id, page, text in rows:
            if doc_id not in documents:
                continue
            if doc_id not in metadata:
                doc = documents[doc_id]
                metadata[doc_id] = self._matching(_relevance_stems(tokens(' '.join((doc.title, *doc.aliases)))))
            # Only Word rows can carry indexed table headings.
            chunk = indexed_chunk(documents, doc_id, page, text, rowid) if page is None else None
            body = PAGE_HEADER.sub('', text, count=1) if page is not None else text
            if page is not None and _contents_only(body):
                continue
            if chunk:
                body = ' '.join((*chunk.table_headers, body))
            units = RULE_BOUNDARY.split(body)
            if self.contact:
                units = [unit for unit in units if self.contact.search(unit)]
                if not units:
                    continue
                body = ' '.join(units)
            hits = self.body_matches(body)
            title_hits = metadata[doc_id]
            combined = hits | title_hits
            weight = self._weight(combined)
            keyword_match = len(self.alternatives) == 1 and self.specific and combined
            if not keyword_match and not (
                hits and len(combined) >= self.minimum and len(combined & self.specific) >= self.needed_specific
                and weight >= 0.55 * self.total and all(scope & combined for scope in self.scopes)
            ):
                continue
            # Use title and aliases to establish the topic. Prefer pages that
            # supply the remaining requested details in their own text.
            details = hits - title_hits
            local = max((self._unit_priority(unit, self.body_matches(unit), title_hits)
                         for unit in units), default=(0, 0, 0))
            priority = (*local, self._weight(details),
                        sum(bool(scope & details) for scope in self.scopes), self._weight(hits))
            if doc_id not in priorities or priority > priorities[doc_id]:
                priorities[doc_id] = priority
                supported[doc_id] = (rowid, page, text)
        return supported

    def matches_table_label(self, chunk: Chunk) -> bool:
        # A table row can answer a question about its label with numbers
        # alone. Keep the existing table selector and its conflict checks.
        return any(
            (label := _relevance_stems(tokens(cell))) and label <= self.specific
            for cell in chunk.table_cells if not any(char.isdigit() for char in cell)
        )


def excerpt(text: str, words: list[str], limit: int = 280) -> str:
    if len(text) <= limit:
        return text
    # NFC can merge several source characters into one. Keep a mapping back
    # to the original fragment so a match after combining marks stays visible.
    clusters = []
    for index, char in enumerate(text):
        if clusters and unicodedata.category(char).startswith('M'):
            clusters[-1][1] += char
        else:
            clusters.append([index, char])
    normalized_parts = []
    offsets = []
    for index, cluster in clusters:
        part = normalize(cluster)
        normalized_parts.append(part)
        offsets.extend([index] * len(part))
    normalized = ''.join(normalized_parts)
    match = re.search('|'.join(re.escape(word) for word in words), normalized) if words else None
    position = offsets[match.start()] if match else 0
    start = max(0, position - limit // 3)
    while start and unicodedata.category(text[start]).startswith('M'):
        start -= 1
    end = min(len(text), start + limit)
    while end < len(text) and unicodedata.category(text[end]).startswith('M'):
        end += 1
    return ('…' if start else '') + text[start:end].strip() + ('…' if end < len(text) else '')


def _entity_phrases(query, extractor):
    if extractor is None:
        return []
    try:
        extracted = extractor.extract(query)
        query_normalized = normalize(query)
        phrases = []
        for entity in extracted:
            if not isinstance(entity, str):
                continue
            entity = normalize(entity).strip()
            # A real entity must come from the student's query, not model-added text.
            if not entity or entity not in query_normalized:
                continue
            words = re.findall(r'[^\W_]+', entity)
            if len(words) >= 2:
                phrase = ' '.join(words)
                if phrase not in phrases:
                    phrases.append(phrase)
        return phrases
    except Exception:
        logger.error('Не удалось выделить сущности GLiNER; используется обычный поиск')
        return []


def _page_continuation(chunks: tuple[Chunk, ...], index: int) -> Chunk | None:
    current = chunks[index]
    if current.page is None or index + 1 == len(chunks):
        return None
    following = chunks[index + 1]
    if following.page != current.page + 1:
        return None
    head = PAGE_HEADER.sub('', current.text).strip()
    head = FOOTNOTE.split(head, maxsplit=1)[0].rstrip()
    if not CLAUSE_NUMBER.search(head):
        return None
    completed = bool(re.search(r'[.!?][»")]*$', head))
    for following in chunks[index + 1:]:
        if following.page != current.page + 1:
            break
        body = PAGE_HEADER.sub('', following.text).strip()
        if not body:
            continue
        paragraph = body.split('\n\n', 1)[0]
        boundary = CLAUSE_NUMBER.search(paragraph)
        tail = paragraph[:boundary.start()].rstrip() if boundary else paragraph
        number = re.match(r'^\s*(\d{1,2}(?:\.\d{1,2})+)\s+', head)
        exception = (r'Исключение\s+из\s+(?:этого\s+правила|(?:правила|пункта)\s+'
                     + (re.escape(number.group(1)) if number else r'(?!)') + r'(?![\d.]))\s*:\s*\S')
        explicit_exception = (completed and '\n\n' not in head
                              and len(list(CLAUSE_NUMBER.finditer(head))) == 1
                              and re.match(r'^\s*\d{1,2}(?:\.\d{1,2})+\s+', head)
                              and re.match(exception, tail, re.IGNORECASE))
        if not explicit_exception and (completed or not re.match(r'[а-яё–-]', body)):
            break
        if tail:
            if not completed:
                sentence = re.search(r'[.!?][»\")]*?(?=\s|$)', tail)
                if sentence:
                    tail = tail[:sentence.end()]
            return Chunk(current.document_id, tail, following.page)
    return None


def numbered_rules(text):
    """Find clause boundaries without splitting inline references and examples."""
    return (match for match in NUMBERED_RULE.finditer(text)
            if not NUMBER_REFERENCE.search(text[max(0, match.start() - 40):match.start()]))


def _rule_continuation(chunks: tuple[Chunk, ...], index: int, page_context: str) -> Chunk | None:
    current = chunks[index]
    if current.page is None:
        return None
    head = PAGE_HEADER.sub('', page_context).strip()
    head = FOOTNOTE.split(head, maxsplit=1)[0].rstrip()
    rules = list(numbered_rules(head))
    if not rules and not head.endswith((':', ';', ',')):
        return None
    rule = head[rules[-1].start():] if rules else head.rsplit('\n\n', 1)[-1]
    completed = bool(re.search(r'[.!?][»")]*$', rule))
    exception = None
    if completed and rules:
        code = re.escape(rules[-1].group().strip().rstrip('.'))
        exception = re.compile(
            rf'^Исключение\s+из\s+(?:этого\s+правила|(?:правила|пункта)\s+{code}(?![\d.]))\s*:\s*\S',
            re.IGNORECASE,
        )
    paragraphs = []
    for following in chunks[index + 1:]:
        body = PAGE_HEADER.sub('', following.text).strip()
        if following.page == current.page and (not body or body.startswith(('*', '\uf02a'))):
            continue
        if following.page != current.page + 1:
            break
        if body:
            paragraphs.extend(body.split('\n\n'))
    parts = []
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph or paragraph.startswith(('*', '\uf02a')):
            break
        boundary = next(numbered_rules(paragraph), None)
        tail = paragraph[:boundary.start()].rstrip() if boundary else paragraph
        is_item = bool(LIST_ITEM.match(tail))
        if not parts:
            if completed and not (LINKED_CONDITION.match(tail) or exception and exception.match(tail)):
                break
            if not completed and not (is_item or re.match(r'^[а-яё]', tail)):
                break
        elif not (is_item or LINKED_CONDITION.match(tail)):
            break
        sentence = SENTENCE_END.search(tail)
        if (sentence and not is_item and not LINKED_CONDITION.match(tail)
                and not (exception and exception.match(tail))
                and not LINKED_CONDITION.match(tail[sentence.end():].lstrip())):
            tail = tail[:sentence.end()]
        parts.append(tail)
        if boundary:
            break
    if parts:
        return Chunk(current.document_id, '\n\n'.join(parts), current.page + 1)
    return None


def form_appendix(result: SearchResult) -> str | None:
    heading = APPENDIX_HEADING.match(result.excerpt)
    return heading['code'] if heading else None


def _form_stems(text):
    return {_relevance_stem(word) for word in tokens(text)
            if word not in FORM_WORDS | FORM_IGNORED | QUESTION_WORDS}


def _form_request_text(query):
    return FORM_FOLLOWUP.split(query, maxsplit=1)[0].strip()


def _form_query_stems(query):
    text = FORM_NAVIGATION.sub('', APPENDIX_REQUEST.sub('', STANDARD_NUMBER.sub('', query)))
    return _form_stems(text)


def ambiguous_forms(question, forms):
    if len(forms) < 2:
        return False
    requests = re.split(r'\bи\b|,', _form_request_text(question), flags=re.I)
    if len(requests) == 1:
        return True
    selected = set()
    for request in requests:
        wanted = _form_query_stems(request)
        scores = [len(wanted & _form_stems(form.form_title or '')) for form in forms]
        high = max(scores)
        best = [i for i, score in enumerate(scores) if score and score == high]
        if len(best) > 1:
            return True
        selected.update(best)
    return len(selected) != len(forms)


def _form_header_body(text):
    body = PAGE_HEADER.sub('', text, count=1).strip()
    if not APPENDIX_HEADING.match(body) and re.match(r'^\s*фгбоу\s+во\b', text, re.I):
        # Some extracted page headers place their title after the page count.
        # Keep the appendix if it follows that header, not a clause or a TOC.
        header = re.match(r'^\s*фгбоу\s+во.{0,440}?всего листов\s+\d+\b'
                          r'(?:(?!\d+\.\d+|оглавление|содержание).){0,120}?(?=приложение\s)',
                          text, re.I | re.S)
        if header:
            return text[header.end():].strip()
    return body


@lru_cache(maxsize=4096)
def _form_headings(text, pdf):
    body = _form_header_body(text) if pdf else text.strip()
    if _contents_only(body) or re.search(r'\n\s*\n\d+\s+Приложение\s', body, re.I):
        return ()
    paragraphs = re.split(r'\n\s*\n', body)
    headings = []
    for i, paragraph in enumerate(paragraphs if not pdf else paragraphs[:1]):
        paragraph = paragraph.strip()
        appendix = APPENDIX_HEADING.match(paragraph) or UNNUMBERED_APPENDIX.match(paragraph)
        start = paragraph[appendix.end():].strip(' \t\r\n–—:') if appendix else paragraph
        if not start and appendix and i + 1 < len(paragraphs):
            start = paragraphs[i + 1].strip()
        if not start or (not appendix and not FORM_HEADING.match(start)):
            continue
        # A collection of examples can carry a separate heading for the
        # individual example in the same extracted paragraph.
        nested = re.match(r'^Примеры\b.+?(?=\s+Пример\b)\s+', start, re.S)
        if nested:
            start = start[nested.end():]
        field = FORM_FIELDS.search(start)
        title = start[:field.start()].rstrip() if field else start
        heading = FORM_HEADING.match(title)
        if heading:
            name = [_relevance_stem(word) for word in tokens(title[heading.end():])[:2]]
            for echo in re.finditer(r'\s+(?=[А-ЯЁ][а-яё]+\s+[а-яё]+)', title):
                if echo.start() <= heading.end():
                    continue
                restart = [_relevance_stem(word) for word in tokens(title[echo.end():])[:2]]
                if len(name) == 2 and restart == name:
                    title = title[:echo.start()]
                    break
        for label in re.finditer(r'(?<=\s)([А-ЯЁ]{4,})\d*(?=\s|$)', title):
            if _relevance_stem(normalize(label[1])) in _form_stems(title[:label.start()]):
                title = title[:label.start()]
                break
        title = ' '.join(title.split()).strip(' —–:')
        if (not title or len(title.split()) > 22 or CONTENTS_ENTRY.search(title)
                or FORM_STATEMENT.search(title) or re.search(r'[.;!?]\s+[А-ЯЁ]', title)):
            continue
        if not FORM_HEADING.match(title):
            following = paragraphs[i + 1:i + 3]
            if not (field or any(FORM_FIELDS.search(part) for part in following)):
                continue
        label = ' '.join(appendix[0].split()) if appendix else ''
        if i and not label and headings and headings[-1][0] == title:
            continue
        headings.append((title, label))
    return tuple(headings)


def _form_results(query, documents, scoped, levels):
    target = _form_request_text(query)
    target_words = set(re.findall(r'[^\W_]+', normalize(target)))
    if re.match(r'^\s*(?:нуж\w*|требу\w*)\s+ли\b', target, re.I):
        return []
    if not (FORM_HEADING.match(target) or FORM_NAVIGATION.search(target)
            or ('где' in target_words and FORM_WORDS & target_words)):
        return []
    appendix = {normalize(code) for code in APPENDIX_REQUEST.findall(target)}
    request = _form_query_stems(target)
    if not request and not appendix:
        return []
    candidates = []
    for doc in documents.values():
        if scoped and doc.id not in scoped:
            continue
        declared = document_education_levels(doc)
        if levels and declared and levels.isdisjoint(declared):
            continue
        doc_scope = ' '.join((doc.title, *doc.aliases))
        doc_stems = _form_stems(doc_scope)
        initials = ''.join(word[0] for word in tokens(doc_scope))
        acronyms = {_relevance_stem(normalize(word)) for word in re.findall(r'\b[А-ЯЁA-Z]{2,6}\b', target)
                    if normalize(word) in initials}
        doc_stems.update(acronyms)
        metadata = {(form.page, normalize(form.title)): form for form in doc.forms}
        seen_pages = set()
        for chunk in doc.chunks:
            if chunk.table_cells:
                continue
            later_page_chunk = chunk.page is not None and chunk.page in seen_pages
            seen_pages.add(chunk.page)
            headings = _form_headings(chunk.text, chunk.page is not None)
            if chunk.page is not None and not headings and not _contents_only(chunk.text):
                # A short standalone page header can precede an appendix.
                # Only page-specific declared forms may use this route.
                parts = re.split(r'\n\s*\n', chunk.text, maxsplit=1)
                if (len(parts) == 2 and len(parts[0]) <= 180
                        and not re.search(r'[.;!?]|\b\d+\.\d+\b', parts[0])
                        and not re.search(r'\b(?:содержание|оглавление)\b', parts[0], re.I)
                        and (APPENDIX_HEADING.match(parts[1].strip())
                             or UNNUMBERED_APPENDIX.match(parts[1].strip()))):
                    headings = tuple((title, label) for title, label in _form_headings(parts[1], True)
                                     if (chunk.page, normalize(title)) in metadata)
            for title, label in headings:
                form = metadata.get((chunk.page, normalize(title)))
                # Later page fragments can be a continuation of an ordinary
                # rule. Require both an actual appendix heading and matching
                # page-specific form metadata before treating one as a form.
                if later_page_chunk and (not form or not (APPENDIX_HEADING.match(label)
                                                          or UNNUMBERED_APPENDIX.match(label))):
                    continue
                if form and form.level and levels and levels.isdisjoint(form.level.split(' и ')):
                    continue
                marker = APPENDIX_HEADING.match(label)
                if appendix and (not marker or normalize(marker['code']) not in appendix):
                    continue
                title_stems = _form_stems(title)
                variants = [title_stems, *(_form_stems(alias) for alias in form.aliases)] if form else [title_stems]
                # Parenthetical explanations can be used as alternate names.
                alternate = re.sub(r'\b[\w-]+\s+\(([^()]+)\)', r'\1', title)
                if alternate != title:
                    variants.append(_form_stems(alternate))
                source = SearchResult(doc.id, doc.title, '\n'.join(filter(None, (label, title))),
                                      chunk.page, doc.download_url, fragment=chunk.text, form_title=title,
                                      education_scope=tuple(sorted(declared)))
                candidates.append((source, title_stems, variants, doc_stems))

    def matching(wanted):
        scores = []
        for source, title_stems, variants, doc_stems in candidates:
            if not wanted and appendix:
                scores.append((0, source))
                continue
            for variant in variants:
                if variant & wanted and variant <= wanted | doc_stems and wanted <= title_stems | variant | doc_stems:
                    scores.append((len(wanted & title_stems), source))
                    break
        best = max((score for score, _ in scores), default=-1)
        return [source for score, source in scores if score == best]

    forms = matching(request)
    if not forms and re.search(r'\bи\b', target, re.I):
        parts = [matching(_form_query_stems(part)) for part in re.split(r'\bи\b', target, flags=re.I)]
        if all(parts):
            forms = [form for part in parts for form in part]
    return list({(form.id, form.page, form.form_title): form for form in forms}.values())


class SearchService:
    def __init__(self, documents: list[Document] | None = None, *, connection=None,
                 documents_provider=None, entity_extractor=None):
        self._search_lock = Lock()
        self.entity_extractor = entity_extractor
        self._row_chunks = {}
        self._chunk_rowids = {}
        self.documents_provider = documents_provider
        self.documents = {doc.id: doc for doc in (documents or [])}
        if connection is not None:
            if documents_provider is None and documents is None:
                raise ValueError('Внешнему индексу нужны документы или documents_provider')
            self.connection = connection
            return
        if documents_provider is not None:
            raise ValueError('documents_provider требует внешний индекс')
        self.connection = sqlite3.connect(':memory:', check_same_thread=False)
        self.connection.execute("CREATE VIRTUAL TABLE chunks USING fts5(title, aliases, text, document_id UNINDEXED, page UNINDEXED, original UNINDEXED, tokenize='unicode61')")
        for doc in (documents or []):
            for chunk in doc.chunks:
                indexed = ' '.join((*chunk.table_headers, chunk.text))
                cursor = self.connection.execute(
                    'INSERT INTO chunks (title, aliases, text, document_id, page, original) VALUES (?, ?, ?, ?, ?, ?)',
                    (normalize(doc.title), normalize(' '.join(doc.aliases)), normalize(indexed), doc.id, chunk.page, chunk.text))
                self._row_chunks[cursor.lastrowid] = chunk
                self._chunk_rowids[id(chunk)] = cursor.lastrowid
        self.connection.commit()

    def _chunk(self, documents, doc_id, page, text, rowid=None):
        if rowid in self._row_chunks:
            return self._row_chunks[rowid]
        chunks = documents[doc_id].chunks
        if rowid is not None:
            match = next((chunk for chunk in chunks if chunk.index_rowid == rowid), None)
            if match is not None and (match.page, match.text) == (page, text):
                return match
            if any(chunk.index_rowid is not None for chunk in chunks):
                # The index may have changed between loading documents and
                # reading FTS. Never borrow another row's table header.
                return None
        return next((chunk for chunk in chunks if chunk.page == page and chunk.text == text), None)

    @staticmethod
    def _table_snapshot(document, chunk):
        if chunk is None or chunk.table_index is None or document.table_snapshots is None:
            return None
        return next((table for table in document.table_snapshots
                     if table.table_index == chunk.table_index), None)

    def search(self, query: str) -> list[SearchResult]:
        with self._search_lock:
            return self._search_snapshot(query)

    def retrieve(self, query: str) -> list[SearchResult]:
        """Return passages for answering, including multiple pages of a document."""
        with self._search_lock:
            return self._search_snapshot(query, with_context=True)

    def retrieve_for_answer(self, query: str, *, reformulations: tuple[str, ...] = ()) -> list[SearchResult]:
        """Return a broad pool requiring evidence verification before display."""
        with self._search_lock:
            return self._search_snapshot(query, with_context=True, reformulations=reformulations)

    def _search_snapshot(self, query, *, with_context=False, reformulations=None):
        # A writer may replace index rows between the provider's metadata reads
        # and the FTS query. Read both from one SQLite snapshot, including when
        # a caller already owns a surrounding transaction.
        self.connection.execute('SAVEPOINT search_snapshot')
        try:
            return self._search(query, with_context=with_context, reformulations=reformulations)
        finally:
            self.connection.execute('RELEASE SAVEPOINT search_snapshot')

    def _search(self, query: str, *, with_context: bool = False,
                reformulations: tuple[str, ...] | None = None) -> list[SearchResult]:
        words = tokens(query)
        if not words:
            return []
        documents = self.documents_provider() if self.documents_provider is not None else self.documents
        normalized_query = normalize(query)
        standards = standard_revisions(query)
        scoped = set()
        if standards:
            for doc in documents.values():
                declared = document_standards(doc)
                if any((code, year) in standards or (code, '') in standards for code, year in declared):
                    scoped.add(doc.id)
        if standards and not scoped:
            return []
        query_words = re.findall(r'[^\W_]+', normalized_query)
        levels = education_levels(EDUCATION_NEGATION.sub('', query))
        if reformulations is not None:
            return self._retrieve_for_answer(query, reformulations, documents, scoped, standards, levels)
        forms = _form_results(query, documents, scoped, levels)
        form_followup = bool(with_context and FORM_FOLLOWUP.search(normalized_query))
        if forms and not form_followup:
            if with_context:
                return forms
            chosen = set()
            for form in forms:
                if len(chosen) == 3 and form.id not in chosen:
                    continue
                chosen.add(form.id)
            return [form for form in forms if form.id in chosen]
        form_results = forms
        phrases = _entity_phrases(query, self.entity_extractor)
        academic = _academic_terms(words)
        # These queries already have a scope-aware route that retrieves the
        # specific practice rule or recognised form, including follow-ups.
        has_special_route = (form_results or (with_context and (
            _practice_page_limit(words) or (levels and practice_order_question(words))
        )))
        relevance = _DocumentRelevance(query, words, academic) if not scoped and not has_special_route else None
        if relevance and not relevance.check_required:
            relevance = None
        if with_context and not (relevance and relevance.contact):
            return form_results + self._retrieve(words, phrases, documents, scoped,
                                                 {code for code, _ in standards}, levels,
                                                 relevance, academic)
        # Only word tokens enter the expression; MATCH is always parameterized.
        scoped_terms = [term for term in words if term != 'сто'
                        and term not in {part for pair in standards for part in pair}]
        # With multiple explicit standards, match the topic in their text;
        # metadata-only hits otherwise select arbitrary pages of each PDF.
        terms = scoped_terms if len(scoped) > 1 and scoped_terms else list(dict.fromkeys(words + academic))
        stemmer = snowballstemmer.stemmer('russian')
        prefixes = {stemmer.stemWord(term) for term in terms if re.fullmatch('[а-я]{4,}', term)}
        if relevance:
            prefixes.update(relevance.expanded_prefixes(terms))
        # Form titles often occur both in references and on the actual form.
        # Keep the more precise exact-word ranking for these requests.
        if FORM_WORDS.intersection(query_words):
            prefixes.clear()
        expression = ' OR '.join(['"' + term + '"' for term in terms + phrases]
                                 + [f'"{prefix}"*' for prefix in prefixes if len(prefix) >= 4])
        rows = self.connection.execute(
            'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks, 5.0, 4.0, 1.0), rowid',
            (expression,),
        )
        rows = list(rows)
        supporting = relevance.supporting_rows(rows, documents, self._chunk) if relevance else {}
        supported = supporting.keys() if relevance else documents.keys()
        query_stems = set(stemmer.stemWords([word for word in terms if word not in QUESTION_WORDS]))
        document_scores = {
            doc_id: len(query_stems & set(stemmer.stemWords(tokens(' '.join((doc.title, *doc.aliases))))))
            for doc_id, doc in documents.items() if doc_id in supported
        }
        rows.sort(key=lambda row: document_scores.get(row[1], 0), reverse=True)
        results = []
        seen = set()
        for rowid, document_id, page, text in rows:
            if document_id in seen:
                continue
            doc = documents.get(document_id)
            if doc is None:
                logger.warning('Индекс ссылается на отсутствующий документ')
                continue
            if document_id not in supported:
                continue
            if scoped and doc.id not in scoped:
                continue
            declared_levels = document_education_levels(doc)
            if levels and declared_levels and declared_levels.isdisjoint(levels):
                continue
            if relevance:
                rowid, page, text = supporting[document_id]
            chunk = self._chunk(documents, doc.id, page, text, rowid)
            results.append(SearchResult(doc.id, doc.title, excerpt(text, words), page, doc.download_url, fragment=text,
                                        table_headers=chunk.table_headers if chunk else (),
                                        table_cells=chunk.table_cells if chunk else (), index_rowid=rowid,
                                        table_header_cells=chunk.table_header_cells if chunk else (),
                                        table_snapshot=self._table_snapshot(doc, chunk),
                                        table_index=chunk.table_index if chunk else None,
                                        education_scope=tuple(sorted(declared_levels))))
            seen.add(document_id)
            if len(results) == 3:
                break
        return results

    def _retrieve_for_answer(self, query, reformulations, documents, scoped, standards, levels):
        declared_levels = {doc.id: document_education_levels(doc) for doc in documents.values()}
        allowed = {doc_id for doc_id, declared in declared_levels.items()
                   if (not scoped or doc_id in scoped)
                   and (not levels or not declared or not declared.isdisjoint(levels))}
        if not allowed:
            return []
        scope_filter = ''
        scope_values = []
        excluded = documents.keys() - allowed
        if excluded:
            scope_values = sorted(allowed if len(allowed) <= len(excluded) else excluded)
            operation = 'IN' if len(allowed) <= len(excluded) else 'NOT IN'
            scope_filter = f'AND document_id {operation} ({", ".join("?" for _ in scope_values)})'

        variants = [query]
        seen_queries = {normalize(query).strip()}
        for variant in reformulations[:3]:
            key = normalize(variant).strip() if isinstance(variant, str) else ''
            if key and key not in seen_queries:
                variants.append(variant[:350])
                seen_queries.add(key)
        phrases = _entity_phrases(query, self.entity_extractor)
        standard_terms = {'сто', *(part for pair in standards for part in pair)}
        metadata = {doc_id: _relevance_stems(tokens(' '.join((documents[doc_id].title, *documents[doc_id].aliases))))
                    for doc_id in allowed}
        ranked_rows = []
        bodies = {}
        stemmer = snowballstemmer.stemmer('russian')
        for index, variant in enumerate(variants):
            variant_words = tokens(variant)
            words = [word for word in variant_words if word not in QUESTION_WORDS]
            if standards:
                words = [word for word in words if word not in standard_terms]
            academic = _academic_terms(variant_words)
            keywords = expand_query(words + academic)
            if not keywords:
                continue
            relevance = _DocumentRelevance(variant, words, academic)
            prefixes = relevance.expanded_prefixes(keywords)
            prefixes.update(stem for word in keywords
                            if re.fullmatch('[а-я]{4,}', word)
                            and len(stem := stemmer.stemWord(word)) >= 3)
            terms = keywords + (phrases if index == 0 else [])
            clauses = [f'"{term}"' for term in terms] + [f'"{stem}"*' for stem in sorted(prefixes)]
            expression = 'text : (' + ' OR '.join(clauses) + ')'
            rows = self.connection.execute(
                'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
                f'{scope_filter} ORDER BY bm25(chunks), rowid LIMIT ?',
                [expression, *scope_values, ANSWER_FTS_WINDOW],
            )
            candidates = []
            frequency = Counter()
            for position, row in enumerate(rows):
                rowid, doc_id, page, text = row
                if doc_id not in allowed:
                    continue
                if rowid not in bodies:
                    body = PAGE_HEADER.sub('', text, count=1) if page is not None else text
                    if page is None:
                        chunk = self._chunk(documents, doc_id, page, text, rowid)
                        if chunk and chunk.table_headers:
                            body = '\n\n'.join((*chunk.table_headers, body))
                    units = () if page is not None and _contents_only(body) else (
                        tuple(_relevance_stems(tokens(unit)) for unit in RULE_BOUNDARY.split(body)))
                    bodies[rowid] = (set().union(*units), units)
                body, units = bodies[rowid]
                if not units:
                    continue
                hits = relevance._matching(body)
                local_hits = [relevance._matching(unit) for unit in units]
                frequency.update(hits)
                candidates.append((row, position, hits, local_hits))

            weights = {stem: weight * log1p((len(candidates) + 1) / (frequency[stem] + 1))
                       for stem, weight in relevance.weights.items()}

            def score(candidate):
                (_, doc_id, _, _), position, hits, local_hits = candidate
                detail = relevance._matching(metadata[doc_id]) - hits
                coverage = sum(weights[stem] for stem in sorted(hits))
                local = max((sum(weights[stem] for stem in sorted(unit)) for unit in local_hits), default=0)
                return (coverage + local + 0.3 / (1 + position / 8)
                        + 0.25 * relevance._weight(detail))

            ranked_rows.append([row for row, *_ in sorted(candidates, key=score, reverse=True)])

        def source_key(row):
            rowid, doc_id, page, _ = row
            return (doc_id, page) if page is not None else (doc_id, None, rowid)

        # Merge by physical page before accumulating ranks: matching several
        # chunks on one page should occupy only one position per search.
        fusion = Counter()
        representative = {}
        first_rows = []
        for ranking in ranked_rows:
            unique = {}
            for row in ranking:
                unique.setdefault(source_key(row), row)
            if unique:
                first_rows.append(next(iter(unique.values())))
            for position, (key, row) in enumerate(unique.items()):
                fusion[key] += 1 / (8 + position)
                representative.setdefault(key, row)
        combined = [representative[key] for key, _ in fusion.most_common()]
        if len(scoped) > 1:
            first_by_document = {}
            for row in combined:
                first_by_document.setdefault(row[1], row)
            first_rows = list(first_by_document.values()) + first_rows

        results = []
        seen = set()
        positions = {}
        query_words = tokens(query)

        def append(rowid, doc_id, page, text):
            key = source_key((rowid, doc_id, page, text))
            if key in seen or len(results) >= ANSWER_CONTEXT_LIMIT:
                return
            seen.add(key)
            doc = documents[doc_id]
            chunk = self._chunk(documents, doc_id, page, text, rowid)
            page_context = None
            continuation = None
            if page is not None:
                if doc_id not in positions:
                    by_page = {}
                    for i, part in enumerate(doc.chunks):
                        by_page.setdefault(part.page, []).append(i)
                    positions[doc_id] = by_page
                indices = positions[doc_id].get(page, ())
                if indices:
                    page_context = '\n\n'.join(doc.chunks[i].text for i in indices)
                    continuation = _rule_continuation(doc.chunks, indices[-1], page_context)
            results.append(SearchResult(
                doc_id, doc.title, excerpt(text, query_words), page, doc.download_url,
                fragment=text, continuation=continuation, index_rowid=rowid,
                table_headers=chunk.table_headers if chunk else (),
                table_cells=chunk.table_cells if chunk else (),
                table_header_cells=chunk.table_header_cells if chunk else (),
                table_snapshot=self._table_snapshot(doc, chunk),
                education_scope=tuple(sorted(declared_levels[doc_id])),
                table_index=chunk.table_index if chunk else None,
                page_context=page_context,
            ))
            previous = positions.get(doc_id, {}).get(page - 1) if page is not None else None
            if previous:
                previous_text = '\n\n'.join(doc.chunks[i].text for i in previous)
                tail = _rule_continuation(doc.chunks, previous[-1], previous_text)
                if tail and tail.text.split('\n\n', 1)[0] in text:
                    head = doc.chunks[previous[-1]]
                    append(head.index_rowid or self._chunk_rowids.get(id(head)), doc_id, head.page, head.text)

        for row in first_rows + combined:
            append(*row)
            if len(results) >= ANSWER_CONTEXT_LIMIT:
                break
        return results

    def _retrieve(self, words, phrases, documents, scoped, codes, levels, relevance, academic):
        keywords = expand_query([word for word in words if word not in QUESTION_WORDS] + academic)
        # Find standards that express page limits as the volume of practice
        # reporting, without boosting those general words in passage ranking.
        if _practice_page_limit(words):
            keywords.extend(('объем', 'количество', 'отчетности'))
        if scoped:
            keywords = [word for word in keywords if word != 'сто' and word not in codes]
            if any(word.startswith(('действ', 'вступ', 'утверд')) for word in words):
                keywords.extend(('введен', 'утвержден'))
            if any(word.startswith(('замен', 'стар')) for word in words):
                keywords.append('взамен')
        keywords = list(dict.fromkeys(keywords or words))
        stemmer = snowballstemmer.stemmer('russian')
        prefixes = {word: stemmer.stemWord(word) for word in keywords if re.fullmatch('[а-я]{4,}', word)}
        prefixes = {word: stem for word, stem in prefixes.items() if len(stem) >= 4}
        clauses = ['"' + term + '"' for term in keywords + phrases]
        expanded_prefixes = set(prefixes.values())
        if relevance:
            expanded_prefixes.update(relevance.expanded_prefixes(keywords))
        clauses.extend(f'"{prefix}"*' for prefix in sorted(expanded_prefixes))
        if scoped:
            clauses.extend(f'{{title aliases}}:"{code}"' for code in sorted(codes))
        parameters = [' OR '.join(clauses)]
        scope_filter = ''
        if scoped:
            scope_filter = f'AND document_id IN ({", ".join("?" for _ in scoped)})'
            parameters.extend(sorted(scoped))
        document_levels = {
            doc.id: document_education_levels(doc)
            for doc in documents.values()
        } if levels else {}
        excluded = {doc_id for doc_id, declared in document_levels.items() if declared and declared.isdisjoint(levels)}
        if excluded:
            scope_filter += f' AND document_id NOT IN ({", ".join("?" for _ in excluded)})'
            parameters.extend(sorted(excluded))
        rows = list(self.connection.execute(
            'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
            f'{scope_filter} ORDER BY bm25(chunks, 2.0, 2.0, 1.0), rowid',
            parameters,
        ))
        if relevance and any(
            chunk.table_cells and relevance.matches_table_label(chunk)
            for doc in documents.values() if doc.id not in excluded
            for chunk in doc.chunks
        ):
            relevance = None
        supporting = relevance.supporting_rows(rows, documents, self._chunk) if relevance else {}
        supported = supporting.keys() if relevance else documents.keys()
        if not supported:
            return []
        rows = [row for row in rows if row[1] in supported]
        candidates = []
        frequency = Counter()
        matching_documents = {}
        document_words = {doc_id: set(re.findall(r'[^\W_]+', normalize(' '.join((doc.title, *doc.aliases)))))
                          for doc_id, doc in documents.items()}
        def diverse_window(rows, limit, quota):
            counts = Counter()
            accepted = []
            reserved = {}
            for row in rows:
                doc_id = row[1]
                if doc_id not in reserved:
                    reserved[doc_id] = row
                if counts[doc_id] < quota and len(accepted) < limit:
                    accepted.append(row)
                    counts[doc_id] += 1
            protected = ([row for doc_id, row in reserved.items() if doc_id in scoped] +
                         [row for doc_id, row in reserved.items() if doc_id not in scoped])[:limit]
            ids = {row[0] for row in protected}
            return (protected + [row for row in accepted if row[0] not in ids])[:limit]

        for rowid, doc_id, page, text in diverse_window(rows, 120, 20):
            if doc_id not in documents:
                continue
            chunk = self._chunk(documents, doc_id, page, text, rowid)
            indexed = ' '.join((*chunk.table_headers, text)) if chunk else text
            body = PAGE_HEADER.sub('', normalize(indexed), count=1) if page is not None else normalize(indexed)
            body_words = set(tokens(body))
            matching = {word for word in keywords if word in body_words or (
                word in prefixes and any(term.startswith(prefixes[word]) for term in body_words)
            )}
            candidates.append((doc_id, page, text, matching, rowid))
            for word in matching:
                matching_documents.setdefault(word, set()).add(doc_id)

        frequency.update({word: len(doc_ids) for word, doc_ids in matching_documents.items()})

        topic_words = []
        content_docs = set()
        if len(scoped) > 1:
            topic_words = [word for word in words if word != 'сто' and word not in codes
                           and not re.fullmatch(r'\d{4}', word) and word not in QUESTION_WORDS]
            content_docs = {doc_id for doc_id, _, body, _, _ in candidates
                            if set(topic_words).intersection(tokens(PAGE_HEADER.sub('', body)))}
            if content_docs:
                candidates = [candidate for candidate in candidates if candidate[0] not in content_docs
                              or set(topic_words).intersection(tokens(PAGE_HEADER.sub('', candidate[2])))]

        query_stems = set(stemmer.stemWords([word for word in words if word not in QUESTION_WORDS]))
        metadata_stems = {doc_id: set(stemmer.stemWords(list(metadata)))
                          for doc_id, metadata in document_words.items()}

        def rank(item):
            position, (doc_id, _, _, matching, _) = item
            coverage = sum(1 / (1 + frequency[word]) ** 0.5 for word in matching)
            return (coverage + 0.18 / (1 + position / 10) + 0.3 * len(metadata_stems[doc_id] & query_stems)
                    + 0.6 * bool(levels.intersection(document_levels.get(doc_id, ()))))

        ranked = sorted(enumerate(candidates), key=rank, reverse=True)
        original_match = ' OR '.join(f'"{term}"' for term in words + phrases)
        exact = self.connection.execute(
            'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
            f'{scope_filter} ORDER BY bm25(chunks, 5.0, 4.0, 1.0), rowid',
            [original_match, *parameters[1:]],
        )
        exact = diverse_window((row for row in exact if row[1] in supported), 20, 4)
        results = []
        seen = set()

        def append(doc_id, page, text, rowid=None):
            key = (doc_id, rowid) if rowid is not None else (doc_id, page, text)
            if doc_id not in supported or (doc_id in content_docs
                    and not set(topic_words).intersection(tokens(PAGE_HEADER.sub('', text)))):
                return
            if key not in seen:
                doc = documents[doc_id]
                seen.add(key)
                matched = self._chunk(documents, doc_id, page, text, rowid)
                index = next((i for i, chunk in enumerate(doc.chunks) if chunk is matched), None)
                continuation = _page_continuation(doc.chunks, index) if index is not None else None
                # If this chunk starts with the second half of a rule, give its
                # numbered first half the same opportunity before context limits.
                if index is not None and index > 0:
                    previous_index = index - 1
                    while (previous_index >= 0 and doc.chunks[previous_index].page == page
                           and not PAGE_HEADER.sub('', doc.chunks[previous_index].text).strip()):
                        previous_index -= 1
                    if previous_index >= 0:
                        previous = doc.chunks[previous_index]
                        tail = _page_continuation(doc.chunks, previous_index)
                        if (tail is not None and tail.page == page
                                and tail.text.split('\n\n', 1)[0] in PAGE_HEADER.sub('', text)):
                            append(doc_id, previous.page, previous.text,
                                   previous.index_rowid or self._chunk_rowids.get(id(previous)))
                results.append(SearchResult(doc_id, doc.title, excerpt(text, words), page, doc.download_url,
                                            fragment=text, continuation=continuation,
                                            table_headers=matched.table_headers if matched else (),
                                            table_cells=matched.table_cells if matched else (), index_rowid=rowid,
                                            table_header_cells=matched.table_header_cells if matched else (),
                                            table_snapshot=self._table_snapshot(doc, matched),
                                            table_index=matched.table_index if matched else None,
                                            education_scope=tuple(sorted(document_education_levels(doc)))))

        # Preserve one order rule per requested educational level before the
        # shared context limit can discard either relevant standard.
        if levels and practice_order_question(words):
            for level in sorted(levels):
                for _, (doc_id, page, text, _, rowid) in ranked:
                    if (level in document_levels.get(doc_id, ())
                            and PRACTICE_ORDER_RULE.search(normalize(PAGE_HEADER.sub('', text)))):
                        append(doc_id, page, text, rowid)
                        break

        # Reserve a scope-compatible limit rule before ordinary truncation.
        if _practice_page_limit(words):
            question = ' '.join(words)
            for _, (doc_id, page, text, _, rowid) in ranked:
                doc = documents[doc_id]
                if (practice_limit_applies(question, doc.title, text)
                        and PRACTICE_LIMIT_RULE.search(normalize(text))):
                    append(doc_id, page, text, rowid)
                    break
        if len(scoped) > 1:
            first_by_document = {}
            for _, (doc_id, page, text, _, rowid) in ranked:
                first_by_document.setdefault(doc_id, (page, text, rowid))
            for doc_id, (page, text, rowid) in list(first_by_document.items())[:CONTEXT_MATCHES]:
                append(doc_id, page, text, rowid)
        if relevance and ranked and not results:
            doc_id = ranked[0][1][0]
            rowid, page, text = supporting[doc_id]
            append(doc_id, page, text, rowid)
        for _, (doc_id, page, text, _, rowid) in ranked:
            if len(results) >= CONTEXT_MATCHES:
                break
            append(doc_id, page, text, rowid)
        if relevance:
            selected = list(dict.fromkeys(source.id for source in results[:CONTEXT_MATCHES]))
            for doc_id in selected[:2]:
                rowid, page, text = supporting[doc_id]
                append(doc_id, page, text, rowid)
        # A long, multi-part question can rank unrelated matches above both
        # footnote rules. Give each requested property a chance to enter context.
        if (any(word.startswith(('сноск', 'сносок')) for word in words)
                and any(word.startswith('нумер') for word in words)
                and any(word.startswith('точк') for word in words)):
            for term in ('нумер', 'точк'):
                related = self.connection.execute(
                    'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
                    f'{scope_filter} ORDER BY bm25(chunks, 2.0, 2.0, 1.0), rowid LIMIT 2',
                    [f'"сноск"* AND "{term}"*', *parameters[1:]],
                )
                for rowid, doc_id, page, text in related:
                    if doc_id in documents:
                        append(doc_id, page, text, rowid)
        # Preserve strong exact matches from the ordinary BM25 search.
        exact_docs = set()
        for rowid, doc_id, page, text in exact:
            if doc_id not in exact_docs and doc_id in documents:
                append(doc_id, page, text, rowid)
                exact_docs.add(doc_id)
                if len(exact_docs) == 2:
                    break
        for source in results[:CONTEXT_MATCHES]:
            chunks = documents[source.id].chunks
            for index, chunk in enumerate(chunks):
                rowid = chunk.index_rowid or self._chunk_rowids.get(id(chunk))
                if ((source.index_rowid is not None and rowid == source.index_rowid)
                        or (source.index_rowid is None and (chunk.page, chunk.text) == (source.page, source.fragment))):
                    for neighbor in (index + 1, index - 1):
                        if len(results) >= CONTEXT_LIMIT:
                            return results
                        if 0 <= neighbor < len(chunks):
                            adjacent = chunks[neighbor]
                            if adjacent.page == source.page:
                                append(source.id, adjacent.page, adjacent.text,
                                       adjacent.index_rowid or self._chunk_rowids.get(id(adjacent)))
                            elif neighbor < index and _page_continuation(chunks, neighbor):
                                append(source.id, adjacent.page, adjacent.text,
                                       adjacent.index_rowid or self._chunk_rowids.get(id(adjacent)))
                    break
        return results
