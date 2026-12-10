import logging
import re
import sqlite3
import unicodedata
from collections import Counter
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
STANDARD_NUMBER = re.compile(r'\bсто\s*(?:№\s*)?(\d{3})(?:\s*[-‐‑‒–—−]\s*(\d{4}))?\b', re.IGNORECASE)
STANDARD_CHOICE = re.compile(r'\s*(?:или|и|,)\s*(?:сто\s*(?:№\s*)?)?(\d{3})(?:\s*[-‐‑‒–—−]\s*(\d{4}))?\b', re.IGNORECASE)
PAGE_HEADER = re.compile(r'^\s*фгбоу\s+во\b.{0,440}?\bлист\s+\d+\s+всего листов\s+\d+\b',
                         re.DOTALL | re.IGNORECASE)
CLAUSE_NUMBER = re.compile(r'(?<![\w.])\d{1,2}(?:\.\d{1,2})+(?![.\d])\s+(?=[А-ЯЁ])')
CONTEXT_MATCHES = 5
CONTEXT_LIMIT = 17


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
    declared = source_education_levels(' '.join((doc.title, *doc.aliases)))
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
                       r'(?=.*\b(?:максим|предел|лимит|количеств|объем|ограничен))'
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
    head = re.split(r'\n\s*\n\s*[*\uf02a]', head, maxsplit=1)[0].rstrip()
    if not CLAUSE_NUMBER.search(head):
        return None
    completed = bool(re.search(r'[.!?][»")]*$', head))
    for following in chunks[index + 1:]:
        if following.page != current.page + 1:
            break
        body = PAGE_HEADER.sub('', following.text).strip()
        if not body:
            continue
        # A lower-case opening can finish a sentence. A dash can continue a
        # list. A new numbered item or a heading is independent.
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

    def _search_snapshot(self, query, *, with_context=False):
        # A writer may replace index rows between the provider's metadata reads
        # and the FTS query. Read both from one SQLite snapshot, including when
        # a caller already owns a surrounding transaction.
        self.connection.execute('SAVEPOINT search_snapshot')
        try:
            return self._search(query, with_context=with_context)
        finally:
            self.connection.execute('RELEASE SAVEPOINT search_snapshot')

    def _search(self, query: str, *, with_context: bool = False) -> list[SearchResult]:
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
        levels = education_levels(query)
        form_followup = bool(with_context and re.search(
            r'(?:[.?!]\s*|\bи\s+)(?:что|кто|как|куда|когда|сколько|каки\w*)\b', normalized_query))
        form_results = []
        if (FORM_WORDS.intersection(query_words) or any(word.startswith('скача') for word in query_words)) and (form_followup or not any(
                word.startswith(('заполн', 'оформля', 'записыва')) for word in query_words)):
            stemmer = snowballstemmer.stemmer('russian')
            query_key = ' '.join(stemmer.stemWords([word for word in query_words if word not in STOP_WORDS]))
            query_stems = set(query_key.split())
            forms = []
            reordered_forms = []
            short_diary = bool(with_context and re.search(
                r'\b(?:форм[аыуе]|бланк(?:а|и)?|шаблон(?:а)?|образец)\s+'
                r'дневник\w*\s+спо(?=\s*(?:$|'
                r'[.?!]\s*(?:$|(?:что|кто|как|куда|когда|сколько|каки\w*)\b)|'
                r'и\s+(?:что|кто|как|куда|когда|сколько|каки\w*)\b))', normalized_query))
            diary_forms = []
            for doc in documents.values():
                if scoped and doc.id not in scoped:
                    continue
                declared_levels = document_education_levels(doc)
                if levels and declared_levels and declared_levels.isdisjoint(levels):
                    continue
                for form in doc.forms:
                    if levels and not levels.intersection(form.level.split(' и ')):
                        continue
                    if short_diary and re.search(r'\bдневник\w*\b', normalize(form.title)):
                        diary_forms.append((doc, form))
                    aliases = [' '.join(stemmer.stemWords([word for word in re.findall(r'[^\W_]+', normalize(alias))
                                                          if word not in STOP_WORDS])) for alias in form.aliases]
                    exact = any(alias and re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', query_key)
                                for alias in aliases)
                    # Longer aliases can name the form and its institution in
                    # different sentences. Require every meaningful alias word.
                    reordered = any(len(alias.split()) >= 3 and set(alias.split()) <= query_stems
                                    for alias in aliases)
                    if not exact and not reordered:
                        continue
                    chunk = next((chunk for chunk in doc.chunks if chunk.page == form.page
                                  and normalize(form.title) in normalize(chunk.text)), None)
                    if chunk is not None:
                        result = SearchResult(doc.id, doc.title, excerpt(chunk.text, tokens(form.title)),
                                              chunk.page, doc.download_url, fragment=chunk.text,
                                              form_title=form.title,
                                              education_scope=tuple(sorted(declared_levels)))
                        (forms if exact else reordered_forms).append(result)
            if not forms:
                forms = reordered_forms
            if not forms and len(diary_forms) == 1:
                doc, form = diary_forms[0]
                if normalize(form.title) == 'форма дневника практики':
                    chunk = next((chunk for chunk in doc.chunks if chunk.page == form.page
                                  and normalize(form.title) in normalize(chunk.text)), None)
                    if chunk is not None:
                        forms.append(SearchResult(doc.id, doc.title, excerpt(chunk.text, tokens(form.title)),
                                                  chunk.page, doc.download_url, fragment=chunk.text,
                                                  form_title=form.title,
                                                  education_scope=tuple(sorted(document_education_levels(doc)))))
            if forms:
                if not form_followup:
                    return forms
                form_results = forms
        phrases = _entity_phrases(query, self.entity_extractor)
        if with_context:
            return form_results + self._retrieve(words, phrases, documents, scoped,
                                                 {code for code, _ in standards}, levels)
        # Only word tokens enter the expression; MATCH is always parameterized.
        scoped_terms = [term for term in words if term != 'сто'
                        and term not in {part for pair in standards for part in pair}]
        # With multiple explicit standards, match the topic in their text;
        # metadata-only hits otherwise select arbitrary pages of each PDF.
        terms = scoped_terms if len(scoped) > 1 and scoped_terms else words
        stemmer = snowballstemmer.stemmer('russian')
        prefixes = {stemmer.stemWord(term) for term in terms if re.fullmatch('[а-я]{4,}', term)}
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
        query_stems = set(stemmer.stemWords([word for word in terms if word not in QUESTION_WORDS]))
        def document_score(row):
            doc = documents.get(row[1])
            if doc is None:
                return 0
            title_stems = set(stemmer.stemWords(tokens(' '.join((doc.title, *doc.aliases)))))
            return len(query_stems & title_stems)
        rows.sort(key=document_score, reverse=True)
        results = []
        seen = set()
        for rowid, document_id, page, text in rows:
            if document_id in seen:
                continue
            doc = documents.get(document_id)
            if doc is None:
                logger.warning('Индекс ссылается на отсутствующий документ')
                continue
            if scoped and doc.id not in scoped:
                continue
            declared_levels = document_education_levels(doc)
            if levels and declared_levels and declared_levels.isdisjoint(levels):
                continue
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

    def _retrieve(self, words, phrases, documents, scoped, codes, levels):
        keywords = expand_query([word for word in words if word not in QUESTION_WORDS])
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
        clauses.extend(f'"{prefix}"*' for prefix in sorted(set(prefixes.values())))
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
        rows = self.connection.execute(
            'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
            f'{scope_filter} ORDER BY bm25(chunks, 2.0, 2.0, 1.0), rowid',
            parameters,
        )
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
            metadata = document_words[doc_id]
            return (coverage + 0.18 / (1 + position / 10) + 0.3 * len(metadata_stems[doc_id] & query_stems)
                    + 0.6 * bool(levels.intersection(document_levels.get(doc_id, ()))))

        ranked = sorted(enumerate(candidates), key=rank, reverse=True)
        original_match = ' OR '.join(f'"{term}"' for term in words + phrases)
        exact = self.connection.execute(
            'SELECT rowid, document_id, page, original FROM chunks WHERE chunks MATCH ? '
            f'{scope_filter} ORDER BY bm25(chunks, 5.0, 4.0, 1.0), rowid',
            [original_match, *parameters[1:]],
        )
        exact = diverse_window(exact, 20, 4)
        results = []
        seen = set()

        def append(doc_id, page, text, rowid=None):
            key = (doc_id, rowid) if rowid is not None else (doc_id, page, text)
            if (doc_id in content_docs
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
                        if tail is not None and tail.page == page and tail.text in PAGE_HEADER.sub('', text):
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
        for _, (doc_id, page, text, _, rowid) in ranked:
            if len(results) >= CONTEXT_MATCHES:
                break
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
