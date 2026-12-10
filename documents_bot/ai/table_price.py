"""Conservative source-bound price evidence from one complete simple table."""

import re
from collections.abc import Sequence

import snowballstemmer

from ..core.models import SearchResult
from ..core.search import normalize


_QUESTION = re.compile(r'^сколько\s+(?:рублей\s+)?стоит\s+(?:(прибор)\s+)?([а-яa-z]{3,30})\s*\??$')
_PRICE = re.compile(r'^(?:стоимость|цена)\s*,\s*(?:рублей|руб\.)$')
_DEPOSIT = re.compile(r'^(?:депозит|залог)\s*,\s*(?:рублей|руб\.)$')
_NAME = re.compile(r'^[а-яa-z]{3,30}$')
_AMOUNT = re.compile(r'^\d{1,7}$')


def asks_for_named_table_price(question: str, sources: Sequence[SearchResult]) -> bool:
    match = _QUESTION.fullmatch(normalize(question).strip())
    return bool(match and any(source.table_cells and normalize(source.table_cells[0]) == match.group(2)
                              for source in sources))


def simple_table_price(question: str, selected: Sequence[SearchResult],
                       candidates: Sequence[SearchResult], all_sources: Sequence[SearchResult]) -> SearchResult | None:
    """Return a source only for a very narrow, fully represented table.

    The result supports quoting that document's row, not a claim that the
    entire corpus contains no different price. Unknown structures fail closed.
    """
    match = _QUESTION.fullmatch(normalize(question).strip())
    if not match or not all_sources:
        return None
    kind, requested = match.groups()
    selected_rows = {(source.id, source.index_rowid, source.excerpt) for source in selected}
    valid = []
    for source in candidates:
        snapshot = source.table_snapshot
        if (source.page is not None or not source.title
                or not source.table_cells or snapshot is None or not snapshot.complete
                or snapshot.outside_text or snapshot.header_rows != 1 or len(snapshot.rows) < 2):
            continue
        # A retrieved conflicting or unclear source mentioning the same name
        # prevents choosing a single document. Unrelated documents do not.
        stemmer = snowballstemmer.stemmer('russian')
        target = stemmer.stemWord(requested)
        if any(other.id != source.id and target in stemmer.stemWords(re.findall(
                r'[а-яa-z]+', normalize(' '.join((other.title, other.fragment or other.excerpt)))))
               for other in all_sources):
            continue
        headers = snapshot.rows[0]
        if (len(headers) not in (2, 3) or normalize(headers[0]) not in ('прибор', 'название')
                or (kind and normalize(headers[0]) != 'прибор')):
            continue
        price_columns = [index for index in range(1, len(headers)) if _PRICE.fullmatch(normalize(headers[index]))]
        if len(price_columns) != 1:
            continue
        price_index = price_columns[0]
        if any(index != price_index and not _DEPOSIT.fullmatch(normalize(headers[index]))
               for index in range(1, len(headers))):
            continue
        if (source.table_header_cells != (headers,)
                or source.table_headers != (' | '.join(headers),)
                or source.excerpt != ' | '.join(source.table_cells)
                or (source.id, source.index_rowid, source.excerpt) not in selected_rows):
            continue
        rows = snapshot.rows[1:]
        if any(len(row) != len(headers) for row in rows):
            continue
        if any(any(row) and (not _NAME.fullmatch(normalize(row[0]))
                             or any(value and not _AMOUNT.fullmatch(value) for value in row[1:]))
               for row in rows):
            continue
        matched = [row for row in rows if normalize(row[0]) == requested]
        if (len(matched) != 1 or matched[0] != source.table_cells
                or not matched[0][price_index] or int(matched[0][price_index]) == 0):
            continue
        valid.append(source)
    return valid[0] if len(valid) == 1 else None


def table_summary(question: str, selected: Sequence[SearchResult],
                  candidates: Sequence[SearchResult], all_sources: Sequence[SearchResult]) -> tuple[SearchResult, str] | None:
    """Quote a uniquely validated name and its price with the original units."""
    source = simple_table_price(question, selected, candidates, all_sources)
    if source is None:
        return None
    headers = source.table_snapshot.rows[0]
    price_index = next(index for index, header in enumerate(headers)
                       if _PRICE.fullmatch(normalize(header)))
    summary = f'{headers[0]}: {source.table_cells[0]}. {headers[price_index]}: {source.table_cells[price_index]}.'
    if len(summary) > 320:
        return None
    return source, summary
