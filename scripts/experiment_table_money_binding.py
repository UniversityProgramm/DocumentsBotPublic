"""Unsafe research prototype: not used by the bot; see RAG final report."""
import re

import snowballstemmer

from documents_bot.ai.evidence import Fact
from documents_bot.core.models import SearchResult
from documents_bot.core.search import normalize, tokens


def _table_money_matches(fact: Fact, passage: SearchResult, question: str) -> bool:
    """Accept only an unambiguous amount in an identified row and column."""
    headers, cells = passage.table_header_cells, passage.table_cells
    if not headers or len(cells) < 2 or any(len(row) != len(cells) for row in headers):
        return False
    stemmer = snowballstemmer.stemmer('russian')
    question_words = set(stemmer.stemWords(tokens(question)))
    label_words = tokens(cells[0])
    if not label_words or any(not word.isalpha() for word in label_words):
        return False
    if not set(stemmer.stemWords(label_words)).issubset(question_words):
        return False
    target = {'стоимость': 'price', 'размер штрафа': 'penalty',
              'размер штрафа за печать': 'penalty', 'условия залога': 'deposit'}.get(fact.label)
    if target is None:
        return False
    columns = []
    for index in range(1, len(cells)):
        heading = ' '.join(row[index] for row in headers)
        words = tokens(heading)
        groups = set()
        for word in words:
            if re.match(r'^(?:стоимост|цен[аыуеой]|тариф)', word):
                groups.add('price')
            if re.match(r'^штраф', word):
                groups.add('penalty')
            if re.match(r'^(?:залог|депозит)', word):
                groups.add('deposit')
        if groups != {target}:
            continue
        # A qualifier such as "продления" must also occur in the question.
        qualifiers = [word for word in words if not re.match(
            r'^(?:стоимост|цен[аыуеой]|тариф|штраф|залог|депозит|рубл|руб$)', word)]
        if not set(stemmer.stemWords(qualifiers)).issubset(question_words):
            continue
        columns.append((index, heading))
    if len(columns) != 1:
        return False
    index, heading = columns[0]
    # Do not silently drop qualifiers in either direction. A word naming the
    # requested action or group must appear in this column's heading or the
    # row label, and conditional columns make the amount ambiguous here.
    generic = re.compile(r'^(?:сколько|стоит|стоимост|цен[аыуеой]|тариф|штраф|залог|депозит|рубл|руб$|како\w*)')
    required = [word for word in tokens(question) if not generic.match(word)]
    described = ' '.join((cells[0], heading, *(row[0] for row in headers)))
    if not set(stemmer.stemWords(required)).issubset(set(stemmer.stemWords(tokens(described)))):
        return False
    for other in range(1, len(cells)):
        other_heading = ' '.join(row[other] for row in headers)
        if other != index and cells[other].strip() and re.search(
                r'\b(?:услови|примечани|ограничени)', normalize(other_heading)):
            return False
    value = normalize(cells[index]).strip()
    if not re.fullmatch(r'\d+(?:[ \u00a0]\d{3})*(?:[.,]\d{1,2})?\s*(?:руб(?:л\w*)?\.?|₽)?', value):
        return False
    return bool(re.search(r'\bруб(?:л\w*)?\b|₽', normalize(heading + ' ' + value)))
