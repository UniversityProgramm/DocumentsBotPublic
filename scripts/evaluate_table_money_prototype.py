"""Reproduce unsafe prototype outcomes on independently proposed examples."""
import json
from dataclasses import asdict

from documents_bot.ai.evidence import requested_facts
from documents_bot.core.models import SearchResult
from scripts.experiment_table_money_binding import _table_money_matches

CASES = [
    ('Сколько стоит печать без обложки?', ('Услуга', 'Цена, руб.'), ('Печать с обложкой', '300')),
    ('Сколько стоит печать с обложкой?', ('Услуга', 'Цена, руб.'), ('Печать без обложки', '300')),
    ('Сколько стоит Орбита для студентов?', ('Категория', 'Стоимость, руб.'), ('Не студенты Орбита', '200')),
    ('Сколько стоит Орбита?', ('Название', 'Цена, руб.', 'Категория'), ('Орбита', '300', 'Только студенты')),
    ('Сколько стоит Орбита?', ('Название', 'Цена, руб.', 'Период'), ('Орбита', '300', 'За день')),
]
for question, headers, cells in CASES:
    source = SearchResult('fixture.docx', 'Документ', ' | '.join(cells), None, None,
                          table_headers=(' | '.join(headers),), table_cells=cells,
                          table_header_cells=(headers,))
    print(json.dumps({'question': question, 'source': asdict(source),
                      'requested_facts': [fact.label for fact in requested_facts(question)],
                      'prototype_accepts': any(_table_money_matches(fact, source, question)
                                               for fact in requested_facts(question)),
                      'expected': 'не подтверждено'}, ensure_ascii=False))
