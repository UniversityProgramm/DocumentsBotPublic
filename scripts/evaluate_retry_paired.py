"""Collect fresh full inputs for independently specified paired retry questions.

The synthetic centre and gold set are deliberately separate from the workshop in
scripts/evaluate_rag.py. Positive/negative pair labels are defined before inference.
"""
import argparse
import asyncio
import gzip
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from docx import Document as Word

from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.importer import load_document, load_documents
from scripts import evaluate_rag

QUESTIONS = Path('scripts/data/rag-retry-paired-questions.json')


def paired_word(root):
    path = root / 'памятка-учебного-центра.docx'
    document = Word()
    document.add_heading('Памятка учебного центра', 0)
    document.add_paragraph('После занятия ключ от прибора возвращают дежурному лаборанту на стойке выдачи.')
    table = document.add_table(rows=4, cols=2)
    pairs = [
        ('Поверка мультиметра', 'Заявку оформляют через электронный журнал центра. Подтверждение направляет инженер мастерской.'),
        ('Защитная каска', 'Каску выдают на четыре рабочих дня. Продление оформляет администратор центра.'),
        ('Бронирование измерительного стенда', 'Стенд бронируют через электронный журнал центра не позднее двух рабочих дней до занятия.'),
        ('Инструменты после занятий', 'Каждый инструмент возвращают после использования.')
    ]
    for row, (subject, rule) in zip(table.rows, pairs):
        row.cells[0].text = subject
        row.cells[1].text = rule
    document.save(path)
    return load_document(path, root, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--questions', default='')
    parser.add_argument('--gpu-layers', type=int, default=-1)
    args = parser.parse_args()
    args.replay = None
    args.suite = 'retry-paired'
    documents = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    items = json.loads(QUESTIONS.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as directory, gzip.open(args.output, 'wt', encoding='utf-8') as output:
        word = paired_word(Path(directory))
        with patch.object(evaluate_rag, 'questions', return_value=items):
            asyncio.run(evaluate_rag.run(args, documents, word, extractor, output))


if __name__ == '__main__':
    main()
