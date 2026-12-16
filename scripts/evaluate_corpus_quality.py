"""Проверка поиска по девяти PDF во временном индексе до вызова Qwen."""

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.search import SearchService
from documents_bot.core.storage import PersistentStore


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / 'data'
DOCUMENTS = {
    'leave': 'Polozhenie-o-poryadke-i-osnovaniyakh-predostavleniya-akademicheskogo-otpuska-obuchayushchimsya-FGBOU-VO-MGU-im.-N.P.-Ogaryeva.pdf',
    'readmission': 'Polozhenie-o-poryadke-otchisleniya-iz-universiteta-i-vosstanovleniya-v-sostav-obuchayushchikhsya-FGBOU-VO-_MGU-im.-N.-P.-Ogaryeva_.pdf',
    'plan': 'Polozhenie-ob-obuchenii-po-individualnomu-uchebnomu-planu_2023.pdf',
    'funding': 'Polozhenie-o-perekhode-obuchayushchikhsya.pdf',
    'transfer': 'Polozhenie-o-poryadke-perevoda-studentov-FGBOU-VO-MGU-im.-N.P.-Ogaryeva.pdf',
}

# Физические страницы PDF. Вопросы выделены из прежней проверки пяти положений.
CASES = [
    ('Сколько лет хранят протоколы комиссии по академическому отпуску?', 'leave', 8),
    ('Возможны ли дистанционные заседания комиссии по академическому отпуску?', 'leave', 8),
    ('Какой кворум комиссии по академическому отпуску?', 'leave', 7),
    ('Как сообщают решение комиссии об академическом отпуске без ФИО?', 'leave', 8),
    ('Кто согласует заявление иностранца на академический отпуск?', 'leave', 6),
    ('Сколько учебных дней дается на объяснение дисциплинарного проступка?', 'readmission', 9),
    ('Кто утверждает состав аттестационной комиссии по восстановлению?', 'readmission', 14),
    ('На сколько бесплатное обучение после восстановления может превысить плановый срок?', 'readmission', 14),
    ('В какой срок рассматривается заявление о восстановлении?', 'readmission', 14),
    ('Когда можно повторить итоговое испытание бакалавриата после восстановления?', 'readmission', 16),
    ('Кто отвечает за выполнение индивидуального учебного плана?', 'plan', 9),
    ('Кто контролирует выполнение индивидуального учебного плана?', 'plan', 9),
    ('Какие документы получает студент индивидуального учебного плана для аттестации?', 'plan', 8),
    ('Когда возможны иные сроки аттестации по индивидуальному плану?', 'plan', 8),
    ('Что считается академической задолженностью при индивидуальном плане?', 'plan', 8),
    ('Как считаются бюджетные места для перехода с платного обучения?', 'funding', 11),
    ('Кто определяет места за счет средств университета при переходе с платного?', 'funding', 11),
    ('Нужны ли свободные места для перехода с платного на бесплатное?', 'funding', 11),
    ('Кто принимает решение о переходе с платного на бесплатное?', 'funding', 14),
    ('Что включить в форму заявления на переход с платного на бюджет?', 'funding', 16),
    ('Как учитываются академические отпуска при подсчете платных мест для перевода?', 'transfer', 6),
    ('В какой срок оценивают документы о переводе по программам ВО и СПО?', 'transfer', 8),
    ('Что прилагают к справке о переводе?', 'transfer', 9),
    ('Когда выдают студенческий билет после приказа о переводе?', 'transfer', 10),
    ('Зависит ли перевод от времени учебного года?', 'transfer', 5),
]

# Контроль содержания трёх выдержек по соответствующим пунктам положений.
CASE_EVIDENCE = {
    1: ('протоколы хранятся', 'у секретаря комиссии 5 лет'),
    9: ('заявление о восстановлении', 'аттестационной комиссией', 'в недельный срок'),
    12: ('контроль за выполнением', 'осуществляют деканы факультетов (директора институтов)'),
}


def load_cases(split):
    for number, (question, document, page) in enumerate(CASES, 1):
        case = dict(id=f'case-{number:02}', question=question, document=document, page=page)
        if number in CASE_EVIDENCE:
            case['evidence'] = CASE_EVIDENCE[number]
        yield 'original', case
    for group in ('dev', 'control'):
        if split in ('all', group):
            records = json.loads((DATA / f'primary-documents-{group}.json').read_text(encoding='utf-8'))
            for record in records:
                yield group, record


def references(results):
    return [{'id': result.id, 'page': result.page, 'position': index}
            for index, result in enumerate(results, 1)]


def has_evidence(result, markers):
    text = ' '.join((result.fragment or result.excerpt,
                     result.continuation.text if result.continuation else ''))
    text = re.sub(r'\s+', ' ', text.casefold().replace('ё', 'е'))
    return all(marker in text for marker in markers)


def evaluate(service, case):
    sources = service.search(case['question'])
    passages = service.retrieve(case['question'])
    row = {
        'case': case['id'],
        'sources': references(sources),
        'passages': references(passages),
    }
    stats = Counter(total=1, sources_empty=int(not sources), passages_empty=int(not passages))
    if 'document' not in case:
        stats.update(sources_for_absent=int(bool(sources)), passages_for_absent=int(bool(passages)))
        return row, stats
    expected = DOCUMENTS[case['document']]

    def matching(results):
        return [index for index, result in enumerate(results, 1)
                if result.id == expected and result.page == case['page']]

    source_matches = matching(sources)
    passage_matches = matching(passages)
    stats.update(
        first_page=int(1 in source_matches),
        source_page=int(bool(source_matches)),
        passage_page=int(bool(passage_matches)),
        unrelated_sources=sum(result.id != expected for result in sources),
        queries_with_unrelated_sources=int(any(result.id != expected for result in sources)),
    )
    row.update(expected_id=expected, expected_page=case['page'], source_positions=source_matches,
               passage_positions=passage_matches)
    if 'evidence' in case:
        evidence = [index for index in passage_matches if has_evidence(passages[index - 1], case['evidence'])]
        row['evidence_positions'] = evidence
        stats['clause_checks'] = 1
        stats['clause_evidence'] = int(bool(evidence))
    row['source_status'] = ('first' if 1 in source_matches else 'later' if source_matches else
                            'wrong_page' if any(result.id == expected for result in sources) else
                            'wrong_document' if sources else 'empty')
    row['passage_status'] = ('found' if passage_matches else
                             'wrong_page' if any(result.id == expected for result in passages) else
                             'wrong_document' if passages else 'empty')
    return row, stats


def prepare_corpus(target):
    source = ROOT / 'documents'
    pdfs = sorted(path for path in source.rglob('*.pdf') if path.is_file())
    if len(pdfs) != 9 or not set(DOCUMENTS.values()).issubset(path.name for path in pdfs):
        raise ValueError('Ожидаются девять PDF, включая пять положений из набора вопросов')
    for path in [*pdfs, source / 'metadata.json']:
        relative = target / path.relative_to(source)
        relative.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, relative)
    return len(pdfs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('all', 'original', 'dev', 'control'), default='all',
                        help='новые примеры в дополнение к 25 исходным вопросам')
    parser.add_argument('--model', type=Path, default=ROOT / '.models' / 'gliner-multi-v2.1',
                        help='путь к локальной модели GLiNER')
    parser.add_argument('--details', type=Path, help='сохранить позиции страниц в JSON')
    args = parser.parse_args()
    if not (args.model / 'gliner_config.json').is_file():
        parser.error(f'Локальная модель GLiNER не найдена: {args.model}')

    groups = {}
    rows = []
    with TemporaryDirectory(prefix='documentsbot-quality-') as tmp:
        root = Path(tmp)
        corpus = root / 'documents'
        count = prepare_corpus(corpus)
        store = PersistentStore(root / 'index.sqlite3', corpus)
        try:
            report = store.sync()
            if report.failed or len(report.imported) != count:
                raise RuntimeError(f'Ошибка импорта корпуса: {report.failed}')
            extractor = GLiNEREntityExtractor.from_pretrained(str(args.model.resolve()))
            service = SearchService(connection=store.connection, documents_provider=store.documents,
                                    entity_extractor=extractor)
            for group, case in load_cases(args.split):
                row, stats = evaluate(service, case)
                rows.append(row)
                result_type = 'with_answer' if 'document' in case else 'without_answer'
                groups.setdefault(f'{group}/{result_type}', Counter()).update(stats)
        finally:
            store.close()
    if args.details:
        args.details.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
