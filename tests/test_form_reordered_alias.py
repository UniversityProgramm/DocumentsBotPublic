from documents_bot.core.models import Chunk, Document, Form
from documents_bot.core.search import SearchService


def test_form_alias_can_match_institution_before_form_name():
    form = Form('Форма дневника практики для обучающихся Медицинского института',
                ('дневник медицинского института',), 34, 'ВО')
    doc = Document('medical.pdf', 'Практика ВО', (), 'https://example.org/medical.pdf',
                   (Chunk('medical.pdf', form.title, 34),), (form,))
    service = SearchService([doc])

    results = service.retrieve('Я из Медицинского института. Скиньте бланк именно нашего дневника.')

    assert len(results) == 1
    assert results[0].form_title == form.title
    assert results[0].page == 34
    assert results[0].download_url == doc.download_url


def test_reordered_form_alias_requires_all_words():
    form = Form('Форма дневника медицинского института',
                ('дневник медицинского института',), 34, 'ВО')
    doc = Document('medical.pdf', 'Практика ВО', (), None,
                   (Chunk('medical.pdf', form.title, 34),), (form,))

    results = SearchService([doc]).retrieve('Бланк дневника юридического института')

    assert all(result.form_title is None for result in results)
