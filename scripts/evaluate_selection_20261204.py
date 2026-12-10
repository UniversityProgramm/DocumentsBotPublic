"""Isolated selection and partial-answer experiments; never modifies production RAG."""
import argparse
import asyncio
import copy
import gzip
import json
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from documents_bot.ai import rag
from documents_bot.ai.entities import GLiNEREntityExtractor
from documents_bot.core.importer import load_documents
from scripts import evaluate_rag as evaluation

SPARSE = (' Выбирай только минимально достаточные отрывки, которые прямо отвечают '
          'на конкретную часть вопроса или содержат необходимое условие или исключение. '
          'Не выбирай отрывки лишь из-за совпадения темы, заголовка или слов. '
          'Сохраняй все необходимые части ответа и продолжения на соседних страницах.')
PARTIAL = (' При неполном ответе выбери все отрывки, подтверждающие известные части. '
           'В поле missing укажи дословные подстроки исходного вопроса, для которых '
           'в найденных отрывках нет ответа; не переформулируй, не добавляй слова, '
           'стандарты, факты или условия. Если все части подтверждены, верни пустой список.')


class Recorder(evaluation.Recorder):
    partial = False

    def load(self, **kwargs):
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        model = rag._load_llama(seed=42, **kwargs)
        template = model.metadata['tokenizer.chat_template']
        eos = model.detokenize([model.token_eos()], special=True).decode('utf-8')
        bos_id = model.token_bos()
        bos = model.detokenize([bos_id], special=True).decode('utf-8') if bos_id >= 0 else ''
        model.chat_handler = Jinja2ChatFormatter(
            template='{% set enable_thinking = false %}' + template,
            eos_token=eos, bos_token=bos, stop_token_ids=[model.token_eos()],
        ).to_chat_handler()
        self.model = model
        return self

    def create_chat_completion(self, **kwargs):
        response = super().create_chat_completion(**kwargs)
        if not self.partial or kwargs.get('response_format') != rag.EVIDENCE_FORMAT:
            return response

        def reject():
            # An evidence-only object is valid for production but invalid for
            # this experiment; do not accidentally accept it as historical.
            rejected = copy.deepcopy(response)
            try:
                rejected['choices'][0]['message']['content'] = 'null'
            except (TypeError, KeyError, IndexError):
                pass
            return rejected

        try:
            content = response['choices'][0]['message']['content']
            value = json.loads(content, object_pairs_hook=rag._unique_json_object)
            if (not isinstance(value, dict) or set(value) != {'evidence', 'missing'}
                    or not isinstance(value['evidence'], list) or len(value['evidence']) > 3
                    or any(type(item) is not int for item in value['evidence'])
                    or not isinstance(value['missing'], list) or len(value['missing']) > 3
                    or any(not isinstance(item, str) for item in value['missing'])):
                return reject()
        except (TypeError, KeyError, IndexError, ValueError):
            return reject()
        # Keep the unmodified model response in the diagnostic row. Only the
        # experiment's validated evidence crosses into the production parser.
        adapted = copy.deepcopy(response)
        adapted['choices'][0]['message']['content'] = json.dumps({'evidence': value['evidence']})
        return adapted

    def answer_with_sources(self, query, sources):
        answer = super().answer_with_sources(query, sources)
        accepted = []
        if self.partial and answer and answer.sources:
            try:
                content = self.row['model_response']['choices'][0]['message']['content']
                missing = json.loads(content)['missing']
                if isinstance(missing, list):
                    accepted = list(dict.fromkeys(x for x in missing if isinstance(x, str)
                                                and len(x.strip()) >= 4 and x in query))[:3]
            except (TypeError, KeyError, IndexError, ValueError):
                pass
            if accepted:
                answer = replace(answer, text=answer.text + '\n\nНе удалось подтвердить: '
                                 + '; '.join(accepted) + '.')
                self.row['answer'] = answer.text
        self.row['accepted_missing'] = accepted
        return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('output', type=Path)
    parser.add_argument('--variants', default='baseline,sparse,partial,combined')
    parser.add_argument('--questions', default='')
    args = parser.parse_args()
    variants = args.variants.split(',')
    if set(variants) - {'baseline', 'sparse', 'partial', 'combined'}:
        parser.error('unknown variant')
    if len(variants) > 1 and '{variant}' not in args.output.name:
        parser.error('Для нескольких вариантов укажите {variant} в имени выходного файла')
    diagnostics = [x for x in evaluation.questions('primary') if x['number'] in {2, 12, 13, 14, 20, 28, 42, 43, 44}]
    diagnostics += [x for x in evaluation.questions('paraphrases') if x['number'] == 106]
    diagnostics += [x for x in evaluation.questions('transfer') if x['number'] in {208, 209, 210}]
    holdout = json.loads(Path('scripts/data/rag-selection-2026-12-04-holdout.json').read_text(encoding='utf-8'))
    cases = diagnostics + holdout
    requested = {int(x) for x in args.questions.split(',') if x}
    if requested:
        cases = [x for x in cases if x['number'] in requested]
        if {x['number'] for x in cases} != requested:
            parser.error('unknown question')
    documents = load_documents('documents')
    extractor = GLiNEREntityExtractor.from_pretrained('.models/gliner-multi-v2.1')
    base_prompt = rag.SYSTEM_PROMPT
    base_format = rag.EVIDENCE_FORMAT
    with tempfile.TemporaryDirectory() as directory:
        word = evaluation.synthetic_word(Path(directory))
        for variant in variants:
            sparse = variant in ('sparse', 'combined')
            partial = variant in ('partial', 'combined')
            prompt = base_prompt + (SPARSE if sparse else '')
            fmt = base_format
            if partial:
                prompt = prompt.replace('Если недостаточно данных, верни {"evidence":[]}. ', '') + PARTIAL
                fmt = {'type': 'json_object', 'schema': {'type': 'object',
                       'properties': {'evidence': {'type': 'array', 'maxItems': 3, 'items': {'type': 'integer'}},
                                      'missing': {'type': 'array', 'maxItems': 3, 'items': {'type': 'string'}}},
                       'required': ['evidence', 'missing'], 'additionalProperties': False}}
            Recorder.partial = partial
            class Args:
                model = args.model
                gpu_layers = -1
                replay = None
                suite = 'custom'
                questions = ''
            outpath = args.output.with_name(args.output.name.replace('{variant}', variant))
            with ExitStack() as stack:
                stack.enter_context(patch.object(evaluation, 'Recorder', Recorder))
                stack.enter_context(patch.object(evaluation, 'questions', return_value=cases))
                stack.enter_context(patch.object(rag, 'SYSTEM_PROMPT', prompt))
                stack.enter_context(patch.object(rag, 'EVIDENCE_FORMAT', fmt))
                output = stack.enter_context(gzip.open(outpath, 'xt', encoding='utf-8'))
                print('VARIANT', variant, flush=True)
                asyncio.run(evaluation.run(Args, documents, word, extractor, output))


if __name__ == '__main__':
    main()
