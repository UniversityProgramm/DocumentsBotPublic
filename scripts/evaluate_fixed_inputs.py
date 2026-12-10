"""Compare a GGUF on recorded inputs; do not invoke retrieval or Telegram."""
import argparse
import gzip
import json
from time import perf_counter
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('input')
p.add_argument('output')
p.add_argument('--questions', default='')
args = p.parse_args()
selected = {int(x) for x in args.questions.split(',') if x}
with gzip.open(args.input, 'rt', encoding='utf-8') as f:
    rows = [r for r in map(json.loads, f) if not selected or r['number'] in selected]
llm = Llama(model_path=args.model, n_ctx=8192, n_gpu_layers=-1, seed=42, verbose=True)
template = llm.metadata['tokenizer.chat_template']
eos = llm.detokenize([llm.token_eos()], special=True).decode('utf-8')
bos_id = llm.token_bos()
bos = llm.detokenize([bos_id], special=True).decode('utf-8') if bos_id >= 0 else ''
formatter = Jinja2ChatFormatter(template='{% set enable_thinking = false %}' + template,
                                eos_token=eos, bos_token=bos, stop_token_ids=[llm.token_eos()])
llm.chat_handler = formatter.to_chat_handler()
print('NO_THINK_TEMPLATE_APPLIED', flush=True)
with gzip.open(args.output, 'wt', encoding='utf-8') as f:
    warmed = False
    for row in rows:
        inp = row.get('model_input')
        if inp is None:
            out = {'number': row['number'], 'model_input': None, 'model_response': None, 'model_seconds': None}
        else:
            if not warmed:
                llm.create_chat_completion(**inp)
                warmed = True
            t = perf_counter()
            response = llm.create_chat_completion(**inp)
            elapsed = perf_counter() - t
            out = {'number': row['number'], 'question': row['question'], 'model_input': inp,
                   'model_response': response, 'model_seconds': elapsed}
            print(row['number'], round(elapsed, 2), response['choices'][0]['message']['content'], flush=True)
        f.write(json.dumps(out, ensure_ascii=False) + '\n')
        f.flush()
