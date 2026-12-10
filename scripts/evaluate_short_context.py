import gzip,json,time
from llama_cpp import Llama
paths=['tests/fixtures/validated-7b.jsonl.gz','tests/fixtures/transfer-validated-7b.jsonl.gz']
selected=[(0,4),(1,212),(1,213),(0,33),(0,36),(0,39),(0,43),(0,44),(0,47),(0,48),(1,211),(1,216)]
rows=[{r['number']:r for r in map(json.loads,gzip.open(p,'rt'))} for p in paths]
llm=Llama(model_path='.models/qwen2.5-7b-instruct-q4_k_m/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf', n_ctx=8192,n_gpu_layers=-1,seed=42,verbose=False)
with gzip.open('iteration-short-context-7b.jsonl.gz','wt') as f:
 for group,num in selected:
  row=rows[group][num]
  if not row['model_input']: continue
  args=row['model_input']; payload=json.loads(args['messages'][1]['content']); payload['sources']=payload['sources'][:3]; args['messages'][1]['content']=json.dumps(payload,ensure_ascii=False)
  t=time.perf_counter(); result=llm.create_chat_completion(**args); elapsed=time.perf_counter()-t
  out={'number':num,'question':row['question'],'model_input':args,'model_response':result,'seconds':elapsed,'baseline_response':row['model_response']}
  f.write(json.dumps(out,ensure_ascii=False)+'\n');f.flush();print(num,round(elapsed,2),result['choices'][0]['message']['content'],flush=True)
