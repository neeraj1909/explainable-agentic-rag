"""Matched real-model runner; results stream to JSONL for audit/recovery."""
import argparse, concurrent.futures, json, os, sys, threading, time, traceback
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--dataset', required=True)
p.add_argument('--output', required=True)
p.add_argument('--limit', type=int, default=50)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--modes', nargs='+', default=['two-step','agentic','graph','orchestrated-graph'])
a=p.parse_args()
repo=Path(a.repo).resolve(); os.chdir(repo); sys.path.insert(0, str(repo))
os.environ['PHOENIX_ENABLED']='false'
os.environ['LITELLM_MODEL']=os.environ.get('RAG_EVAL_MODEL', 'gpt-4o-mini')
os.environ['LITELLM_API_KEY']=os.environ['OPENAI_API_KEY']
os.environ['LITELLM_STREAMING']='false'
os.environ['OPENAI_CHAT_STREAMING']='false'
os.environ['OPENAI_CHAT_MODEL']=os.environ['LITELLM_MODEL']
os.environ['LITELLM_API_BASE']=os.environ.get('RAG_EVAL_API_BASE', 'https://api.openai.com/v1')
os.environ['OPENAI_EMBEDDING_MODEL']=os.environ.get('RAG_EVAL_EMBEDDING', 'text-embedding-3-large')
top_k=int(os.environ.get('RAG_EVAL_TOP_K', '5'))
os.environ['RAG_TOP_K']=str(top_k)
os.environ.setdefault('RAG_USE_RERANKER', 'false')
from app.bootstrap import build_default_rag_service
from app.contracts import RAGMode, RAGRequest
from langchain_community.callbacks.manager import get_openai_callback
from langchain_openai import ChatOpenAI
modes=tuple(RAGMode(value) for value in a.modes)
examples=[json.loads(s) for s in Path(a.dataset).read_text().splitlines()][:a.limit]
start=time.perf_counter()
llm=ChatOpenAI(model=os.environ['LITELLM_MODEL'], api_key=os.environ['OPENAI_API_KEY'], base_url='https://api.openai.com/v1', streaming=False, timeout=30, temperature=0, reasoning_effort='none')
service=build_default_rag_service(modes=modes,top_k=top_k,checkpoint_file=Path('/tmp') / f'rag-compare-{os.getpid()}.db',llm=llm)
print(json.dumps({'event':'initialized','seconds':round(time.perf_counter()-start,2),'count':len(examples),'model':os.environ['LITELLM_MODEL'],'embedding':os.environ['OPENAI_EMBEDDING_MODEL'],'top_k':top_k,'reranker':os.environ['RAG_USE_RERANKER']}),flush=True)
lock=threading.Lock()
def run(case, mode):
    begin=time.perf_counter(); row={'case':case,'mode':mode.value}
    try:
        # The file-backed orchestrated-graph saver is a demo and does not advertise concurrent writes.
        def invoke():
            with get_openai_callback() as cb:
                response=service.answer(RAGRequest(query=case['question'],mode=mode,top_k=top_k,max_retries=1,thread_id=f"eval-{os.getpid()}-{case['id']}-{mode.value}"))
                usage={'prompt_tokens':cb.prompt_tokens,'completion_tokens':cb.completion_tokens,'total_tokens':cb.total_tokens,'callback_cost_usd':cb.total_cost}
            return response,usage
        if mode is RAGMode.orchestrated_graph:
            with lock: response,usage=invoke()
        else: response,usage=invoke()
        expected=set(case['sources']); found={e.source for e in response.evidence if e.source}
        row.update(status='success',response=response.model_dump(mode='json'),usage=usage,source_hit=bool(expected & found) if expected else None,source_recall=len(expected & found)/len(expected) if expected else None,source_precision=(len(expected & found)/len(found) if found else 0) if expected else None)
    except Exception as exc:
        row.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:500])
    row['wall_ms']=round((time.perf_counter()-begin)*1000,2)
    return row
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w') as f, concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
    tasks=[pool.submit(run,case,mode) for case in examples for mode in modes]
    for n,future in enumerate(concurrent.futures.as_completed(tasks),1):
        row=future.result(); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
        print(json.dumps({'event':'completed','n':n,'total':len(tasks),'id':row['case']['id'],'mode':row['mode'],'status':row['status']}),flush=True)
