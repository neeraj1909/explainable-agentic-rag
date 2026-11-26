"""Run resumable AI-judged retrieval and generation metrics on retained results."""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import hashlib
import json
import time
from pathlib import Path
import httpx
from dotenv import dotenv_values
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PROMPT = (HERE / 'prompt.txt').read_text(encoding='utf-8')
MODEL = 'gpt-5.6-sol'
KEYS = {'chunk_relevance','reference_claims','response_type','correctness','answer_relevance','answer_claims','citations','reason'}

def check(j, count):
    if not isinstance(j, dict) or set(j) != KEYS: raise ValueError('invalid keys')
    if not isinstance(j['chunk_relevance'], list) or len(j['chunk_relevance']) != count or any(type(x) is not bool for x in j['chunk_relevance']): raise ValueError('invalid chunk relevance')
    for field in ('reference_claims','answer_claims'):
        if not isinstance(j[field], list): raise ValueError('invalid claims')
        if any(not isinstance(x,dict) or set(x)!={'claim','supported'} or not isinstance(x['claim'],str) or type(x['supported']) is not bool for x in j[field]): raise ValueError('invalid claim item')
    if not j['reference_claims']: raise ValueError('empty reference claims')
    allowed={'response_type':{'answer','partial_abstention','abstention'},'correctness':{'complete','partial','incorrect','not_applicable'},'answer_relevance':{'relevant','partly_relevant','irrelevant','not_applicable'},'citations':{'valid','mixed','invalid','none','not_applicable'}}
    if any(j[k] not in v for k,v in allowed.items()) or not isinstance(j['reason'],str): raise ValueError('invalid enum or reason')
    if j['response_type']=='abstention':
        if any(j[k]!='not_applicable' for k in ('correctness','answer_relevance','citations')) or j['answer_claims']: raise ValueError('invalid abstention')
    elif any(j[k]=='not_applicable' for k in ('correctness','answer_relevance','citations')): raise ValueError('invalid non-abstention')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=12); ap.add_argument('--limit',type=int); args=ap.parse_args()
    with (BASE/'human-review-cases-v3.csv').open(newline='',encoding='utf-8') as f: refs={r['id']:r for r in csv.DictReader(f)}
    assert len(refs)==66 and all(r['human_verdict']=='accepted' for r in refs.values())
    source=BASE/'raw/run-2026-11-26/results.jsonl'; rows=[json.loads(s) for s in source.read_text(encoding='utf-8').splitlines()]
    assert len(rows)==264 and len({(r['case']['id'],r['mode']) for r in rows})==264
    for r in rows:
        ref=refs[r['case']['id']]
        assert r['case']['question']==ref['question'] and r['case']['reference']==ref['reference'] and r['status']=='success'
    output=HERE/'judgments.jsonl'; done=set()
    if output.exists():
        for line in output.read_text().splitlines():
            r=json.loads(line)
            if r['status']=='success': done.add((r['case_id'],r['mode']))
    todo=[r for r in rows if (r['case']['id'],r['mode']) not in done]
    if args.limit: todo=todo[:args.limit]
    key=dotenv_values(ROOT/'.env').get('OPENAI_API_KEY')
    if not key: raise SystemExit('Missing OPENAI_API_KEY in project .env')
    client=OpenAI(api_key=key,base_url='https://api.openai.com/v1',http_client=httpx.Client(trust_env=False,timeout=90),max_retries=2)
    provenance={'model':MODEL,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'reference_csv_sha256':hashlib.sha256((BASE/'human-review-cases-v3.csv').read_bytes()).hexdigest(),'results_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'expected':264}
    (HERE/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    def judge(r):
        case=r['case']; response=r['response']; evidence=[{k:e.get(k) for k in ('source','page','chunk_id','content')} for e in response.get('evidence',[])]
        payload={'question':refs[case['id']]['question'],'reference':refs[case['id']]['reference'],'answer':response.get('answer',''),'evidence':evidence}
        start=time.monotonic(); record={'case_id':case['id'],'mode':r['mode']}
        for attempt in range(3):
            try:
                out=client.chat.completions.create(model=MODEL,temperature=0,reasoning_effort='none',response_format={'type':'json_object'},max_completion_tokens=2200,messages=[{'role':'system','content':PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
                j=json.loads(out.choices[0].message.content); check(j,len(evidence))
                return {**record,'status':'success','judgment':j,'usage':out.usage.model_dump() if out.usage else None,'judge_ms':round((time.monotonic()-start)*1000),'attempts':attempt+1}
            except Exception as ex:
                error=type(ex).__name__ + (': ' + str(ex) if type(ex) is ValueError and str(ex) in {'invalid keys','invalid chunk relevance','invalid claims','invalid claim item','empty reference claims','invalid enum or reason','invalid abstention','invalid non-abstention'} else '')
        return {**record,'status':'failed','error':error,'attempts':3}
    with output.open('a',encoding='utf-8') as f, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(judge,todo),1):
            f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
            print(json.dumps({'done':i,'total':len(todo),'case':r['case_id'],'mode':r['mode'],'status':r['status']}),flush=True)
    client.close()
if __name__=='__main__': main()
