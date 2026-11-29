from pathlib import Path
import collections, hashlib, json, math, re, statistics
base=Path('/home/neeraj/output/codebase-walkthrough/explainable-agentic-rag/evaluation-2026-11-22')
cases=[json.loads(x) for x in (base/'cases-v3-distinct.jsonl').read_text().splitlines()]
expected={c['id'] for c in cases}; modes=['two-step','agentic','graph','orchestrated-graph']; report={'dataset_sha256':hashlib.sha256((base/'cases-v3-distinct.jsonl').read_bytes()).hexdigest(),'cases':len(cases),'stages':{},'caveats':['Questions and references were AI authored and independently AI reviewed, not human adjudicated.','Page match only establishes page presence, not entailment; quote match requires normalized literal substring in one returned chunk.','Service latency is wall-clock under concurrent shared host load; orchestrated-graph runs were serialized at the file checkpoint boundary.','Chat cost estimate assumes all prompt tokens uncached at $4/million and output tokens at $20/million. Excludes embeddings, judge and superseded runs, and is not billing.']}
def norm(x):return re.sub(r'\W+', ' ',x.lower()).strip()
for stage in ('baseline','after'):
 rows=[json.loads(x) for x in (base/f'{stage}-v3.jsonl').read_text().splitlines()]
 assert len(rows)==len(cases)*len(modes) and len({(r['case']['id'],r['mode']) for r in rows})==len(rows)
 assert {(r['case']['id'],r['mode']) for r in rows}=={(c,m) for c in expected for m in modes}
 result={}
 for mode in modes:
  group=[r for r in rows if r['mode']==mode]; ok=[r for r in group if r['status']=='success']; labeled=[r for r in ok if r['case']['sources']]; lat=sorted(r['response']['metrics']['latency_ms'] for r in ok if r['response']['metrics']['latency_ms'] is not None)
  page=quote=0
  for r in labeled:
   e=r['response']['evidence']; c=r['case']; pg=c.get('evidence_page_zero_based')
   page+=any(x['source'] in c['sources'] and x['page']==pg for x in e) if pg is not None else 0
   q=norm(c.get('supporting_quote',''))
   quote+=bool(q) and any(q in norm(x.get('content') or '') for x in e)
  inp=sum(r['usage']['prompt_tokens'] for r in ok); out=sum(r['usage']['completion_tokens'] for r in ok)
  ev=[r for r in ok if r['response']['evidence']]
  result[mode]={'runs':len(group),'success':len(ok),'errors':dict(collections.Counter(r.get('error_type') for r in group if r['status']!='success')),'labeled_n':len(labeled),'source_hit_count':sum(r['source_hit'] for r in labeled),'source_precision_mean':round(statistics.mean(r['source_precision'] for r in labeled),4),'source_recall_mean':round(statistics.mean(r['source_recall'] for r in labeled),4),'supporting_page_hit_count':page,'quote_literal_hit_count':quote,'service_latency_p50_ms':round(statistics.median(lat),1),'service_latency_p95_ms':round(lat[math.ceil(.95*len(lat))-1],1),'chat_prompt_tokens':inp,'chat_completion_tokens':out,'chat_uncached_cost_estimate_usd':round((4*inp+20*out)/1e6,4),'next_actions':dict(collections.Counter(str(r['response']['next_action']) for r in ok)),'verification':dict(collections.Counter(r['response']['verification']['status'] for r in ok)),'evidence_present':len(ev),'metadata_complete':sum(all(e['source'] and e['chunk_id'] and e['page'] is not None for e in r['response']['evidence']) for r in ev),'route_present':sum(bool(r['response']['route_history']) for r in ok)}
 report['stages'][stage]=result
(base/'summary-v3.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
