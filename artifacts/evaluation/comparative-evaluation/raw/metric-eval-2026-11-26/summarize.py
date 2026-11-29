"""Summarize validated case-level judgments; all denominators are explicit."""
import collections, json, statistics
from pathlib import Path
here=Path(__file__).resolve().parent
rows=[json.loads(line) for line in (here/'judgments.jsonl').read_text().splitlines()]
judgments=[r for r in rows if r['status']=='success']
assert len(judgments)==264 and len({(r['case_id'],r['mode']) for r in judgments})==264
result={}
for mode in ('two-step','agentic','graph','orchestrated-graph'):
    group=[r['judgment'] for r in judgments if r['mode']==mode]
    assert len(group)==66
    nonempty=[j for j in group if j['chunk_relevance']]
    context_precision=[sum(j['chunk_relevance'])/len(j['chunk_relevance']) for j in nonempty]
    recall=[sum(c['supported'] for c in j['reference_claims'])/len(j['reference_claims']) for j in group]
    answered=[j for j in group if j['response_type']!='abstention']
    claimful=[j for j in answered if j['answer_claims']]
    faithful=[sum(c['supported'] for c in j['answer_claims'])/len(j['answer_claims']) for j in claimful]
    counts=lambda k:dict(collections.Counter(j[k] for j in group))
    result[mode]={'cases':len(group),'context_precision_macro':round(statistics.mean(context_precision),4) if context_precision else None,'context_precision_denominator':len(nonempty),'context_relevance_any':sum(any(j['chunk_relevance']) for j in group),'reference_claim_recall_macro':round(statistics.mean(recall),4),'correctness_counts':counts('correctness'),'answer_relevance_counts':counts('answer_relevance'),'citation_counts':counts('citations'),'response_type_counts':counts('response_type'),'faithfulness_macro':round(statistics.mean(faithful),4) if faithful else None,'faithfulness_denominator':len(claimful),'answer_claims_total':sum(len(j['answer_claims']) for j in group),'answer_claims_supported':sum(sum(c['supported'] for c in j['answer_claims']) for j in group),'answered':len(answered)}
usage={'prompt_tokens':sum((r.get('usage') or {}).get('prompt_tokens',0) for r in judgments),'completion_tokens':sum((r.get('usage') or {}).get('completion_tokens',0) for r in judgments)}
output={'modes':result,'usage':usage,'failed_attempt_rows':sum(r['status']!='success' for r in rows),'notes':['Context precision is the unranked fraction of returned chunks judged useful; agentic returned evidence can combine multiple retrieval calls.','Context relevance is the count of cases with at least one relevant returned chunk.','Reference claim recall measures the fraction of judge-extracted reference claims supported by returned evidence, macro-averaged over cases.','Faithfulness is the macro average of supported answer claims among answered cases with substantive claims; abstentions and zero-claim cases excluded.','Complete/partial/incorrect and citations are categorical judge ratings. Abstentions are separately counted; no score is invented.','Judge-extracted claims and relevance decisions are model opinions, not human output ratings.']}
(here/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
