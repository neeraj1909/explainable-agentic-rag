# Comparative evaluation analysis

This analysis records how the evaluation dataset was made, what was reviewed, how the four workflows were measured, and what the results do and do not establish. The full experiment history and case-level examples are in [report.md](report.md). It distinguishes the earlier **custom OpenAI judge evaluation** from the later Ragas library evaluation of the same retained responses.

## Executive findings

On 66 questions, each of the four modes returned a recorded result, for 264 system runs. A separate judge then completed 264/264 comparisons against the reviewed references. In this sample, agentic RAG had the highest judged reference-claim recall (97.0%) and the most complete answers (62/66), but a lower proportion of its returned chunks were judged useful (34.9%). Its evidence can contain chunks from multiple retrieval calls, so its retrieved sets are not directly equivalent to the other modes' fixed five chunks.

The multi-agent graph is implemented and was measured, but **withheld all 66 answers** under the default verification and review policy. It retrieved supporting material for many cases, but its answer correctness and faithfulness cannot be measured from a withheld answer. The graph mode exposed review-pending drafts; these are not approved answers. These findings do not establish a general winner: this is a small, correlated dataset, the AI judge shares the generator model, and generated answers were not independently human-rated.

## Dataset and review

The first real-model comparison used 53 prompts: five templated variations for each of ten original curated topics, plus three missing-evidence questions. Because the variants were correlated, a later evaluation set was built with **66 distinct questions** over six research PDFs. AI authors created each question, reference answer, expected document, zero-based PDF page, and supporting excerpt. A separate AI reviewer checked the questions against the identified source pages; four reference or page issues were corrected. The [AI review records](raw/cases-v3-ai-review.jsonl) and [dataset](cases-v3-distinct.jsonl) are available for inspection. The dataset SHA-256 is `ebcc05a2d32d3d77f70836e9dc40090a96669d2a3d61fbecab9fde3ef6907ce9`.

Neeraj subsequently reported reviewing **all 66 questions and reference answers**, finding no issues. The [human-review sheet](human-review-cases-v3.csv) records his accepted verdicts, no corrections, and review date. His review did not rate the generated answers, individual retrieved-chunk relevance, judge-extracted claims, or citation support. This distinction matters: a human-reviewed reference does not make an AI judge's scores human ratings.

Each case labels one source PDF. The 66 questions cover only **31 distinct labeled source-page pairs** across six PDFs, and some share passages. Labels are not an exhaustive list of every relevant chunk or document. The corpus also contained a CV; two chunks from it appeared in the November 26 returned evidence. Results therefore characterize this corpus and question set, not a representative production workload.

## Workflows and protocol

| Mode | Behavior evaluated |
|---|---|
| Two-step | Retrieve evidence and generate an answer in a fixed sequence. |
| Agentic | Use an agent and retrieval tools; multiple calls can contribute evidence. |
| Graph | Run a stateful workflow with retrieval, verification, and review routing. |
| Multi-agent | Route among planner, retriever, explainer, and verifier roles in a shared LangGraph state machine. |

The November 26 project-local rerun evaluated the same 66 questions once per mode. Generation used OpenAI `gpt-5.6-sol` at temperature zero and `text-embedding-3-large`; retrieval used top-k 5 and no reranker. The agentic mode can call retrieval more than once and returned 5–15 chunks across calls; the other modes returned five. All 264 calls completed without recorded exceptions. The [per-run responses and evidence](raw/run-2026-11-26/results.jsonl), [run summary](raw/run-2026-11-26/summary.json), and earlier [provenance](provenance-v3.json) preserve the details. The November 22 before/after experiment and the November 26 rerun are distinct observations; elapsed time and runtime conditions do not support a causal comparison between those dates.

A later custom judge pass used the stored outputs and human-reviewed reference CSV; it did not rerun retrieval or generation. The judge was the same `gpt-5.6-sol` model used for generation, so its assessments are not independent of the generator. The [exact prompt](raw/metric-eval-2026-11-26/prompt.txt), [per-case judgments](raw/metric-eval-2026-11-26/judgments.jsonl), [provenance](raw/metric-eval-2026-11-26/provenance.json), and [aggregate](raw/metric-eval-2026-11-26/summary.json) are retained. Two failed attempts were retained and retried; all 264 case/mode pairs have a successful judgment.

## Measures and interpretation

The following are custom metrics calculated from AI judgments, except supporting-page hit and service latency:

- **Context relevance:** whether the judge finds any returned chunk useful for answering the question, reported as cases out of 66.
- **Context precision:** per case, the fraction of returned chunks judged useful, averaged across cases. This is **unranked** and is not Ragas' rank-sensitive context precision.
- **Reference-claim recall:** per case, the fraction of claims extracted from the reference that the judge finds supported by at least one returned chunk, averaged across cases. It is not exhaustive recall over all relevant documents.
- **Supporting-page hit:** whether returned evidence includes the case's labeled source and zero-based PDF page. A matching page does not prove answer support.
- **Answer correctness:** judge-rated complete, partial, or incorrect compared with the reference, with full abstentions counted separately.
- **Answer relevance:** whether a substantive answer addresses the question, regardless of whether the answer is true.
- **Faithfulness:** per answered case, the fraction of extracted answer claims the judge finds supported by returned evidence, averaged over answered cases. Full abstentions have no answer-faithfulness score.
- **Citation support:** whether explicit answer citations resolve to returned source/page/chunk identifiers and support their attached claims.
- **Explainability signals:** presence of source/page/chunk metadata, route history and review status. Presence is a traceability proxy; the judge did not grade explanation or routing faithfulness.
- **Latency and usage:** service latency excludes index construction and is measured on a shared concurrently loaded machine. Captured model token usage is not an actual billed cost.

These conceptual definitions overlap with [Ragas context recall](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_recall/) and [faithfulness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/), but this custom pass does not invoke Ragas, and its precision differs from [Ragas context precision](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/). Scores from different judge prompts or evaluation implementations should not be presented as directly comparable.

## Ragas evaluation of the retained responses

The 264 retained November 26 responses were subsequently evaluated using **Ragas 0.4.3** with `gpt-5.6-sol` as judge and `text-embedding-3-large` for answer relevancy. This was a new scoring pass, not new retrieval or generation. Its [runner](../../../app/evaluation/score_retained_ragas.py), [per-case scores](ragas-2026-11-26/scores.jsonl), [summary](ragas-2026-11-26/summary.json), and [provenance](ragas-2026-11-26/provenance.json) record the run. All **264/264 case–mode pairs** have scores. Full-abstention labels were supplied by the preceding custom judge; answer-only metrics are N/A for those cases. Each retrieval mean covers 66 cases; answer metrics cover 59, 66, 62, and 0 cases respectively.

| Mode | Ragas context precision | Ragas context recall | Ragas faithfulness | Ragas factual correctness | Ragas answer relevancy |
|---|---:|---:|---:|---:|---:|
| Two-step | 61.4% | 78.8% | 85.9% | 19.2% | 76.2% |
| Agentic | 60.3% | 94.7% | 70.7% | 21.4% | 79.4% |
| Graph | 64.0% | 84.1% | 85.9% | 23.2% | 76.0% |
| Multi-agent | 57.8% | 78.0% | N/A | N/A | N/A |

Ragas context precision is rank-sensitive and differs from the unranked custom measure below. In agentic mode, evidence can combine multiple retrieval calls, so its saved order is not necessarily one ranked retrieval list. Reference-claim recall and Ragas recall use related ideas but distinct prompts and implementations. The graph scores apply to review-pending drafts. Multi-agent scores retrieval, but not answer quality, because the workflow withheld all 66 answers.

**Factual-correctness calibration limitation:** 127 of 187 answered responses received zero. In a checked example (`a-01`, two-step), the answer correctly said the dataset was sampled from Twitter, matching the short reference, but Ragas assigned zero: its default claim decomposition bundled that fact with additional topic and organizer details not present in the short reference. A zero therefore cannot be taken as proof that the answer is wholly false. Ragas factual correctness is a different metric from the custom judge's complete/partial/incorrect categories, and these figures require human calibration before being used as an accuracy claim. The same-model judge and correlated, single-reviewer reference set also limit every metric. Ragas answer relevancy uses embeddings and is not proof of factual support.

## Retrieval results

| Mode | Any relevant context | Custom context precision | Reference-claim recall | Supporting-page hit |
|---|---:|---:|---:|---:|
| Two-step | 62/66 | 36.7% | 81.4% | 58/66 |
| Agentic | 66/66 | 34.9% | 97.0% | 63/66 |
| Graph | 63/66 | 38.5% | 84.3% | 56/66 |
| Multi-agent | 59/66 | 35.5% | 79.5% | 52/66 |

All four modes returned the single labeled document in every case, making document hit/recall 66/66 and a weak differentiator here. The reference-claim and relevance scores are model assessments, not human-labeled retrieval ground truth. Agentic's broader evidence pool can increase recall while bringing more irrelevant chunks; the comparison cannot isolate the effect of architecture from the different amount of evidence returned.

## Generation and citations

| Mode | Complete / partial / incorrect / abstained | Relevant answers / answered | Faithfulness, answered cases | Valid citations / answered |
|---|---:|---:|---:|---:|
| Two-step | 50 / 6 / 3 / 7 | 58/59 | 96.2% (59) | 57/59 |
| Agentic | 62 / 4 / 0 / 0 | 66/66 | 97.3% (66) | 59/66 |
| Graph | 54 / 6 / 2 / 4 | 61/62 | 97.6% (62) | 61/62 |
| Multi-agent | 0 / 0 / 0 / 66 | N/A | N/A (0) | N/A |

Complete/partial/incorrect categories and abstentions are mutually exclusive. Partially abstaining responses with substantive content count among answered cases. Answer-only metrics omit full abstentions; they must be read with the total availability and abstention counts to avoid favoring a mode that withholds answers. Citation validity is based on the AI judge's assessment and is not proof of claim-level entailment.

The graph and multi-agent modes requested human review on all 66 cases. Multi-agent withheld every answer, so a score of N/A means **no answer was available to score**, not perfect faithfulness. The earlier November 26 judge considered 56/66 multi-agent abstentions inappropriate given the retrieved evidence; that is an AI opinion, not a human-verified failure count. The current lexical overlap verifier cannot independently establish semantic support, and its conservative behavior creates an availability cost. The CLI does not provide a durable approval interface; the graph can expose an unapproved draft while review is pending.

## Latency, costs, and guardrail findings

| Mode | Service p50 | Service p95 |
|---|---:|---:|
| Two-step | 2.24 s | 3.02 s |
| Agentic | 4.09 s | 7.94 s |
| Graph | 6.00 s | 8.68 s |
| Multi-agent | 6.42 s | 8.33 s |

These timings were collected under concurrent shared-host load; they exclude index construction and are not isolated production benchmarks. November 26 generation recorded 737,486 input and 37,415 output tokens. The new custom judge pass recorded 442,327 input and 54,828 output tokens for successful calls; failed attempts may also have incurred usage. Embedding/indexing usage, provider billing, cached-input adjustments, and actual total costs were not captured. A callback value of zero is not evidence of free inference.

Earlier controlled tests exposed three important failure boundaries: lexical overlap accepted a contradiction, empty multi-agent retrieval could loop, and a rejected or malformed review decision needed to prevent finalization. The changed implementation treats overlap as screening rather than semantic verification, bounds empty retrieval, and rejects invalid approval. The targeted contradiction and forced-empty probes were **not rerun** as part of the November 26 scoring pass; see [report.md](report.md) for the actual historical tests and limitations.

## Remaining work

1. Independently human-review a sample of generated answers and their evidence/citation judgments across all modes, including withheld responses. Measure agreement rather than assuming that the judge is correct.
2. Improve and test the approval experience and semantic verification: preserve reviewable drafts, require explicit approval before finalization, and reassess availability without weakening evidence checks.
3. Expand the dataset with independently reviewed missing-evidence, contradiction, and empty-retrieval cases; add exhaustive relevance labels where feasible.
4. Reconcile actual spend against provider billing if a total cost is required. Keep future runs and their model, prompt, dataset, and scoring provenance separate.
