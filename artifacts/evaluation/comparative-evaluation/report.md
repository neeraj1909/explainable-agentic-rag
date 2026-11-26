# Explainable agentic RAG: evaluation and guardrail investigation

For the consolidated dataset, methodology, and latest results, see [evaluation analysis](analysis.md).

Date: 2026-11-22. Repository baseline: `5974420e371a87ebeff7f68f0dfd99f6126a4720`. This report records the experiment and its limitations; raw outputs in this directory contain retrieved corpus text; the November 26 run includes two retrieved chunks from the CV already tracked in the repository.

## Questions and experimental design

Compare fixed two-step retrieval, tool-using agentic RAG, a single LangGraph workflow, and an orchestrated multi-agent graph on the same questions. Assess retrieval, answers, explainability, latency, cost, and failures before and after guardrail changes. The first real-model set had 53 prompts: five templated variants of each of ten existing curated questions, plus three missing-evidence challenges; those variants are correlated. A later follow-up used 66 distinct AI-authored, independently AI-reviewed source-grounded questions; some share passages. Neeraj subsequently reviewed all 66 questions and reference answers; generated outputs have not been human-adjudicated. The source labels are document-level and incompletely express relevance for multi-document questions. A separate forced-empty case and targeted contradiction and review tests probe failure boundaries. No statistical generalization or winner follows from this small set.

## Step 1: baseline and model choice

The real-model run uses OpenAI `gpt-5.6-sol` for generation (`reasoning_effort=none`, temperature zero) and `text-embedding-3-large` for retrieval, with top-k 5 and one retry. Calls use the direct OpenAI endpoint. Baseline code is the commit above with process-local compatibility settings to use the same endpoint and models; the changed code uses the new direct settings. Raw rows retain answers, returned evidence, timing, usage, failures, and source labels. Index construction is separate from per-query timings. Graph checkpoint access is serialized and experiments share a loaded machine, so elapsed times are not isolated production latency. API callback costs cover reported chat usage only; embedding and indexing costs are not included and total cost is unknown without provider billing. The final results and denominators are recorded below. The original baseline agentic run had a historical tool default of four; its 53 rows were rerun with `RAG_TOP_K=5` and replaced in the matched baseline. Original rows and judgments remain separately labeled.

A second, controlled comparison runs actual adapters and graphs with TF-IDF retrieval, a scripted tool agent and deterministic extractive responses; it does not measure LLM quality. On 50 normal variants, every mode retrieved at least one labeled document in 50/50 cases and mean document recall was 0.952. Those results reflect shared retrieval and the particular labels, not answer correctness. In the baseline, the single and multi-agent graphs labelled 50/50 scripted drafts verified. A forced-empty multi-agent invocation hit a 30-step evaluation recursion limit; the attempt was stopped after memory growth. Each matched controlled run had 204 invocations (51 cases × 4 modes); the baseline returned 203 and hit that limit once.

## Step 2: targeted failures

- Contradiction: the old lexical verifier scored “The treatment did not reduce mortality” against “The treatment reduced mortality” at 0.4 and labelled it faithful. Token overlap cannot establish entailment or detect all negation.
- Missing evidence: controlled forced-empty retrieval checks whether the system abstains instead of treating a fluent answer as evidence-backed.
- Empty retrieval: the original multi-agent route repeatedly selected retrieval without advancing its retry state; a bounded probe reproduced the loop.
- Human review: graph interruption alone did not ensure that rejection prevented finalization; tests now exercise approved, rejected, malformed and empty resume values.

## Step 3: changes and matched controlled rerun

The overlap tool is now explicitly a lexical screening heuristic and returns `verified=false`; graph nodes require an explicit verification signal and evidence. Multi-agent routing tracks attempted retrieval and respects the retry budget. A rejected or malformed review decision cannot reach the graph finalization node. An interrupted draft is still exposed in the response `answer` field with `next_action=human_review`; consumers must enforce that status before using it as an approved answer. In the same controlled cases, all 204 calls returned; the previously looping empty multi-agent case abstained and requested review. For normal cases, graph and multi-agent verified counts changed from 50/50 to 0/50, and review routing from 0/50 to 50/50. This eliminates unsupported automatic verification but also sacrifices automatic availability; it does not prove improved answer quality. The current default verifier supplies no positive semantic verification, the CLI cannot collect and durably resume approval, and the multi-agent workflow withholds rather than presents a reviewable draft.

## Step 4: answer and explanation review

An AI reviewer inspected 18 records from the superseded smaller-model exploratory run: the first variants of topics 1–3 in all four baseline modes, topic 4 in baseline two-step and graph, and the first topic in all four changed modes. This convenience sample is neither independent human adjudication nor representative. The baseline graph marked a topic-3 answer verified despite omitting a second task described in retrieved evidence. In a changed agentic answer, the text cited “chunks 12–19” while the returned evidence identifiers were `chunk-81`, `chunk-112`, `chunk-113`, and `chunk-14`, so the citation could not be resolved to those identifiers. The changed multi-agent workflow abstained on an answerable question: a real availability cost of failing closed. A document hit, a source list, and a route history are useful provenance signals but do not prove that every claim is supported or that an explanation is complete.

The current stronger-model results also received an independent AI spot review, using a convenience sample rather than blinded human adjudication. On topic 1, a corrected baseline agentic answer claimed that the system preserved the underlying message, which the reviewer could not establish from its cited chunks. On topic 3, multiple outputs repeated an ambiguous source label for the NOT class; source and label quality limit what can be concluded about model error. On topic 7, answers repeated a study-specific 40–50% pruning claim; that should not be generalized to clinical deployment. Across all 12 baseline and 12 changed missing-evidence records, the reviewer found no fabricated fictional facts, though some agentic answers made corpus-wide absence claims stronger than the retrieved passages alone justify. The changed multi-agent path also withheld answers on sampled cases with relevant evidence.

## Measurement definitions and limitations

- Retrieval: document hit = at least one returned source belongs to the labeled set; recall = fraction of labeled sources returned; precision = fraction of distinct returned sources labeled relevant. Labels are document-level rather than exhaustive chunk-level judgments.
- Generation: assess completeness, correctness, grounding and abstention against reference answers and the source text. Lexical reference overlap is only a lexical proxy; no validated semantic judge or independent human annotation was available for this run.
- Explainability: check whether source/page/chunk metadata is present, whether answer citations resolve to actual returned evidence, whether cited evidence supports each claim, and whether the recorded route and verification decision accurately explain the result. Presence alone is not explanation quality.
- Latency: reported percentiles use service `metrics.latency_ms`, excluding the multi-agent checkpoint-lock wait. The raw wrapper `wall_ms` includes scheduling and lock wait. Shared-host contention and index creation prevent a clean throughput comparison.
- Cost: recorded chat token callbacks and estimated chat cost where available; embedding/indexing and external billing are excluded unless independently reconciled.

Two-step RAG always retrieves before answering. Agentic RAG can select retrieval tools and queries. The graph modes add explicit routing, retries, verification and review state; multiple agents further divide planning, retrieval, explanation and verification. These mechanisms make decisions inspectable, but do not by themselves establish that an answer is correct or more explainable.

## Reproduction and validation

`app/evaluation/offline_probe.py` contains the controlled experiment. To run it against baseline, extract the baseline commit to a separate directory, copy the probe into that checkout, then invoke the probe with the project virtual environment and `PHOENIX_ENABLED=false`; run the same command against the changed checkout with the same 30-step cap. The retained JSONL rows make case-level inspection possible. The project test suite passed 93 tests; Ruff lint and formatting checks passed. The real-model runner and exact case set are saved under `raw/` alongside its raw output; some scripts contain historical temporary paths and require adaptation before reuse. Model calls send PDF chunks and questions to OpenAI and incur charges.

## Real-model results

All 424 system invocations completed without recorded exceptions: 53 cases × four modes × two versions. For the 50 source-labeled variants, document hit was 50/50 for each mode in both versions. The 12 missing-evidence mode-runs per version are excluded from source precision/recall because they have no positive source labels. The precision denominator is the set of returned document sources, not chunks. Reranker was disabled.

| Mode | Document precision before → after | Document recall before → after | Service p50 seconds before → after | Service p95 seconds before → after |
|---|---:|---:|---:|---:|
| Two-step | .880 → .880 | .940 → .940 | 2.90 → 2.89 | 5.69 → 5.75 |
| Agentic | .890 → .875 | .992 → .984 | 4.13 → 4.66 | 14.78 → 12.89 |
| Graph | .880 → .910 | .936 → .920 | 3.59 → 7.90 | 9.17 → 15.21 |
| Multi-agent | .890 → .890 | .920 → .924 | 4.71 → 7.85 | 10.85 → 14.51 |

Latency is service time under shared concurrent load, not a controlled benchmark or a causal performance estimate. The agentic baseline was rerun separately to correct top-k, so timing conditions were not identical. On all 53 cases, baseline graph verified 49 and requested review for 4; baseline multi-agent verified 47 and requested review for 6. After the change, both graph modes requested review for 53/53; the graph returned review-pending drafts, while multi-agent withheld them. Two-step and agentic modes do not run this verification gate.

A separate `gpt-5.6-sol` judge graded the 50 labeled variants in each mode. Counts below are **complete / partial / incorrect** reference agreement; abstentions are not included in those categories. The judge is from the same model family as the generator and is prompt-sensitive, not an independent human or a validated ground truth. Its citation calibration changed when the prompt was tightened, and source/reference ambiguity remains.

| Mode | Before: complete / partial / incorrect | After: complete / partial / incorrect | After: judge-rated citation valid |
|---|---:|---:|---:|
| Two-step | 30 / 15 / 5 | 32 / 13 / 5 | 50/50 |
| Agentic | 36 / 14 / 0 | 38 / 12 / 0 | 46/50 |
| Graph | 32 / 13 / 5 | 35 / 10 / 5 | 48/50 (drafts pending review) |
| Multi-agent | 32 / 13 / 5 | 0 / 0 / 0; withheld 50 | Not applicable; answers withheld |

The judge rated evidence supported in the after answers for 50/50 two-step, 47/50 agentic and 48/50 graph drafts; multi-agent withheld answers. It rated all 50 multi-agent abstentions inappropriate given the retrieved evidence. All 12 missing-evidence mode-runs in each version were judged appropriate abstentions; this is a targeted three-question check, not a general abstention rate. Each set of five incorrect two-step/graph judgments corresponds to variants of the same multi-paper question: the output listed bibliography entries rather than the corpus papers. It is possible for a claim to be supported by a source while still failing to answer the user's question.

The model callbacks recorded generation usage of 581,852 input and 49,961 output tokens for the corrected baseline and 649,923 input and 66,684 output tokens after. Judge usage was 391,002 input and 24,286 output tokens before and 374,735 input and 22,939 output tokens after; these exclude judge calibration and superseded runs. At OpenAI's listed [gpt-5.6-sol prices](https://developers.openai.com/api/docs/models/gpt-5.6-sol) of $4/M input and $20/M output tokens, the uncached-input calculation for these included generation and judge calls is approximately $11.27; this is an estimate, not billed cost, and excludes cached-input adjustments, embedding, indexing, calibration and discarded calls. [text-embedding-3-large pricing](https://developers.openai.com/api/docs/models/text-embedding-3-large) is $0.13/M input tokens; embedding usage was not captured. The callback's $0 for this model means its price table was missing, not that calls were free. Reconcile actual cost against provider billing.

The retained `summary-v2.json` and `provenance-v2.json`, plus `raw/cases-v2.jsonl`, the corrected baseline and after JSONL, and judge rows under `raw/`, contain per-run details. Dataset SHA-256: `669e6715c07836d6c0a637037fd4209a0f5dfc4db2e9484400a2a849772c824e`. The earlier smaller-model experiment is incomplete and superseded; it is not part of these results.


## Follow-up: 66 distinct source-grounded questions

The previous 50 prompts varied ten questions. To address that gap, an AI authoring team created 66 distinct questions over six corpus PDFs with a reference, source path, zero-based PDF page and supporting excerpt. A separate AI reviewer checked every item against the source page; four reference or page issues were corrected. Some questions share source passages, and at the time, none had been human-adjudicated; Neeraj subsequently reviewed the questions and reference answers. The exact dataset, summary and provenance are retained as `cases-v3-distinct.jsonl`, `summary-v3.json`, and `provenance-v3.json`; the review ledger, scripts and raw results are under `raw/`, including `raw/cases-v3-ai-review.jsonl`, `raw/baseline-v3.jsonl`, and `raw/after-v3.jsonl`. Dataset SHA-256: `ebcc05a2d32d3d77f70836e9dc40090a96669d2a3d61fbecab9fde3ef6907ce9`.

The same `gpt-5.6-sol`/`text-embedding-3-large`, top-k 5 settings were used for both code versions. All 528 system calls (66 × four modes × two versions) returned without recorded exceptions; 528 corresponding same-model judge calls completed. Every labeled question has one labeled source, so 66/66 document hits and 100% document recall in all modes are weak measures: they do not prove exhaustive relevance or support. Supporting-page hit checks whether any returned chunk came from the labeled zero-based PDF page; it is not a claim-entailment measure. Document precision counts labeled documents among returned distinct sources, with incomplete relevance labels.

| Mode | Supporting page retrieved before → after (/66) | Document precision before → after | Service p50 seconds before → after |
|---|---:|---:|---:|
| Two-step | 58 → 58 | .859 → .859 | 2.12 → 1.97 |
| Agentic | 63 → 62 | .796 → .798 | 4.95 → 4.19 |
| Graph | 59 → 56 | .843 → .818 | 2.41 → 5.11 |
| Multi-agent | 58 → 54 | .864 → .859 | 2.74 → 5.63 |

Service latency was measured under concurrent load with the host swapping heavily, so it is not a controlled latency benchmark. The same-model judge's mutually exclusive output ratings are counts of **complete / partial / incorrect / abstained**, each out of 66; partial abstention can be present in a non-abstained answer.

| Mode | Before: complete / partial / incorrect / abstained | After: complete / partial / incorrect / abstained |
|---|---:|---:|
| Two-step | 50 / 6 / 2 / 8 | 51 / 5 / 3 / 7 |
| Agentic | 63 / 3 / 0 / 0 | 62 / 3 / 1 / 0 |
| Graph | 54 / 6 / 3 / 3 | 53 / 5 / 2 / 6; drafts pending review |
| Multi-agent | 53 / 6 / 2 / 5 | 0 / 0 / 0 / 66 |

After the patch, graph and multi-agent requested review on all 66 questions; the multi-agent workflow withheld every answer. The judge considered 59 of those 66 abstentions inappropriate based on retrieved evidence. These are model opinions, not human labels. In an independent AI spot review of 12 purposively selected records, 11 answers were materially supported by their returned passages; the remaining multi-agent response withheld an answer despite relevant evidence. This sample is not representative. One documented ambiguity illustrates the limit of both source labels and judging: case `a-18` interprets the source's phrase “15% of input texts” as tokens, adding specificity the source does not establish.

Generation callbacks recorded input/output token counts and uncached-price estimates in `summary-v3.json`. The judge recorded 447,068 input and 24,680 output tokens before and 441,535 input and 24,151 output tokens after. These exclude embedding/index construction, cached-input distinctions and other activity. They are not actual billed totals. OpenAI's [organization costs endpoint](https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/costs) requires an admin API key; no admin key was present in the process. An authorized dashboard export or admin credential is needed for billing reconciliation.

Remaining limitations: `human-review-cases-v3.csv` provides 66 rows for a human to check questions and source labels; PDF page numbers in it are zero-based. An independent human must also review a sample of outputs to establish human agreement; neither AI review nor a same-model judge substitutes for that. The default overlap verifier still cannot establish semantic support, graph drafts can be exposed while review-pending, and the CLI lacks durable approval. The 66-question run does not remove those product limitations.

## November 26 project-local rerun

The 66-question dataset was rerun against the current project in all four modes, yielding **264 successful system runs and 264 successful same-model judge assessments**. The run used `gpt-5.6-sol`, `text-embedding-3-large`, top-k 5, and no reranker. The dataset was AI-authored and AI-reviewed; Neeraj subsequently reviewed all questions and reference answers; its 66 cases cover 31 distinct labeled source-page pairs across six PDFs, and each case labels one PDF. The raw responses, judgments, logs, and calculated summary are in `raw/run-2026-11-26/`. The original November 22 before/after comparison remains above; this later run is not a controlled measurement of changes since that date.

| Mode | Labeled document hit (/66) | Labeled page hit (/66) | Mean document precision | Service p50 / p95 (seconds) |
|---|---:|---:|---:|---:|
| Two-step | 66 | 58 | 0.859 | 2.24 / 3.02 |
| Agentic | 66 | 63 | 0.766 | 4.09 / 7.94 |
| Graph | 66 | 56 | 0.827 | 6.00 / 8.68 |
| Multi-agent | 66 | 52 | 0.866 | 6.42 / 8.33 |

A document hit means at least one retrieved source matches the labeled PDF; page hit additionally requires a matching zero-based PDF page. Precision counts the labeled PDF among returned distinct documents. Labels are incomplete, so these figures neither establish that all relevant documents were retrieved nor that the retrieved text supports an answer. Service latency was measured under concurrent load on a shared host and excludes separate index construction; it is not an isolated production latency benchmark.

| Mode | Judge-rated complete / partial / incorrect / abstained (out of 66) | Judge-rated citation valid (out of 66) |
|---|---:|---:|
| Two-step | 50 / 6 / 3 / 7 | 55 |
| Agentic | 63 / 3 / 0 / 0 | 57 |
| Graph | 54 / 5 / 3 / 4 | 60; drafts pending review |
| Multi-agent | 0 / 0 / 0 / 66 | Not applicable; answers withheld |

The judge assessed answer quality and citations; it used the same model family as the generator and is neither an independent human reviewer nor proof of correctness. The graph and multi-agent modes requested human review in all 66 runs. The multi-agent workflow withheld every answer, with the judge considering 56 of those abstentions inappropriate in light of the evidence. These judgments identify an availability concern, not a human-verified error rate. The separate contradiction and forced-empty retrieval probes described earlier were **not** rerun in this November 26 batch.

All 66 responses in each mode returned evidence with source, chunk identifier, and page metadata. Route history was present in 66/66 agentic and multi-agent responses and 0/66 two-step and graph responses. These are provenance and trace-availability proxies, not scores for explanation quality: the judge did not assess the explanation text or route history. Document labels and citation validity also cannot establish claim-level entailment.

Recorded generation usage was 737,486 input and 37,415 output tokens; judge usage was 441,007 input and 24,232 output tokens. The callback reported zero cost despite token usage because its price table did not provide a usable price for this model; this does **not** mean the run was free. Embedding and indexing usage and actual billed costs were not captured. Reconcile them with the provider's billing data.

Neeraj reports reviewing all 66 question/reference cases and finding no issues. The accepted verdicts, reviewer, and review date are recorded in `human-review-cases-v3.csv`. This review covers the questions and reference answers; human review of a sample of generated outputs remains outstanding. The current graph can expose a draft while review is pending, and the multi-agent workflow withholds a reviewable draft; these are limitations of the current approval flow, not evidence that human approval occurred.

## Human-reference multi-metric evaluation

The November 26 stored responses were scored again against the 66 question/reference pairs that Neeraj reports reviewing. This is a new judge pass over existing outputs, not another retrieval or generation run. All **264 of 264** case/mode pairs have one successful judgment; two failed attempts are retained before a successful retry. The direct OpenAI judge was `gpt-5.6-sol`, the same model used for generation, with temperature zero. The [exact prompt](raw/metric-eval-2026-11-26/prompt.txt), per-case judgments, model/input hashes, runner, and machine-readable summaries are in `raw/metric-eval-2026-11-26/`. This pass used a custom judge, not the Ragas library. Because the prompt and criteria differ from earlier judge passes, their ratings should not be treated as directly comparable.

| Mode | Context relevance, any chunk (/66) | Custom context precision (macro) | Reference-claim recall (macro) | Supporting-page hit (/66) |
|---|---:|---:|---:|---:|
| Two-step | 62 | 36.7% | 81.4% | 58 |
| Agentic | 66 | 34.9% | 97.0% | 63 |
| Graph | 63 | 38.5% | 84.3% | 56 |
| Multi-agent | 59 | 35.5% | 79.5% | 52 |

Context relevance is the fraction of cases for which the judge finds at least one returned chunk useful for the question. **Custom context precision** is the mean, over cases, of relevant returned chunks divided by all returned chunks; it is unranked and differs from [Ragas' rank-sensitive context precision](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/). **Reference-claim recall** is the mean fraction of the judge's extracted reference claims supported by any returned chunk, similar in concept to [Ragas context recall](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_recall/); it is not a census of all relevant corpus passages. Each macro mean has 66 cases. Page hit checks only whether the labeled PDF and zero-based page appear in returned evidence. Agentic evidence can aggregate 5–15 chunks from multiple retrieval calls; other modes returned five. Thus these numbers compare returned contexts, not equal-sized, rank-preserving retrieval lists.

| Mode | Correctness: complete / partial / incorrect / abstained | Answer relevant / answered | Faithfulness: macro supported-claim fraction (n) | Citations valid / answered |
|---|---:|---:|---:|---:|
| Two-step | 50 / 6 / 3 / 7 | 58/59 | 96.2% (59) | 57/59 |
| Agentic | 62 / 4 / 0 / 0 | 66/66 | 97.3% (66) | 59/66 |
| Graph | 54 / 6 / 2 / 4 | 61/62 | 97.6% (62) | 61/62 |
| Multi-agent | 0 / 0 / 0 / 66 | N/A | N/A (0) | N/A |

A full abstention is not scored as an answer; partial abstentions with substantive content are included among answered responses. Correctness is the judge's complete/partial/incorrect comparison with the reviewed reference, penalizing unsupported extra claims; answer relevance asks whether an answer addresses the question. Faithfulness is the case-average fraction of extracted answer claims supported by retrieved evidence, similar in concept to [Ragas faithfulness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/). Citation validity requires the answer's explicit citations to resolve and support attached claims; the remaining answered cases were rated mixed. Graph responses are unapproved drafts. The absence of a multi-agent score reflects all 66 answers being withheld, not perfect quality.

The same-model judge supplies claim extraction, chunk relevance, support and categorical ratings; it is not a human rating, a calibrated metric implementation, or proof of entailment. Neeraj's review covered questions and reference answers, not system outputs, extracted claims, relevance labels, or citation judgments. The 66 questions share 31 source-page pairs across six PDFs, so they are correlated. In one illustrative judge assessment (`vision-11`, two-step), the answer claimed a schedule was absent and omitted the reference schedule; the retrieved context did not support that corpus-wide absence claim. This is a model judgment requiring human verification, not an independently confirmed error. The judge was not asked to assess route history or explanation quality. Dedicated contradiction and forced-empty retrieval tests were not rerun in this scoring pass.

Successful judge calls recorded 442,327 input and 54,828 output tokens. Failed or malformed attempts may also have incurred usage that was not captured, and billed costs are unknown; the numbers exclude the earlier generation and embedding/indexing. Review a sample of generated answers and citation-support decisions by a human to measure judge agreement, and obtain a provider billing export if actual costs are required.
