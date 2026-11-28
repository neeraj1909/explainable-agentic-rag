# Evaluation analysis: Explainable Agentic RAG

This document explains how we created and reviewed the questions, ran the system, measured its responses, investigated failures, and evaluated the updated multi-agent workflow. The measurements describe this project's research corpus and sample; they are not production accuracy guarantees. The [experiment report](report.md) preserves the longer experiment history and case-level observations.

## Start here: what the system does

**Retrieval-augmented generation (RAG)** answers a question by first searching a collection of documents, then giving the retrieved text to a language model to help it answer. A **chunk** is a small piece of a document returned by the search. A chunk's source and PDF page help the reader locate the evidence behind an answer.

This project compares four ways to run that process:

| Workflow | How it handles a question |
|---|---|
| Two-step | Searches once, then generates an answer from the returned chunks. |
| Agentic | Lets a model decide when to use the search tool; it may search more than once. |
| Graph | Runs retrieval, answer generation, verification, and review as steps in a stateful workflow. |
| Multi-agent | Routes work among planner, retriever, explainer, and verifier roles in a shared workflow. These are workflow roles, not separate deployed services. |

The project calls itself **explainable** because it returns evidence details and, for workflows that provide it, a history of routing decisions. These records help someone inspect what the system did. They do not by themselves prove that an answer is correct or that every claim is supported.

## What we found

- In the historical four-mode run, the multi-agent workflow processed all 66 questions but withheld every final answer. Its drafts were not saved, so their answer quality could not be scored. That is why the historical tables show **N/A**, meaning *no answer was available to score*, not a score of zero.
- After the workflow was updated to retain an explicitly **unapproved draft**, a separate multi-agent run produced 66 drafts. A model assessed 57 as supported and nine as requiring further review. All 66 final answers remained withheld for human approval.
- An AI judge rated the new drafts as 52 complete, six partial, one incorrect, and seven abstentions. An **abstention** is a response that does not provide a substantive answer. These are model judgments of drafts, not human ratings or approved answers.
- The 66 questions cover a small set of papers and some share source passages. The model that judged the answers belongs to the same model family as the generator. The results therefore do not establish a general winner.

## How the dataset was created and reviewed

The first comparison used 53 prompts: five variations of each of ten original topics, plus three questions designed to test missing evidence. Because questions derived from the same topic are related rather than independent, a later dataset was created with **66 distinct questions** drawn from six research PDFs.

AI authors wrote each question, a **reference answer** (the expected answer used for comparison), the expected document, a supporting excerpt, and its PDF page. Pages are **zero-based**: page 0 is the first page of the PDF. A separate AI reviewer checked each case against its cited page, and four reference or page issues were corrected. The [dataset](cases-v3-distinct.jsonl) and [AI review records](raw/cases-v3-ai-review.jsonl) are retained.

Neeraj subsequently reported reviewing all 66 questions and reference answers and finding no issues. His accepted verdicts, reviewer name, and review date are recorded in the [human-review CSV](human-review-cases-v3.csv). This review covered the questions and reference answers; it did not rate the generated answers, decide which retrieved chunks were relevant, or validate the AI judges' verdicts.

The 66 questions cover **31 distinct source-and-page pairs**. Each case labels one expected PDF, not every document or passage that might also be relevant. Some questions share passages, so the dataset is small and correlated. The indexed corpus also contained a CV; two of its chunks appeared in the historical November 26 retrieved evidence.

## What we ran

The historical project-local run asked all 66 questions of each of the four workflows: **264 system runs**. It used OpenAI `gpt-5.6-sol` to generate text and `text-embedding-3-large` to represent text for search. An **embedding** is a numerical representation used to find text with similar meaning. **Top-k 5** means the retriever requested five chunks per search. No separate reranker—a component that reorders retrieved chunks—was used.

Agentic mode could make multiple search calls and returned 5–15 chunks across them; the other modes returned five chunks each. This difference matters when comparing retrieval: agentic mode had more opportunities to find evidence, but also returned more text that might not be useful. All 264 calls returned without recorded exceptions. The [historical responses](raw/run-2026-11-26/results.jsonl) and [summary](raw/run-2026-11-26/summary.json) include the evidence and timings.

We then evaluated those stored responses twice: first with a **custom OpenAI judge**, meaning a model following our own evaluation prompt, and then with **Ragas 0.4.3**, a library that implements RAG evaluation metrics. These were scoring passes over existing answers, not new system runs. The same model family was used for generation and judging, so agreement may be biased. The custom [prompt](raw/metric-eval-2026-11-26/prompt.txt), [judgments](raw/metric-eval-2026-11-26/judgments.jsonl), and Ragas [scores](ragas-2026-11-26/scores.jsonl) are available.

## How to read the metrics

The evaluators use the question, reference answer, returned chunks, and generated answer. Most labels below are made by an AI judge, not a human. A **claim** is a statement in an answer or reference that can be checked against evidence.

| Metric | What it asks | Important limit |
|---|---|---|
| Context relevance | Did the returned chunks contain anything useful for the question? | A useful chunk does not guarantee the answer used it correctly. |
| Context precision | How much returned material is useful? Our custom score is the fraction of chunks judged useful; Ragas also considers their order. | The two implementations differ. Multiple agentic searches do not form one simple ranked list. |
| Context recall | How much of the reference answer can the returned chunks support? | This checks the reference's claims, not every relevant passage in the corpus. |
| Supporting-page hit | Was the labeled PDF page among the returned chunks? | A page match alone does not prove that a claim is supported. |
| Answer correctness | Does the answer agree with and cover the reference? The custom judge uses complete, partial, or incorrect categories. | References can be short or incomplete, and the judge can make mistakes. |
| Answer relevance | Does the answer address the question? | An answer can be relevant and still be false. |
| Faithfulness | Are the answer's claims supported by the returned chunks? | This measures support in the supplied evidence, not truth in the wider world. |
| Citation support | Do the answer's explicit source or chunk references resolve and support their associated claims? | The reported result is an AI judgment and needs human checking. |
| Latency | How long a response took to run. **p50** is the median; **p95** is the time at or below which 95% of recorded runs fell. | The runs shared a loaded machine and excluded index construction. |

A fully abstaining answer has no answer-quality score. We report abstentions and the number of scored answers so that withholding an answer cannot appear to improve a workflow's score. The [Ragas context-precision](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/), [context-recall](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_recall/), and [faithfulness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/) documentation explains the library's definitions. Our custom metrics are related concepts, not identical implementations.

## Historical results: four workflows

The table below is the Ragas pass over the historical 264 responses. Retrieval metrics include 66 cases per mode. Answer metrics exclude full abstentions; graph answers were drafts pending review.

| Mode | Context precision | Context recall | Faithfulness | Factual correctness | Answer relevancy | Substantive answers |
|---|---:|---:|---:|---:|---:|---:|
| Two-step | 61.4% | 78.8% | 85.9% | 19.2% | 76.2% | 59/66 |
| Agentic | 60.3% | 94.7% | 70.7% | 21.4% | 79.4% | 66/66 |
| Graph | 64.0% | 84.1% | 85.9% | 23.2% | 76.0% | 62/66 |
| Multi-agent | 57.8% | 78.0% | N/A | N/A | N/A | 0/66 |

The custom judge used different instructions and produced different measures. It rated complete / partial / incorrect / abstained answers as **50/6/3/7** for two-step, **62/4/0/0** for agentic, **54/5/3/4** for graph, and **0/0/0/66** for multi-agent. These counts cannot be compared directly to Ragas's numerical factual-correctness scores.

All modes retrieved each case's single labeled document at least once. That 66/66 document hit rate is a weak distinction because the labels are incomplete and only one document is labeled per case. The labeled supporting page was returned for 58 two-step, 63 agentic, 56 graph, and 52 multi-agent cases.

**Why is Ragas factual correctness low?** In one checked case, the answer correctly said that the dataset was sampled from Twitter, but Ragas scored it zero. It grouped that fact with additional details into one claim, and the short reference did not contain all those details. A zero is therefore not proof that the whole answer was false. The metric needs human calibration on this dataset before it is presented as an accuracy rate.

## Guardrail failures and changes

A **guardrail** is a check or rule intended to stop an unsafe or unsupported workflow outcome. Earlier targeted checks exposed three problems:

1. A token-overlap verifier could treat “The treatment did not reduce mortality” as supported by “The treatment reduced mortality.” The sentences share words but contradict each other.
2. When retrieval returned no chunks, the multi-agent workflow could repeatedly retry until a test recursion limit stopped it.
3. A rejected or malformed human-review decision needed to prevent finalization.

The changes stopped treating overlap as semantic proof, bounded the empty-retrieval path, and made invalid or rejected review decisions fail closed. **Fail closed** means that when the check cannot establish the required condition, the workflow does not release the answer. Those changes reduced false certification but also made the multi-agent mode withhold every final answer in the historical run. The [experiment report](report.md) describes the controlled before-and-after tests; those targeted probes were separate from the historical 264-response scoring pass.

## New run: semantic assessment and multi-agent drafts

For this run, the multi-agent workflow retained a separate `draft_answer` for inspection and evaluation. A **semantic verifier** uses a model to assess whether each factual claim is supported, contradicted, or insufficiently supported by the returned evidence. It records chunk identifiers for the assessment and fails closed on missing evidence, invalid identifiers, malformed model output, and provider failures. A model's assessment is advisory; it is neither human approval nor proof of truth. The version used for this run withheld final answers and requested human review.

A fresh multi-agent run used the same 66 reviewed questions, `gpt-5.6-sol`, `text-embedding-3-large`, top-k 5, one retry, temperature zero, and no reranker. **Temperature zero** is a generation setting intended to reduce randomness; it does not make model outputs guaranteed or deterministic. All 66 calls returned a draft. The verifier marked **57 supported** and **nine requiring review**; all 66 final answers remained withheld. The [responses](semantic-multiagent-v2-2026-11-26/responses.jsonl), [run settings and input hashes](semantic-multiagent-v2-2026-11-26/responses-provenance.json), and [summary](semantic-multiagent-v2-2026-11-26/summary.json) record the run. A hash is a file fingerprint used to identify the exact input.

Three small live probes checked a supported claim, its negated contradiction, and missing evidence. The verifier marked the supported claim as supported and did not verify the other two. These probes show the observed behavior on those examples; they are too few to measure a reliable false-accept rate. See the [probe results](semantic-multiagent-v2-2026-11-26/challenge-results.jsonl).

The custom judge evaluated the **drafts**, including seven that abstained. It rated the 59 substantive drafts as **52 complete, six partial, and one incorrect**; all 59 were rated relevant. It rated 52 citations valid, five mixed, and two invalid. Mean claim faithfulness was **93.9%** among those 59 drafts. Custom context precision was **37.3%** and reference-claim recall **81.4%**, each across 66 cases. These are same-model AI assessments; the [per-case judgments](semantic-multiagent-v2-2026-11-26/custom.jsonl) are not human verdicts.

Ragas then scored the same new drafts. It used the custom judge's abstention labels to exclude seven cases from answer-only metrics:

| Ragas metric | Mean | Cases |
|---|---:|---:|
| Context precision | 62.1% | 66 |
| Context recall | 80.3% | 66 |
| Faithfulness | 73.8% | 59 |
| Factual correctness | 21.2% | 59 |
| Answer relevancy | 79.5% | 59 |

The [per-case Ragas scores](semantic-multiagent-v2-2026-11-26/ragas.jsonl) and [scoring provenance](semantic-multiagent-v2-2026-11-26/ragas-provenance.json) are separate from the historical scores. The short-reference limitation above also applies here. The historical post-guardrail run did not retain its drafts, so we cannot calculate a paired before-and-after improvement in draft quality. The newer run was also performed separately from the historical four-mode run; differences should not be attributed solely to the workflow change.

## Current multi-agent release policy

The current multi-agent workflow releases an answer with `verified=true` when the semantic verifier assesses its claims as supported by retrieved evidence. If evidence is missing, a claim contradicts the evidence, identifiers are invalid, or assessment fails, the workflow returns an abstention with `verified=false`. Human approval is not required for each answer. The model-based assessment is not a guarantee of factual accuracy.

The updated workflow was run on the same 66 reviewed cases. All calls completed: it marked **58 responses verified** and withheld **eight**. The custom AI judge labeled nine responses as abstentions, including one marked verified by the workflow. Among the remaining 57 substantive responses, the judge rated **53 complete and four partial** against the references; it rated **55 citations valid and two mixed**. These are automated judgments, not human ratings. A verified response can still be an abstention, illustrating that the verification status should not be read as answer quality.

Ragas assessed the same responses. Context precision was **66.14%** and context recall **84.85%** over all 66 cases. Faithfulness was **81.70%**, factual correctness **16.56%**, and answer relevancy **77.45%** over 57 responses; the nine abstentions identified by the custom judge were excluded from answer metrics. The [summary](automatic-release-2026-11-28/summary.json), [responses](automatic-release-2026-11-28/responses.jsonl), [custom judgments](automatic-release-2026-11-28/custom.jsonl), and [Ragas scores](automatic-release-2026-11-28/ragas.jsonl) preserve the results. This run was separate from the four-mode comparison, and its same-model judges, short references, and small correlated dataset limit the conclusions; release counts are not accuracy rates.

## Latency, usage, and limitations

In the historical run, service p50 / p95 latency was **2.24 / 3.02 seconds** for two-step, **4.09 / 7.94** for agentic, **6.00 / 8.68** for graph, and **6.42 / 8.33** for multi-agent. The host was concurrently loaded, and index construction was excluded, so these are not isolated production benchmarks.

The historical generation callbacks recorded 737,486 input and 37,415 output tokens. A **token** is a unit of text counted by the model provider. The later custom judge recorded 442,327 input and 54,828 output tokens for successful calls; failed attempts may also have incurred usage. Embedding and index-construction usage, cached-input adjustments, and actual billed totals were not fully captured. A callback reporting zero cost does not mean the calls were free.

The generated answers and citations were reviewed automatically by the custom judge, and Ragas supplied a separate automated scoring pass. These judgments are not human verdicts. The AI judges and semantic verifier have not been calibrated against an independent set of human-labeled supported, contradictory, and insufficient-evidence examples. Further work could improve calibration and expand the dataset and relevance labels; provider billing would need reconciliation if an actual cost is required.
