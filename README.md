# Explainable Agentic RAG

A document-grounded question-answering system for examining **what evidence was retrieved, how an answer was produced, and where a workflow requires review**. It compares fixed retrieval with agent-controlled and graph-orchestrated workflows over the same PDF corpus.

Organizations answering questions over research, policies, or internal documents need more than a fluent response. A useful answer must be traceable to the relevant source, expose missing evidence, and make uncertainty visible. This repository provides a common service and response contract for investigating those requirements across four RAG designs. It also includes a comparative evaluation runner and trace instrumentation to make workflow tradeoffs observable.

> **Current scope:** local command-line workflows and an in-memory PDF index. Attribution and routing are implemented; semantic claim verification and an interactive, durable approval workflow are not. Treat output as research assistance requiring review, especially for consequential decisions.

## Evaluation and observed failures

The [evaluation analysis](artifacts/evaluation/comparative-evaluation/analysis.md) explains dataset creation, human review, methods, results and limitations. The [66-question dataset](artifacts/evaluation/comparative-evaluation/cases-v3-distinct.jsonl), [human-review sheet](artifacts/evaluation/comparative-evaluation/human-review-cases-v3.csv), detailed [experiment report](artifacts/evaluation/comparative-evaluation/report.md), scripts and raw artifacts are under `artifacts/evaluation/comparative-evaluation/` and eligible for Git tracking. The earlier `~/output` directory remains a backup. Raw outputs include retrieved corpus passages, including two chunks from the tracked CV in the November 26 run. Historical scripts may reference temporary or absolute paths and require adaptation before rerunning.

The 66 human-reviewed question/reference pairs were used to score the stored November 26 responses with **Ragas 0.4.3**. All 264 case/mode pairs completed; retrieval metrics cover 66 cases per mode, and answer metrics exclude full abstentions. Scores are means from the same model used for generation, not human output ratings.

| Mode | Context precision | Context recall | Faithfulness | Factual correctness | Answer relevancy | Answered |
|---|---:|---:|---:|---:|---:|---:|
| Two-step | 61.4% | 78.8% | 85.9% | 19.2% | 76.2% | 59/66 |
| Agentic | 60.3% | 94.7% | 70.7% | 21.4% | 79.4% | 66/66 |
| Graph | 64.0% | 84.1% | 85.9% | 23.2% | 76.0% | 62/66 |
| Multi-agent | 57.8% | 78.0% | N/A | N/A | N/A | 0/66 |

Ragas and the custom judge below use different rubrics and should not be compared as equivalent scores. In a calibration example, Ragas scored a factually matching answer zero when it bundled the correct fact with extra details into one claim; the short reference did not contain every detail. Treat low factual-correctness scores as a signal for further review, not a validated error rate. Agentic evidence can aggregate multiple retrieval calls, so Ragas context precision is not based on one uniform top-five ranking. Graph answers are pending review, and the multi-agent workflow withheld every answer. See the [analysis](artifacts/evaluation/comparative-evaluation/analysis.md) and [per-case Ragas scores](artifacts/evaluation/comparative-evaluation/ragas-2026-11-26/scores.jsonl).

The November 26 stored responses were also evaluated against the 66 references Neeraj reviewed. A custom same-model AI judge (not Ragas) completed 264/264 judgments; answer scores below exclude full abstentions. Context precision is the unranked fraction of returned chunks judged relevant, averaged across 66 cases, and reference-claim recall measures the fraction of reference claims judged supported by returned context.

| Mode | Context precision | Reference-claim recall | Complete answers / answered | Faithfulness (answered) |
|---|---:|---:|---:|---:|
| Two-step | 36.7% | 81.4% | 50/59 | 96.2% |
| Agentic | 34.9% | 97.0% | 62/66 | 97.3% |
| Graph | 38.5% | 84.3% | 54/62 | 97.6% |
| Multi-agent | 35.5% | 79.5% | N/A (66 withheld) | N/A |

The agentic mode can return more chunks across multiple retrieval calls; graph answers are unapproved drafts. Multi-agent retrieval was evaluated on all 66 cases, but the workflow withheld every final answer because its default verifier did not certify them, so answer-quality metrics are not applicable. These scores are AI judgments, not human ratings of outputs. See the [full metric definitions and limitations](artifacts/evaluation/comparative-evaluation/report.md#human-reference-multi-metric-evaluation).

A follow-up comparison used **66 distinct questions** grounded in six PDFs, each with a source page and evidence excerpt. The questions were AI-authored and independently AI-reviewed; Neeraj subsequently reviewed all 66 questions and reference answers. Generated outputs have not been human-adjudicated, and some questions share passages. Both code versions completed all 264 mode-runs without recorded exceptions. The previous 53-case experiment below includes targeted missing-evidence challenges.

| Mode | Supporting page retrieved before → after (/66) | Judge-rated complete answers before → after (/66) | After: human-review routing |
|---|---:|---:|---:|
| Two-step | 58 → 58 | 50 → 51 | Not applicable |
| Agentic | 63 → 62 | 63 → 62 | Not applicable |
| Graph | 59 → 56 | 54 → 53 | 66/66; drafts pending review |
| Multi-agent | 58 → 54 | 53 → 0 | 66/66; answers withheld |

The supporting-page metric checks whether retrieval returned a chunk from the labeled PDF page; it does not prove a claim is supported. Every case names one relevant document and every mode returned it, so document recall is a weak measure here. The answer judge uses the same model family as the generator and is not a human or independently validated judge. It judged 59 of the 66 multi-agent abstentions inappropriate given the retrieved evidence. Results should not be generalized from this small, correlated corpus; latency was collected under heavy host contention.

The original checked dataset contains ten curated questions with reference answers and document-level relevance labels. Chunk-level labels are not populated because the current global sequential chunk IDs can change with corpus ordering. The RAGAS runner supports faithfulness, context precision, context recall, factual correctness and answer relevancy, subject to the limitations of its evaluator model and the underlying labels.

A controlled offline before/after probe exercised the production adapters and graphs with TF-IDF retrieval over the PDFs, a deterministic extractive answer, a scripted agent and the same 30-step graph recursion cap. It used **50 question variants derived from the ten topics**, plus a forced-empty retrieval case. These are correlated variants, not 50 independently authored or reviewed topics; this is a guardrail diagnostic, not a benchmark of LLM quality or a comparison of model intelligence.

| Observation | Before guardrail changes | After guardrail changes |
|---|---:|---:|
| Normal cases per mode returning at least one labeled source | 50/50 | 50/50 |
| Mean document-level source recall per mode | 0.952 | 0.952 |
| Normal single-graph cases marked verified | 50/50 | 0/50; 50/50 routed to review |
| Normal multi-agent cases marked verified | 50/50 | 0/50; 50/50 requested review |
| Forced-empty multi-agent case | Hit the 30-step recursion cap | Returned an abstention requiring review |

The same probe found incomplete or nonsensical extractive answers marked verified in the baseline despite a retrieved relevant source. A separate targeted case showed the lexical verifier accepting “The treatment did not reduce mortality” against evidence that the treatment reduced mortality. The changes remove the unsupported certification; they do not prove semantic correctness or improve generation quality. The controlled runs overlapped other work on the host, so their timings are not a latency comparison.

A matched real-model run used `gpt-5.6-sol` (`reasoning_effort=none`, temperature 0), `text-embedding-3-large`, top-k 5 and one retry. It ran 53 cases per mode before and after the guardrail changes: the same 50 correlated variants and three missing-evidence challenges. All 424 invocations returned without recorded exceptions. The baseline agentic mode was rerun with its tool default corrected to five; original rows were retained separately.

| Mode | Labeled cases with a source hit, before / after | Mean document recall, before / after | Service p50 seconds, before / after | After: judge complete / partial / incorrect |
|---|---:|---:|---:|---:|
| Two-step | 50/50 / 50/50 | .940 / .940 | 2.90 / 2.89 | 32 / 13 / 5 |
| Agentic | 50/50 / 50/50 | .992 / .984 | 4.13 / 4.66 | 38 / 12 / 0 |
| Graph | 50/50 / 50/50 | .936 / .920 | 3.59 / 7.90 | 35 / 10 / 5; drafts pending review |
| Multi-agent | 50/50 / 50/50 | .920 / .924 | 4.71 / 7.85 | 50 withheld; not graded as answers |

The answer scores are judgments from the same model family, not independent human ratings; a prompt change altered a citation calibration decision. The five incorrect graph and two-step cases are variants of one question where the answer listed bibliography entries instead of identifying corpus papers. All 12 missing-evidence mode-runs per version were judged appropriate abstentions. After the guardrail change, both graph modes requested review on all 53 cases; multi-agent withheld all 50 answerable variants, showing the availability cost of the conservative verifier. The graph outputs scored above are **unapproved drafts**.

Document hit and recall use incomplete document-level relevance labels, not claim support or chunk recall. The 50 variants represent only ten topics, so rates do not establish a general winner. Latencies are service times under shared concurrent load, not controlled performance benchmarks; the corrected agentic baseline ran separately. The callbacks recorded generation tokens but did not recognize the model's price, and embedding/indexing usage was not measured. Actual total cost therefore requires OpenAI billing reconciliation. Local raw results include retrieved corpus text.

To reproduce the current-version offline diagnostic without a provider call:

```bash
PHOENIX_ENABLED=false uv run python -m app.evaluation.offline_probe \
  --output /tmp/rag-offline-results.jsonl
```

For model-based evaluation, preview the existing runner first:

```bash
uv run python -m app.evaluation.run_manifest validate-dataset
uv run python -m app.evaluation.run_manifest \
  validate-manifest artifacts/evaluation/baseline/manifest.json
uv run python -m app.evaluation.run_ragas_eval \
  --modes two-step agentic graph multi-agent --limit 2 --repeat 1 \
  --output-dir evaluation/smoke --dry-run
```

Removing `--dry-run` calls OpenAI for indexing, generation and RAGAS evaluation and writes `manifest.json` and `results.jsonl`. Provider use incurs costs. Review the corpus and output location before running: the checked corpus includes `docs/neeraj_cv.pdf`, and document chunks, questions and outputs may be sent to the provider. See [baseline manifest notes](artifacts/evaluation/baseline/README.md) for provenance and retention details. The checked manifest freezes input provenance; it is not a quality result.

## At a glance

| Capability | Implementation | Boundary |
|---|---|---|
| Document ingestion | Load and split PDFs directly under `docs/`; embed and index chunks | The index is rebuilt in memory when a retriever is constructed |
| Retrieval | Dense retrieval with source, page, chunk and ranking metadata | Optional second embedding-similarity pass is disabled by default; it is not a dedicated reranker |
| Orchestration | Two-step, tool-using agent, single graph and multi-agent graph | The caller selects the mode; there is no automatic mode selector |
| Explainability | Evidence metadata, graph route history and optional Phoenix traces | A citation or route is not proof that a claim is supported |
| Guardrails | Bounded retries, no-evidence handling, explicit review routing | Lexical overlap cannot establish entailment; default graph answers require review |
| Evaluation | Shared four-mode RAGAS runner, reviewed source labels and offline probes | The original checked dataset has ten curated topics; the 66-case set covers six PDFs, and model-judge scores require validation |

## How it works

```mermaid
flowchart LR
    PDF[PDF corpus] --> LOAD[Load pages and split chunks]
    LOAD --> EMBED[OpenAI embeddings]
    EMBED --> INDEX[In-memory vector index]
    Q[Question and mode] --> SERVICE[RAGService]
    INDEX --> RETRIEVER[Attributed retriever]
    RETRIEVER --> MODES[Selected workflow]
    SERVICE --> MODES
    MODES --> OUTPUT[Answer, evidence, verification and route]
    MODES --> TRACE[Optional Phoenix / OpenTelemetry]
    EVAL[Evaluation cases] --> SERVICE
    OUTPUT --> EVAL
```

The same question can be submitted to four workflows:

| Mode | Execution | When it is useful |
|---|---|---|
| `two-step` | Retrieve a fixed top-k evidence set once, then generate an answer | A simple baseline for measuring the value and overhead of additional orchestration |
| `agentic` | Give a model a retrieval tool; it chooses whether and how to call it | Exploring targeted or repeated retrieval when a single query may be insufficient |
| `graph` | Classify, retrieve, generate, verify, retry and route to review using a typed LangGraph | Inspecting explicit state transitions, retry behavior and review decisions |
| `multi-agent` | Route among planner, retriever, explainer and verifier roles | Inspecting a decomposed workflow and its routing history |

Agentic behavior is not automatically better than fixed retrieval. It can add latency, model calls and failure paths. The comparison should be made on matched questions, sources, quality and operational cost rather than on the number of agents or tool calls.

### Architecture components

1. **Configuration and composition** — `app/config.py` validates settings and builds direct OpenAI chat and embedding clients. `app/bootstrap.py` composes the retriever, models, graph nodes and checkpointers.
2. **Ingestion and retrieval** — `app/rag/loaders.py`, `splitter.py`, `vectorstore.py` and `retriever.py` load pages, split text, create the in-memory vector index and return attributed evidence. Every PDF directly under `RAG_DOCS_DIR` is included.
3. **Application service and contracts** — `app/services/rag_service.py` dispatches requests through mode adapters. `app/contracts.py` defines versioned requests, responses, evidence, verification, metrics, route history and progress events. `app/ports/` defines narrow interfaces for retrieval, verification and checkpoint operations.
4. **Workflows** — `app/rag/` contains the two-step and tool-driven workflows; `app/graphs/` contains the single and multi-agent state machines. `app/rag/mode_adapters.py` translates their framework-specific outputs into the shared contract.
5. **Observability** — `app/observability.py` configures Phoenix/OpenTelemetry instrumentation. Retrieval spans and model/tool traces help inspect execution; they may contain document text and queries.
6. **Evaluation** — `app/evaluation/` holds the curated examples, input manifest, four-mode adapter, RAGAS metric bindings and controlled offline probe. The runner retains failures alongside successful rows.

See [architecture](docs/architecture.md) for implementation detail and target designs.

## Explainability and guardrails

Each canonical response can carry the answer, evidence chunks, source/page/chunk identifiers, retrieval and selection scores, verification status, confidence metadata, route history, runtime metrics and a next action. Available metadata differs by mode and is not invented when absent. In the agentic path, evidence is derived from retrieval-tool messages; graph routes expose the steps taken through the workflow.

These signals answer different questions:

- **Attribution:** which passages were returned and where did they come from?
- **Process:** which retrieval, generation, retry and routing steps occurred?
- **Support:** does each answer claim follow from the cited passage? This requires claim-level assessment; source presence alone does not answer it.
- **Decision:** was an answer verified, withheld, or sent for human review?

The current `calculate_faithfulness_stub` computes token overlap only. A contradictory claim can share many words with its evidence, so the stub cannot mark an answer semantically verified. The graph modes now fail closed when the verifier cannot establish support. Empty retrieval is bounded in the multi-agent workflow, and the single graph does not finalize an unapproved review draft. A rejected or malformed approval is not treated as approval.

The tradeoff is deliberate: **the default verifier cannot automatically certify graph answers**. The single-graph CLI can return `next_action=human_review`, but cannot collect and durably resume a reviewer decision. The response may expose an unapproved draft in its `answer` field; consumers must enforce the review status before treating it as approved. The multi-agent workflow withholds an unverified answer and requests review; it does not provide a durable review interface. Two-step and agentic modes do not inherit the graph verification gate. These are not substitutes for a validated semantic verifier, authorization controls, or human review.

## Getting started

### Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- An OpenAI API key with access to the selected chat and embedding models
- Local PDF files in `docs/`, or another directory selected by `RAG_DOCS_DIR`
- Optional: a Phoenix collector for tracing

```bash
git clone https://github.com/neeraj1909/explainable-agentic-rag.git
cd explainable-agentic-rag
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The default chat model is `gpt-5.6-sol` with `reasoning_effort=none`; the default embedding model is `text-embedding-3-large`. Both call OpenAI directly. The RAGAS judge uses the configured chat model and embedding model, with the same model-specific reasoning setting. Shell environment variables take precedence over `.env`; if a different key is already exported, use `env -u OPENAI_API_KEY` for a command that should use the project file. Never commit credentials.

For a run without a local trace collector, set `PHOENIX_ENABLED=false`. This disables exporting traces, not OpenAI calls.

```bash
# Fixed retrieval baseline
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode two-step --query "What are the main stages of SafeSpeech?" --k 5

# Agent-controlled retrieval
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode agentic --query "What are the main stages of SafeSpeech?" --json

# Graph modes and route / review information
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode graph --query "What are the main stages of SafeSpeech?" --json
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode multi-agent --query "What are the main stages of SafeSpeech?" --json

# Compare the two-step and agentic modes
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode compare --query "What are the main stages of SafeSpeech?"
```

The graph modes also accept `--max-retries`, `--thread-id` and `--stream`. `--json` returns canonical response data; streamed progress events go to stderr. A separate `python -m app.main` entry point searches arXiv rather than the local PDF corpus.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Shared API key for chat and embeddings |
| `OPENAI_CHAT_MODEL` | `gpt-5.6-sol` | Chat model used by workflows and evaluator; this default uses `reasoning_effort=none` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model used to build and query the index |
| `OPENAI_CHAT_STREAMING`, `OPENAI_CHAT_TIMEOUT_SECONDS` | `true`, `30` | Chat client behavior |
| `OPENAI_EMBEDDING_TIMEOUT_SECONDS` | `30` | Embedding client timeout |
| `RAG_DOCS_DIR` | `docs` | Directory containing the PDF corpus |
| `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K` | `800`, `120`, `5` | Chunking and retrieval settings |
| `RAG_USE_RERANKER` | `false` | Enable a second embedding-similarity pass; the default `RAG_RERANKER_EMBEDDING_MODEL` is `text-embedding-3-large` |
| `PHOENIX_ENABLED`, `PHOENIX_COLLECTOR_ENDPOINT` | `true`, `http://localhost:6006/v1/traces` | Trace exporter configuration |

See [.env.example](.env.example) for all supported settings, including the second-pass embedding model. That optional pass adds embedding requests and uses the same default model as initial retrieval, so it may not change ranking. It is not a dedicated reranker. `RAG_INDEX_DIR` is reserved for a future persistent index; the current implementation does not persist the vector index.

## Project structure

```text
app/
├── bootstrap.py, config.py       # dependency composition and settings
├── contracts.py, services/, ports/ # canonical API and boundaries
├── rag/                          # ingestion, retrieval, workflows and adapters
├── graphs/                       # single and multi-agent LangGraph workflows
├── tools/                        # retrieval, attribution and verification tools
├── evaluation/                   # dataset, manifests, probes and RAGAS runner
├── observability.py              # Phoenix / OpenTelemetry integration
└── main.py                       # separate arXiv research assistant
docs/                             # architecture, troubleshooting and PDF corpus
artifacts/evaluation/baseline/    # checked input-provenance manifest
tests/                            # configuration, contract, workflow and evaluation tests
```

## Development and verification

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

For troubleshooting, see [docs/troubleshooting.md](docs/troubleshooting.md). The repository currently has no HTTP API, production deployment package, persistent vector index or concurrent production checkpoint store. Traces and raw evaluation artifacts can contain retrieved corpus text.

## License

[MIT](LICENSE).
