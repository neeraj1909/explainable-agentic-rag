# Explainable Agentic RAG

Explainable Agentic RAG is a document-grounded question-answering system for exploring how retrieved evidence, workflow decisions, and review status affect the reliability of generated answers. It compares four retrieval-augmented generation (RAG) workflows over a shared PDF corpus, with source attribution, verification signals, and evaluation built into a common response contract.

Teams working with research and other document collections need more than a fluent answer: they need to find the supporting passage, understand how the answer was produced, and identify claims that need review. This project makes those signals visible while comparing a fixed retrieval baseline with agentic and graph-based workflows.

## Evaluation

The evaluation uses **66 questions and reference answers** grounded in six research PDFs. The cases were AI-authored and AI-reviewed, then reviewed by Neeraj. Retrieval and answer quality were assessed with **Ragas 0.4.3** and a separate custom OpenAI judge. The table shows Ragas averages:

| Workflow | Context precision | Context recall | Faithfulness | Factual correctness | Answer relevancy | Answers scored |
|---|---:|---:|---:|---:|---:|---:|
| Orchestrated graph | 66.1% | 84.8% | 81.7% | 16.6% | 77.5% | 57/66 |

**Context precision** measures how well the retrieved chunks are ranked for usefulness; **context recall** measures how much of the reference answer is supported by the retrieved context. **Faithfulness** measures whether answer claims are supported by that context. Factual correctness compares an answer with the reference, while answer relevancy measures whether it addresses the question.

The table reports the latest run under the current release policy; other workflows were evaluated separately and are not shown as a controlled head-to-head comparison. The workflow marked 58 responses verified and withheld eight; the automated judge classified nine responses as abstentions, including one marked verified. Full abstentions are excluded from answer metrics. In a checked case, Ragas factual correctness scored an answer containing the correct reference fact as zero because it grouped that fact with additional details; these scores need calibration before being interpreted as an accuracy rate. The dataset is small and correlated, and the judge uses the same model family as the generator. Generated answers and citations were assessed automatically, not independently human-rated.

The [evaluation analysis](artifacts/evaluation/comparative-evaluation/analysis.md) explains dataset creation, metrics, results, failure cases, costs, and limitations. It also records the custom-judge results and links to the underlying data.

## How it works

```mermaid
flowchart LR
    PDF[PDF documents] --> CHUNK[Load and split pages]
    CHUNK --> INDEX[Embed and index chunks]
    Q[Question and workflow] --> SERVICE[RAG service]
    INDEX --> RETRIEVE[Attributed retrieval]
    RETRIEVE --> FLOW[Selected workflow]
    SERVICE --> FLOW
    FLOW --> RESPONSE[Answer or draft, evidence, status, route]
    RESPONSE --> EVAL[Evaluation]
```

1. **Ingestion and indexing** load PDFs from `docs/`, split pages into chunks, and build an in-memory vector index using OpenAI embeddings.
2. **Retrieval** selects relevant chunks and attaches source, page, chunk identifier, and ranking information where available.
3. **Workflow execution** generates an answer using the selected retrieval strategy and records the workflow's decisions.
4. **Response and evaluation** expose evidence, verification status, route history, and metrics through a shared contract. Ragas and the custom judge assess retrieval and answer quality against reviewed references.

| Workflow | Behavior |
|---|---|
| `two-step` | Retrieves evidence once and generates an answer from it. |
| `agentic` | Lets a model use a retrieval tool, potentially making multiple searches. |
| `graph` | Runs retrieval, generation, verification, retries, and review routing as a stateful workflow. |
| `orchestrated-graph` | Uses a rule-based orchestrator to route among retrieval, generation, and verification roles in a shared graph. |

The orchestrated graph uses role-specific nodes and shared state. Its orchestrator follows fixed Python rules; the roles are not independent autonomous agents or separate services. Historical evaluation files use the current workflow name while preserving run dates and measured results; the evaluations were not rerun for the rename.

## Explainability and guardrails

Responses can include source and page references, evidence chunks, retrieval scores, route history, verification details, and a next action. These help a reader inspect the evidence and workflow; a citation or trace alone does not prove that a claim is supported.

The orchestrated graph verifier uses a model to assess claims against retrieved evidence. A supported answer is released with `verified=true`; missing evidence, invalid chunk identifiers, contradictions, and assessment failures lead to an abstention with `verified=false`. No human approval is required for this workflow. The model's assessment can be wrong, so verification is a signal rather than a guarantee of truth. The single-graph workflow can expose a draft while review is pending, so consumers must respect its `next_action`. Two-step and agentic workflows do not use that graph review gate.

## Getting started

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), an OpenAI API key, and PDF documents in `docs/` or the directory configured by `RAG_DOCS_DIR`.

```bash
git clone https://github.com/neeraj1909/explainable-agentic-rag.git
cd explainable-agentic-rag
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The default chat model is `gpt-5.6-sol`, the embedding model is `text-embedding-3-large`, and the default retrieval size is five chunks. Both models use the OpenAI API directly. See [.env.example](.env.example) for configuration, including optional Phoenix tracing. Set `PHOENIX_ENABLED=false` when no trace collector is running.

```bash
# Fixed retrieval baseline
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode two-step --query "What are the main stages of SafeSpeech?" --k 5

# Agent-controlled retrieval
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode agentic --query "What are the main stages of SafeSpeech?" --json

# Stateful graph workflows
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode graph --query "What are the main stages of SafeSpeech?" --json
PHOENIX_ENABLED=false uv run python -m app.rag.cli \
  --mode orchestrated-graph --query "What are the main stages of SafeSpeech?" --json
```

Model and embedding calls use the configured OpenAI account. The indexed PDFs and retrieved passages can be sent to the provider as part of those calls.

## Reproducing evaluations

The [reviewed cases](artifacts/evaluation/comparative-evaluation/human-review-cases-v3.csv), [evaluation analysis](artifacts/evaluation/comparative-evaluation/analysis.md), per-case outputs, and scoring provenance are in `artifacts/evaluation/comparative-evaluation/`. To run a provider-free guardrail diagnostic:

```bash
PHOENIX_ENABLED=false uv run python -m app.evaluation.offline_probe \
  --output /tmp/rag-offline-results.jsonl
```

The orchestrated graph evaluator can collect responses, apply the custom judge, and score them with Ragas. Use a new output directory for each configuration; these commands call OpenAI and may incur charges.

```bash
uv run python -m app.evaluation.evaluate_orchestrated_graph_drafts collect --output-dir evaluation/orchestrated-graph
uv run python -m app.evaluation.evaluate_orchestrated_graph_drafts custom --output-dir evaluation/orchestrated-graph
uv run python -m app.evaluation.evaluate_orchestrated_graph_drafts ragas --output-dir evaluation/orchestrated-graph
```

## Project structure

```text
app/
├── bootstrap.py, config.py        # dependency composition and settings
├── contracts.py, services/, ports/ # shared request/response and interfaces
├── rag/                           # PDF loading, retrieval, workflows, adapters
├── graphs/                        # single-graph and orchestrated workflows
├── tools/                         # retrieval, attribution, semantic verification
├── evaluation/                    # datasets, runners, metrics, offline probes
├── observability.py               # Phoenix / OpenTelemetry tracing
└── main.py                        # separate arXiv research assistant
docs/                              # PDF corpus and architecture documentation
artifacts/evaluation/              # evaluation datasets, analysis, and results
tests/                             # contracts, workflows, and evaluation tests
```

## Development

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

See [architecture](docs/architecture.md) and [troubleshooting](docs/troubleshooting.md) for implementation details. The project is licensed under the [MIT License](LICENSE).
