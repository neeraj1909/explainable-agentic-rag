"""Collect and score orchestrated graph answers and explicitly unverified drafts.

Use a fresh output directory for a new run. Collection and both scoring stages
are resumable and retain failed attempts. Nothing in this module approves a
response; answer_source records whether the evaluated text was released or a
pending-review draft.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import time
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from langchain_community.callbacks.manager import get_openai_callback
from openai import AsyncOpenAI

from app.config import OPENAI_BASE_URL, chat_model_options, get_llm_client, get_settings
from app.evaluation.metrics import EvaluationSample, build_ragas_metric_suite

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/evaluation/comparative-evaluation"
DATASET = BASE / "cases-v3-distinct.jsonl"
REFERENCES = BASE / "human-review-cases-v3.csv"
PROMPT = BASE / "raw/metric-eval-2026-11-26/prompt.txt"
ANSWER_METRICS = frozenset({"faithfulness", "factual_correctness", "answer_relevancy"})


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(paths: list[Path]) -> str:
    """Fingerprint both filenames and bytes used to build the run."""
    checksum = hashlib.sha256()
    for path in sorted(paths):
        checksum.update(str(path.relative_to(ROOT)).encode())
        checksum.update(path.read_bytes())
    return checksum.hexdigest()


def prepare_output(directory: Path, stage: str, metadata: dict) -> None:
    """Forbid mixing records from different inputs or settings on resume."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stage}-provenance.json"
    output = directory / f"{stage}.jsonl"
    if output.exists() and (
        not path.exists() or json.loads(path.read_text()) != metadata
    ):
        raise ValueError(f"{stage} provenance differs; use a fresh output directory")
    if not output.exists():
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_cases() -> list[dict]:
    cases = read_rows(DATASET)
    with REFERENCES.open(newline="", encoding="utf-8") as file:
        refs = {r["id"]: r for r in csv.DictReader(file)}
    if len(cases) != 66 or len(refs) != 66 or len({c["id"] for c in cases}) != 66:
        raise ValueError("expected 66 unique cases and reviewed references")
    for case in cases:
        ref = refs[case["id"]]
        if (
            ref["human_verdict"] != "accepted"
            or case["question"] != ref["question"]
            or case["reference"] != ref["reference"]
        ):
            raise ValueError("case does not match an accepted reference")
    return cases


def select_answer(response: dict) -> tuple[str, str]:
    """Return answer text with explicit authority label; never score withheld notice."""
    verification = response.get("verification") or {}
    if (
        verification.get("verified") is True
        and response.get("next_action") == "no_follow_up_needed"
    ):
        answer = response.get("answer") or ""
        if answer.strip():
            return answer, "released_answer"
    draft = response.get("draft_answer")
    if isinstance(draft, str) and draft.strip():
        return draft, "unverified_draft"
    return "", "withheld"


def run_collection(directory: Path, limit: int | None = None) -> None:
    from app.bootstrap import build_default_rag_service
    from app.contracts import RAGMode, RAGRequest

    cases = load_cases()
    settings = get_settings()
    meta = {
        "dataset_sha256": digest(DATASET),
        "reference_sha256": digest(REFERENCES),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "temperature": 0,
        "streaming": False,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "fetch_k_multiplier": settings.fetch_k_multiplier,
        "chat_timeout_seconds": float(settings.chat_timeout_seconds),
        "embedding_timeout_seconds": float(settings.embedding_timeout_seconds),
        "top_k": 5,
        "max_retries": 1,
        "reranker": settings.use_reranker,
        "mode": "orchestrated-graph",
        "expected_cases": len(cases),
        "application_sha256": tree_digest(list((ROOT / "app").rglob("*.py"))),
        "corpus_sha256": tree_digest(list((ROOT / settings.docs_dir).glob("*.pdf"))),
    }
    if settings.use_reranker:
        raise ValueError("matched run requires RAG_USE_RERANKER=false")
    prepare_output(directory, "responses", meta)
    path = directory / "responses.jsonl"
    done = {r["case"]["id"] for r in read_rows(path) if r["status"] == "success"}
    remaining = [c for c in cases if c["id"] not in done]
    if limit is not None:
        remaining = remaining[:limit]
    if not remaining:
        return
    llm = get_llm_client(settings=settings, streaming=False, temperature=0)
    service = build_default_rag_service(
        modes=(RAGMode.orchestrated_graph,),
        top_k=5,
        checkpoint_file=directory / "checkpoints.db",
        llm=llm,
    )
    for case in remaining:
        start = time.perf_counter()
        row = {"case": case, "mode": "orchestrated-graph"}
        try:
            with get_openai_callback() as cb:
                result = service.answer(
                    RAGRequest(
                        query=case["question"],
                        mode=RAGMode.orchestrated_graph,
                        top_k=5,
                        max_retries=1,
                        thread_id=f"draft-eval-{case['id']}-{uuid4()}",
                    )
                )
                usage = {
                    "prompt_tokens": cb.prompt_tokens,
                    "completion_tokens": cb.completion_tokens,
                    "total_tokens": cb.total_tokens,
                    "callback_cost_usd": cb.total_cost,
                }
            response = result.model_dump(mode="json")
            _, source = select_answer(response)
            row.update(
                status="success", response=response, usage=usage, answer_source=source
            )
        except Exception as exc:
            row.update(status="failed", error_type=type(exc).__name__)
        row["wall_ms"] = round((time.perf_counter() - start) * 1000, 2)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"case_id": case["id"], "status": row["status"]}), flush=True)


def valid_judgment(j: dict, n: int) -> bool:
    keys = {
        "chunk_relevance",
        "reference_claims",
        "response_type",
        "correctness",
        "answer_relevance",
        "answer_claims",
        "citations",
        "reason",
    }
    if not isinstance(j, dict) or set(j) != keys:
        return False
    if (
        not isinstance(j["chunk_relevance"], list)
        or len(j["chunk_relevance"]) != n
        or any(type(x) is not bool for x in j["chunk_relevance"])
    ):
        return False
    for field in ("reference_claims", "answer_claims"):
        if not isinstance(j[field], list) or any(
            not isinstance(x, dict)
            or set(x) != {"claim", "supported"}
            or not isinstance(x["claim"], str)
            or type(x["supported"]) is not bool
            for x in j[field]
        ):
            return False
    if not j["reference_claims"] or not isinstance(j["reason"], str):
        return False
    allowed = {
        "response_type": {"answer", "partial_abstention", "abstention"},
        "correctness": {"complete", "partial", "incorrect", "not_applicable"},
        "answer_relevance": {
            "relevant",
            "partly_relevant",
            "irrelevant",
            "not_applicable",
        },
        "citations": {"valid", "mixed", "invalid", "none", "not_applicable"},
    }
    if any(j[k] not in choices for k, choices in allowed.items()):
        return False
    fields = ("correctness", "answer_relevance", "citations")
    if j["response_type"] == "abstention":
        return all(j[k] == "not_applicable" for k in fields) and not j["answer_claims"]
    return all(j[k] != "not_applicable" for k in fields)


async def score(
    directory: Path, stage: str, workers: int, limit: int | None = None
) -> None:
    if stage not in {"custom", "ragas"}:
        raise ValueError("unknown score stage")
    cases = {case["id"]: case for case in load_cases()}
    source = directory / "responses.jsonl"
    records = read_rows(source)
    rows = {}
    for row in records:
        if row["status"] != "success":
            continue
        case = row["case"]
        case_id = case["id"]
        if (
            case_id not in cases
            or case != cases[case_id]
            or row["mode"] != "orchestrated-graph"
            or case_id in rows
        ):
            raise ValueError("invalid or duplicate collected result")
        rows[case_id] = row
    settings = get_settings()
    metadata = {
        "responses_sha256": digest(source),
        "references_sha256": digest(REFERENCES),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "expected_cases": 66,
        "stage": stage,
    }
    if stage == "custom":
        metadata["prompt_sha256"] = digest(PROMPT)
    else:
        metadata["ragas_version"] = version("ragas")
        metadata["custom_labels_sha256"] = digest(directory / "custom.jsonl")
    prepare_output(directory, stage, metadata)
    dest = directory / f"{stage}.jsonl"
    done = {r["case_id"] for r in read_rows(dest) if r["status"] == "success"}
    labels = (
        {
            r["case_id"]: r
            for r in read_rows(directory / "custom.jsonl")
            if r["status"] == "success"
        }
        if stage == "ragas"
        else {}
    )
    if stage == "ragas" and not set(rows).issubset(labels):
        raise ValueError("custom judgments required for all successful cases")
    todo = [r for key, r in rows.items() if key not in done]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return
    suite = build_ragas_metric_suite(settings=settings) if stage == "ragas" else None
    settings.require_chat_credentials()
    client = (
        AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=OPENAI_BASE_URL,
            timeout=90,
        )
        if stage == "custom"
        else None
    )
    semaphore = asyncio.Semaphore(workers)
    lock = asyncio.Lock()

    async def one(row: dict) -> None:
        async with semaphore:
            case, response = row["case"], row["response"]
            answer, answer_source = select_answer(response)
            evidence = response.get("evidence", [])
            record = {
                "case_id": case["id"],
                "mode": row["mode"],
                "answer_source": answer_source,
            }
            if stage == "custom":
                payload = {
                    "question": case["question"],
                    "reference": case["reference"],
                    "answer": answer,
                    "evidence": [
                        {k: e.get(k) for k in ("source", "page", "chunk_id", "content")}
                        for e in evidence
                    ],
                }
                for attempt in range(3):
                    try:
                        result = await client.chat.completions.create(
                            model=settings.chat_model,
                            temperature=0,
                            **chat_model_options(settings.chat_model),
                            response_format={"type": "json_object"},
                            max_completion_tokens=2200,
                            messages=[
                                {"role": "system", "content": PROMPT.read_text()},
                                {
                                    "role": "user",
                                    "content": json.dumps(payload, ensure_ascii=False),
                                },
                            ],
                        )
                        j = json.loads(result.choices[0].message.content)
                        if not valid_judgment(j, len(evidence)):
                            raise ValueError("invalid judge schema")
                        if not answer and j["response_type"] != "abstention":
                            raise ValueError("empty answer must be abstention")
                        record.update(
                            status="success",
                            judgment=j,
                            usage=result.usage.model_dump() if result.usage else None,
                            attempts=attempt + 1,
                        )
                        break
                    except Exception as exc:
                        if attempt == 2:
                            record.update(
                                status="failed",
                                error_type=type(exc).__name__,
                                attempts=3,
                            )
            else:
                sample = EvaluationSample(
                    user_input=case["question"],
                    response=answer,
                    retrieved_contexts=[e.get("content") or "" for e in evidence],
                    reference=case["reference"],
                )
                abstained = (
                    labels[case["id"]]["judgment"]["response_type"] == "abstention"
                )
                record.update(abstained=abstained, metrics={}, errors={})
                for binding in suite.bindings:
                    if abstained and binding.name in ANSWER_METRICS:
                        record["metrics"][binding.name] = None
                        continue
                    for attempt in range(3):
                        try:
                            result = await binding.metric.ascore(
                                **{k: getattr(sample, k) for k in binding.fields}
                            )
                            value = float(result.value)
                            if not math.isfinite(value) or not 0 <= value <= 1:
                                raise ValueError("invalid score")
                            record["metrics"][binding.name] = value
                            break
                        except Exception as exc:
                            if attempt == 2:
                                record["errors"][binding.name] = type(exc).__name__
                record["status"] = "partial" if record["errors"] else "success"
            async with lock:
                with dest.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    json.dumps(
                        {
                            "stage": stage,
                            "case_id": case["id"],
                            "status": record["status"],
                        }
                    ),
                    flush=True,
                )

    await asyncio.gather(*(one(row) for row in todo))
    if client is not None:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "custom", "ragas"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if args.stage == "collect":
        run_collection(args.output_dir, args.limit)
    else:
        asyncio.run(score(args.output_dir, args.stage, args.workers, args.limit))


if __name__ == "__main__":
    main()
