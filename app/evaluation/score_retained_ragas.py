"""Score retained comparative RAG responses with the project's Ragas metrics.

Scores each successful case/mode pair once. Ragas judges retrieved contexts for
all modes, but answer metrics are omitted for full abstentions identified by
the recorded independent scoring pass. JSONL records are append-only and
successful entries are skipped on resumption.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

from app.config import get_settings
from app.evaluation.metrics import EvaluationSample, build_ragas_metric_suite

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/evaluation/comparative-evaluation"
SOURCE = BASE / "raw/run-2026-11-26/results.jsonl"
LABELS = BASE / "raw/metric-eval-2026-11-26/judgments.jsonl"
REFERENCES = BASE / "human-review-cases-v3.csv"
OUTPUT = BASE / "ragas-2026-11-26"
ANSWER_METRICS = frozenset({"faithfulness", "factual_correctness", "answer_relevancy"})


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_samples() -> list[tuple[dict, EvaluationSample, bool]]:
    with REFERENCES.open(newline="", encoding="utf-8") as f:
        refs = {r["id"]: r for r in csv.DictReader(f)}
    if len(refs) != 66 or not all(
        r["human_verdict"] == "accepted" for r in refs.values()
    ):
        raise ValueError("expected 66 accepted reference cases")
    labels = {
        (r["case_id"], r["mode"]): r["judgment"]["response_type"]
        for r in read_jsonl(LABELS)
        if r["status"] == "success"
    }
    rows = read_jsonl(SOURCE)
    if len(rows) != 264 or len(labels) != 264:
        raise ValueError(
            "expected 264 results and 264 successful response classifications"
        )
    samples = []
    for r in rows:
        c, out = r["case"], r["response"]
        if (
            r["status"] != "success"
            or c["question"] != refs[c["id"]]["question"]
            or c["reference"] != refs[c["id"]]["reference"]
        ):
            raise ValueError("result does not match human-reviewed reference")
        abstained = labels[(c["id"], r["mode"])] == "abstention"
        sample = EvaluationSample(
            user_input=c["question"],
            response=out.get("answer") or "",
            retrieved_contexts=[e.get("content") or "" for e in out["evidence"]],
            reference=refs[c["id"]]["reference"],
        )
        samples.append((r, sample, abstained))
    if len({(r["case"]["id"], r["mode"]) for r, _, _ in samples}) != 264:
        raise ValueError("duplicate case/mode results")
    return samples


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def run(limit: int | None, workers: int) -> None:
    samples = load_samples()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dest = OUTPUT / "scores.jsonl"
    done = (
        {
            (r["case_id"], r["mode"])
            for r in read_jsonl(dest)
            if r["status"] == "success"
        }
        if dest.exists()
        else set()
    )
    todo = [
        (r, s, a) for r, s, a in samples if (r["case"]["id"], r["mode"]) not in done
    ]
    if limit is not None:
        todo = todo[:limit]
    settings = get_settings()
    suite = build_ragas_metric_suite(settings=settings)
    provenance = {
        "ragas_version": version("ragas"),
        "judge_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "results_sha256": sha256(SOURCE),
        "human_reference_sha256": sha256(REFERENCES),
        "abstention_labels_sha256": sha256(LABELS),
        "expected_case_mode_pairs": 264,
        "note": "Abstentions are classified by the preceding custom judge; agentic context order can span retrieval calls.",
    }
    provenance_path = OUTPUT / "provenance.json"
    if dest.exists():
        if (
            not provenance_path.exists()
            or json.loads(provenance_path.read_text(encoding="utf-8")) != provenance
        ):
            raise ValueError(
                "existing scores provenance differs; use a new output directory"
            )
    else:
        provenance_path.write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
    semaphore = asyncio.Semaphore(workers)
    lock = asyncio.Lock()

    async def one(row: dict, sample: EvaluationSample, abstained: bool) -> None:
        async with semaphore:
            record = {
                "case_id": row["case"]["id"],
                "mode": row["mode"],
                "abstained": abstained,
                "metrics": {},
                "errors": {},
            }
            for binding in suite.bindings:
                if abstained and binding.name in ANSWER_METRICS:
                    record["metrics"][binding.name] = None
                    continue
                inputs = {field: getattr(sample, field) for field in binding.fields}
                for attempt in range(3):
                    try:
                        result = await binding.metric.ascore(**inputs)
                        value = float(result.value)
                        if not math.isfinite(value) or not 0 <= value <= 1:
                            raise ValueError("non-finite or out-of-range Ragas score")
                        record["metrics"][binding.name] = value
                        break
                    except Exception as exc:
                        if attempt == 2:
                            record["errors"][binding.name] = type(exc).__name__
                        else:
                            await asyncio.sleep(1 + attempt)
            record["status"] = "partial" if record["errors"] else "success"
            async with lock:
                with dest.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    json.dumps(
                        {
                            "case_id": record["case_id"],
                            "mode": record["mode"],
                            "status": record["status"],
                            "errors": record["errors"],
                        }
                    ),
                    flush=True,
                )

    await asyncio.gather(*(one(*item) for item in todo))


def summarize() -> dict:
    """Aggregate successful per-case scores with explicit denominators."""
    records = read_jsonl(OUTPUT / "scores.jsonl")
    successful = {
        (r["case_id"], r["mode"]): r for r in records if r["status"] == "success"
    }
    summary = {
        "successful_pairs": len(successful),
        "attempt_records": len(records),
        "modes": {},
    }
    for mode in ("two-step", "agentic", "graph", "orchestrated-graph"):
        group = [r for (_, m), r in successful.items() if m == mode]
        metrics = {}
        for name in (
            "context_precision",
            "context_recall",
            "faithfulness",
            "factual_correctness",
            "answer_relevancy",
        ):
            vals = [
                r["metrics"][name] for r in group if r["metrics"].get(name) is not None
            ]
            metrics[name] = {
                "mean": sum(vals) / len(vals) if vals else None,
                "n": len(vals),
            }
        summary["modes"][mode] = {
            "cases": len(group),
            "abstentions": sum(r["abstained"] for r in group),
            "metrics": metrics,
        }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    asyncio.run(run(args.limit, args.workers))
    if (OUTPUT / "scores.jsonl").exists():
        summarize()


if __name__ == "__main__":
    main()
