# Orchestrated graph automated release and evaluation

## Plan Operator Contract (“Do next steps”)

Reopen this plan first. Resume at the earliest incomplete implementation checkbox; if uncertain, use **What else remains?**. After each work chunk, update the snapshot, checkboxes, blockers, and remaining work. If all items are complete, run the available end-to-end validation and record its evidence; redeploy only when a deployment target exists. If blocked, record the blocker and continue with any independent unblocked work.

## Status Snapshot (2026-11-29)

- Scope complete: supported orchestrated graph answers are automatically released; unsupported or unassessable answers are withheld. Human approval is not required for every answer.
- Fresh live evaluation completed all 66 calls: 58 answers released and eight withheld. Custom automated judging and Ragas scored all 66 cases. AI judgments are not human ratings.
- The full project suite passed: `uv run pytest -q` — 145 passed. Documentation and evaluation analysis were updated.
- No deployment target is defined for this repository. The real-model evaluation exercised the available workflow boundary. Ongoing research limitations include dataset size, AI-judge reliability, and verifier calibration.

## Status Snapshot (2026-11-28)

- Work started from repository commit `53f7ab2`; the existing 66 reviewed references and prior automated draft judgments were retained.
- Automatic release implementation completed with 34 focused tests passed. Fresh evaluation used the configured `.env` key and a process-local proxy workaround; machine memory pressure was monitored.

## Goal / Why / Success Metrics

- Release a orchestrated graph answer automatically only when semantic verification and evidence satisfy the release policy; otherwise return an explicit abstention or uncertainty outcome. Do not require human approval for each answer.
- Evaluate generated answers and citations automatically against the existing 66 reviewed references, preserving provenance and reporting AI judgments as AI judgments.
- Verify supported, contradiction, insufficient evidence, malformed/provider failure, and empty retrieval paths through appropriate tests and a real end-to-end run where available.

## Current State

- `app/graphs/orchestrated_graph.py` orchestrates the workflow; `app/rag/mode_adapters.py` maps its state to the response contract.
- `app/tools/semantic_verification.py` implements model-assisted claim verification. Existing evaluation is in `app/evaluation/evaluate_orchestrated_graph_drafts.py` and `artifacts/evaluation/comparative-evaluation/analysis.md`.
- The preceding orchestrated graph run retained 66 drafts and withheld final answers. Its custom and Ragas scores are automated judgments, not human assessment of outputs.
- Risk: a model verifier can misclassify evidence; its result cannot establish truth. Fail closed on missing or invalid evidence and model errors.

## Implementation Blueprint

### Phase 0 — Recon / alignment

- [x] Identify workflow, verifier, evaluation records, and current release limitation.

### Phase 1 — Core implementation

- [x] Update `app/graphs/orchestrated_graph.py` and response mapping as needed to release supported answers automatically and explicitly abstain on unsupported or unassessable answers; preserve evidence and verification status.
- [x] Add focused tests for the release policy and failure paths; 34 focused tests passed.

### Phase 2 — Evaluation and documentation

- [x] Run or adapt `app/evaluation/evaluate_orchestrated_graph_drafts.py` against the same 66 references; retain per-case responses, automated answer and citation judgments, metrics, settings, and provenance. Record errors and coverage accurately.
- [x] Update `README.md` and `artifacts/evaluation/comparative-evaluation/analysis.md` with current behavior and measured outcomes; clearly distinguish historical drafts, new releases, and automated versus human review.

### Phase 3 — Validation and handoff

- [x] Run focused tests, full project tests, and end-to-end workflow validation where credentials and service access allow. Record commands and outcomes.
- [x] Update status, blockers, and remaining work; report meaningful measurement limits.

## Context & Anti-Patterns

- Reuse the current response contract, semantic verifier, and evaluation harness; do not equate lexical overlap with entailment or treat an AI judge as human review.
- Preserve reviewed-reference and raw-output provenance; do not compare separately run experiments as causal proof of improvement.
- Do not expose credentials or overwrite previous experiment artifacts.

## Validation Loop

1. Syntax/imports and focused tests for changed modules.
2. `uv run pytest -q` for the project test suite.
3. Exercise supported and failure paths at the workflow boundary with controlled responses.
4. Run the available real-model 66-case collection and automated scoring. This repository does not define a Docker deployment target; record any unavailable external boundary rather than claiming a deployment.

## Open Questions & Risks

- Model availability, credentials, provider errors, and output coverage require runtime verification.
- Model-generated verifier and judge labels can be wrong or correlated; report those limits and release counts alongside answer scores.

## Plan Watchers

- **Status cadence:** update the snapshot after each phase or a new blocker; synchronize checkboxes and remaining work.
- **Current blockers:** none for this scope. There is no deployment target in this repository.

## What else remains?

- [x] Implement and run focused tests for the automatic release policy.
- [x] Evaluate generated answers and citations and retain reproducible results.
- [x] Update documentation, run validation, and record outcomes.

No implementation or user review remains for this scope. Dataset size, verifier calibration, and AI-judge reliability remain research limitations.
