# Rename the orchestrated graph workflow

## Plan Operator Contract (“Do next steps”)

Reopen this plan first. Resume with the earliest incomplete checkbox in the implementation blueprint; if uncertain, consult **What else remains?**. After each work chunk, update the snapshot, blockers, checklist, and remaining work. Record a blocker before moving to any independent unblocked item. Once all items are complete, run the full available validation loop and deploy only if an applicable deployment target exists; record evidence in the snapshot.

## Status Snapshot (2026-11-29)

- Scope complete: active code, CLI, evaluation artifacts, and documentation use the orchestrated graph name. The prior mode name was removed; existing callers must migrate.
- Validation: `uv run pytest -q` passed 147 tests; the focused suite passed 81. Historical migration checked numeric values and provenance hashes; the migration manifest records the changes.
- The README and evaluation analysis were updated. No provider evaluation was rerun; this was a terminology migration, not a new performance experiment.
- There is no repository deployment target for this change.

- Work starts from commit `10ae59a`. The workflow uses role-specific graph nodes coordinated by rule-based routing, not independently deployed agents.
- The user changed scope: remove the legacy the previous mode name alias and rename active code and interfaces completely. This is a breaking change for existing callers. The user approved rewriting historical evaluation records; migrate mode identifiers and paths while preserving numeric results, retaining traceability, and recalculating provenance as needed, and recording the migration in a manifest.

## Goal / Why / Success Metrics

- Prefer **orchestrated graph** in product-facing descriptions, CLI, and results so readers understand the architecture.
- Use `orchestrated-graph` throughout active code and interfaces; remove the the previous mode name alias and explain the breaking change for existing callers.
- Migrate historical evaluation data and identifiers with updated hashes, provenance, and a migration manifest; independently verify numeric results and coverage remain unchanged.
- Validate the new mode and rejection of the removed alias at the service/CLI boundary, run focused and full tests, and check the final diff.

## Current State

- `app/contracts.py` defines the mode enum; `app/bootstrap.py` wires graph dependencies; `app/rag/mode_adapters.py` maps results; `app/rag/cli.py` exposes CLI choices.
- `app/evaluation/systems.py` and `app/evaluation/cli.py` select comparison modes. `app/evaluation/evaluate_orchestrated_graph_drafts.py` consumes historical records and provenance.
- `README.md`, `docs/architecture.md`, `docs/troubleshooting.md`, and `artifacts/evaluation/comparative-evaluation/{analysis,report}.md` describe the workflow and results.
- Risk: removal of the legacy mode intentionally breaks old callers. Historical records refer to the previous mode name; migration must update affected provenance and verify numeric integrity.

## Implementation Blueprint

### Phase 0 — Recon / alignment

- [x] Identify user-visible names, wiring, historical records, and compatibility constraints.

### Phase 1 — Code and migration

- [x] Rename the active public contract, CLI, bootstrap, evaluation selectors, module names, and identifiers to `orchestrated-graph`; remove the legacy alias.
- [x] Verify invocation, streaming, response serialization, error handling, and rejection of the removed mode name; identify any necessary migration steps for existing callers.
- [x] Add focused provider-free tests for the new name and removed alias.

### Phase 2 — Documentation and results

- [x] Update README, architecture, troubleshooting, and narrative evaluation results to use the clearer name and explain the breaking change and historical label.
- [x] Migrate historical evaluation artifacts, paths, mode identifiers, and provenance as approved; verify numeric results, case coverage, and links remain intact.

### Phase 3 — Validation and handoff

- [x] Run focused tests and `uv run pytest -q`; check the new CLI choice, rejection of the old choice, and `git diff --check`.
- [x] Update this plan's snapshot, blockers, and remaining work; state the deployment boundary and test evidence.

## Context & Anti-Patterns

- The orchestrator routes by Python conditions; planner, retriever, explainer, and verifier are roles in a shared workflow. Do not imply independent autonomous agents or a new experiment.
- Removal of the old external mode is intentional; document migration. When migrating old evaluations, update and verify provenance and preserve numeric measurements.
- Do not silently rewrite generated JSONL/checkpoint files or claim that renaming improves performance.

## Validation Loop

1. Check syntax/imports and focused provider-free tests for contracts, CLI, adapters, and bootstrap.
2. Run `uv run pytest -q` for the full unit/integration suite.
3. Exercise the new name through the service/CLI boundary with controlled dependencies and confirm the removed name is rejected.
4. Check Markdown links, raw-artifact provenance, and `git diff --check`. There is no known Docker deployment target for this documentation/CLI change; do not claim a deployment without one.

## Open Questions & Risks

- Existing callers using the previous mode name will need to migrate. Historical artifact migration must update provenance and verify numeric integrity.
- Rename active internal identifiers and migrate historical file names and raw outputs with updated provenance and independent numeric validation.

## Plan Watchers

- **Status cadence:** update the snapshot after each phase or new blocker, and synchronize the checklist and remaining work.
- **Current blockers:** none. The user approved historical record migration.

## What else remains?

- [x] Rename active code and validate the new mode and removal of the legacy alias.
- [x] Finish narrative documentation; migrate historical evaluation evidence and verify provenance and numeric integrity.
- [x] Run full tests and final validation; update this plan with results.

No implementation remains for this scope. Historical evaluation results remain subject to their documented limitations.
