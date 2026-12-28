# Workflow consolidation inventory — 2026-12-17

Branch: `plan/workflow-consolidation-20261217`
Base: `origin/main` @ `1bd22ece`

## Scope

Goal from the iteration plan: reduce active workflows from 73 to at most 10, without silently dropping scientific provenance or breaking repository gates.

This inventory is read-only. It records the current state before any deletion or migration.

## Counts

- Active workflow files: **73** (`*.yml` under `.github/workflows/`).
- Test references to workflow paths: **62 references / 28 distinct paths**.
- Workflow basenames referenced in `tests/`: **18**.
- Hard gate: `tools/verify_research_sources.py` requires the exact active workflow inventory declared in `research/consolidation/source-retention-2026-10-07.json`.

## Workflow paths referenced by tests

| Path | Refs | Exists |
|---|---:|---|
| `.github/workflows/ci.yml` | 16 | yes |
| `.github/workflows/dataset-driven-iteration.yml` | 4 | yes |
| `.github/workflows/product-development-experiment.yml` | 4 | yes |
| `.github/workflows/model-training.yml` | 4 | yes |
| `.github/workflows/model-training-preflight.yml` | 3 | yes |
| `.github/workflows/real-human-qualification.yml` | 3 | no |
| `.github/workflows/product-training-data-contract.yml` | 3 | yes |
| `.github/workflows/github-hosted-resource-probe.yml` | 2 | yes |
| `.github/workflows/impostor.yml` | 2 | no |
| `.github/workflows/target-dut-qualification.yml` | 2 | no |
| `.github/workflows/kws-landing-status.yml` | 2 | yes |
| `.github/workflows/shipping-approval.yml` | 1 | no |
| `.github/workflows/authorized-voice-clone-contracts.yml` | 1 | yes |
| `.github/workflows/model-registry-contract.yml` | 1 | yes |
| `.github/workflows/other.yml` | 1 | no |
| `.github/workflows/product-development-pair-analysis.yml` | 1 | yes |
| `.github/workflows/product-development-paired-experiment.yml` | 1 | yes |
| `.github/workflows/development-generalization-*.yml` | 1 | no |
| `.github/workflows/gru-*.yml` | 1 | no |
| `.github/workflows/rnn-development-curriculum.yml` | 1 | no |
| `.github/workflows/rnn-frozen-candidate-qualification.yml` | 1 | no |
| `.github/workflows/resumable-development-curriculum.yml` | 1 | no |
| `.github/workflows/development-round-segment.yml` | 1 | no |
| `.github/workflows/new.yml` | 1 | no |
| `.github/workflows/model-promotion.yml` | 1 | no |
| `.github/workflows/release.yml` | 1 | no |
| `.github/workflows/restricted-development-dataset-iteration.yml` | 1 | no |
| `.github/workflows/far-nightly.yml` | 1 | yes |

Most “missing” paths are negative assertions: tests explicitly check that retired workflows stay absent.

## Existing workflow basenames referenced in tests

These 18 files cannot be deleted without editing or rewiring tests:

1. `acoustic-boundary-segmentation.yml`
2. `authorized-voice-clone-contracts.yml`
3. `ci.yml`
4. `dataset-driven-iteration.yml`
5. `decoder-boundary-requalification.yml`
6. `decoder-boundary-separability.yml`
7. `far-nightly.yml`
8. `github-hosted-resource-probe.yml`
9. `kws-landing-status.yml`
10. `model-registry-contract.yml`
11. `model-training-preflight.yml`
12. `model-training.yml`
13. `product-development-experiment.yml`
14. `product-development-pair-analysis.yml`
15. `product-development-paired-experiment.yml`
16. `product-training-data-contract.yml`
17. `repository-cleanup.yml`
18. `training-integration.yml`

## Why raw deletion is unsafe

`tools/verify_research_sources.py:481-483` enforces:

```python
actual = {str(p.relative_to(root)) for p in (root / '.github/workflows').glob('*') if p.is_file()}
if actual != paths | set(additions):
    raise ValueError('active workflow inventory changed')
```

`paths` comes from `baseline_active_workflows`; `additions` comes from a fixed approved list and `current_added_active_workflows`. Both bind current file bytes. Deleting or adding any workflow file requires a coordinated update to that manifest and to the verifier’s accepted-set logic.

Additional constraints:

- `test_product_development_experiment.py` asserts dozens of exact strings inside `product-development-experiment.yml`.
- `test_repository_cleanup_contract.py` requires four active authority workflows and reads `far-nightly.yml`.
- `test_terminal_docs.py` reads `kws-landing-status.yml`, `training-integration.yml`, `repository-cleanup.yml`, and `far-nightly.yml`.
- `tools/test_inventory.py` has an `OFFICIAL_WORKFLOWS` list.
- `research/consolidation/source-retention-2026-10-07.json` records exact identities for the current active set.

## Proposed migration, in batches

1. **Inventory commit (this change).** No behavior change.
2. **Archive historical workflows.** Move inactive workflows under `research/consolidation/archive/workflows/`, preserving bytes and provenance. Do not delete evidence.
3. **Update retention gate.** Extend `verify_research_sources.py` to accept an explicit post-consolidation active set; update `source-retention-2026-10-07.json` with a new revision section rather than rewriting history.
4. **Rewire tests.** Replace assertions tied to retired workflow files with assertions on the consolidated workflow set; keep negative checks for retired workflows.
5. **Reduce to ≤10.** Candidate active set:
   - `ci.yml`
   - `dataset-driven-iteration.yml`
   - `model-training.yml`
   - `model-training-preflight.yml`
   - `product-development-experiment.yml`
   - `product-training-data-contract.yml`
   - `far-nightly.yml`
   - `kws-landing-status.yml`
   - `repository-cleanup.yml`
   - `training-integration.yml`
6. **Verify.** Run targeted tests, then full Python test suite, then workflow YAML parse check.

## Decision

Proceed batch-by-batch. Each batch must leave the repository green. If a batch would destroy provenance or require weakening a gate, stop and document the blocker instead of forcing the count down.
