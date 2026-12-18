# Workflow consolidation result — 2026-12-18

Branch: `plan/workflow-consolidation-20261217`

## Outcome

- Active workflows: **10** (before: 73).
- Archived workflows: **63**, bytes preserved under `research/consolidation/archive/workflows/20261217/<name>.yml.txt`.
- No historical workflow bytes were deleted.
- `tools/verify_research_sources.py` passes: `PASS: 718 exact retained files; historical workflows inactive; Cosy30 disarmed`.

## Active set

1. `ci.yml`
2. `dataset-driven-iteration.yml`
3. `model-training.yml`
4. `model-training-preflight.yml`
5. `product-development-experiment.yml`
6. `product-training-data-contract.yml`
7. `far-nightly.yml`
8. `kws-landing-status.yml`
9. `repository-cleanup.yml`
10. `training-integration.yml`

## Gate changes

- `tools/verify_research_sources.py` accepts an optional `workflow_consolidation` section in the source-retention manifest.
- The section binds both active and archived workflow bytes (`bytes`, `sha256`, `git_blob_sha1`, `mode`).
- Synthetic fixtures without that section keep the historical verification path.
- Fixed Windows path normalization in the active-workflow inventory comparison (`as_posix()`); `str(relative_to())` produced backslashes on this host.

## Test rewiring

Archived workflows still read by tests now resolve to the archive path:

- `test_acoustic_boundary_segmentation.py`
- `test_authorized_voice_cloning.py`
- `test_dataset_iteration.py`
- `test_decoder_boundary_requalification.py`
- `test_decoder_boundary_separability.py`
- `test_github_hosted_resource_probe.py`
- `test_product_development_experiment.py`
- `tools/test_inventory.py`
- `research/english_v5_mero/test_profile.py`

Historical expectations inside archived workflow bytes were left unchanged.

## Validation

Passed:

- `python3 tools/verify_research_sources.py`
- Four standalone workflow-content tests (acoustic boundary, decoder requalification, decoder separability, product development experiment).
- Three targeted pytest cases: archived identity, workflow boundary expectations, English v5 workflow registration.

Known pre-existing Windows-only failures in the wider suite (mode-bit checks under `os.name == 'nt'`, `os.confstr` mocks, SDK build tests) remain unchanged by this migration.

## Post-consolidation inventory fix

- `tools/test_inventory.py --official-workflows` now also scans archived `.yml.txt` declarations and labels them `archived-not-executable`; it does not claim they are active or executed.
- Added regression test `test_archived_declarations_are_not_executable` in `tests/test_test_inventory.py`.
- Validated on a Linux checkout at `2adcbb0`:
  - `python tests/test_test_inventory.py`: 13 tests, OK.
  - `python tools/test_inventory.py --official-workflows`: exit 0; 363 test files declared; 44 archived-only declarations.
  - `python tools/verify_research_sources.py`: `PASS: 718 exact retained files; historical workflows inactive; Cosy30 disarmed`.
