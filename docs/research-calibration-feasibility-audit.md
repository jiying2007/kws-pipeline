# Calibration feasibility diagnostics from saved evidence

`tools/audit_calibration_feasibility.py` is an independent, standard-library-only
audit for **explicitly opened development or calibration evidence**. It finds
name-level support gaps hidden by aggregate calibration support and necessary
conditions that no change of cut can repair under the saved conditional outcomes.
It never imports or executes a scorer, model, intake, training stage, or frozen
experiment helper. It does not select, recommend, or write a new threshold table.
Original CALIBRATION, thresholds, GATE, and scientific conclusions remain unchanged.

## Inputs and invocation

Supply one explicit request and four byte-pinned files. There is no directory
discovery, recursive search, or implicit sibling-file lookup. Paths are resolved
relative to the request file. Replace each SHA placeholder with the hash of the
exact saved file; copying a hash from a different serialization is insufficient.

```json
{
  "schema": "kws-calibration-feasibility-request-v1",
  "scope": "calibration",
  "opened": true,
  "context": "prospective-development",
  "inputs": {
    "design": {"path": "../opened/design.json", "sha256": "<64 lowercase hex characters>"},
    "scores": {"path": "../opened/anonymous.json", "sha256": "<64 lowercase hex characters>"},
    "thresholds": {"path": "../opened/THRESHOLDS.json", "sha256": "<64 lowercase hex characters>"},
    "calibration": {"path": "../opened/CALIBRATION.json", "sha256": "<64 lowercase hex characters>"}
  },
  "requirements": {
    "min_own_rate": "5/6",
    "min_engine_rate": "2/3",
    "min_samples_per_name_engine": 1
  }
}
```

```sh
python3 -I -S -B tools/audit_calibration_feasibility.py \
  --request audit-requests/request.json

python3 -I -S -B tools/audit_calibration_feasibility.py \
  --request audit-requests/request.json \
  --output diagnostics/feasibility.json --fail-on-findings
```

Default output is JSON on stdout. `--output` additionally creates one **new**
report; its parent must exist and it must be outside the directories containing
all four inputs **and the request**. Existing files and aliases into those
directories are rejected. No input file or directory is written.

`scope=calibration` requires `role=scorer_calibration`; `scope=development`
requires `role=development`. A blind design role is rejected before score
contents are opened. `opened=true` is an explicit caller declaration, **not an
external confidentiality guarantee**. SHA pins bind contents; they cannot prove
that blind evidence was never seen or identify a renamed, mislabeled blind file.
The caller must only supply already opened evidence.

Use `context=post-terminal-development` for retrospective development diagnostics
after an experiment terminates. That produces
`evidence_class=post-terminal-development-diagnostic`, rather than the
`prospective-diagnostic` class used for `prospective-development`. Neither class
changes or validates an original scientific result or a future candidate.

## Supported saved format and consistency checks

The adapter accepts the existing `kws-final-ipa-design-v1` design format and
matching `kws-contrast-pronunciation-rN-anonymous-v1` /
`kws-contrast-pronunciation-rN-calibration-v1` score and lock formats. The
calibration input is the original aggregate `CALIBRATION.json`, not a public
commitment wrapper. A saved threshold table is required; the tool cannot invent
one for a failed calibration that produced none.

The design contains `rows` with `id`, `engine`, and `condition_id`. Scores contain
the exact same unique ID roster, `n`, and saved `winner`, `open_id`, `eligible`,
`margin`, and two-element `cut_outcomes` on every row. Named labels come from the
saved threshold table. A design condition outside that table is a non-name
control. Supported names are uppercase identifiers other than UNKNOWN and OTHER.

The four files must agree on batch, role, protocol, scorer, worker, source
manifest/registration commitments, design bytes, score bytes, historical PCM
commitment, and aggregate counts. Both design and scores must declare no training
authority; scores must also declare no formal gate authority. Optional upstream
score commitments must agree when present. The adapter checks the declared
**four-observer** format: integer `receipt_count = 4 * planned_rows`, with
`planned_rows = n = number of design rows`. This checks metadata consistency;
it does not read or verify real observer receipts or prove that model calls ran.
If CALIBRATION additionally contains `thresholds` or `threshold_lock_file_sha256`,
that table or commitment must match the supplied lock. The original aggregate
format need not contain either field: in that case the lock is bound by the
explicit request SHA, shared design/score metadata, and aggregate readback.
This is not verification of a nonexistent external cut commitment, protected Git
publication, or the authenticity of an operator-supplied pin.

Duplicate JSON keys, non-finite numbers (including `1e999` in unused metadata),
boolean numeric values, duplicate/mismatched IDs, mismatched pins, conflicting
metadata, and invalid conditional routes are rejected. Request size is limited
to 1 MiB, each input to 64 MiB, rows to 100,000, and names/engines to 64 each.

Saved `decision` and `research_decision` fields are intentionally unused: a
calibration score file may still describe the earlier development cuts. The
current saved lock is read back from the saved branches:

1. `open_id != null` is fixed OTHER; both branches must be OTHER.
2. Otherwise `winner == null` is fixed UNKNOWN; both branches must be UNKNOWN.
3. Otherwise use `cut_outcomes[int(eligible and margin >= cut[winner])]`.

An ineligible row can therefore support a name through branch zero, and a
resolver can emit a name different from `winner`. The audit preserves these
cases instead of substituting `winner == truth and eligible`. Its aggregate
engine support must equal the saved CALIBRATION/lock counts; it reports the
original `passed` value without changing or recomputing that scientific result.

## Meaning and limits of the report

The requested rates are exact fractions or decimal strings in `(0, 1]`. The
required integer support is `ceil(rate * actual denominator)` for each name and
each name/engine cell. For example, 5/6 requires 5 of 6 calibration samples, and
2/3 requires 2 of 3; these are explicit prospective diagnostic criteria, not a
replacement for an experiment's frozen gate. Missing or too-small cells are
reported as insufficient coverage, never silently omitted.

`aggregate_pass_masks_support_gap` means the recorded aggregate calibration
passed while the saved lock falls short of these explicitly requested name or
engine criteria. It does not relabel that original calibration as failed.

For each saved winner, all its rows share one cut. The audit starts with eligible
rows on branch one and visits the finite states obtained by moving the cut past
each distinct saved margin. Equal-margin rows change together; ineligible rows
remain on branch zero. This enumerates **all real cuts**, a relaxation of any
finite calibration grid. It does not assume that name support is monotone.

For a single name or name/engine objective, its upper bound is the sum of each
winner group's maximum for that objective. A second bound restricts every group
to states with zero wrong named outputs. If any group has no such state,
`zero_wrong_named_table_exists=false` and those constrained bounds are null.
Otherwise at least one zero-wrong-name table exists, which alone says nothing
about whether it can meet all support requirements.

Different marginal maxima can require conflicting cuts. Consequently:

- `necessary_condition_failed` proves a requested condition is impossible under
  the saved branches, even in the relaxed all-real-cut domain.
- `insufficient_data` records inadequate name/engine coverage when no stronger
  impossibility was demonstrated.
- `not_ruled_out_by_individual_ceilings` does **not** prove joint feasibility,
  finite-grid feasibility, qualification, or a future scientific pass.

There is no combinatorial joint solver and no emitted witness or selected cut.
Reports contain aggregate counts and input hashes, not row records. Every report
sets `formal_gate_authority`, `intake_authority`, and `training_authority` false,
and records zero new model/scorer calls.

Exit 0 means a diagnostic report was produced, including reports with findings.
With `--fail-on-findings`, exit 1 indicates diagnostic findings for development
automation; it is not a scientific experiment's exit code. Exit 2 denotes an
invalid request, input, path, or output operation. Synthetic counterexamples in
`tests/test_calibration_feasibility_audit.py` exercise these boundaries without
loading an original study or a model.
