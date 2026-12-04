# Local execution foundations — disabled

This package prepares a distinct local execution contract for a future G3/G4
study. It cannot start training, synthesis, observers, encoders, or a scorer.
The two new configuration files are disabled with null release, runtime,
registration and registry bindings. `require_training_entry()` always rejects,
including when metadata is structurally valid. The existing GitHub custody,
artifact, first-main-push and trainer guards are unchanged.

Passing these engineering fixtures does not pass G1, G2 or G3, release a
candidate, create a training authority, reopen R40, or qualify a product.

## Components

| File | Responsibility |
|---|---|
| `identity.py` | Exact local schemas, fixed budgets, candidate-relative snapshot bindings and a separate local identity without GitHub fields. |
| `claims.py` | Pure preparation and validation of writes to one preregistered persistent registry, using real externally retained provider receipts. It performs no provider writes. |
| `ledger.py` | Durable entered, original returned, qualified, frozen and terminal records; full state-machine replay without resume. |
| `sandbox.py` | A launcher for one fixed file-only capability fixture. It creates its own decoys and has no arbitrary worker command or production training entry. |
| `fixture_worker.py` | Actual read/write/network isolation checks inside the namespaces; no model imports or real source data. |

The default files are
[`english-kws-v7-local-execution-plan.json`](../../../configs/research/english-kws-v7-local-execution-plan.json)
and
[`english-kws-v7-local-training-binding.json`](../../../configs/research/english-kws-v7-local-training-binding.json).

## External identity and the once-only claim

The contract requires one actual provider object for the entire study. Its
stable identifier, initial bytes and real creation response must be fixed in
the eventual registered plan. The immutable study-spec digest is established
before that registry is created, avoiding a circular hash dependency. The
public registration can then bind the study spec and registry; the private
binding pins the exact plan bytes and the qualified candidate snapshots.

The registry has exactly two permanent candidate slots. The claim key hashes
the study ID, study-spec digest and candidate. It contains no working directory,
output filename or retry number. Only `null -> CLAIMED` is accepted. A later
`COMPLETED`, `STOPPED` or `UNKNOWN` transition retains the first execution ID,
attempt, candidate and plan digest. There is no reset or release operation.

`prepare_claim()` receives the original pre-state bytes and an external service
receipt. It derives the expected version from that receipt; the caller cannot
supply a different version. Version zero must match the exact preregistered
genesis and real creation-response digest. A later state requires a complete
actual readback whose provider ID, version and UTF-8 body match the proposed
pre-state. Its response digest is an independently supplied trusted input.
An empty invented body paired with a real occupied version is rejected before
any write can be proposed.

The authenticated outer coordinator must obtain and retain that trusted input
itself. It must not accept a worker's claimed response or let the claimant
choose both a document and its purported trusted hash. A hash binds bytes; it
does not authenticate a provider. The package deliberately does not pretend
that self-supplied JSON proves service origin.

The actual provider operation must replace the same stable object with
`expected_current_version`. A stale conflict stops that attempt. It must not
be retried with another filename, registry, execution ID or directory. A
successful response is closed only after exact next-version readback of the
same bytes. Concurrent advancement that prevents this exact closure remains
unresolved and cannot authorize an execution.

A future production entry must perform the fresh authenticated CAS operation
for each launch. Replaying an old closure or creating a new local directory is
not a new claim. There is intentionally no production entry in this package;
all accepted metadata closures have `training_authority: false`.

Synthetic service-shaped values in unit tests are conspicuously marked
`FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE`. They test data binding and rejection, not
provider capability. The separate capability experiment used a newly created
fixture object at the real service: creation at v0, writer A replacing v0 to
v1, writer B still expecting v0 receiving a non-retryable version conflict,
and a final v1 readback exactly equal to A. Original successful and conflicting
responses are retained privately. It created no research or training claim.

## First-return and update ledger

The trusted controller creates a new ledger outside all worker-visible mounts.
The start record binds the exact plan, claim and complete disjoint TRAIN/DEV
row rosters. It does not decide whether a dataset was scientifically admitted;
that remains an external G3 prerequisite.

Before each numerical operation, `entered()` spends its attempt durably. For a
forward, the entered record already specifies the input-feature digest and
expected V7 logits: batch one, the input frame count, four outputs, float32.
The expected geometry cannot be supplied or changed by the return. The method
must finish its file and directory `fsync` before the caller enters a forward.

`returned()` preserves the entire original serialized return and its receipt
before checking its expected byte count or finite values. An invalid shape or
NaN is retained and stops the session. A second return, another kind, another
ordinal or a reference to a different entered event cannot qualify.

For an optimizer update the original return is `None`, encoded as `null\n`.
Separate post-update model, optimizer and RNG digests are required evidence;
they are not mislabeled as the optimizer's returned logits. This foundation
does not compute those digests from PyTorch state or claim that their syntax
proves an actual update. Those hooks belong to a later separately reviewed
integration with the unchanged trainer mathematics.

| Operation, per candidate | Entered cap and completion rule |
|---|---|
| TRAIN forward | Exactly 384 qualified returns, two before each update. |
| Optimizer update | Exactly 192; original None return and separate state evidence. |
| Freeze | Once after all TRAIN updates and returns; pins model and TRAIN-only normalization. |
| Frozen reload forward | Exactly two, after freeze. |
| ONNX tracing forward | At most one; one is required for this proposed export completion contract. |
| DEV forward | Complete preregistered roster, 12–24 rows, each once after freeze; no row selection. |
| Other source, observer, encoder, parity or G5 call | No supported event kind or permission. |

`inspect_ledger()` replays the same strict state machine, checks typed schemas
and counts, follows exact entered/returned references, rehashes the original
bytes, and requalifies each tensor against its predeclared contract. A valid
hash chain alone cannot certify a zero-call `COMPLETED` record. A missing
terminal, abrupt exit or uncommitted file yields `UNKNOWN`; it never allows
resume or frees the persistent claim.

This proves ordering and byte/geometry integrity of the ledger. It does not
prove the numerical provenance of arbitrary tensors. Actual model entry hooks,
complete candidate materialization, trained-state serialization, and independent
runtime verification remain necessary before a future training entry exists.

## Actual isolation fixture

`run_file_fixture()` creates only new decoy files. The fixed worker receives its
own small candidate file read-only, its fixed code and config read-only, a
specific stdlib Python runtime read-only, an empty writable output directory,
and private temporary storage. It receives no host root, `/workspace`, `/home`,
venv/site-packages tree, other candidate, protected dataset, parent credential,
or inherited file descriptor. The parent owns the logs and capability receipt.

The launcher uses an outer mandatory user/network namespace and bubblewrap for
the private mount, user, PID, IPC and UTS namespaces. The outer network namespace
leaves loopback down. This avoids an unnecessary loopback-configuration netlink
operation that the current host rejects; it does not enable that operation or
fall back to the host network. Capability removal and disabled nested user
namespaces remain mandatory. No `sudo`, escalation, `--*-try`, `--share-net` or
cwd/chmod-only substitute is used.

The fixed worker verifies all six namespace identities differ, reads its own
candidate, writes only its output, and actually attempts the forbidden reads
and input/code writes. It also verifies that the parent's loopback listener and
an external route are unreachable. Only new decoys are used for the full packet,
other candidate, protected-data and credential checks.

The development capability run preserved two failures before succeeding: the
original bubblewrap loopback netlink refusal, and an implementation error that
tried to remount a non-mountpoint directory. The corrected fixture makes input,
code and runtime roots separate tmpfs mounts before remounting them read-only.
Original commands, code versions, stdout, stderr and result files were retained.

The passing test used the actual local Python 3.12.16 stdlib, with its binary,
dynamic libraries and 899 stdlib files inventoried. It did not load PyTorch or
prove that a future training runtime is usable or equivalent to the older
GitHub environment. A host that cannot meet these namespace checks fails the
test; there is no silent skip or weaker launcher.

## Verification and remaining integration

Run the no-model contract and actual-decoy suite with:

```bash
python3 -I -S -B research/english_kws_v7/local_execution/test_foundations.py -v
```

The tests retain their new fixture directories. Metadata and ledger checks can
also run under `-OO`; critical guards do not use Python assertions. Tests cover
the occupied-registry fake-prestate attack, stale/conflicting service-shaped
responses, unchanged candidate slots, typed identity/budget attacks, complete
192/384 execution ordering using synthetic float bytes, pre-freeze DEV, duplicate
returns, wrong references/kinds/ordinals, scalar-as-logits and NaN rejection,
forged completion, and an abrupt process exit after a durable entered event.
No test invokes a model, training operation, source, actual protected data, or
provider mutation.

This is an explicitly executed local capability suite, outside the top-level
official CI test inventory. It does not add or activate a GitHub workflow and
does not claim that shared CI runners possess the tested namespace capability.
The retained local execution receipts, rather than a CI declaration, are its
execution evidence.

Production remains disabled until a separate prospective study binds a real
admitted candidate snapshot, an exact runnable training runtime, authenticated
coordinator receipts, immutable code, actual model/update capture hooks, and
the necessary source/trainer consumer interfaces. It must preserve the original
192 updates, 384 TRAIN forwards, complete DEV within 24, independent candidate
state, and all auxiliary call accounting. None of those scientific prerequisites
is supplied by an engineering test result.
