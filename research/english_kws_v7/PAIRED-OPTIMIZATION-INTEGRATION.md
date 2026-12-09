# Paired optimization source and SDK integration

The `request_normalized` and `learning_rate` packages define separately identified
research arms against the frozen `weak_phone` reference. W3 changes only the
speech CTC denominator from input frames to request units. W4 keeps frame
normalization and changes only the fixed learning rate from 0.00012 to 0.0012.
Both preserve the reference seeds, sampling, augmentation, model, decoder and
2,048-update limit. Their documentation describes noisy request supervision and
the limits of the resulting evidence.

The V7 source-only CI job executes all four contract/budget entries using
`python3 -I -S -B`. They use metadata, scalar runtime doubles and temporary
ledgers. These entry points do not initialize a neural model, reserve a real
fit or open experiment audio. CI declarations also feed the repository's
existing executable test inventory; the new exact path filters make changes to
each entry trigger the job.

The existing standalone CMake installs are retained as `weak-phone-c11-sdk-host`
and `weak-phone-c11-sdk-armv7` Actions artifacts. Each contains the installed
static library, public header, replay executable, CMake package and deployment
documentation. `BUILD-MANIFEST.json` records every installed file's relative
path, mode, size and SHA-256; it also records the full compiler version, target
flags, compiler/CMake sysroots, actual compile commands, checkout SHA and
source-file hashes. `BUILD-MANIFEST.sha256` binds that JSON.
Artifacts are retained for 30 days and should be copied to durable delivery
storage when needed.

These SDK artifacts contain no model pack or input. They establish a built
software package. Acoustic quality, independent qualification and physical
device timing/memory measurements are separate evidence. A caller supplies a
trusted pack identity and its candidate, vocabulary and protocol bindings as
documented in `weak_phone/DEPLOYMENT.md`.

This integration preserves the frozen implementation/test bytes and all prior
source-retention archives and provenance. Only current workflow identities and
an appended maintenance receipt change in the retention registry.
