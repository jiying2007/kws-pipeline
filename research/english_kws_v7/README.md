# V7 C runtime SDK package

This standalone CMake project packages the existing V7 research runtime as an
installable static C11 library. It contains the runtime, six public headers,
and a relocatable CMake package. It carries no model weights, frozen device
binding record, calibration result, or release qualification.

The candidate-specific model layout follows the training exporter. Building
or consuming this package does not establish G1/G2/G3
acceptance, FAR/FRR, latency, or SSC305 board readiness. SSC305 hardware, BSP/AFE
identity, real-time performance, and room validation remain separate gates.

The input `Linear(40,96)` preserves signed values; each of the four causal
memory blocks applies ReLU after its residual addition. This matches
`training/english_kws_dual_track_v7_train.py` without changing the 43,876
parameters or the `KWSV7C01` pack. The native event tests include an analytic
negative projection with five causal memory taps, checked for both candidate
IDs and contiguous or fragmented PCM feeds. This fixture uses invented
weights and zero PCM; it does not establish parity for trained models.

The [nonzero regression fixture](tests/nonzero_parity_v1/fixture.json) preserves
the first PyTorch logits from a separately registered, program-generated PCM
comparison, plus its exact untrained dense pack. The native event test recreates
the PCM with the Python standard library and checks the full frontend, all four
memory blocks, two candidate IDs, fragmented feeds and the 8,191/8,192-sample
frame boundary. It also reuses the existing tone/event fixture. CI consumes the
saved reference; it does not import NumPy/Torch, rerun PyTorch or train weights.
The fixtures are not installed with the SDK and do not qualify trained models
or SSC305 hardware.

## Build and install

From the repository root, with a C11 GNU/Clang toolchain and CMake 3.16 or newer:

```sh
cmake -S research/english_kws_v7 -B build/v7-sdk \
  -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/v7-sdk-install"
cmake --build build/v7-sdk --target EnglishKwsV7 --parallel 2
cmake --install build/v7-sdk
```

These commands build the library target and install the SDK files. The existing
dump executable and runtime tests remain build-tree targets; they are not
installed or invoked by these commands. No model download, model load, audio
processing, or training occurs during this package build.

The install tree contains:

- `lib/libEnglishKwsV7.a`;
- `include/v7_ctc.h`, `include/v7_kws_stream.h`, and
  `include/v7_device_binding.h`;
- `include/v7_ctc_scored.h`, `include/v7_kws_scored.h`, and
  `include/v7_device_binding_scored.h` for the separately versioned scored path;
- `lib/cmake/EnglishKwsV7/EnglishKwsV7Config.cmake` and its exported target files.

`GNUInstallDirs` may select a different library directory. Both library and
include directories must be nonempty paths relative to the install prefix,
without `..`. The package has no release version declaration; retain the exact
source commit and toolchain identity with a build delivered for review.

## Consume the installed package

```cmake
find_package(EnglishKwsV7 CONFIG REQUIRED)
target_link_libraries(your_application PRIVATE EnglishKwsV7::runtime)
```

The target supplies the installed include directory, C11 requirement, and the
existing Unix math-library dependency. Applications can include
`v7_device_binding.h`; its two header dependencies are installed beside it.
Application device startup still requires the independently provisioned
identity and binding record described in that header.

The consumer fixture below uses only the installed package. It reads the
device startup function's address and queries the model/state storage sizes.
It never calls device startup, model loading, or audio feed. Moving the prefix
before configuring the consumer checks that exported include/library paths
are relocatable:

```sh
mv build/v7-sdk-install build/v7-sdk-relocated
cmake -S research/english_kws_v7/tests/consumer -B build/v7-sdk-consumer \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/v7-sdk-relocated"
cmake --build build/v7-sdk-consumer --parallel 2
./build/v7-sdk-consumer/v7_sdk_consumer
```

Successful compilation and linking demonstrate host SDK consumption. The
storage-size check does not measure recognition quality or board behavior.

## Offline pronunciation observer

The R25 research observer compares English pronunciations on a host CPU with a separately supplied encoder and frozen readout. [Usage and numerical smoke tests](pronunciation_observer/README.md)

## Ordered pronunciation research

The [sequence evidence primitives](r41_sequence/README.zh-CN.md) retain complete
CTC sequence evidence and distinguish conditional alignment from proof of
pronunciation. [Paired source requests](paired_source/README.zh-CN.md) enforce
one declared native token intervention with shared source settings. The
[ordered posterior development classifier](ordered_posterior/README.zh-CN.md)
learns from complete archived phoneme-posterior sequences, with whole-person
and joint source/person holdouts. Its host observer dependency and development
weights do not replace the deployable V7 KWS model or grant G1 admission.

## Bounded synthetic exploration (2026-12-09)

The [new exploration path](exploration/README.zh-CN.md) connects fixed-budget
source generation, [four native observers](exploration/OBSERVERS.md), raw
phoneme evidence, transitive source ancestry, externally pinned TRAIN/DEV
snapshots and independent 43,876-parameter candidate training. Historical
failed source studies and disabled training configurations retain their
original status. Test fixtures are mathematical implementation checks only.

The [scored streaming decoder](scored_decoder.md) sums complete CTC paths,
requires a complete-word margin and replays the entire state machine for
each working point. Its new binding is separate from the existing greedy ABI.
Numerical CAL/LOCKED replay does not establish source admission; the new
research qualification remains unavailable until independent phrase and
whole-track source evidence is implemented and supplied.

## Prospective R35 entry

[R35 entry verification and interpreter preflight](R35_ENTRY.md) reads the exact
ten-file G1 intake, recomputes fixed-cut blind decisions, and verifies the three
public commitments. Cold intake uses explicitly separate verifier and encoder
interpreters. Failed studies remain closed; the entry reader does not activate
the older R13/R17 G2 scoring path or authorize training.
