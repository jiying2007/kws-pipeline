# R13, R16 and R17 scorers to native VoxCPM and G3 admission

The source experiment remains the byte-pinned final-IPA contract
`949cf70e9d2ff67de74258bda934eb9f1c404915b2fa9059b65e156b5d93a6dd`.
The scoring model, formal scoring protocol and intake executable have separate
identities. Only the exact triples in `SCORING_ROUNDS`, with intake identities
derived by `INTAKE_BY_PROTOCOL`, are accepted. Changes to any member need a new
reviewed triple.

| Round | Scorer MODEL.json SHA-256 | Formal protocol SHA-256 | Intake executable SHA-256 |
| --- | --- | --- | --- |
| R13 historical | `06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916` | `991cc5da7c4b7de78548b02137ddd26513f9bab029bf27ff672da0f8fbfa7cac` | `96b9973268d39b41643045ee04b27ce01706251dc98d07b7f450093ac33f2e7e` |
| R16 source repair | `06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916` | `bc87af0c0ae659ee93b7a41842708d633d33552f3e6e9df41fbd9a693d9d95f7` | `e1e2e6511bcc6ea4675b8b767479da4efce02bdae4cfd14439e22440a47c6997` |
| R17 corroborated reject-only | `ccbc4c64392814009219731f3c0234ed1a20af471183cfb3916fce40dd50f291` | `536974f7578873aa1179d021050b1d84233dac276d7d52e34727a70df839ffdf` | `c1c1b415613181fad624232ca756db258fa6b131db7d0612e09b308b4019124c` |

The R16 protocol changes only the three source identity fields; its verification
scripts and R13 model remain byte-identical. Its intake changes only the exact
protocol constant. R17 has its own scorer, protocol and intake triple. Members
cannot be mixed, and the G2 evaluation executable must use the same formal
protocol as its admitted G1 round. No registered triple establishes a passing
outcome by itself.

No formal result, threshold lock, G1 admission or training authorization is
included in this change. The training plan stays disabled. Tests use explicitly
synthetic byte/schema fixtures and perform no TTS, neural inference or training.

## Preserved boundaries

- G1 uses the original 72 calibration / 144 blind process. `admit-g1` executes
  the registered intake unchanged, including its cold neural replay and
  protected-main ordering. It preserves `ADMISSION.json`, `GATE.json`,
  `THRESHOLDS.json`, `ANONYMOUS.json`, `DESIGN.json`, `REGISTRATION.json` and
  `MANIFEST.json` as their original file bytes. R17 additionally requires the
  eighth file, `UPSTREAM_R13.json`, copied byte-for-byte from
  `study/scorer_blind/composite/upstream-r13.json`. Do not reconstruct or
  canonicalize these custody files.
- The R13 G1 gate has no legacy `schema` or `evidence_sha256` field. The consumer
  reads its original fields and validates its 144/576 scale, two engines,
  eight-name floors, zero target false accepts and 132 non-targets per target.
  R13 threshold hashes refer to raw file bytes, not canonical JSON.
- G2 retains 8 target, 22 near and 32 fresh confirmation rows. The original
  source-contract functions validate the designs and calculate the same counts.
  Only those pure functions are loaded from the frozen `r13_contract` files;
  the old acoustic scorer, fitter and threshold reader are never invoked.
- Each phase requires the previous phase's committed passing gate, actual native
  PLAN/SEALED files and independent mother identifiers and PCM. The two research
  references are also declared members of the formal TRAIN6/DEV2 reference set.
  Reference reuse is explicit; generated mothers are fresh across phases.
- All four original observers keep their native captures and identity/lock
  checks. Fresh multilingual middle, multilingual logits and English logits
  are checked locally. Frozen `score.py` and `cut_readback.verdict` determine
  pronunciation; ASR transcripts remain diagnostic.
- The formal batch has 80 native mothers and 96 rows. Two mother utterances per
  target/group produce the registered three tempos. UNKNOWN stays zero weight.
  Admission and candidate snapshots never enable an optimizer.

## Native runtime identity

The CPU kit's actual runtime is `research-uint32-seed-native-token-plan`:

| Object | SHA-256 |
| --- | --- |
| Original `e5b89534…/examples/voxcpm_tts.cpp` | `97c140d97dfa0a34c232f02eca9340d3840dbad27288b77d81ff2e115b02409f` |
| Seed/input patch | `b94a381228b2da32a436ef69deb645436c882e15b1976451b3e2841a69e1e6f5` |
| Native acquisition patch | `df90c07f8ee6c59bf82c628ea1c2185f1672f5f9ef16e1121ed31d123da6ef5b` |
| Checked token-plan patch | `96a4345b810c128f89717b09593056758446341b9e77955e7f17da8f1877f059` |
| Effective TTS C++ | `8df46930f18b8af312aa7a01f6efacfb0348db8f8a178287757c347a17498e7e` |
| CPU executable | `a3e89401818b1df498449527452b482d0ef5e3ddd4e20bbd6fc48b85b2fc74b8` |
| Q8_0 + AudioVAE F16 GGUF | `7f9666c409c406b7bc27bb6d624d51dc2e915682b0229ecf697219cb3558f673` |

The original C++ hash was rechecked against the public pinned commit's blob
`31456175a00790eddab02cf5c80a8c68b0517a81`. Existing historical runtime variants
retain their old recorded identities for readback. The new mode records the
actual three-patch chain and converter wrapper instead of attaching the old
single-patch source hash to a different binary.

The unchanged native maximum is `min(6 * target_tokens + 10, 2000)`. Spelling and
explicit strings therefore have different frame limits despite paired seeds.
Every frame-limited first return fails acquisition and is retained without a
retry. Stop differences alone are not evidence of a pure phoneme-input effect.
Checked token arrays are the official tokenizer's prompt-plus-target input;
they do not introduce an invented phoneme embedding.

## Executable sequence

All paths below are explicit command arguments; `--help` lists the complete
interface. Use the locked tokenizer environment (Transformers 4.46.3 and
tokenizers 0.20.3), the original native probe files and the registered model
environments. No model downloads or shared ASR APIs are needed.
Commands below are relative to `research/english_kws_v7`; `python` denotes the
registered interpreter for the relevant step.

1. Select the scorer explicitly when preparing R17:

   ```sh
   python -B english_kws_v7_voxcpm_prepare.py prepare \
     --kit KIT --references REFS --output PREPARED --batch-prefix BATCH \
     --scorer-sha256 ccbc4c64392814009219731f3c0234ed1a20af471183cfb3916fce40dd50f291
   ```

   The CLI default is the R13 scorer; omitting `--scorer-sha256` does not select
   R17. Preparation verifies only the eight synthetic TRAIN/DEV reference WAVs
   and writes the 8/22/32/96 designs, 142 mother token plans and a draft source
   registration. It synthesizes nothing and opens no CAL/LOCKED reference
   audio. The draft cannot authorize the producer.
2. After a real formal G1 pass and its three protected-main commitments, obtain
   the entry through exactly one cold intake. When the reviewed single-intake
   launcher (`run_r17_stage.py`) owns the run, its intake stage invokes
   `admit-g1` once and produces
   `STUDY/G1-ENTRY`; use that directory as `ENTRY`. If this wrapper entry already
   exists, continue to step 3 without another `admit-g1` invocation.

   For a run without that wrapper, and only when no cold intake or started
   attempt already exists, invoke the bridge directly:

   ```sh
   python -B english_kws_v7_r13_bridge.py admit-g1 \
     --config INTAKE_CONFIG.json --output ENTRY
   ```

   This command runs the unchanged registered cold intake once and builds the
   entry from that same return; it is not a second step after running the intake
   executable separately. The config gives the original `intake` path plus
   `study`, `history`, `repo`, `formal`, `candidate`, `weights`,
   `english_weights`, `encoder_python`, `scorer_python`, `thresholds`, the three
   fixed `registration_ref` / `calibration_ref` / `blind_result_ref` values,
   `gate_file`, and optionally `workers`. `gate_file` must match the cold
   intake's returned raw gate hash exactly.

   Preserve the sibling `ENTRY.started` directory, including its original
   `ADMISSION.json` and `ADMISSION.json.verification-attempt`, as well as the
   resulting `ENTRY` directory. If an earlier direct intake or failed attempt
   exists without a valid entry, stop and retain those records for custody
   review; do not rerun the cold intake to manufacture an entry.
3. `english_kws_v7_voxcpm_prepare.py bind-entry
   --draft PREPARED/DRAFT_SOURCE_REGISTRATION.json --entry ENTRY
   --output REGISTRATION.json` binds that entry to the matching scorer draft.
   Review and commit the resulting source registration on protected kws-data
   main. The bridge checks
   original G1 public registration/cut/verdict bytes and the ordering of all
   three G1 commitments before that source registration.
4. `english_kws_v7_r13_bridge.py generate` accepts that fixed `--source-registration-ref`, its raw
   SHA, `--entry`, `--repo`, one role's `--design` and `--native-journal`, `--kit`
   and a new `--stage`. It validates all synthetic references and official/native
   token arrays before the first forward. Every planned native call gets one
   started/returned record. Failure preserves the mother WAV/log and stops the
   batch from receiving a usable seal. A prior started directory cannot retry.
5. `english_kws_v7_voxcpm_prepare.py bind-return` verifies the complete original native journal and
   records its actual seal. Commit this updated registration before evaluation.
   Collect the four observers against the anonymous `stage/controls/blind`
   directory with the separately pinned outer launcher. The original worker
   already supports 8, 22, 32 and 96 rows and is unchanged.
6. `english_kws_v7_r13_bridge.py evaluate` consumes the stage, frozen formal/model bundles and
   encoder/scorer executables. It preserves the registered scoring files,
   including R17's original upstream scores, and emits the
   computed evidence and gate, or an unsuccessful gate. Add only an actual
   passing gate with `english_kws_v7_voxcpm_prepare.py bind-return --gate GATE.json`, commit the next
   source registration, and advance to the next registered role.
7. After formal96, `english_kws_v7_voxcpm_packet.py` assembles original native
   mothers, checked token receipts, four observer captures, G1 custody files,
   model preparation metadata, corpus and execution manifest. Its mandatory
   source-run input describes the real protected data-repository artifact job;
   the corpus separately says that waveform generation occurred on the local
   offline CPU. It calls the ordinary admission and snapshot builder. Only a
   separate reviewed training-plan binding and the existing first-main-run
   guard can execute G3 training.

The scripts do not edit data main, invent run IDs, manufacture pass receipts,
retry failed synthesis or switch on training. A failed G1 remains failed and
prevents `bind-entry`/generation from acquiring a valid protected registration.
