# Sixth G1 at the admission boundary

The ordinary V7 admission command accepts the source registration at
`kws-data@bbd444170286a8163c11149bc6ff327e472db768`. Its raw SHA-256 is
`ee2d7b77f87894ea994ee12c95669f69a366b4c2c955278f86e64e34c38b5a05`.
The producer command is `composite-ipa` from
`kws-data@06dcf05f16d48b31950aeaeeb7b735da76b8b700`.

Provide a trusted local kws-data Git object database, the registered private
scorer ZIP and the original evidence study. The JSON passed as
`--sixth-inputs` contains five paths, relative to the descriptor or absolute.

| Key | Input |
| --- | --- |
| `study` | Directory containing `scorer_calibration` and `scorer_blind`, with their native captures, anonymous predictions, frozen source designs and original assessment files |
| `history` | Complete 8,190-PCM pre-registration exclusion list |
| `history_prefix` | Prior 8,154-PCM exclusion file |
| `challenge_manifest` | Registered 36-row Pico development challenge manifest |
| `private_archive` | Registered ZIP with the scorer, model parameters and 127 authenticated payloads |

Select the observer environment separately using `--native-runtime`. Each
stage's runtime must resolve to this operator-selected directory. For a full G1
readback, supply the independent public blind-result Git commit and raw file
SHA-256. Use a new output directory:

```sh
python automation/english_kws_dual_track_v7_admit.py \
  --packet /data/packet --output /data/private-g1-readback \
  --registration-sha256 ee2d7b77f87894ea994ee12c95669f69a366b4c2c955278f86e64e34c38b5a05 \
  --sixth-inputs /data/sixth-inputs.json --native-runtime /data/native-runtime \
  --producer-repo /data/kws-data --verify-g1 blind \
  --blind-result-commit "$PUBLIC_COMMIT" --blind-result-sha256 "$PUBLIC_SHA256"
```

A calibration-only replay uses `--verify-g1 calibration` and omits both blind
publication arguments. The diagnostic command writes one `G1_READBACK.json`
after verifying the scorer archive, source registration, observer locks and
calibration threshold. For blind replay it compares all seven regenerated
private files across both batches byte for byte with the original assessments.
The complete admission operation evaluates both batches. A failed G1 stops it
before writing admission files. A passing G1 still requires formal downstream
G2 evidence and the separate G3 release review. Sixth G1 readbacks confer no
training authorization.
