# B58 producer evidence at the V7 admission boundary

The admission CLI recognizes the immutable B58 source registration by its raw SHA-256 or the protocol in the execution plan. Both paths require the independently supplied source-registration SHA-256. The existing final-IPA v1 admission and training procedures retain their own registration and evidence formats.

Supply a local `kws-data` Git object database and a private input JSON containing these five keys. Paths are absolute or relative to the JSON file.

| Key | Input |
|---|---|
| `scorer_calibration` | Original 72-row run including its four observer directories and assessment |
| `scorer_blind` | Original 144-row run including its four observer directories and assessment |
| `history_prefix` | Frozen 6,906-PCM history |
| `challenge_manifest` | Registered independent 36-row development challenge manifest |
| `history` | Frozen union of 6,942 PCM hashes |

Use the registered analysis environment with NumPy 2.3.5 and SciPy 1.17.0. For a diagnostic run supply a fresh output directory and an existing packet directory.

```sh
python automation/english_kws_dual_track_v7_admit.py \
    --packet "$packet" --output "$new_output" --producer-repo "$producer_repo" \
    --registration-sha256 96dcddf0910a5e918db07ffa6673d0ba19b9f9ad2ccd440d3a29d511f5676208 \
    --b58-inputs "$inputs" --verify-g1 blind \
    --blind-result-commit "$public_commit" \
    --blind-result-sha256 6ee6f6c39bcd7192ac96ec8d70d65677ce281c910c4fd8084da5b93f29b626e1
```

The command exports the registered scorer from Git into a new temporary directory, authenticates its 78-file dependency closure at the scorer and threshold checkpoints, checks the source registration and public threshold commitment, and recomputes decisions from the PCM and native observations. It compares the original assessments and recalculated raw evidence byte for byte. The written diagnostic receipt gives gate and evidence digests and describes each completed batch. A negative gate remains a verified measurement, so the diagnostic can exit successfully. The normal admission command omits `--verify-g1` and rejects this registered negative outcome before creating any admission, snapshot or training confirmation.

For the 72-row calibration measurement alone, use `--verify-g1 calibration` and omit both blind-result arguments. Neither readback invokes ASR, TTS or the KWS optimizer. B58's registered blind result yielded 80/96 own-name matches and one VOSEN false acceptance. This study has no eligible downstream 8, 22, 32 or formal 96-row packet.
