# Qwen non-clone pilot evidence and offline checks

This directory consolidates public research evidence from [PR #729](https://github.com/jiying2007/kws-pipeline/pull/729), original head `22505bf68b6c57747a8da35fd83e6ea4982d096c`. Run receipts retain the executed source commit and artifact identifier. Expired artifact payloads remain identified by the hashes in the original receipts.

| Evidence | Outcome | Source |
|---|---|---|
| Four-clip pilot and three-observer screen | Four generated clips and 12 completed observations. Three clips matched the requested text across all observers. | [Archived receipt](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/qwen-nonclone-asr-20261104/public-run-metadata.json) |
| 64-cell preset generation | 64 verified files, 64 unique hashes and 130.16 seconds. Pronunciation and naturalness remained pending at this checkpoint. | [Archived receipt](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/qwen-nonclone64-20261104/public-run-metadata.json) |
| Native preparation and output scanning | Fence V2 failed during a concurrent output replacement. Scan V3 completed the output scan, then stopped at Sense native identity with an unresolved `AttributeError`. | [Fence V2](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/native-prepare-fence-v2-20261104/verified-run-result.json) · [Scan V3](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/native-prepare-scan-v3-20261104/verified-run-result.json) |
| Tokenizer V4 preparation | Qwen, SenseVoice and Whisper reached zero-forward preparation. Audio inputs and recognition calls were both zero. | [Tokenizer V4](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/native-prepare-tokenizer-v4-20261104/verified-run-result.json) |

The pilot screen counts only those four generated clips. The later [64-file native screening track](../public-zh64-asr-20261114/README.md) has a separate denominator and receipts. These records provide no training admission, human-gold labels, acoustic acceptance, or model promotion.

The copied source files `balanced_order.py` and `output_size.py` preserve the [ordinal-only schedule](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/native-asr-integration-20261104/balanced_order.py) and the [bounded output scanner](https://github.com/jiying2007/kws-pipeline/blob/22505bf68b6c57747a8da35fd83e6ea4982d096c/research/native-prepare-scan-v3-20261104/output_size.py). The scanner verifies an observation within a fixed limit and detects changes during the scan. It does not impose an operating-system quota.

Run the local fixtures on Linux with CPython 3.12:

```sh
python3 -B research/qwen_nonclone_history/test_offline_receipts.py
```

The fixtures use JSON and temporary files. This directory has no model runner or workflow trigger. Consumed run refs remain retired.
