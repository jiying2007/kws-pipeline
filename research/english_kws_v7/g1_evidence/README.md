# Frozen G1 common-word control readback

This readback separates renderer trace integrity, local phone discrimination
and unrestricted word discrimination. A renderer trace is not an independent
acoustic label. In particular, none of these controls enters wake training,
and the existing G1/G2 admission and promotion rules are untouched.

With the separately held original `control/` directory:

```sh
python3 -I -S -B -OO research/english_kws_v7/g1_evidence/replay.py \
  /path/to/control research/english_kws_v7/g1_evidence/common-word-receipt-sha256.json
```

Keep the checked-in pins independent of the evidence directory. Do not regenerate
them from the files under review. The PCM and score tensors are validated locally
and are not committed. Expected covered data: 80 PCM files, 40 matched renderer
trace pairs, and 160 original observer returns. On this panel both observers
jointly discriminate one pair in the renderer's local timing window and no
pairs in unrestricted word decoding. A failed or missing readback is not a
negative acoustic result. An unscorable local window is reported as UNKNOWN.
