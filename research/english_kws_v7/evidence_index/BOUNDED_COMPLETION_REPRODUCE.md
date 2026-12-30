# Reproduction
In this directory with C11 compiler, Python 3 and NumPy:
```sh
gcc -O2 -std=c11 -Wall -Wextra -Werror -shared -fPIC ctc_gap.c -lm -o libgap.so
python test_ctc_gap.py
python -OO test_ctc_gap.py
gcc -O0 -std=c11 -Wall -Wextra -Werror -shared -fPIC ctc_gap.c -lm -o libgap_o0.so
KWS_GAP_LIB="$PWD/libgap_o0.so" python -O test_ctc_gap.py
```
API: input nonnegative finite native posterior rows, arbitrary native blank and query labels; row normalization occurs internally. The last owned frames must be contiguous final frames. Scratch is caller allocated, double aligned, non-aliasing; size queried for M and G. Mode 0 bounds contiguous blank run, mode 1 bounds intervening non-emitting frames. No epsilon mapping. Max score across separate pronunciation variants is not a union probability.
Private replay scripts and score/receipt hashes are retained in the V1296 private archive; input native posterior and metadata are unchanged from V1294/V1295. Replays verify per-window cache hashes and native model checkpoint SHA. The fixed previous calibration is the primary comparison; CAL refit sensitivity not a new evaluation. No target or human audio, no model training, no SSC305 validation.
