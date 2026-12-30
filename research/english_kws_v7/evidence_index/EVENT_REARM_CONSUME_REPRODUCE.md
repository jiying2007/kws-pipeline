# Reproduce V1297
```sh
gcc -O2 -std=c11 -Wall -Wextra -Werror -shared -fPIC episode_rearm.c -o libepisode.so
gcc -O2 -std=c11 -Wall -Wextra -Werror -shared -fPIC ctc_consume.c -lm -o libconsume.so
python test_rearm.py
python -OO test_rearm.py
gcc -O0 -std=c11 -Wall -Wextra -Werror -shared -fPIC episode_rearm.c -o libepisode_o0.so
gcc -O0 -std=c11 -Wall -Wextra -Werror -shared -fPIC ctc_consume.c -lm -o libconsume_o0.so
EPISODE_LIB="$PWD/libepisode_o0.so" CONSUME_LIB="$PWD/libconsume_o0.so" python -O test_rearm.py
```
The episode input is a finite per-query threshold margin for a real owned release, stable query order. First clock origin chosen by caller; subsequent releases must be consecutive and monotonically spaced by configured period. On invalid/missing release return error without state mutation; caller determines stream recovery. Codes LOW/HELD/LOSER/WIN, one winner max margin, ties lowest canonical index. No cooldown duration sweeps.
The consume C API is the V1296 gap recurrence with optional initial previous native raw probability row, no lexical prefix. Scratch double-aligned, nonaliasing, caller-owned. At a consumed center, a repeat of its raw label in the next frame must not fabricate a new CTC emission. If cut outside visible history use original history start. Compare same current posterior, no labels or future samples. Private cached replay, per-event traces and exact hash manifest retained. 
