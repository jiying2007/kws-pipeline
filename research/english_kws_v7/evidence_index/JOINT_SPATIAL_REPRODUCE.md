# V1278 independent spatial-capture numerical kernels
These are standalone generic research kernels and tests, not a change to the private Audio Pipeline DSP defaults.
- Test integer convex blend rounding and boundary behavior: cc -std=c11 -O0 -Wall -Wextra -Werror test_blend.c -o test_blend && ./test_blend; repeat with -O2.
- Build the standalone little-endian raw S16LE interleaved two-channel reader: cc -std=c11 -O2 -Wall -Wextra -Werror blend.c -o blend; run only on explicitly authorized input. Partial samples fail closed (nonzero exit; discard any partial output). This is offline reference code, not a product API.
- Synthetic fractional-delay kernel test: python3 -B test_geometry.py and python3 -B -OO test_geometry.py. Integer shifts are separate from the bounded fractional kernel; unqualified first fixture is rejected.
- 3:1 coefficient is fixed before evidence. It protects the primary channel from perfect destructive summation at a cost in noise reduction. No direction-tracking, no automatic primary selection; swapped channel is a counterexample. No deployment claim.
- Full paired joint simulation/teacher/student evidence and exact source identity are kept in the authorized private artifact; public files contain only aggregate results and generic code. Runs use only ordinary synthesized speech, no target, no human-data training.
