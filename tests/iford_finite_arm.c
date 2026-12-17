/* Cross-build with the IFORD SDK headers and --gc-sections. No device needed. */
#include "../integration/iford/iford_kws.c"
#include <float.h>
#include <assert.h>
#ifndef __ARM_NEON
#error Requires ARM NEON
#endif
int main(void) {
    const float bad[] = {INFINITY, -INFINITY, NAN, -NAN};
    for (size_t i = 0; i < HISTORY; ++i)
        state[i] = i % 2 ? FLT_MAX : -FLT_MAX;
    assert(valid(state, HISTORY));
    for (size_t n = 1; n <= 17; ++n) {
        assert(valid(state, n));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < sizeof bad / sizeof *bad; ++j) {
                state[i] = bad[j];
                assert(!valid(state, n));
            }
            state[i] = -0.0f;
        }
    }
    state[HISTORY-1] = NAN;
    assert(!valid(state, HISTORY));
    return 0;
}
