/* Offline experiment only. Same host decode ABI as r4_host.c. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

int r4_decode(const float *scores, size_t frames, uint8_t *ids) {
    if (!scores || !ids || frames > UINT32_MAX-50) return -1;
    unsigned previous = 0, tokens = 0, at[4] = {0}, next[3] = {0};
    unsigned level[4] = {0}, consumed = 0, run = 0;
    for (unsigned t = 0; t < frames; ++t, scores += 5) {
        ids[t] = 0;
        unsigned best = 0;
        for (unsigned i = 0; i < 5; i++) {
            if (!isfinite(scores[i])) return -1;
            if (scores[i] > scores[best]) best = i;
        }
        unsigned repeat = best == previous;
        previous = best;
        run = repeat ? run+1 : 1;
        if (!best) continue;
        float sum = 0;
        for (unsigned i = 0; i < 5; ++i) sum += expf(scores[i]-scores[best]);
        unsigned strength = (sum <= 2.f) + (sum <= 1.25f);
        /* Adjacent repetitions and brief blank splits reinforce one token. */
        if (repeat || ((tokens & 15) == best && t-at[3] <= 6)) {
            if (level[3] < strength) level[3] = strength;
            if (tokens != 0x3434 || run != 8) continue;
        } else {
            tokens = ((tokens << 4) | best) & 0xffff;
            for (unsigned i = 0; i < 3; ++i) {
                at[i] = at[i+1];
                level[i] = level[i+1];
            }
            at[3] = t;
            level[3] = strength;
        }
        unsigned id = tokens == 0x1234 ? 1 : tokens == 0x3434 ? 2 : 0;
        if (!id || at[0] < consumed || t-at[0] >= 150 || t < next[id]) continue;
        unsigned weak = 2;
        for (unsigned i = 0; i < 4; ++i) if (level[i] < weak) weak = level[i];
        if (!weak) continue;
        /* Short, ambiguous 3434 bursts need a sustained final token. */
        if (id == 2 && at[3]-at[0] < 10 && weak < 2 && run < 8) continue;
        ids[t] = id;
        consumed = t+1;
        next[id] = t+50;
    }
    return 0;
}
