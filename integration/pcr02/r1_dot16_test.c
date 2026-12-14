#include "i16_certified_head.h"
#include "r1_dot16.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    uint32_t seed = 137;
    unsigned count = 0;
    for (unsigned pad = 0; pad < 16; ++pad) {
        int16_t *xs = malloc((140+pad)*sizeof(*xs));
        int8_t *ws = malloc(140+pad);
        if (!xs || !ws) return 2;
        int16_t *x = xs+pad;
        int8_t *w = ws+pad;
        for (int mode = 0; mode < 400; ++mode) {
            int64_t expected = 0;
            for (int i = 0; i < 140; ++i) {
                seed = seed*1664525u + 1013904223u;
                x[i] = (int16_t)((int)(seed>>16)-32768);
                w[i] = (int8_t)((int)(seed & 255)-128);
                if (mode < 4) {
                    x[i] = mode&1 ? INT16_MAX : INT16_MIN;
                    w[i] = mode&2 ? INT8_MAX : INT8_MIN;
                } else if (mode < 144) {
                    x[i] = i == mode-4 ? INT16_MIN : 0;
                    w[i] = INT8_MAX;
                }
                expected += (int64_t)x[i] * w[i];
            }
            if (integer_dot(x,w) != expected) return 1;
            ++count;
        }
        free(xs);
        free(ws);
    }
    printf("dot_comparisons=%u\n",count);
    return 0;
}
