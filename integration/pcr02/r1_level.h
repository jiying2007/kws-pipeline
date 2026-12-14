/* Noncommercial research. Causal gain on mono PCM16LE, 16 kHz. */
#ifndef PCR02_R1_LEVEL_H
#define PCR02_R1_LEVEL_H
#include <stdint.h>
#include <stddef.h>

typedef struct {
    unsigned peak, samples, hold, boost;
} r1_level;

/* Zero initialization is unity gain. Each 10 ms block updates the
 * target for the next block. A louder peak can reduce gain immediately. */
static void r1_level_apply(r1_level *s, unsigned char *out,
                           const unsigned char *in, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 2) {
        unsigned raw = (unsigned)in[i] | ((unsigned)in[i + 1] << 8);
        unsigned mag = raw < 32768u ? raw : 65536u - raw;
        if (mag > s->peak) s->peak = mag;
        unsigned amplified = mag + (mag * s->boost >> 12);
        if (amplified > 24576u && s->boost) {
            s->boost = mag >= 24576u ? 0u : (24576u << 12) / mag - 4096u;
            amplified = mag + (mag * s->boost >> 12);
            s->hold = 50;
        }
        unsigned value = raw < 32768u ? amplified : 65536u - amplified;
        out[i] = (unsigned char)value;
        out[i + 1] = (unsigned char)(value >> 8);
        if (++s->samples == 160) {
            unsigned target = s->peak <= 4096u ? 12288u :
                s->peak >= 16384u ? 0u : (16384u << 12) / s->peak - 4096u;
            if (target < s->boost || s->peak >= 16384u) {
                s->boost = target;
                s->hold = 50;
            } else if (s->hold) {
                --s->hold;
            } else if (s->peak >= 512u) {
                unsigned step = target - s->boost;
                s->boost += step < 1024u ? step : 1024u;
            } else {
                s->boost = s->boost > 1024u ? s->boost - 1024u : 0u;
            }
            s->samples = s->peak = 0;
        }
    }
}
#endif
