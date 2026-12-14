/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PCR02_STREAM_H
#define PCR02_STREAM_H
#include "pcr02_wake.h"

/* One zero-initialized cursor per engine. Pass only mono 16 kHz S16LE and
 * capture timestamps in milliseconds, never enqueue or wall-clock time.
 * Keep feeding on one thread. On pause, profile switch or generation change,
 * clear the cursor and reset the engine before consuming the next segment. */
typedef struct {
    uint64_t seq, capture_ms;
    size_t bytes;
} pcr02_cursor;

typedef enum {
    PCR02_CONTIGUOUS = 0,
    PCR02_SEQUENCE_GAP = 1,
    PCR02_CAPTURE_GAP = 2,
    PCR02_PADDED_GAP = 3,
    PCR02_INVALID_FRAME = -1
} pcr02_gap;

static inline pcr02_gap pcr02_feed_frame(pcr02_wake *w, pcr02_cursor *cursor,
                                         uint64_t seq, uint64_t capture_ms,
                                         const void *pcm, size_t bytes) {
    if (!w || !cursor || !pcm || !bytes || bytes > 3072 || bytes % 2) {
        if (w) pcr02_reset(w);
        if (cursor) cursor->bytes = 0;
        return PCR02_INVALID_FRAME;
    }
    pcr02_gap gap = PCR02_CONTIGUOUS;
    if (cursor->bytes) {
        if (seq != cursor->seq + 1u) {
            gap = PCR02_SEQUENCE_GAP;
        } else if (capture_ms < cursor->capture_ms) {
            gap = PCR02_CAPTURE_GAP;
        } else {
            /* Accept up to half a period of jitter, including ms rounding.
             * Reject duplicates and jumps. Compare before multiplying to
             * avoid wrapping on discontinuities near UINT64_MAX. */
            uint64_t delta = capture_ms - cursor->capture_ms;
            if (!delta || delta > 144 || delta * 64 < cursor->bytes ||
                delta * 64 > cursor->bytes * 3)
                gap = PCR02_CAPTURE_GAP;
        }
    }
    if (gap != PCR02_CONTIGUOUS) pcr02_reset(w);
    if (pcr02_feed(w, pcm, bytes)) {
        pcr02_reset(w);
        cursor->bytes = 0;
        return PCR02_INVALID_FRAME;
    }
    cursor->seq = seq;
    cursor->capture_ms = capture_ms;
    cursor->bytes = bytes;
    return gap;
}

/* Optional experiment for a single missing 40 ms capture block. Only use
 * with a known continuous capture session and a reliable sample clock.
 * A synthetic block advances the event clock and can itself emit a hit.
 * Clear this state on every externally requested reset. */
typedef struct {
    pcr02_cursor cursor;
    uint64_t last_fill_ms;
    int filled;
} pcr02_gap_state;

static inline pcr02_gap pcr02_feed_padded(pcr02_wake *w, pcr02_gap_state *state,
                                          uint64_t seq, uint64_t capture_ms,
                                          const void *pcm, size_t bytes) {
    if (!state) return pcr02_feed_frame(w, NULL, seq, capture_ms, pcm, bytes);
    pcr02_cursor *c = &state->cursor;
    if (w && pcm && bytes == 1280 && c->bytes == 1280 &&
        seq == c->seq + 1u && capture_ms > c->capture_ms) {
        const uint64_t delta = capture_ms - c->capture_ms;
        if (delta >= 76 && delta <= 84 &&
            (!state->filled || (capture_ms >= state->last_fill_ms &&
                                capture_ms - state->last_fill_ms >= 1500))) {
            static const unsigned char zeros[1280] = {0};
            if (pcr02_feed(w, zeros, sizeof zeros) || pcr02_feed(w, pcm, bytes)) {
                pcr02_reset(w);
                c->bytes = 0;
                state->filled = 0;
                return PCR02_INVALID_FRAME;
            }
            c->seq = seq;
            c->capture_ms = capture_ms;
            state->last_fill_ms = capture_ms;
            state->filled = 1;
            return PCR02_PADDED_GAP;
        }
    }
    pcr02_gap gap = pcr02_feed_frame(w, c, seq, capture_ms, pcm, bytes);
    if (gap == PCR02_INVALID_FRAME) state->filled = 0;
    return gap;
}
#endif
