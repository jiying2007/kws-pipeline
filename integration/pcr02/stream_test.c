/* Deterministic feed contract independent of the model. */
#include "pcr02_stream.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
struct pcr02_wake {
    unsigned calls, fail, resets;
    unsigned char data[2560];
    size_t bytes;
};
void pcr02_reset(pcr02_wake *w) { ++w->resets; }
int pcr02_feed(pcr02_wake *w, const void *pcm, size_t bytes) {
    if (++w->calls == w->fail || bytes > sizeof w->data - w->bytes) return -1;
    memcpy(w->data + w->bytes, pcm, bytes);
    w->bytes += bytes;
    return 0;
}

int main(void) {
    unsigned char captured[1280], zeros[1280] = {0};
    memset(captured, 0x55, sizeof captured);
    for (unsigned fail = 0; fail <= 2; ++fail) {
        pcr02_wake w = {0};
        w.fail = fail;
        pcr02_gap_state state = {{41, 120, 1280}, 0, 0};
        int result = pcr02_feed_padded(&w, &state, 42, 200, captured, sizeof captured);
        if (fail) {
            CHECK(result == PCR02_INVALID_FRAME && w.calls == fail);
            CHECK(w.resets == 1 && !state.cursor.bytes && !state.filled);
        } else {
            CHECK(result == PCR02_PADDED_GAP && w.calls == 2 && !w.resets);
            CHECK(w.bytes == sizeof w.data && !memcmp(w.data, zeros, sizeof zeros));
            CHECK(!memcmp(w.data + sizeof zeros, captured, sizeof captured));
            CHECK(state.cursor.capture_ms == 200 && state.cursor.seq == 42);
            CHECK(state.filled && state.last_fill_ms == 200);
        }
    }
    for (unsigned delta = 1499; delta <= 1500; ++delta) {
        pcr02_wake w = {0};
        pcr02_gap_state state = {{10, 100 + delta - 80, 1280}, 100, 1};
        int rc = pcr02_feed_padded(&w, &state, 11, 100 + delta, captured, sizeof captured);
        CHECK(rc == (delta == 1500 ? PCR02_PADDED_GAP : PCR02_CAPTURE_GAP));
        CHECK(w.calls == (delta == 1500 ? 2u : 1u));
        CHECK(w.resets == (delta == 1500 ? 0u : 1u));
    }
    pcr02_wake w = {0};
    pcr02_gap_state state = {{11, 400, 1280}, 0, 0};
    CHECK(pcr02_feed_padded(&w, &state, 12, 380, captured, sizeof captured) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_padded(&w, &state, 13, 500, captured, sizeof captured) == PCR02_CAPTURE_GAP);
    CHECK(w.calls == 2 && w.resets == 2 && !state.filled);
    return 0;
}
