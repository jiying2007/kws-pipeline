#ifndef R1_SHERPA_GATE_H
#define R1_SHERPA_GATE_H

#include "r1_sherpa_worker.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_sherpa_gate r1_sherpa_gate;

enum r1_sherpa_gate_result {
    R1_SHERPA_GATE_INVALID = -2,
    R1_SHERPA_GATE_UNAVAILABLE = -1,
    R1_SHERPA_GATE_OK = 0,
    R1_SHERPA_GATE_HISTORY_LOST = 1,
};

enum { R1_SHERPA_GATE_PACKET_SAMPLES = 320, R1_SHERPA_GATE_HISTORY_PACKETS = 96 };

/* The serialized capture owner owns this gate and borrows its worker. Feed
 * ordered 20 ms PCM16LE blocks beginning at the capture epoch origin. The
 * caller drains worker results on its usual capture clock and supplies only
 * the trigger observed by this block. The gate does not join the worker. */
r1_sherpa_gate *r1_sherpa_gate_create(r1_sherpa_worker *worker);
void r1_sherpa_gate_destroy(r1_sherpa_gate *gate);

/* Evaluate the pinned Mandarin R1 prefix on one native frame. OR positive
 * observations across the committed capture block. A native frame index of
 * zero or a discontinuity clears the prefix history. */
int r1_sherpa_gate_observe(r1_sherpa_gate *gate, uint64_t frame, const double *logits);

/* A lost history drops only the auxiliary session. A later trigger can
 * restart using retained PCM. Worker failures require owner recovery off
 * the capture path. Callers may continue their native feed in both cases. */
enum r1_sherpa_gate_result r1_sherpa_gate_feed(r1_sherpa_gate *gate,
    const r1_adla_capture_span *span, const void *pcm, size_t bytes, int trigger);

/* At real EOF, admit retained PCM before closing the worker with drain.
 * Returns 0 once admitted, 1 to retry after processing or result delivery,
 * or a negative gate error. Does not wait for a slot or join the worker. */
int r1_sherpa_gate_flush(r1_sherpa_gate *gate);

#ifdef __cplusplus
}
#endif
#endif
