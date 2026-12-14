/* Noncommercial R1 experiment. One 10 ms fbank grid, three 30 ms contexts. */
#ifndef PCR02_R1_PHASE_H
#define PCR02_R1_PHASE_H
#include <stdint.h>
#include <string.h>

typedef int (*r1_phase_sink)(void *, unsigned, uint64_t, uint64_t, const double *);
typedef struct {
    uint64_t next;
    double history[5][80];
    double context[400];
} r1_phase_grid;

/* Caller zeroes the grid on startup/reset and discards it on failure.
 * Row and callback buffers are borrowed only for this call. */
static int r1_phase_push(r1_phase_grid *grid, uint64_t index, uint64_t end,
                         const double *row, r1_phase_sink sink, void *user) {
    if (!grid || !row || !sink || index != grid->next ||
        index > (UINT64_MAX - 400) / 160 || end != 400 + 160 * index) return -1;
    memcpy(grid->history[index % 5], row, sizeof(grid->history[0]));
    ++grid->next;
    if (index < 2) return 0;
    const unsigned phase = (unsigned)((index - 2) % 3);
    const uint64_t frame = (index - 2) / 3;
    /* Each lane starts with its own first row repeated three times. */
    for (unsigned k = 0; k < 5; ++k) {
        uint64_t source = (!frame && k < 2) ? phase : index + k - 4;
        memcpy(grid->context + k * 80, grid->history[source % 5], sizeof(grid->history[0]));
    }
    return sink(user, phase, frame, end, grid->context);
}
#endif
