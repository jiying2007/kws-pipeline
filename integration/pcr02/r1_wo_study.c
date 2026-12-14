/* Host-only single-frame WO intervention. No hidden vectors in the trace. */
#define main replay_main
#include "replay.c"
#undef main

static double rows[3][141];
static unsigned char mask[256];
static unsigned frame;
static int trace;
static int secondary;

static double project(const double *x, const double *row) {
    double sum = row[140];
    for (unsigned i = 0; i < 140; ++i) sum += x[i] * row[i];
    return sum;
}

void r1_study(const double *x, double *y, double other) {
    y[3] += project(x, rows[0]);
    double old = y[4] + project(x, rows[1]);
    double next = y[4] + project(x, rows[2]);
    if (trace)
        fprintf(stderr, "WO_FRAME %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                y[0], y[1], y[2], y[3], other, old, next);
    if (secondary) {
        /* Only strengthen a runner-up behind a non-keyword class. */
        y[4] = old < next && next < other && other > y[0] &&
               other > y[1] && other > y[2] && other > y[3] ? next : old;
    } else {
        y[4] = frame < sizeof mask && mask[frame] ? next : old;
    }
    ++frame;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    trace = !strcmp(argv[1], "--trace");
    secondary = !strcmp(argv[1], "--secondary");
    if (!trace && !secondary && strcmp(argv[1], "--swap")) return 2;
    if (fread(rows, 1, sizeof rows, stdin) != sizeof rows ||
        fread(mask, 1, sizeof mask, stdin) != sizeof mask) return 2;
    for (unsigned j = 0; j < 3; ++j)
        for (unsigned i = 0; i < 141; ++i)
            if (!isfinite(rows[j][i]) || fabs(rows[j][i]) > 16) return 2;
    for (unsigned i = 0; i < sizeof mask; ++i)
        if (mask[i] > 1) return 2;
    int rc = replay_main(1, argv);
    if (frame > sizeof mask || !frame) return 2;
    fprintf(stderr, "WO_COUNT %u\n", frame);
    return rc;
}
