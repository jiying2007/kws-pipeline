/* Compare every dense stage and all recurrent cache entries with the pinned core. */
#include "r1dfsmn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

r1dfsmn_status reference_step(r1dfsmn_model *, const double *, size_t,
                             double *, size_t, double *, size_t);
static r1dfsmn_model models[2];
static double output[2][R1DFSMN_OUTPUTS], trace[2][R1DFSMN_TRACE_FLOATS];

static int exercise(const unsigned char *data) {
    for (int i = 0; i < 2; ++i)
        if (r1dfsmn_load_view(&models[i], data, R1DFSMN_Q8_PACKAGE_BYTES,
                              R1DFSMN_PAYLOAD_LITTLE_ENDIAN, PCR02_REUSE_SHA)) return 3;
    uint32_t seed = 73;
    for (int frame = 0; frame < 128; ++frame) {
        double x[R1DFSMN_INPUTS];
        for (unsigned i = 0; i < R1DFSMN_INPUTS; ++i) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = frame ? (double)(seed >> 16) / 2048 - 8 : 0;
        }
        if (frame == 63 && (r1dfsmn_reset(&models[0]) || r1dfsmn_reset(&models[1]))) return 4;
        for (int i = 0; i < 2; ++i) {
            if ((i ? r1dfsmn_step : reference_step)(&models[i], x, R1DFSMN_INPUTS,
                    output[i], R1DFSMN_OUTPUTS, trace[i], R1DFSMN_TRACE_FLOATS)) return 5;
        }
        if (memcmp(output[0], output[1], sizeof(output[0])) ||
            memcmp(trace[0], trace[1], sizeof(trace[0])) ||
            memcmp(models[0].cache, models[1].cache, sizeof(models[0].cache))) {
            fprintf(stderr, "dense mismatch at frame %d\n", frame);
            return 6;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    FILE *file = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (!file) return 2;
    const size_t n = R1DFSMN_Q8_PACKAGE_BYTES;
    unsigned char *data = malloc(n);
    int ok = data && fread(data, 1, n, file) == n && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    int rc = ok ? exercise(data) : 2;
    free(data);
    return rc;
}
