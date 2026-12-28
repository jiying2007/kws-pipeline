/* Compare the compact frontend with the frozen dense frontend on one PCM file. */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "r1_compact_mel.h"

enum { TABLE_VALUES = 400 + 80 * 257, MAX_SAMPLES = 1000000 };

static uint64_t cpu_ns(void)
{
    struct timespec clock;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &clock)) {
        return 0;
    }
    return (uint64_t)clock.tv_sec * UINT64_C(1000000000) + (uint64_t)clock.tv_nsec;
}

static int read_test_file(const char *path, void *data, size_t capacity, size_t *bytes)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        return 1;
    }
    *bytes = fread(data, 1, capacity, file);
    int error = fgetc(file) != EOF || ferror(file);
    return fclose(file) || error;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s FRONTEND.f32le MONO16K.pcm\n", argv[0]);
        return 2;
    }
    static float table_file[TABLE_VALUES];
    static double dense_table[TABLE_VALUES];
    static int16_t pcm[MAX_SAMPLES];
    size_t table_bytes = 0, pcm_bytes = 0;
    if (read_test_file(argv[1], table_file, sizeof(table_file), &table_bytes) ||
        table_bytes != sizeof(table_file) ||
        read_test_file(argv[2], pcm, sizeof(pcm), &pcm_bytes) ||
        pcm_bytes < 400 * sizeof(*pcm) || pcm_bytes % sizeof(*pcm)) {
        return 2;
    }
    for (size_t i = 0; i < TABLE_VALUES; ++i) {
        dense_table[i] = table_file[i];
    }
    const r1d_fbank_tables tables = {R1DCF_TABLE_SCHEMA, 400, 80 * 257,
                                    dense_table, dense_table + 400};
    r1d_fbank_fbank dense;
    r1_mel_bank compact;
    if (r1d_fbank_fbank_init(&dense, &tables) ||
        r1_mel_init(&compact, (const unsigned char *)table_file, table_bytes)) {
        return 2;
    }
    double a[80], b[80];
    r1d_fbank_trace dense_trace, compact_trace;
    size_t frames = 1 + (pcm_bytes / sizeof(*pcm) - 400) / 160;
    for (size_t i = 0; i < frames; ++i) {
        if (r1d_fbank_fbank_frame(&dense, pcm + i * 160, a, &dense_trace) ||
            r1_mel_frame(&compact, pcm + i * 160, b, &compact_trace) ||
            memcmp(a, b, sizeof(a)) || memcmp(&dense_trace, &compact_trace, sizeof(dense_trace))) {
            fprintf(stderr, "Frontend mismatch at PCM frame %zu\n", i);
            return 1;
        }
    }
    uint64_t totals[2] = {0, 0};
    const unsigned order[] = {0, 1, 1, 0, 1, 0, 0, 1};
    for (unsigned pass = 0; pass < sizeof(order) / sizeof(order[0]); ++pass) {
        uint64_t start = cpu_ns();
        for (size_t i = 0; i < frames; ++i) {
            int status = order[pass] ? r1_mel_frame(&compact, pcm + i * 160, b, NULL)
                                     : r1d_fbank_fbank_frame(&dense, pcm + i * 160, a, NULL);
            if (status) {
                return 1;
            }
        }
        uint64_t end = cpu_ns();
        if (!start || end < start) {
            return 1;
        }
        totals[order[pass]] += end - start;
    }
    printf("{\"identical_pcm_frames\":%zu,\"repetitions_per_variant\":4,"
           "\"dense_cpu_ns\":%" PRIu64 ",\"compact_cpu_ns\":%" PRIu64 "}\n",
           frames, totals[0], totals[1]);
    return 0;
}
