/* Independent PCM16LE study, one active pair. No wake callback or SDK dependency.
 * Each record supplies two exclusive sample endpoints followed by PCM up to
 * the second endpoint. Endpoints come from the reference trace, not a detector. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#ifdef REPEAT_DOUBLE
typedef double real;
#else
typedef float real;
#endif

enum { WINDOW = 9600, FFT = 512, BLOCK = 160, BANDS = 32, STEPS = 32 };
typedef struct {
    int16_t ring[WINDOW];
    real saved[STEPS * BANDS];
    real re[FFT], im[FFT];
    uint32_t count, next;
    double norm;
} Study;

static real hann[400], cosine[FFT / 2], sine[FFT / 2];

static void init_tables(void) {
    const double tau = 2.0 * acos(-1.0);
    for (int i = 0; i < 400; ++i) hann[i] = .5 - .5 * cos(tau * i / 399);
    for (int i = 0; i < FFT / 2; ++i) {
        cosine[i] = cos(tau * i / FFT);
        sine[i] = -sin(tau * i / FFT);
    }
}

static int sample(const Study *s, unsigned i) {
    unsigned pos = s->next + i;
    return s->ring[pos < WINDOW ? pos : pos - WINDOW];
}

static uint64_t energy(const Study *s, int start) {
    uint64_t sum = 0;
    for (int i = start; i < start + BLOCK; ++i) {
        int v = sample(s, i);
        sum += (uint64_t)(v * v);
    }
    return sum;
}

static void spectrum(Study *s, int start, real *bands) {
    unsigned j = 0;
    for (unsigned i = 0; i < FFT; ++i) {
        s->re[j] = i < 400 ? hann[i] * sample(s, start + i) : 0;
        s->im[j] = 0;
        unsigned bit = FFT / 2;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
    }
    for (int half = 1; half < FFT; half *= 2) {
        for (int base = 0; base < FFT; base += 2 * half) {
            for (int i = 0; i < half; ++i) {
                int a = base + i, b = a + half, k = i * (FFT / 2 / half);
                real x = cosine[k] * s->re[b] - sine[k] * s->im[b];
                real y = cosine[k] * s->im[b] + sine[k] * s->re[b];
                s->re[b] = s->re[a] - x;
                s->im[b] = s->im[a] - y;
                s->re[a] += x;
                s->im[a] += y;
            }
        }
    }
    double mean = 0;
    for (int i = 0; i < BANDS; ++i) {
        double power = 0;
        for (int k = 8*i + 1; k <= 8*i + 8; ++k) {
            double x = s->re[k], y = s->im[k];
            power += x*x + y*y;
        }
        bands[i] = log1p(power);
        mean += bands[i];
    }
    for (int i = 0; i < BANDS; ++i) bands[i] -= mean / BANDS;
}

static int extract(Study *s, int second, double *score) {
    uint64_t peak = 0;
    for (int i = 0; i < WINDOW; i += BLOCK) {
        uint64_t e = energy(s, i);
        if (e > peak) peak = e;
    }
    if (!peak) return -1;
    int start = 0, end = WINDOW;
    while (energy(s, start) * 1000 < peak) start += BLOCK;
    while (energy(s, end - BLOCK) * 1000 < peak) end -= BLOCK;
    if (start) start -= BLOCK;
    if (end < WINDOW) end += BLOCK;
    if (end - start < 400) return -1;

    double norm = 0, dot = 0;
    for (int i = 0; i < STEPS; ++i) {
        real row[BANDS];
        int offset = (i * (end - start - 400) + 15) / 31;
        spectrum(s, start + offset, row);
        for (int j = 0; j < BANDS; ++j) {
            int k = i * BANDS + j;
            double v = row[j];
            norm += v*v;
            if (second) dot += v * s->saved[k];
            else s->saved[k] = v;
        }
    }
    if (!(norm > 0)) return -1;
    if (second) *score = dot / sqrt(norm * s->norm);
    else s->norm = norm;
    return 0;
}

#ifndef PCR02_R1_REPEAT_STUDY
/* Split even a single input block at the exact logical endpoint. */
static int feed(Study *s, const int16_t *pcm, unsigned n, const uint32_t *ends,
                double *score) {
    while (n) {
        int second = s->count >= ends[0];
        unsigned take = ends[second] - s->count;
        if (!take) return -1;
        if (take > n) take = n;
        if (take > WINDOW - s->next) take = WINDOW - s->next;
        memcpy(s->ring + s->next, pcm, take * sizeof(*pcm));
        s->next = (s->next + take) % WINDOW;
        s->count += take;
        pcm += take;
        n -= take;
        if (s->count == ends[second] && extract(s, second, score)) return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    unsigned block = 640;
    if (argc == 2 && !strcmp(argv[1], "--single")) block = 1;
    else if (argc == 2 && !strcmp(argv[1], "--odd")) block = 317;
    else if (argc != 1) return 2;
    static Study state;
    int16_t pcm[640];
    uint32_t ends[2];
    const uint16_t endian = 1;
    if (*(const unsigned char *)&endian != 1) return 2;
    init_tables();
    printf("%zu %zu\n", sizeof(state), sizeof(hann) + sizeof(cosine) + sizeof(sine));
    for (;;) {
        size_t bytes = fread(ends, 1, sizeof(ends), stdin);
        if (!bytes && feof(stdin) && !ferror(stdin)) break;
        if (bytes != sizeof(ends) || ends[0] < WINDOW || ends[0] >= ends[1] ||
            ends[1] > 16000u * 60u) return 3;
        state.count = state.next = 0;
        double score = 0;
        clock_t elapsed = 0;
        while (state.count < ends[1]) {
            unsigned n = ends[1] - state.count;
            if (n > block) n = block;
            if (fread(pcm, sizeof(*pcm), n, stdin) != n) return 3;
            clock_t begin = clock();
            if (feed(&state, pcm, n, ends, &score)) return 4;
            elapsed += clock() - begin;
        }
        printf("%.17g %.3f\n", score, 1e6 * elapsed / CLOCKS_PER_SEC);
    }
    return 0;
}
#endif
