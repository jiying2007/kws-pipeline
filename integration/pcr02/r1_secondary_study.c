/* Host-only diagnostics. Never linked into the business library. */
#define main replay_main
#include "replay.c"
#undef main

static float wo[141];
#ifdef PCR02_R1_DUAL_STUDY
static float primary[141];
static int dual;
#endif
static unsigned long long frames, eligible, changed;
static int enabled;
static int features, tempo, suffix;
#ifdef PCR02_R1_OFFSET_STUDY
static int offset_study;
static float primary_offset;
#endif

void r1_secondary(const double *x, double *y, double other, int original) {
    ++frames;
    if (features) {
        fprintf(stderr, "TEMPO_FRAME %d %.17g", original, other);
        for (unsigned i = 0; i < 140; ++i) fprintf(stderr, " %.17g", x[i]);
        fputc('\n', stderr);
        return;
    }
#ifdef PCR02_R1_OFFSET_STUDY
    if (offset_study && !original) {
        ++eligible;
        ++changed;
        y[4] += primary_offset;
        return;
    }
#endif
#ifdef PCR02_R1_DUAL_STUDY
    const float *row = wo;
    if (dual && !original) row = primary;
    else
#endif
    if (!enabled || !!original != suffix) return;
    if (!tempo)
        for (unsigned i = 0; i < 5; ++i)
            if (other <= y[i]) return;
    ++eligible;
    double score = 0;
#ifdef PCR02_R1_DUAL_STUDY
    for (unsigned i = 0; i < 140; ++i) score += x[i] * (double)row[i];
    score += row[140];
#else
    for (unsigned i = 0; i < 140; ++i) score += x[i] * (double)wo[i];
    score += wo[140];
#endif
    if (tempo || (y[4] < score && score < other)) {
        ++changed;
        y[4] = score;
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    features = !strcmp(argv[1], "--tempo-features");
#ifdef PCR02_R1_OFFSET_STUDY
    offset_study = !strcmp(argv[1], "--primary-offset-live");
    suffix = offset_study || !strcmp(argv[1], "--suffix-live");
#else
    suffix = !strcmp(argv[1], "--suffix-live");
#endif
#ifdef PCR02_R1_DUAL_STUDY
    dual = !strcmp(argv[1], "--dual-live");
    suffix |= dual;
#endif
    tempo = suffix || !strcmp(argv[1], "--tempo-live");
    enabled = tempo || !strcmp(argv[1], "--secondary");
    if (!enabled && !features && strcmp(argv[1], "--control")) return 2;
    if (enabled) {
        if (fread(wo, 1, sizeof wo, stdin) != sizeof wo) return 2;
#ifdef PCR02_R1_DUAL_STUDY
        if (dual) {
            if (fread(primary, 1, sizeof primary, stdin) != sizeof primary) return 2;
            for (unsigned i = 0; i < 141; ++i)
                if (!isfinite(primary[i])) return 2;
            fputs("DUAL_LIVE\n", stderr);
        }
#endif
        for (unsigned i = 0; i < 141; ++i)
            if (!isfinite(wo[i])) return 2;
#ifdef PCR02_R1_OFFSET_STUDY
        if (offset_study) {
            if (fread(&primary_offset, sizeof primary_offset, 1, stdin) != 1 ||
                !isfinite(primary_offset) || fabsf(primary_offset) > 8.0f) return 2;
            fprintf(stderr, "PRIMARY_OFFSET %.9g\n", (double)primary_offset);
        }
#endif
    }
    if (tempo || features) {
        char *live[] = {argv[0], "--live-delivery", NULL};
        int rc = replay_main(2, live);
        fprintf(stderr, "TEMPO_COUNTS %llu %llu %llu\n", frames, eligible, changed);
        return rc;
    }
    int rc = replay_main(1, argv);
    fprintf(stderr, "WO_STRICT %llu %llu %llu\n", frames, eligible, changed);
    return rc;
}
