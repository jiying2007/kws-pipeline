/* Host only. The normal replay and archive never link this hook. */
#define main replay_main
#include "replay.c"
#undef main

static int features;
static double delta[2][141];

void r1_study(const double *x, double *y, double other) {
    if (features) {
        fputs("R1_STUDY", stderr);
        for (unsigned i = 0; i < 140; ++i) fprintf(stderr, " %.17g", x[i]);
        for (unsigned i = 0; i < 5; ++i) fprintf(stderr, " %.17g", y[i]);
        fprintf(stderr, " %.17g\n", other);
        return;
    }
    for (unsigned j = 0; j < 2; ++j) {
        double sum = delta[j][140];
        for (unsigned i = 0; i < 140; ++i) sum += delta[j][i] * x[i];
        y[3+j] += sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (!strcmp(argv[1], "--features")) {
        features = 1;
    } else if (!strcmp(argv[1], "--adapt")) {
        if (fread(delta, 1, sizeof delta, stdin) != sizeof delta) return 2;
        for (unsigned j = 0; j < 2; ++j)
            for (unsigned i = 0; i < 141; ++i)
                if (!isfinite(delta[j][i]) || fabs(delta[j][i]) > 16) return 2;
        fputs("R1_STUDY_ADAPTED\n", stderr);
    } else return 2;
#ifdef PCR02_BAND_FIT
    char *live[] = {argv[0], "--live-delivery", NULL};
    return replay_main(2, live);
#else
    return replay_main(1, argv);
#endif
}
