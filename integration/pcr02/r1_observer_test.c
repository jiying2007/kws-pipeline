/* Ensure the public frame observer always sees dense, unmasked logits. */
#include "fsmn_sdk.h"
#include "r1d_stream.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned frames;
static double saved[FSMN_LOGIT_COUNT];
static double first_features[400];
#ifdef R1_CHECK_ALLOC
#include "r1_scores.h"
static size_t allocated;
void *__real_calloc(size_t, size_t);
void *__wrap_calloc(size_t count, size_t size) {
    allocated += count * size;
    return __real_calloc(count, size);
}
#endif

static int observe(void *user, uint64_t index, uint64_t dependency, uint64_t delivery,
                   const double *features, const double *scores) {
    (void)user;
    if (index || dependency != 720 || delivery != 720 || !features || !scores) return 1;
    for (size_t i = 0; i < FSMN_LOGIT_COUNT; ++i)
        if (!isfinite(scores[i]) || scores[i] == -DBL_MAX) return 1;
    if (!frames) {
        memcpy(saved, scores, sizeof(saved));
        memcpy(first_features, features, sizeof(first_features));
    }
    else if (memcmp(saved, scores, sizeof(saved))) return 1;
    ++frames;
    return 0;
}

static void *read_blob(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *data = malloc(n);
    if (!data || fread(data, 1, n, f) != n || fgetc(f) != EOF || ferror(f)) {
        free(data);
        data = NULL;
    }
    fclose(f);
    return data;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    unsigned char *model = read_blob(argv[1], FSMN_MODEL_BYTES);
    unsigned char *table = read_blob(argv[2], FSMN_TABLE_BYTES);
    unsigned char pcm[1440] = {0};
    int rc = 1;
    if (!model || !table) goto done;
    for (int view = 0; view <= 1; ++view) {
#ifdef R1_CHECK_ALLOC
        allocated = 0;
#endif
        fsmn_sdk *s = (view ? fsmn_sdk_create_view : fsmn_sdk_create)(
            model, FSMN_MODEL_BYTES, table, FSMN_TABLE_BYTES, 0, NULL, observe, NULL);
        if (!s) goto done;
        size_t bytes = 0;
        int error = fsmn_sdk_feed(s, pcm, sizeof(pcm), &bytes);
        if (fsmn_sdk_destroy(s) || error || bytes != sizeof(pcm)) goto done;
#ifdef R1_CHECK_ALLOC
        size_t dense = allocated;
        allocated = 0;
        s = (view ? fsmn_sdk_create_view : fsmn_sdk_create)(
            model, FSMN_MODEL_BYTES, table, FSMN_TABLE_BYTES, 0, NULL, NULL, NULL);
        if (!s) goto done;
        bytes = 0;
        error = fsmn_sdk_feed(s, pcm, sizeof(pcm), &bytes);
        if (fsmn_sdk_destroy(s) || error || bytes != sizeof(pcm)) goto done;
        printf("view=%d dense=%zu packed=%zu\n", view, dense, allocated);
        if (dense != allocated + (FSMN_LOGIT_COUNT - R1_PACKED_COUNT) * sizeof(double)) goto done;
#endif
        r1d_stream *raw = (view ? r1d_create_view : r1d_create)(
            model, FSMN_MODEL_BYTES, table, FSMN_TABLE_BYTES, observe, NULL);
        if (!raw) goto done;
        double logits[R1D_OUTPUTS];
        bytes = 0;
        error = r1d_feed(raw, pcm, sizeof(pcm), &bytes) || bytes != sizeof(pcm) ||
                r1d_reset(raw) || r1d_feature(raw, first_features, logits) ||
                memcmp(saved, logits, sizeof(saved));
        r1d_destroy(raw);
        if (error) goto done;
    }
    if (frames == 4) rc = 0;
done:
    free(table);
    free(model);
    return rc;
}
