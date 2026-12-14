#include "pcr02_wake.h"
#include "kws_pipeline/kws.h"
#include <stdlib.h>
#include <math.h>
#include "model.inc"
#include "pack.inc"

struct pcr02_wake {
    kws_model_t model;
    kws_keyword_pack_t pack;
    void *arena;
    kws_engine_t *engine;
    float floors[2];
    pcr02_sink sink;
    void *user;
};

const char *pcr02_model_sha256(void) { return model_sha; }
const char *pcr02_pack_sha256(void) { return pack_sha; }

void pcr02_close(pcr02_wake *w) {
    if (w) {
        free(w->arena);
        free(w);
    }
}

pcr02_wake *pcr02_open(pcr02_sink sink, void *user) {
    if (!sink) return NULL;
    pcr02_wake *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->sink = sink;
    w->user = user;
    if (kws_model_open(model_data, sizeof(model_data), &w->model) != KWS_OK ||
        kws_keyword_pack_open(pack_data, sizeof(pack_data), &w->model, &w->pack) != KWS_OK ||
        w->pack.keyword_count != 2) goto fail;
    size_t n = kws_engine_required_bytes(&w->model);
    w->arena = malloc(n);
    if (!w->arena ||
        kws_engine_init(w->arena, n, &w->model, NULL, &w->engine) != KWS_OK ||
        kws_engine_set_keyword_pack(w->engine, &w->pack) != KWS_OK) goto fail;
    return w;
fail:
    pcr02_close(w);
    return NULL;
}

void pcr02_reset(pcr02_wake *w) {
    if (w) kws_engine_reset(w->engine);
}

int pcr02_set_floors(pcr02_wake *w, float nihao, float repeat) {
    if (!w || !(nihao >= 0 && nihao <= 1 && repeat >= 0 && repeat <= 1)) return -1;
    w->floors[0] = nihao;
    w->floors[1] = repeat;
    return 0;
}

int pcr02_feed(pcr02_wake *w, const void *pcm, size_t bytes) {
    const unsigned char *p = pcm;
    if (!w || !p || !bytes || bytes % 2) {
        pcr02_reset(w);
        return -1;
    }
    while (bytes) {
        int16_t samples[KWS_MAX_PCM_BLOCK_SAMPLES];
        const size_t n = bytes > sizeof(samples) ? KWS_MAX_PCM_BLOCK_SAMPLES : bytes / 2;
        for (size_t i = 0; i < n; i++)
            samples[i] = (int16_t)((unsigned)p[2*i] | ((unsigned)p[2*i+1] << 8));
        kws_detection_t d;
        int detected = 0;
        if (kws_engine_accept_pcm16(w->engine, samples, n, &d, &detected) != KWS_OK ||
            (detected && (d.keyword_id < 1 || d.keyword_id > 2 ||
                          !isfinite(d.confidence) || d.confidence < 0 || d.confidence > 1))) {
            pcr02_reset(w);
            return -1;
        }
        if (detected && d.confidence >= w->floors[d.keyword_id-1]) {
            pcr02_hit hit = {d.keyword_id, 2u - d.keyword_id,
                d.keyword_id == 1 ? "你好小窝" : "小窝小窝", d.confidence, d.end_sample};
            w->sink(w->user, &hit);
        }
        p += n * 2;
        bytes -= n * 2;
    }
    return 0;
}
