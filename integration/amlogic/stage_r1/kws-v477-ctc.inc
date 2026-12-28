#include "onnxruntime_c_api.h"
#include "pcm_ctc.h"

#include <time.h>

typedef struct {
    uint64_t first, last, ready;
} v477_span;

typedef struct {
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtMemoryInfo *memory;
    OrtValue *input[2], *output[2];
    r5_pcm frontend;
    r5_decoder decoder;
    float features[64], history[64 * 254], next[64 * 254], logits[10];
    v477_span student, projection;
} v477_state;

static uint64_t v477_now(void)
{
    struct timespec ts;
    return clock_gettime(CLOCK_MONOTONIC, &ts) == 0
        ? (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec : 0;
}

static int v477_ok(v477_state *s, OrtStatus *status)
{
    if (!status)
        return 1;
    fprintf(stderr, "v477-runtime-error %s\n", s->api->GetErrorMessage(status));
    s->api->ReleaseStatus(status);
    return 0;
}

static void v477_close(v477_state *s)
{
    if (!s)
        return;
    if (s->api) {
        for (unsigned i = 0; i < 2; ++i) {
            s->api->ReleaseValue(s->input[i]);
            s->api->ReleaseValue(s->output[i]);
        }
        s->api->ReleaseMemoryInfo(s->memory);
        s->api->ReleaseSession(s->session);
        s->api->ReleaseEnv(s->env);
    }
    free(s);
}

static v477_state *v477_open(const char *path)
{
    v477_state *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->api = OrtGetApiBase()->GetApi(17);
    if (!s->api) {
        v477_close(s);
        return NULL;
    }
    const OrtApi *api = s->api;
    OrtSessionOptions *options = NULL;
    const int good = v477_ok(s, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "kws-v477", &s->env)) &&
        v477_ok(s, api->CreateSessionOptions(&options)) &&
        v477_ok(s, api->SetIntraOpNumThreads(options, 1)) &&
        v477_ok(s, api->SetInterOpNumThreads(options, 1)) &&
        v477_ok(s, api->CreateSession(s->env, path, options, &s->session)) &&
        v477_ok(s, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->memory));
    if (options)
        api->ReleaseSessionOptions(options);
    const int64_t features[4] = {1, 32, 1, 2};
    const int64_t history[4] = {1, 64, 1, 254};
    const int64_t logits[4] = {1, 5, 1, 2};
    if (!good ||
        !v477_ok(s, api->CreateTensorWithDataAsOrtValue(s->memory, s->features, sizeof(s->features), features, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->input[0])) ||
        !v477_ok(s, api->CreateTensorWithDataAsOrtValue(s->memory, s->history, sizeof(s->history), history, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->input[1])) ||
        !v477_ok(s, api->CreateTensorWithDataAsOrtValue(s->memory, s->logits, sizeof(s->logits), logits, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->output[0])) ||
        !v477_ok(s, api->CreateTensorWithDataAsOrtValue(s->memory, s->next, sizeof(s->next), history, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->output[1]))) {
        v477_close(s);
        return NULL;
    }
    fprintf(stderr, "v477-ort %s\n", OrtGetApiBase()->GetVersionString());
    return s;
}

static void v477_reset(v477_state *s)
{
    r5_reset(&s->frontend);
    memset(&s->decoder, 0, sizeof(s->decoder));
    memset(s->history, 0, sizeof(s->history));
    s->student = (v477_span){0};
    s->projection = (v477_span){0};
}

static int v477_observe(v477_state *s, const r1_adla_capture_span *span, const unsigned char *pcm)
{
    const uint64_t begin = v477_now();
    int inferred = 0;
    for (unsigned i = 0; i < 320; ++i) {
        const unsigned bits = (unsigned)pcm[2 * i] | (unsigned)pcm[2 * i + 1] << 8;
        const int completion = r5_push(&s->frontend, (int16_t)(bits < 32768 ? (int)bits : (int)bits - 65536));
        if (completion < 0)
            return 0;
        if (!completion)
            continue;
        for (unsigned c = 0; c < 32; ++c) {
            s->features[2 * c] = s->frontend.block[c];
            s->features[2 * c + 1] = s->frontend.block[32 + c];
        }
        const char *inputs[] = {"features", "history"};
        const char *outputs[] = {"logits", "next"};
        if (!v477_ok(s, s->api->Run(s->session, NULL, inputs, (const OrtValue *const *)s->input, 2, outputs, 2, s->output)))
            return 0;
        memcpy(s->history, s->next, sizeof(s->history));
        s->frontend.pending = 0;
        inferred = 1;
        for (unsigned t = 0; t < 2; ++t) {
            float scores[5];
            for (unsigned k = 0; k < 5; ++k) {
                scores[k] = s->logits[2 * k + t];
                if (!isfinite(scores[k]))
                    return 0;
            }
            const unsigned frame = s->decoder.frame;
            const unsigned word = r5_accept(&s->decoder, scores);
            if (!word)
                continue;
            const uint64_t first = span->segment_origin + (uint64_t)s->decoder.at[0] * 320;
            const uint64_t last = span->first_sample + i + 1;
            fprintf(stderr, "v477-student %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                    word, frame, first, last, span->end_sample);
            if (word == 2)
                s->student = (v477_span){first, last, span->end_sample};
        }
    }
    if (inferred)
        fprintf(stderr, "v477-cost %" PRIu64 " %" PRIu64 "\n", span->end_sample, v477_now() - begin);
    return 1;
}

static void v477_join(v477_state *s, r1_adla_stream *native, const r1_adla_capture_span *span, int shadow,
                      v477_publish_fn publish, void *user)
{
    const v477_span a = s->student, b = s->projection;
    if (!a.ready || !b.ready || a.first >= a.last || b.first >= b.last ||
        span->end_sample - a.ready > 2560 || span->end_sample - b.ready > 2560)
        return;
    const uint64_t first = a.first > b.first ? a.first : b.first;
    const uint64_t last = a.last < b.last ? a.last : b.last;
    const uint64_t x = a.last - a.first, y = b.last - b.first;
    if (first >= last || last - first < ((x < y ? x : y) + 1) / 2)
        return;
    s->student.ready = s->projection.ready = 0;
    const uint64_t started = v477_now();
    const r1_candidate_event candidate = {.segment = span->segment, .start_sample = a.first, .end_sample = a.last,
        .delivery_sample = span->end_sample, .word = 2, .source = R1_CANDIDATE_SECONDARY};
    const uint64_t dependency = a.ready > b.ready ? a.ready : b.ready;
    const int result = shadow ? 0 : publish(user, native, &candidate, dependency);
    fprintf(stderr, "v477-joint %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %d %d %" PRIu64 "\n",
            a.first, a.last, a.ready, b.ready, span->end_sample, shadow, result, v477_now() - started);
}
