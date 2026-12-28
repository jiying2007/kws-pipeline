#define _POSIX_C_SOURCE 200809L
#include "r1_adla_stream.h"

#include <fcntl.h>
#include <fenv.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fsmn_detector.h"
#include "model_identity.h"
#include "nnsdk2.h"
#include "r1d_pcm.h"
#include "reference64_fbank.h"
#ifdef R1_ADLA_COMPACT_FRONTEND
#include "r1_compact_mel.h"
#endif
#ifdef R1_ADLA_RESEARCH_WO_MARGIN
#include "r1_wo_margin.h"
#endif
#ifdef R1_ADLA_RESEARCH_K2_RECOVERY
#include "r1_k2_recovery.h"
#endif
#ifdef R1_ADLA_RESEARCH_PHRASE_POLICY
#include "r1_phrase_policy.h"
#endif
#ifdef R1_ADLA_RESEARCH_WORD_PATH
#include "r1_word_path.h"
#endif
#ifdef R1_ADLA_RESEARCH_BU_VETO
#include "r1_bu_veto.h"
#endif
#ifdef R1_ADLA_RESEARCH_K1_HAO_RIVAL
#include "r1_k1_hao_rival.h"
#endif
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
#include "r1_adla_terminal_worker.h"
#endif
#include "sha256.h"

enum { WINDOW = 45, FEATURES = 400, MODEL_HOP = 480, MAX_MODEL_BYTES = 16 * 1024 * 1024 };
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
enum { QUIET_FRAME = 160, QUIET_RING = 256, QUIET_MIN_FRAMES = 20, QUIET_RMS = 55,
       QUIET_RMS_CAP = 160, QUIET_POWER_RATIO = 1024 };
typedef struct {
    uint64_t frames;
    int64_t sum, squared;
    unsigned samples, low_byte;
    int pending_byte;
    uint32_t energy[QUIET_RING];
} r1_quiet_history;
#endif
#ifdef R1_ADLA_STATEFUL
enum { LAYERS = 4, HISTORY = 11, PROJECTION = 128 };
#endif
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
#include "r1_terminal_pcm.h"
enum { TERMINAL_HISTORY = 32768, FEATURE_CENTER_LAG = 520, TERMINAL_PREROLL = 2560,
       TERMINAL_PHASE = 40, TERMINAL_ROWS = TERMINAL_HISTORY / R1_TERMINAL_HOP + 1 };
typedef struct {
    r1_terminal_pcm scorer;
    r1_terminal_pcm_frame rows[2][TERMINAL_ROWS];
    uint64_t next_frame[2];
    fsmn_event key;
    enum r1_adla_terminal_decision decision;
} terminal_frame_cache;
#endif

struct r1_adla_model {
    atomic_size_t references;
    size_t bytes;
    unsigned char payload[];
};

enum { V460_RING = 96, V460_TOKENS = 4 };
struct v460_frame {
    uint64_t dependency;
    float margin[V460_TOKENS];
};

struct r1_adla_stream {
    void *npu;
    r1_adla_model *model;
#ifdef R1_ADLA_STATEFUL
    float features[FEATURES];
    /* Match ADLA NHWC: oldest to newest along W, projections along C. */
    float history[LAYERS][HISTORY][PROJECTION];
#else
    unsigned warm_frames;
    float features[WINDOW][FEATURES];
    float valid[WINDOW];
#endif
    r1d_pcm pcm;
#ifdef R1_ADLA_COMPACT_FRONTEND
    r1_mel_bank bank;
#else
    r1d_fbank_tables tables;
    r1d_fbank_fbank bank;
    double table_values[FSMN_TABLE_BYTES / sizeof(float)];
#endif
    fsmn_detector detector;
#ifdef R1_ADLA_RESEARCH_PHRASE_POLICY
    r1_phrase_policy phrase_policy;
#elif defined(R1_ADLA_RESEARCH_K2_RECOVERY)
    r1_k2_recovery recovery;
#endif
#ifdef R1_ADLA_RESEARCH_WORD_PATH
    r1_word_path word_path;
#endif
#ifdef R1_ADLA_RESEARCH_BU_VETO
    unsigned char bu_history;
#endif
#ifdef R1_ADLA_RESEARCH_K1_HAO_RIVAL
    r1_k1_hao_frame hao_frames[R1_K1_HAO_RING];
#endif
#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
    r1_candidate_merge merge;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    r1_quiet_history quiet_history;
#endif
    enum r1_candidate_policy merge_policy;
    r1_adla_candidate_fn combined_fn;
    void *combined_user;
#endif
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    r1_adla_terminal_worker *terminal;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    int16_t *terminal_history;
    terminal_frame_cache *terminal_cache;
    r1_adla_terminal_pcm_stats terminal_stats;
#endif
#endif
    fsmn_event_fn event_fn;
    fsmn_frame_fn frame_fn;
    void *user;
    uint64_t origin, delivery, frames, bytes, events, segment;
    int busy, phase, callback_failed, profile_enabled;
    struct v460_frame v460_history[V460_RING];
    uint64_t v461_segment, v461_start, v461_end, v461_ready;
    uint64_t v455_dependency;
    double logits[];
};

static size_t allocation_size(fsmn_frame_fn frame_fn)
{
    return sizeof(r1_adla_stream) + (frame_fn ? FSMN_LOGIT_COUNT * sizeof(double) : 0u);
}

r1_adla_model *r1_adla_model_load(const char *path)
{
    if (!path) {
        return NULL;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        return NULL;
    }
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_size <= 0 || info.st_size > MAX_MODEL_BYTES) {
        close(fd);
        return NULL;
    }
    FILE *file = fdopen(fd, "rb");
    if (!file) {
        close(fd);
        return NULL;
    }
    const size_t bytes = (size_t)info.st_size;
    r1_adla_model *model = malloc(sizeof(*model) + bytes);
    int invalid = !model || fread(model->payload, 1, bytes, file) != bytes ||
                  fgetc(file) != EOF || ferror(file);
    if (fclose(file)) {
        invalid = 1;
    }
    if (!invalid) {
        char hash[65];
        r1d_sha256_memory_hex(model->payload, bytes, hash);
        invalid = strcmp(hash, R1_ADLA_MODEL_SHA256) != 0;
    }
    if (invalid) {
        free(model);
        return NULL;
    }
    atomic_init(&model->references, 1);
    model->bytes = bytes;
    return model;
}

static int retain_model(r1_adla_model *model)
{
    size_t references = atomic_load_explicit(&model->references, memory_order_relaxed);
    while (references != SIZE_MAX) {
        if (atomic_compare_exchange_weak_explicit(&model->references, &references, references + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return 1;
        }
    }
    return 0;
}

void r1_adla_model_release(r1_adla_model *model)
{
    if (model && atomic_fetch_sub_explicit(&model->references, 1, memory_order_acq_rel) == 1) {
        free(model);
    }
}

static int tensor_matches(void *npu, amlnn_query_cmd query, uint32_t index,
                          const uint32_t dims[4], const char *name)
{
    amlnn_tensor_attr attr = {.index = index};
    return !amlnn_query(npu, query, &attr, sizeof(attr)) &&
           attr.type == AMLNN_TENSOR_FLOAT32 && attr.fmt == AMLNN_TENSOR_NHWC &&
           attr.n_dims == 4 && !memcmp(attr.dims, dims, 4 * sizeof(*dims)) &&
           (!name || !strncmp(attr.name, name, sizeof(attr.name)));
}

static int init_npu(r1_adla_stream *s, const char *profile_path)
{
    amlnn_init_config config = {
        .backend_type = AMLNN_BACKEND_ADLA_NPU,
        .enable_perf = profile_path && *profile_path,
        .perf_detail_path = profile_path,
    };
    s->profile_enabled = config.enable_perf;
    amlnn_input_output_num io = {0};
    if (amlnn_init(&s->npu, s->model->payload, (uint32_t)s->model->bytes, &config) || !s->npu ||
        amlnn_query(s->npu, AMLNN_QUERY_IN_OUT_NUM, &io, sizeof(io))) {
        return 0;
    }
#ifdef R1_ADLA_STATEFUL
    if (io.n_input != LAYERS + 1 || io.n_output != LAYERS + 1 ||
        !tensor_matches(s->npu, AMLNN_QUERY_INPUT_ATTR, 0, (uint32_t[]){1, 1, 1, FEATURES}, "features") ||
        !tensor_matches(s->npu, AMLNN_QUERY_OUTPUT_ATTR, 0, (uint32_t[]){1, 1, 1, FSMN_LOGIT_COUNT}, "logits")) {
        return 0;
    }
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        char input[32], output[32];
        snprintf(input, sizeof(input), "fsmn%u_history", layer);
        snprintf(output, sizeof(output), "fsmn%u_projection", layer);
        if (!tensor_matches(s->npu, AMLNN_QUERY_INPUT_ATTR, layer + 1,
                            (uint32_t[]){1, 1, HISTORY, PROJECTION}, input) ||
            !tensor_matches(s->npu, AMLNN_QUERY_OUTPUT_ATTR, layer + 1,
                            (uint32_t[]){1, 1, 1, PROJECTION}, output)) {
            return 0;
        }
    }
    return 1;
#else
    return io.n_input == 2 && io.n_output == 1 &&
           tensor_matches(s->npu, AMLNN_QUERY_INPUT_ATTR, 0, (uint32_t[]){1, 1, WINDOW, FEATURES}, NULL) &&
           tensor_matches(s->npu, AMLNN_QUERY_INPUT_ATTR, 1, (uint32_t[]){1, 1, WINDOW, 1}, NULL) &&
           tensor_matches(s->npu, AMLNN_QUERY_OUTPUT_ATTR, 0, (uint32_t[]){1, 1, 1, FSMN_LOGIT_COUNT}, NULL);
#endif
}

static int bank_frame(void *user, const int16_t *pcm, double *row)
{
    r1_adla_stream *s = user;
#ifdef R1_ADLA_COMPACT_FRONTEND
    return r1_mel_frame(&s->bank, pcm, row, NULL);
#else
    return r1d_fbank_fbank_frame(&s->bank, pcm, row, NULL);
#endif
}

static int init_bank(r1_adla_stream *s, const unsigned char *tables, size_t table_bytes)
{
#ifdef R1_ADLA_COMPACT_FRONTEND
    return r1_mel_init(&s->bank, tables, table_bytes);
#else
    (void)table_bytes;
    for (size_t i = 0; i < FSMN_TABLE_BYTES / sizeof(float); ++i) {
        float value;
        memcpy(&value, tables + i * sizeof(value), sizeof(value));
        s->table_values[i] = value;
    }
    s->tables = (r1d_fbank_tables){R1DCF_TABLE_SCHEMA, 400, 80 * 257,
        s->table_values, s->table_values + 400};
    return r1d_fbank_fbank_init(&s->bank, &s->tables);
#endif
}

static const float *infer(r1_adla_stream *s, const double *feature)
{
#ifdef R1_ADLA_STATEFUL
    for (size_t i = 0; i < FEATURES; ++i) {
        s->features[i] = (float)feature[i];
    }
    amlnn_input inputs[LAYERS + 1] = {{.index = 0, .buf = s->features, .size = sizeof(s->features)}};
    amlnn_output outputs[LAYERS + 1] = {{.index = 0, .is_float = 1}};
    for (unsigned i = 0; i < LAYERS; ++i) {
        inputs[i + 1] = (amlnn_input){
            .index = i + 1, .buf = s->history[i], .size = sizeof(s->history[i]),
        };
        outputs[i + 1] = (amlnn_output){.index = i + 1, .is_float = 1};
    }
    if (amlnn_inputs_set(s->npu, LAYERS + 1, inputs) || amlnn_run(s->npu, NULL) ||
        amlnn_outputs_get(s->npu, LAYERS + 1, outputs) ||
        !outputs[0].buf || outputs[0].size != sizeof(float) * FSMN_LOGIT_COUNT) {
        return NULL;
    }
    for (unsigned i = 0; i < LAYERS; ++i) {
        const float *projection = outputs[i + 1].buf;
        if (!projection || outputs[i + 1].size != sizeof(s->history[i][0])) {
            return NULL;
        }
        for (size_t j = 0; j < PROJECTION; ++j) {
            if (!isfinite(projection[j])) {
                return NULL;
            }
        }
    }
    /* The runtime owns these buffers. Copy projections before the next inference. */
    for (unsigned i = 0; i < LAYERS; ++i) {
        memmove(s->history[i], s->history[i] + 1,
                sizeof(s->history[i]) - sizeof(s->history[i][0]));
        memcpy(s->history[i][HISTORY - 1], outputs[i + 1].buf, sizeof(s->history[i][0]));
    }
    return outputs[0].buf;
#else
    memmove(s->features, s->features + 1, sizeof(s->features) - sizeof(s->features[0]));
    for (size_t i = 0; i < FEATURES; ++i) {
        s->features[WINDOW - 1][i] = (float)feature[i];
    }
    if (s->warm_frames < WINDOW) {
        s->valid[WINDOW - ++s->warm_frames] = 1.0f;
    }
    amlnn_input inputs[] = {
        {.index = 0, .buf = s->features, .size = sizeof(s->features)},
        {.index = 1, .buf = s->valid, .size = sizeof(s->valid)},
    };
    amlnn_output output = {.index = 0, .is_float = 1};
    if (amlnn_inputs_set(s->npu, 2, inputs) || amlnn_run(s->npu, NULL) ||
        amlnn_outputs_get(s->npu, 1, &output) || output.size != sizeof(float) * FSMN_LOGIT_COUNT) {
        return NULL;
    }
    return output.buf;
#endif
}

int r1_v455_latest_projection(const r1_adla_stream *s, float out[256], uint64_t *dependency)
{
    if (!s || !out || !dependency)
        return -1;
    if (!s->frames)
        return 0;
    memcpy(out, s->history[2][HISTORY - 1], sizeof s->history[2][0]);
    memcpy(out + PROJECTION, s->history[3][HISTORY - 1], sizeof s->history[3][0]);
    *dependency = s->v455_dependency;
    return 1;
}

int r1_v460_veto_short_greeting(const r1_adla_stream *s, uint64_t segment,
                               uint64_t start, uint64_t stop, uint64_t ready)
{
    if (!s || segment!=s->segment || start<s->origin || stop<start || ready<stop ||
        ready-s->origin>s->delivery || !s->frames)
        return 0;
    const uint64_t first=start-s->origin>1280 ? start-1280 : s->origin;
    const uint64_t last=ready-stop>640 ? stop+640 : ready;
    const uint64_t begin=s->frames>V460_RING ? s->frames-V460_RING : 0;
    if (begin && s->v460_history[begin%V460_RING].dependency>first)
        return 0;
    float best[V460_TOKENS]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    unsigned used=0;
    for (uint64_t tick=begin;tick<s->frames;++tick) {
        const struct v460_frame *frame=&s->v460_history[tick%V460_RING];
        if (frame->dependency<first)
            continue;
        if (frame->dependency>last)
            break;
        ++used;
        for (unsigned i=0;i<V460_TOKENS;++i)
            best[i]=fmaxf(best[i],frame->margin[i]);
    }
    return used>=7 && fmaxf(best[0],best[1]) < -5.f && best[2]>0.f &&
           best[3]>fmaxf(best[0],best[1]);
}

void r1_v461_record_veto(r1_adla_stream *s, uint64_t segment, uint64_t start, uint64_t stop, uint64_t ready)
{
    s->v461_segment=segment;
    s->v461_start=start;
    s->v461_end=stop;
    s->v461_ready=ready;
}

int r1_v461_crosses_veto(const r1_adla_stream *s, uint64_t segment, uint64_t start, uint64_t stop, uint64_t ready)
{
    enum { REPEAT_HISTORY_SAMPLES = 24000 };
    if (segment!=s->segment || segment!=s->v461_segment || !s->v461_ready ||
        ready<s->v461_ready || ready-s->v461_ready>=REPEAT_HISTORY_SAMPLES ||
        stop<=s->v461_start || start>=s->v461_end)
        return 0;
    const uint64_t first=start>s->v461_start ? start : s->v461_start;
    const uint64_t last=stop<s->v461_end ? stop : s->v461_end;
    const uint64_t span=s->v461_end-s->v461_start;
    return last-first>=(span+1)/2;
}

static int callback_result(r1_adla_stream *s, int error)
{
    if (error) {
        s->callback_failed = 1;
    }
    return error;
}

#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
static void stage_quiet(r1_quiet_history *history, const unsigned char *pcm, size_t length)
{
    for (size_t i = 0; i < length; ++i) {
        if (!history->pending_byte) {
            history->low_byte = pcm[i];
            history->pending_byte = 1;
            continue;
        }
        unsigned raw = history->low_byte | (unsigned)pcm[i] << 8;
        int value = raw >= 32768 ? (int)raw - 65536 : (int)raw;
        history->pending_byte = 0;
        history->sum += value;
        history->squared += (int64_t)value * value;
        if (++history->samples == QUIET_FRAME) {
            const int64_t variance = history->squared * QUIET_FRAME - history->sum * history->sum;
            history->energy[history->frames++ % QUIET_RING] =
                (uint32_t)(variance / (QUIET_FRAME * QUIET_FRAME));
            history->samples = 0;
            history->sum = 0;
            history->squared = 0;
        }
    }
}

static uint64_t full_frame_begin(uint64_t sample)
{
    return sample / QUIET_FRAME + (sample % QUIET_FRAME != 0);
}

static uint32_t peak_energy(const r1_adla_stream *s, const r1_candidate_event *candidate)
{
    const r1_quiet_history *history = &s->quiet_history;
    const uint64_t first = full_frame_begin(candidate->start_sample - s->origin);
    const uint64_t end = (candidate->end_sample - s->origin) / QUIET_FRAME;
    if (end > history->frames || first >= end || history->frames - first > QUIET_RING)
        return 0;
    uint32_t peak = 0;
    for (uint64_t i = first; i < end; ++i) {
        const uint32_t energy = history->energy[i % QUIET_RING];
        if (energy > peak)
            peak = energy;
    }
    return peak;
}

static int has_quiet_pause(void *user, const r1_candidate_event *left, const r1_candidate_event *right)
{
    const r1_adla_stream *s = user;
    const r1_quiet_history *history = &s->quiet_history;
    if (left->start_sample < s->origin || right->start_sample <= left->end_sample)
        return 0;
    const uint64_t first = full_frame_begin(left->end_sample - s->origin);
    const uint64_t end = (right->start_sample - s->origin) / QUIET_FRAME;
    unsigned minimum_frames = QUIET_MIN_FRAMES;
    uint32_t power_ratio = QUIET_POWER_RATIO;
    uint32_t rms_cap = QUIET_RMS_CAP;
#ifdef R1_ADLA_RESEARCH_K1_NOISY_PAUSE
    if (right->word == 1 && right->source == R1_CANDIDATE_SECONDARY &&
        (right->evidence & R1_CANDIDATE_SHORT_GREETING)) {
        minimum_frames = 12;
        power_ratio = 128;
        rms_cap = 320;
    }
#endif
    if (end > history->frames || first > end || end - first < minimum_frames ||
        history->frames - first > QUIET_RING)
        return 0;
    const uint32_t a = peak_energy(s, left), b = peak_energy(s, right);
    uint32_t limit = (a < b ? a : b) / power_ratio;
    if (limit < QUIET_RMS * QUIET_RMS)
        limit = QUIET_RMS * QUIET_RMS;
    if (limit > rms_cap * rms_cap)
        limit = rms_cap * rms_cap;
    unsigned run = 0;
    for (uint64_t i = first; i < end; ++i) {
        run = history->energy[i % QUIET_RING] <= limit ? run + 1 : 0;
        if (run == minimum_frames)
            return 1;
    }
    return 0;
}

#endif

static int publish_candidate(r1_adla_stream *s, const r1_candidate_event *candidate, uint64_t available,
                             uint64_t review_ready_sample)
{
#ifndef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
    (void)review_ready_sample;
#endif
    enum r1_candidate_result result =
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
        r1_candidate_merge_offer_with_review_clock(&s->merge, candidate, available, s->merge_policy,
            has_quiet_pause, s, review_ready_sample);
#elif defined(R1_ADLA_RESEARCH_REPEAT_REVIEW)
        r1_candidate_merge_offer_with_quiet(&s->merge, candidate, available, s->merge_policy, has_quiet_pause, s);
#else
        r1_candidate_merge_offer_with_policy(&s->merge, candidate, available, s->merge_policy);
#endif
    fprintf(stderr, "v467-merge %u %u %llu %llu %llu %llu %llu %d\n",
            candidate->source, candidate->word, (unsigned long long)candidate->segment,
            (unsigned long long)candidate->start_sample, (unsigned long long)candidate->end_sample,
            (unsigned long long)candidate->delivery_sample, (unsigned long long)available, (int)result);
    if (result == R1_CANDIDATE_INVALID)
        return FSMN_BAD_ARGUMENT;
    if (result == R1_CANDIDATE_ACCEPTED) {
        ++s->events;
        if (callback_result(s, s->combined_fn(s->combined_user, candidate)))
            return FSMN_CALLBACK_ERROR;
    }
    return FSMN_OK;
}
#endif

#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
static void stage_terminal_pcm(r1_adla_stream *s, const unsigned char *pcm, size_t bytes)
{
    if (!s->terminal_history || !bytes)
        return;
    size_t capacity = TERMINAL_HISTORY * sizeof(*s->terminal_history);
    size_t offset = (size_t)(s->bytes % capacity);
    size_t first = capacity - offset;
    if (first > bytes)
        first = bytes;
    unsigned char *storage = (unsigned char *)s->terminal_history;
    memcpy(storage + offset, pcm, first);
    if (bytes > first)
        memcpy(storage, pcm + first, bytes - first);
}

static void prepare_terminal_cache(r1_adla_stream *s)
{
    terminal_frame_cache *cache = s->terminal_cache;
    if (!cache)
        return;
    uint64_t start_ns = r1_adla_terminal_now_ns();
    for (unsigned phase = 0; phase < 2; ++phase) {
        uint64_t start = cache->next_frame[phase] * R1_TERMINAL_HOP + phase * TERMINAL_PHASE;
        /* Only a crop clamped to the segment start uses phase zero. A crop
         * beyond the PCM history cannot be submitted by offer_forward_terminal. */
        uint64_t limit = s->delivery;
        if (!phase && limit > TERMINAL_HISTORY)
            limit = TERMINAL_HISTORY;
        while (start + R1_TERMINAL_WINDOW < limit) {
            const int16_t *pcm = s->terminal_history + start % TERMINAL_HISTORY;
            size_t head = TERMINAL_HISTORY - start % TERMINAL_HISTORY;
            int16_t window[R1_TERMINAL_WINDOW];
            if (head < R1_TERMINAL_WINDOW) {
                memcpy(window, pcm, head * sizeof(*pcm));
                memcpy(window + head, s->terminal_history, (R1_TERMINAL_WINDOW - head) * sizeof(*pcm));
                pcm = window;
            }
            uint64_t number = cache->next_frame[phase]++;
            r1_terminal_pcm_prepare_frame(&cache->scorer, pcm, &cache->rows[phase][number % TERMINAL_ROWS]);
            ++s->terminal_stats.cache_frames;
            start += R1_TERMINAL_HOP;
        }
    }
    uint64_t end_ns = r1_adla_terminal_now_ns();
    if (start_ns && end_ns >= start_ns) {
        uint64_t elapsed = end_ns - start_ns;
        s->terminal_stats.cache_prepare_ns += elapsed;
        if (elapsed > s->terminal_stats.cache_prepare_max_ns)
            s->terminal_stats.cache_prepare_max_ns = elapsed;
    }
}

static void score_terminal_cache(r1_adla_stream *s, const fsmn_event *key,
    uint64_t begin, size_t count, size_t acoustic_end)
{
    terminal_frame_cache *cache = s->terminal_cache;
    cache->decision = R1_TERMINAL_UNAVAILABLE;
    if (count <= R1_TERMINAL_WINDOW)
        return;
    unsigned residue = begin % R1_TERMINAL_HOP;
    if (residue != 0 && residue != TERMINAL_PHASE)
        return;
    unsigned phase = residue != 0;
    uint64_t first = begin / R1_TERMINAL_HOP;
    uint64_t next = cache->next_frame[phase];
    size_t rows = (count - R1_TERMINAL_WINDOW - 1) / R1_TERMINAL_HOP + 1;
    if (first > next || rows > next - first || next - first > TERMINAL_ROWS)
        return;
    size_t offset = (size_t)(first % TERMINAL_ROWS);
    size_t head = TERMINAL_ROWS - offset;
    if (head > rows)
        head = rows;
    ++s->terminal_stats.submitted;
    s->terminal_stats.job_segment = key->segment;
    s->terminal_stats.job_frame = key->model_frame;
    uint64_t start_ns = r1_adla_terminal_now_ns();
    s->terminal_stats.submitted_ns = s->terminal_stats.started_ns = start_ns;
    float score;
    if (r1_terminal_pcm_score_prepared(&cache->scorer, cache->rows[phase] + offset, head,
        cache->rows[phase], rows - head, count, acoustic_end, &score)) {
        cache->key = *key;
        cache->decision = score < R1_TERMINAL_PCM_V59_CUTOFF ? R1_TERMINAL_VETO : R1_TERMINAL_KEEP;
    }
    s->terminal_stats.finished_ns = r1_adla_terminal_now_ns();
}

static void offer_forward_terminal(r1_adla_stream *s, uint64_t frame, uint64_t dependency)
{
    if (!s->terminal_history || !s->word_path.forward_pending)
        return;
    ++s->terminal_stats.proposed;
    uint64_t first_frame = s->word_path.forward_first;
    if (first_frame > dependency / MODEL_HOP || dependency < FEATURE_CENTER_LAG ||
        UINT64_MAX - s->origin - dependency < MODEL_HOP)
        return;
    /* Model frame zero is centered 200 samples into FBank frame zero. */
    uint64_t first_sample = first_frame * MODEL_HOP + 200;
    uint64_t begin = first_sample > TERMINAL_PREROLL ? first_sample - TERMINAL_PREROLL : 0;
    uint64_t end = dependency - FEATURE_CENTER_LAG;
    if (end < begin || s->delivery - begin > TERMINAL_HISTORY)
        return;
    size_t count = (size_t)(dependency - begin);
    size_t offset = (size_t)(begin % TERMINAL_HISTORY);
    size_t first = TERMINAL_HISTORY - offset;
    if (first > count)
        first = count;
    fsmn_event key = {FSMN_SDK_ABI, 1, s->segment, frame + 1, first_frame,
        s->origin + dependency + MODEL_HOP, 0};
    if (s->terminal_cache) {
        score_terminal_cache(s, &key, begin, count, (size_t)(end - begin));
        return;
    }
    s->terminal_stats.submitted += r1_adla_terminal_worker_offer_spans(s->terminal, &key,
        s->terminal_history + offset, first, s->terminal_history, count - first, (size_t)(end - begin));
}
#endif

#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
typedef struct {
    r1_adla_stream *stream;
    uint64_t frame, dependency;
} r1_native_preview_context;

static int permit_native_preview(void *user, unsigned word, uint64_t first)
{
    const r1_native_preview_context *context = user;
    r1_adla_stream *s = context->stream;
    if (!s->combined_fn)
        return 0;
#ifdef R1_ADLA_RESEARCH_BU_VETO
    if (s->bu_history)
        return 0;
#endif
#ifdef R1_ADLA_RESEARCH_K1_HAO_RIVAL
    if (word == 1 && r1_k1_hao_veto(s->hao_frames, first, context->frame))
        return 0;
#endif
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    /* Keep the established handoff when an external worker owns the terminal decision. */
    if (word == 1 && s->terminal
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
        && !s->terminal_history
#endif
    )
        return 0;
#endif
    r1_candidate_merge preview = s->merge;
    const r1_candidate_event candidate = {.segment = s->segment,
        .start_sample = s->origin + first * MODEL_HOP, .end_sample = s->origin + context->dependency,
        .delivery_sample = s->origin + s->delivery, .word = word, .source = R1_CANDIDATE_NATIVE};
    enum r1_candidate_result result =
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
        r1_candidate_merge_offer_with_review_clock(&preview, &candidate, candidate.delivery_sample,
            s->merge_policy, has_quiet_pause, s, 0);
#elif defined(R1_ADLA_RESEARCH_REPEAT_REVIEW)
        r1_candidate_merge_offer_with_quiet(&preview, &candidate, candidate.delivery_sample,
            s->merge_policy, has_quiet_pause, s);
#else
        r1_candidate_merge_offer_with_policy(&preview, &candidate, candidate.delivery_sample, s->merge_policy);
#endif
    return result == R1_CANDIDATE_ACCEPTED;
}
#endif

static int emit_frame(void *user, int kind, uint64_t index, uint64_t center,
                     uint64_t dependency, int eof, const double *feature)
{
    (void)center;
    r1_adla_stream *s = user;
    if (eof) {
        return FSMN_BACKEND_ERROR;
    }
    if (kind == R1DCF_EVENT_FBANK) {
        return FSMN_OK;
    }
    if (kind != R1DCF_EVENT_CONTEXT || index != s->frames ||
        dependency > s->delivery || s->delivery > UINT64_MAX - s->origin) {
        return FSMN_BACKEND_ERROR;
    }
    const float *values = infer(s, feature);
    if (!values) {
        return FSMN_BACKEND_ERROR;
    }
    ++s->frames;
    s->v455_dependency = s->origin + dependency;
    unsigned best = 0, nonblank_best = 1;
    float nonblank = -INFINITY, runner_up = -INFINITY;
    for (unsigned i = 0; i < FSMN_LOGIT_COUNT; ++i) {
        if (!isfinite(values[i])) {
            return FSMN_BACKEND_ERROR;
        }
        if (values[i] > values[best]) {
            best = i;
        }
        if (i && values[i] > nonblank) {
            runner_up=nonblank;
            nonblank=values[i];
            nonblank_best=i;
        } else if (i && values[i] > runner_up) {
            runner_up=values[i];
        }
    }
    const unsigned token[V460_TOKENS]={1027,1401,1462,2093};
    struct v460_frame *proof=&s->v460_history[index%V460_RING];
    proof->dependency=s->origin+dependency;
    for (unsigned i=0;i<V460_TOKENS;++i)
        proof->margin[i]=values[token[i]]-fmaxf(values[0],token[i]==nonblank_best ? runner_up : nonblank);
#ifdef R1_ADLA_RESEARCH_BU_VETO
    const int bu_near = r1_bu_veto_step(&s->bu_history, values[best], values[R1_BU_TOKEN]);
#endif
#ifdef R1_ADLA_RESEARCH_K1_HAO_RIVAL
    r1_k1_hao_record(&s->hao_frames[index % R1_K1_HAO_RING], values, FSMN_LOGIT_COUNT, best);
#endif
#ifdef R1_ADLA_RESEARCH_WO_MARGIN
    best = r1_wo_margin_token(values, FSMN_LOGIT_COUNT, best);
#endif
    if (s->frame_fn) {
        for (unsigned i = 0; i < FSMN_LOGIT_COUNT; ++i) {
            s->logits[i] = values[i];
        }
        if (callback_result(s, s->frame_fn(s->user, index, s->origin + dependency,
                                          s->origin + s->delivery, feature, s->logits))) {
            return FSMN_CALLBACK_ERROR;
        }
    }
    uint64_t first_frame;
#ifdef R1_ADLA_RESEARCH_PHRASE_POLICY
    int keyword = r1_phrase_step(&s->detector, &s->phrase_policy, index, best, values, &first_frame);
#else
    int keyword = fsmn_detector_step(&s->detector, index, best);
#endif
    if (keyword < 0) {
        return FSMN_BACKEND_ERROR;
    }
#ifndef R1_ADLA_RESEARCH_PHRASE_POLICY
    first_frame = s->detector.token_frames[0];
#endif
#ifdef R1_ADLA_RESEARCH_K2_RECOVERY
    if (r1_k2_step(&s->recovery, index, best, values,
                   !keyword && index >= s->detector.next_allowed[1], &first_frame)) {
        keyword = 2;
        s->detector.next_allowed[1] = index + FSMN_REFRACTORY_FRAMES;
    }
#endif
#ifdef R1_ADLA_RESEARCH_WORD_PATH
#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
    r1_native_preview_context preview = {s, index, dependency};
    keyword = r1_word_path_step_with_preview(&s->word_path, index, best, values, keyword, &first_frame,
        permit_native_preview, &preview);
#else
    keyword = r1_word_path_step(&s->word_path, index, best, values, keyword, &first_frame);
#endif
#endif
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
    offer_forward_terminal(s, index, dependency);
#endif
#ifdef R1_ADLA_RESEARCH_BU_VETO
    /* Keep the decoder's original cooldown and suppress only the callback. */
    if (bu_near) {
        keyword = 0;
    }
#endif
    if (keyword) {
        fsmn_event event = {FSMN_SDK_ABI, (uint32_t)keyword, s->segment, index,
            first_frame, s->origin + dependency, s->origin + s->delivery};
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
        if (keyword == 1) {
            int review = 1;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
            review = !s->terminal_history || s->word_path.forward_emitted;
#endif
            if (review) {
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
                if (s->terminal_history) {
                    s->terminal_stats.confirm_segment = s->segment;
                    s->terminal_stats.confirm_frame = index;
                    s->terminal_stats.confirm_ns = r1_adla_terminal_now_ns();
                }
#endif
                enum r1_adla_terminal_decision result = r1_adla_terminal_worker_take(s->terminal, &event);
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
                terminal_frame_cache *cache = s->terminal_cache;
                if (cache && cache->decision != R1_TERMINAL_UNAVAILABLE &&
                    cache->key.segment == event.segment && cache->key.model_frame == event.model_frame &&
                    cache->key.first_token_frame == event.first_token_frame &&
                    cache->key.dependency_end_sample == event.dependency_end_sample) {
                    result = cache->decision;
                    cache->decision = R1_TERMINAL_UNAVAILABLE;
                }
                if (s->terminal_history) {
                    ++s->terminal_stats.confirmed;
                    s->terminal_stats.ready += result != R1_TERMINAL_UNAVAILABLE;
                    s->terminal_stats.vetoed += result == R1_TERMINAL_VETO;
                }
#endif
                if (result == R1_TERMINAL_VETO)
                    return FSMN_OK;
            }
        }
#endif
#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
        if (s->combined_fn) {
#ifdef R1_ADLA_RESEARCH_K1_HAO_RIVAL
            if (keyword == 1 && r1_k1_hao_veto(s->hao_frames, first_frame, index))
                return FSMN_OK;
#endif
            r1_candidate_event candidate = {.segment = s->segment,
                .start_sample = s->origin + first_frame * MODEL_HOP, .end_sample = event.dependency_end_sample,
                .delivery_sample = event.delivery_end_sample, .word = (unsigned)keyword, .source = R1_CANDIDATE_NATIVE};
            return publish_candidate(s, &candidate, event.delivery_end_sample, 0);
        }
#endif
        ++s->events;
        if (s->event_fn && callback_result(s, s->event_fn(s->user, &event))) {
            return FSMN_CALLBACK_ERROR;
        }
    }
    return FSMN_OK;
}

r1_adla_stream *r1_adla_create_from_model(r1_adla_model *model, const unsigned char *tables,
    size_t table_bytes, uint64_t origin, fsmn_event_fn event_fn, fsmn_frame_fn frame_fn,
    void *user, const char *profile_path)
{
    const uint16_t native_one = 1;
    if (!model || !tables || table_bytes != FSMN_TABLE_BYTES ||
        *(const unsigned char *)&native_one != 1 || fegetround() != FE_TONEAREST) {
        return NULL;
    }
    char hash[65];
    r1d_sha256_memory_hex(tables, table_bytes, hash);
    if (strcmp(hash, R1D_FRONTEND_SHA)) {
        return NULL;
    }
    r1_adla_stream *s = calloc(1, allocation_size(frame_fn));
    if (!s) {
        return NULL;
    }
    if (!retain_model(model)) {
        free(s);
        return NULL;
    }
    s->model = model;
    s->origin = origin;
    s->event_fn = event_fn;
    s->frame_fn = frame_fn;
    s->user = user;
    if (init_bank(s, tables, table_bytes) ||
        r1d_pcm_init(&s->pcm, bank_frame, s, emit_frame, s) || !init_npu(s, profile_path)) {
        r1_adla_destroy(s);
        return NULL;
    }
    fsmn_detector_init(&s->detector);
    return s;
}

r1_adla_stream *r1_adla_create(const char *model_path, const unsigned char *tables,
    size_t table_bytes, uint64_t origin, fsmn_event_fn event_fn, fsmn_frame_fn frame_fn,
    void *user, const char *profile_path)
{
    if (!tables || table_bytes != FSMN_TABLE_BYTES) {
        return NULL;
    }
    r1_adla_model *model = r1_adla_model_load(model_path);
    r1_adla_stream *s = r1_adla_create_from_model(model, tables, table_bytes, origin,
                                                event_fn, frame_fn, user, profile_path);
    r1_adla_model_release(model);
    return s;
}

int r1_adla_feed(r1_adla_stream *s, const unsigned char *pcm, size_t bytes, size_t *consumed)
{
    if (!consumed) {
        return FSMN_BAD_ARGUMENT;
    }
    *consumed = 0;
    if (!s || s->busy || s->phase) {
        return FSMN_BAD_STATE;
    }
    if ((!pcm && bytes) || bytes > FSMN_MAX_INPUT_BYTES) {
        return FSMN_BAD_ARGUMENT;
    }
    if (bytes > UINT64_MAX - s->bytes - UINT64_C(9600) ||
        (s->bytes + bytes) / 2 > UINT64_MAX - s->origin) {
        return FSMN_RANGE_ERROR;
    }
    fenv_t environment;
    if (fegetround() != FE_TONEAREST || feholdexcept(&environment)) {
        return FSMN_BACKEND_ERROR;
    }
    s->busy = 1;
    s->delivery = (s->bytes + bytes) / 2;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    if (s->combined_fn && s->merge_policy == R1_CANDIDATE_SEPARATED_WORDS)
        stage_quiet(&s->quiet_history, pcm, bytes);
#endif
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
    stage_terminal_pcm(s, pcm, bytes);
    prepare_terminal_cache(s);
#endif
    int rc = r1d_pcm_feed(&s->pcm, pcm, bytes, consumed);
    s->bytes += *consumed;
    s->busy = 0;
    if (fesetenv(&environment) || rc) {
        s->phase = 2;
        return s->callback_failed ? FSMN_CALLBACK_ERROR : FSMN_BACKEND_ERROR;
    }
    return FSMN_OK;
}

int r1_adla_finish(r1_adla_stream *s)
{
    if (!s || s->busy || s->phase) {
        return FSMN_BAD_STATE;
    }
    s->busy = 1;
    int rc = r1d_pcm_finish(&s->pcm);
    s->busy = 0;
    s->phase = rc ? 2 : 1;
    return rc ? FSMN_BACKEND_ERROR : FSMN_OK;
}

int r1_adla_reset(r1_adla_stream *s, uint64_t origin)
{
    if (!s || s->busy) {
        return FSMN_BAD_STATE;
    }
    if (s->segment == UINT64_MAX) {
        return FSMN_RANGE_ERROR;
    }
    if (r1d_pcm_init(&s->pcm, bank_frame, s, emit_frame, s)) {
        s->phase = 2;
        return FSMN_BACKEND_ERROR;
    }
    memset(s->features, 0, sizeof(s->features));
#ifdef R1_ADLA_STATEFUL
    memset(s->history, 0, sizeof(s->history));
#else
    memset(s->valid, 0, sizeof(s->valid));
    s->warm_frames = 0;
#endif
    s->origin = origin;
    s->delivery = s->frames = s->bytes = s->events = 0;
    s->phase = s->callback_failed = 0;
    ++s->segment;
#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
    if (s->combined_fn) {
        r1_candidate_merge_reset(&s->merge, s->segment, origin);
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
        memset(&s->quiet_history, 0, sizeof(s->quiet_history));
#endif
    }
#endif
    fsmn_detector_init(&s->detector);
#ifdef R1_ADLA_RESEARCH_PHRASE_POLICY
    memset(&s->phrase_policy, 0, sizeof(s->phrase_policy));
#elif defined(R1_ADLA_RESEARCH_K2_RECOVERY)
    memset(&s->recovery, 0, sizeof(s->recovery));
#endif
#ifdef R1_ADLA_RESEARCH_WORD_PATH
    memset(&s->word_path, 0, sizeof(s->word_path));
#endif
#ifdef R1_ADLA_RESEARCH_BU_VETO
    s->bu_history = 0;
#endif
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
    if (s->terminal_cache) {
        s->terminal_cache->next_frame[0] = s->terminal_cache->next_frame[1] = 0;
        s->terminal_cache->decision = R1_TERMINAL_UNAVAILABLE;
    }
#endif
    return FSMN_OK;
}

#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
int r1_adla_enable_candidate_merge(r1_adla_stream *s, r1_adla_candidate_fn callback, void *user)
{
    if (!callback)
        return FSMN_BAD_ARGUMENT;
    if (!s || s->busy || s->phase || s->bytes || s->event_fn || s->combined_fn)
        return FSMN_BAD_STATE;
    r1_candidate_merge_reset(&s->merge, s->segment, s->origin);
    s->combined_fn = callback;
    s->combined_user = user;
    return FSMN_OK;
}

static int publish_secondary(r1_adla_stream *s, const r1_candidate_event *candidate, uint64_t review_ready_sample)
{
    if (!candidate || candidate->source != R1_CANDIDATE_SECONDARY)
        return FSMN_BAD_ARGUMENT;
    if (!s || s->busy || s->phase || !s->combined_fn)
        return FSMN_BAD_STATE;
    const uint64_t delivered = s->origin + s->bytes / 2;
    if (candidate->delivery_sample != delivered)
        return FSMN_BAD_ARGUMENT;
    s->busy = 1;
    const int rc = publish_candidate(s, candidate, delivered, review_ready_sample);
    s->busy = 0;
    if (rc == FSMN_CALLBACK_ERROR)
        s->phase = 2;
    return rc;
}

int r1_adla_publish_secondary(r1_adla_stream *s, const r1_candidate_event *candidate)
{
    return publish_secondary(s, candidate, 0);
}

int r1_adla_publish_reviewed(r1_adla_stream *s, const r1_candidate_event *candidate,
                             uint64_t max_wait_samples)
{
    if (!candidate || candidate->source != R1_CANDIDATE_SECONDARY ||
        candidate->word < 1 || candidate->word > 2 || candidate->start_sample >= candidate->end_sample ||
        candidate->end_sample > candidate->delivery_sample)
        return FSMN_BAD_ARGUMENT;
    if (!s || s->busy || s->phase || !s->combined_fn)
        return FSMN_BAD_STATE;
    r1_adla_pcm_clock clock;
    int rc = r1_adla_get_pcm_clock(s, &clock);
    if (rc != FSMN_OK)
        return rc;
    if (candidate->segment < clock.segment)
        return R1_ADLA_SECONDARY_STALE;
    if (candidate->segment != clock.segment || candidate->start_sample < clock.origin ||
        candidate->delivery_sample > clock.next_sample)
        return FSMN_BAD_ARGUMENT;
    if (clock.next_sample - candidate->delivery_sample > max_wait_samples)
        return R1_ADLA_SECONDARY_STALE;
    if (s->merge.has_last && s->merge.last.source == R1_CANDIDATE_SECONDARY &&
        s->merge.last.delivery_sample == clock.next_sample && candidate->end_sample < s->merge.last.end_sample)
        return R1_ADLA_SECONDARY_STALE;
    r1_candidate_event delivered = *candidate;
    delivered.delivery_sample = clock.next_sample;
    return publish_secondary(s, &delivered, candidate->delivery_sample);
}

static int enable_separated_words(r1_adla_stream *s, enum r1_candidate_policy policy)
{
    if (!s || s->busy || s->phase || s->bytes || !s->combined_fn)
        return FSMN_BAD_STATE;
    s->merge_policy = policy;
    return FSMN_OK;
}

int r1_adla_enable_separated_first_word(r1_adla_stream *s)
{
    return enable_separated_words(s, R1_CANDIDATE_SEPARATED_FIRST_WORD);
}

int r1_adla_enable_separated_words(r1_adla_stream *s)
{
    return enable_separated_words(s, R1_CANDIDATE_SEPARATED_WORDS);
}
#endif

int r1_adla_notify_gap(r1_adla_stream *s, uint64_t origin)
{
    if (!s || s->busy) {
        return FSMN_BAD_STATE;
    }
    const uint64_t end = s->bytes / 2 + s->bytes % 2;
    if (end > UINT64_MAX - s->origin || origin < s->origin + end) {
        return FSMN_RANGE_ERROR;
    }
    return r1_adla_reset(s, origin);
}

int r1_adla_get_pcm_clock(const r1_adla_stream *s, r1_adla_pcm_clock *clock)
{
    if (!s || !clock)
        return FSMN_BAD_ARGUMENT;
    if (s->busy || s->phase == 2)
        return FSMN_BAD_STATE;
    *clock = (r1_adla_pcm_clock){s->segment, s->origin, s->origin + s->bytes / 2};
    return FSMN_OK;
}

int r1_adla_destroy(r1_adla_stream *s)
{
    if (!s || s->busy) {
        return FSMN_BAD_STATE;
    }
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    r1_adla_terminal_worker_destroy(s->terminal);
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    free(s->terminal_history);
    free(s->terminal_cache);
#endif
#endif
    const int rc = s->npu ? amlnn_destroy(s->npu) : 0;
    r1_adla_model_release(s->model);
    free(s);
    return rc ? FSMN_BACKEND_ERROR : FSMN_OK;
}

int r1_adla_get_stats(const r1_adla_stream *s, r1_adla_stats *stats)
{
    if (!s || !stats) {
        return FSMN_BAD_ARGUMENT;
    }
    *stats = (r1_adla_stats){s->frames, s->events, s->bytes, s->model->bytes,
                            allocation_size(s->frame_fn)};
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    if (s->terminal)
        stats->state_bytes += r1_adla_terminal_worker_bytes();
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    if (s->terminal_history)
        stats->state_bytes += TERMINAL_HISTORY * sizeof(*s->terminal_history);
    if (s->terminal_cache)
        stats->state_bytes += sizeof(*s->terminal_cache);
#endif
#endif
    return FSMN_OK;
}

#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
int r1_adla_enable_terminal_pcm(r1_adla_stream *s)
{
    if (!s || s->busy || s->phase)
        return FSMN_BAD_STATE;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    if (s->terminal_cache)
        return FSMN_BAD_STATE;
#endif
    if (!s->terminal)
        s->terminal = r1_adla_terminal_worker_create();
    return s->terminal ? FSMN_OK : FSMN_BACKEND_ERROR;
}

int r1_adla_offer_terminal_pcm(r1_adla_stream *s, const fsmn_event *key,
    uint64_t observed_end, const int16_t *pcm, size_t samples, size_t acoustic_end)
{
    if (!s || s->busy || s->phase || !key || !s->terminal || key->segment != s->segment ||
        key->model_frame < s->frames || key->first_token_frame > key->model_frame ||
        key->dependency_end_sample < s->origin || observed_end < s->origin ||
        observed_end - s->origin > s->bytes / 2 || samples > observed_end - s->origin)
        return 0;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    if (s->terminal_history)
        return 0;
#endif
    return r1_adla_terminal_worker_offer(s->terminal, key, pcm, samples, acoustic_end);
}

#ifdef R1_ADLA_RESEARCH_K1_FORWARD
int r1_adla_enable_forward_terminal_pcm(r1_adla_stream *s)
{
    if (!s || s->busy || s->phase || s->bytes)
        return FSMN_BAD_STATE;
    if (s->terminal_history)
        return s->terminal_cache ? FSMN_BAD_STATE : FSMN_OK;
    int16_t *history = malloc(TERMINAL_HISTORY * sizeof(*history));
    if (!history)
        return FSMN_BACKEND_ERROR;
    int rc = r1_adla_enable_terminal_pcm(s);
    if (rc) {
        free(history);
        return rc;
    }
    s->terminal_history = history;
    return FSMN_OK;
}

int r1_adla_enable_forward_terminal_cache(r1_adla_stream *s)
{
    if (!s || s->busy || s->phase || s->bytes || s->terminal)
        return FSMN_BAD_STATE;
    if (s->terminal_cache)
        return FSMN_OK;
    int16_t *history = malloc(TERMINAL_HISTORY * sizeof(*history));
    terminal_frame_cache *cache = calloc(1, sizeof(*cache));
    if (!history || !cache) {
        free(history);
        free(cache);
        return FSMN_BACKEND_ERROR;
    }
    r1_terminal_pcm_init(&cache->scorer);
    s->terminal_history = history;
    s->terminal_cache = cache;
    return FSMN_OK;
}

int r1_adla_get_forward_terminal_pcm_stats(const r1_adla_stream *s, r1_adla_terminal_pcm_stats *stats)
{
    if (!s || !stats)
        return FSMN_BAD_ARGUMENT;
    if (s->busy || !s->terminal_history)
        return FSMN_BAD_STATE;
    *stats = s->terminal_stats;
    if (s->terminal_cache)
        return FSMN_OK;
    r1_adla_terminal_timing timing = {0};
    r1_adla_terminal_worker_timing(s->terminal, &timing);
    stats->job_segment = timing.segment;
    stats->job_frame = timing.frame;
    stats->submitted_ns = timing.submitted_ns;
    stats->started_ns = timing.started_ns;
    stats->finished_ns = timing.finished_ns;
    return FSMN_OK;
}
#endif
#endif

int r1_adla_get_last_profile(r1_adla_stream *s, uint64_t *hardware_us, uint64_t *software_us)
{
    if (!s || !hardware_us || !software_us) {
        return FSMN_BAD_ARGUMENT;
    }
    if (s->busy || !s->profile_enabled || !s->frames) {
        return FSMN_BAD_STATE;
    }
    amlnn_profiling_data profile = {0};
    if (amlnn_query(s->npu, AMLNN_QUERY_PERF_DETAIL, &profile, sizeof(profile))) {
        return FSMN_BACKEND_ERROR;
    }
    *hardware_us = profile.us_elapsed_in_hw_op;
    *software_us = profile.us_elapsed_in_sw_op;
    return FSMN_OK;
}
