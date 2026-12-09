#include "v7_ctc_path_mean.h"

#include <math.h>
#include <string.h>

#define PATH_MEAN_MAGIC UINT32_C(0x504d4331)

static double log_add(double left, double right)
{
    double maximum;
    if (left == -INFINITY) return right;
    if (right == -INFINITY) return left;
    maximum = left > right ? left : right;
    return maximum + log1p(exp(-fabs(left - right)));
}

static uint64_t choose_small(uint32_t n, uint32_t k)
{
    uint64_t value = 1u;
    uint32_t i;
    if (k > n) return 0u;
    if (k > n - k) k = n - k;
    /* Called only with n<=259, k<=6. Each multiply/divide is exact integer
     * arithmetic and its product is safely below UINT64_MAX. */
    for (i = 1u; i <= k; ++i) value = value * (n - k + i) / i;
    return value;
}

int en_v7_ctc_path_mean_counts(uint32_t n, uint64_t *full, uint64_t *partial)
{
    uint64_t f, p;
    if (!full || !partial || n > EN_V7_CTC_PATH_MEAN_MAX_WINDOW)
        return EN_V7_CTC_PATH_MEAN_INVALID;
    f = choose_small(n + 3u, 6u);
    p = 1u + choose_small(n + 1u, 2u) + choose_small(n + 2u, 4u);
    *full = f;
    *partial = p;
    return EN_V7_CTC_PATH_MEAN_OK;
}

size_t en_v7_ctc_path_mean_state_bytes(void) { return sizeof(en_v7_ctc_path_mean_state); }

int en_v7_ctc_path_mean_validate(const char *identity,
                                const en_v7_ctc_path_mean_parameters *p)
{
    return identity && strcmp(identity, EN_V7_CTC_PATH_MEAN_IDENTITY) == 0 &&
           p && p->min_window_frames >= 3u &&
           p->max_window_frames >= p->min_window_frames &&
           p->max_window_frames <= EN_V7_CTC_PATH_MEAN_MAX_WINDOW &&
           p->cooldown_samples <= UINT64_MAX / 2u &&
           isfinite(p->score_threshold) && p->score_threshold > 0.0 &&
           isfinite(p->min_complete_margin) && p->min_complete_margin >= 0.0
           ? EN_V7_CTC_PATH_MEAN_OK : EN_V7_CTC_PATH_MEAN_INVALID;
}

int en_v7_ctc_path_mean_init(en_v7_ctc_path_mean_state *s, const char *identity,
                            uint32_t keyword_id, const en_v7_ctc_path_mean_parameters *p)
{
    en_v7_ctc_path_mean_parameters checked;
    if (!s || keyword_id < 1u || keyword_id > 2u ||
        en_v7_ctc_path_mean_validate(identity, p) != EN_V7_CTC_PATH_MEAN_OK)
        return EN_V7_CTC_PATH_MEAN_INVALID;
    checked = *p; /* p may alias the current parameters during reset. */
    memset(s, 0, sizeof(*s));
    s->magic = PATH_MEAN_MAGIC;
    s->keyword_id = keyword_id;
    s->parameters = checked;
    return EN_V7_CTC_PATH_MEAN_OK;
}

int en_v7_ctc_path_mean_reset(en_v7_ctc_path_mean_state *s)
{
    uint64_t count;
    int status;
    if (!s || s->magic != PATH_MEAN_MAGIC) return EN_V7_CTC_PATH_MEAN_INVALID;
    count = s->event_count;
    status = en_v7_ctc_path_mean_init(s, EN_V7_CTC_PATH_MEAN_IDENTITY, s->keyword_id, &s->parameters);
    if (status == EN_V7_CTC_PATH_MEAN_OK) s->event_count = count;
    return status;
}

int en_v7_ctc_path_mean_discontinuity(en_v7_ctc_path_mean_state *s, uint64_t next_sample)
{
    if (!s || s->magic != PATH_MEAN_MAGIC) return EN_V7_CTC_PATH_MEAN_INVALID;
    if (s->clock_initialized && next_sample <= s->last_sample) return EN_V7_CTC_PATH_MEAN_CLOCK;
    s->window_count = 0u;
    s->clock_initialized = 1u;
    s->after_discontinuity = 1u;
    s->last_sample = next_sample;
    s->cooldown_until = 0u;
    return EN_V7_CTC_PATH_MEAN_OK;
}

int en_v7_ctc_path_mean_accept(en_v7_ctc_path_mean_state *s, const float logits[4],
                              uint64_t clock, en_v7_ctc_path_mean_event *out)
{
    static const unsigned labels[7] = {0u, 1u, 0u, 2u, 0u, 3u, 0u};
    double relative[4];
    unsigned n, j, count;
    en_v7_ctc_path_mean_event result;
    if (!s || !logits || !out || s->magic != PATH_MEAN_MAGIC) return EN_V7_CTC_PATH_MEAN_INVALID;
    if (s->clock_initialized && (clock <= s->last_sample ||
        (!s->after_discontinuity && clock - s->last_sample != EN_V7_CTC_PATH_MEAN_HOP)))
        return EN_V7_CTC_PATH_MEAN_CLOCK;
    for (j = 0u; j < 4u; ++j) {
        if (!isfinite(logits[j])) return EN_V7_CTC_PATH_MEAN_NONFINITE;
        relative[j] = (double)logits[j] - (double)logits[0];
    }
    memset(&result, 0, sizeof(result));
    result.available_after_sample = clock;
    s->clock_initialized = 1u;
    s->after_discontinuity = 0u;
    s->last_sample = clock;
    if (clock < s->cooldown_until) {
        s->window_count = 0u;
        *out = result;
        return EN_V7_CTC_PATH_MEAN_OK;
    }
    count = s->window_count < s->parameters.max_window_frames
                ? s->window_count + 1u : s->window_count;
    for (n = count; n > 1u; --n) {
        const double *previous = s->paths[n - 2u];
        double *current = s->paths[n - 1u];
        for (j = 0u; j < 7u; ++j) {
            double total = previous[j];
            if (j > 0u) total = log_add(total, previous[j - 1u]);
            if (j == 3u || j == 5u) total = log_add(total, previous[j - 2u]);
            current[j] = total + relative[labels[j]];
        }
    }
    for (j = 0u; j < 7u; ++j) s->paths[0][j] = -INFINITY;
    s->paths[0][0] = 0.0;
    s->paths[0][1] = relative[1];
    s->window_count = count;
    for (n = s->parameters.min_window_frames; n <= count; ++n) {
        double *p = s->paths[n - 1u];
        double full = log_add(p[5], p[6]);
        double partial = p[0], full_mean, partial_mean, margin, score;
        uint64_t full_count, partial_count;
        for (j = 1u; j < 5u; ++j) partial = log_add(partial, p[j]);
        (void)en_v7_ctc_path_mean_counts(n, &full_count, &partial_count);
        full_mean = full - log((double)full_count);
        partial_mean = partial - log((double)partial_count);
        margin = full_mean - partial_mean;
        if (margin < s->parameters.min_complete_margin) continue;
        score = full_mean / (double)n;
        if (!result.score_available || score > result.score) {
            result.score_available = 1u;
            result.score = score;
            result.complete_margin = margin;
            result.window_frames = n;
            result.window_first_frame_sample = clock - (uint64_t)(n - 1u) * EN_V7_CTC_PATH_MEAN_HOP;
        }
    }
    if (result.score_available && result.score >= s->parameters.score_threshold) {
        result.detected = 1u;
        result.keyword_id = s->keyword_id;
        s->window_count = 0u;
        s->cooldown_until = s->parameters.cooldown_samples > UINT64_MAX - clock
                               ? UINT64_MAX : clock + s->parameters.cooldown_samples;
        if (s->event_count != UINT64_MAX) ++s->event_count;
    }
    *out = result;
    return EN_V7_CTC_PATH_MEAN_OK;
}
