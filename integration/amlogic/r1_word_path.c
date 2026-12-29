#include "r1_word_path.h"

#include <math.h>
#include <stddef.h>

#include "fsmn_detector.h"
#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
#include "r1_k2_recovery.h"
#endif

enum { NI, HAO, XIAO, WO, BLANK, HOUSE, WU, NOON, WATERY };
enum { MIN_AGE = 8, FIRST_K1_RIVAL = 2, FIRST_K2_RIVAL = 6 };
static const double strict_loss = 2.0;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
static const double forward_k1_loss = 4.0;
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
static const double soft_k2_loss = 4.0;
#endif

static const unsigned token_ids[R1_WORD_EVIDENCE] = {
    [NI] = 1027, [HAO] = 1401, [XIAO] = 1462, [WO] = 2093, [BLANK] = 0,
    [HOUSE] = 1479, [WU] = 1229, [NOON] = 1164, [WATERY] = 2599,
};

static const unsigned paths[][R1_WORD_STATES] = {
    {NI,BLANK,HAO,BLANK,XIAO,BLANK,WO},
    {XIAO,BLANK,WO,BLANK,XIAO,BLANK,WO},
    {NI,BLANK,HAO,BLANK,XIAO,BLANK,HOUSE},
    {NI,BLANK,HAO,BLANK,XIAO,BLANK,WU},
    {NI,BLANK,HAO,BLANK,XIAO,BLANK,NOON},
    {NI,BLANK,HAO,BLANK,XIAO,BLANK,WATERY},
    {XIAO,BLANK,WO,BLANK,XIAO,BLANK,HOUSE},
    {XIAO,BLANK,WO,BLANK,XIAO,BLANK,WU},
    {XIAO,BLANK,WO,BLANK,XIAO,BLANK,NOON},
    {XIAO,BLANK,WO,BLANK,XIAO,BLANK,WATERY},
    {XIAO,BLANK,HOUSE,BLANK,XIAO,BLANK,WO},
    {XIAO,BLANK,WU,BLANK,XIAO,BLANK,WO},
    {XIAO,BLANK,NOON,BLANK,XIAO,BLANK,WO},
    {XIAO,BLANK,WATERY,BLANK,XIAO,BLANK,WO},
};

static void advance_path(r1_word_path *path, unsigned word, unsigned slot,
                         unsigned age_limit)
{
    double peak_limit = strict_loss;
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    if (word == 0) {
        peak_limit = forward_k1_loss;
    }
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
    if (word == 1) {
        peak_limit = soft_k2_loss;
    }
#endif
    double (*cost)[R1_WORD_FRAMES] = path->cost[word];
    uint32_t (*peaks)[R1_WORD_FRAMES] = path->peaks[word];
    for (unsigned s = R1_WORD_STATES; s-- > 0;) {
        const unsigned token = paths[word][s];
        const double loss = path->losses[token][slot];
        const int skip_blank = s >= 2 && token != BLANK && token != paths[word][s - 2];
        /* Descending state and age retain every incoming cell until read. */
        for (unsigned age = age_limit; age; --age) {
            unsigned from = s;
            if (s && cost[s - 1][age - 1] < cost[from][age - 1]) {
                from = s - 1;
            }
            if (skip_blank && cost[s - 2][age - 1] < cost[from][age - 1]) {
                from = s - 2;
            }
            cost[s][age] = cost[from][age - 1] + loss;
            uint32_t positions = peaks[from][age - 1];
            /* A path above the acceptance cost cannot fall back below it. */
            if (token != BLANK && cost[s][age] <= peak_limit) {
                const unsigned shift = 8 * (s / 2);
                const unsigned old = (positions >> shift) & 0xffu;
                if (from != s || path->target_scores[token][slot] >= path->target_scores[token][old]) {
                    const uint32_t mask = UINT32_C(0xff) << shift;
                    positions = (positions & ~mask) | ((uint32_t)slot << shift);
                }
            }
            peaks[s][age] = positions;
        }
        cost[s][0] = s == 0 ? loss : INFINITY;
        peaks[s][0] = slot;
    }
}

static int plausible_spacing(uint32_t peaks, unsigned word)
{
    unsigned gaps[3];
    for (unsigned i = 0; i < 3; ++i) {
        const unsigned from = (peaks >> (8 * i)) & 0xffu;
        const unsigned to = (peaks >> (8 * (i + 1))) & 0xffu;
        gaps[i] = (to + R1_WORD_FRAMES - from) % R1_WORD_FRAMES;
        if (gaps[i] < 3 || gaps[i] > 14) {
            return 0;
        }
    }
    if (word == 0) {
        /* A long internal gap relative to the closing pair can splice a
         * greeting from background speech into a separate "xiao wo". */
        return gaps[1] <= gaps[2] + 4;
    }
    return gaps[0] <= gaps[2] + 5 && gaps[2] <= gaps[0] + 5;
}

static double rival_cost(const r1_word_path *path, unsigned word, unsigned end_slot, unsigned max_age)
{
    double cost[R1_WORD_STATES];
    for (unsigned s = 0; s < R1_WORD_STATES; ++s) {
        cost[s] = INFINITY;
    }
    unsigned slot = (end_slot + R1_WORD_FRAMES - max_age) % R1_WORD_FRAMES;
    /* Count back from the current endpoint to restrict admissible starts.
     * Once a start is admissible, only its cost matters for confirmation. */
    for (unsigned remaining = max_age + 1; remaining; --remaining) {
        for (unsigned s = R1_WORD_STATES; s-- > 1;) {
            const unsigned token = paths[word][s];
            double prior = fmin(cost[s], cost[s - 1]);
            if (s >= 2 && token != BLANK && token != paths[word][s - 2]) {
                prior = fmin(prior, cost[s - 2]);
            }
            cost[s] = prior + path->losses[token][slot];
        }
        const double loss = path->losses[paths[word][0]][slot];
        cost[0] = remaining > MIN_AGE ? loss : cost[0] + loss;
        slot = (slot + 1) % R1_WORD_FRAMES;
    }
    return cost[R1_WORD_STATES - 1];
}

static int wo_confirmed(const float *logits)
{
    for (unsigned token = 1; token < FSMN_VOCABULARY_SIZE; ++token) {
        if (token != token_ids[WO] && (double)logits[token_ids[WO]] - logits[token] < 3.0) {
            return 0;
        }
    }
    return 1;
}

static int can_supplement(const r1_word_path *path, unsigned word, uint64_t frame, uint64_t start)
{
    return frame >= path->next_allowed[word] && (!path->has_event || start > path->last_end);
}

static unsigned best_age(const r1_word_path *path, unsigned word, unsigned age_limit)
{
    const double *cost = path->cost[word][R1_WORD_STATES - 1];
    unsigned age = MIN_AGE;
    for (unsigned a = MIN_AGE + 1; a <= age_limit; ++a) {
        if (cost[a] < cost[age]) {
            age = a;
        }
    }
    return age;
}

static int confirm_path(const r1_word_path *path, unsigned word, double min_loss, double max_loss,
                        uint64_t frame, unsigned slot, unsigned age_limit, uint64_t *first)
{
    const unsigned age = best_age(path, word, age_limit);
    const double cost = path->cost[word][R1_WORD_STATES - 1][age];
    const uint64_t start = frame - age;
    if (cost <= min_loss || cost > max_loss || !can_supplement(path, word, frame, start) ||
        !plausible_spacing(path->peaks[word][R1_WORD_STATES - 1][age], word)) {
        return 0;
    }
    const unsigned lower = word == 0 ? FIRST_K1_RIVAL : FIRST_K2_RIVAL;
    const unsigned upper = word == 0 ? FIRST_K2_RIVAL : sizeof(paths) / sizeof(paths[0]);
    for (unsigned rival = lower; rival < upper; ++rival) {
        if (!(rival_cost(path, rival, slot, age_limit) - cost >= 4.0)) {
            return 0;
        }
    }
    *first = start;
    return (int)word + 1;
}

#ifdef R1_ADLA_RESEARCH_K1_FORWARD
static double add_log_mass(double a, double b)
{
    const double top = fmax(a, b);
    return isfinite(top) ? top + log1p(exp(fmin(a, b) - top)) : top;
}

static double forward_mass(const r1_word_path *path, unsigned pattern,
                           unsigned slot, unsigned age_limit)
{
    double sum[R1_WORD_STATES];
    for (unsigned s = 0; s < R1_WORD_STATES; ++s) {
        sum[s] = -INFINITY;
    }
    slot = (slot + R1_WORD_FRAMES - age_limit) % R1_WORD_FRAMES;
    /* Sum alignments ending now with the same admissible starts for every pattern. */
    for (unsigned remaining = age_limit + 1; remaining; --remaining) {
        for (unsigned s = R1_WORD_STATES; s-- > 1;) {
            const unsigned token = paths[pattern][s];
            double prior = add_log_mass(sum[s], sum[s - 1]);
            if (s >= 2 && token != BLANK && token != paths[pattern][s - 2]) {
                prior = add_log_mass(prior, sum[s - 2]);
            }
            sum[s] = prior - path->losses[token][slot];
        }
        if (remaining > MIN_AGE) {
            sum[0] = add_log_mass(sum[0], 0.0);
        }
        sum[0] -= path->losses[paths[pattern][0]][slot];
        slot = (slot + 1) % R1_WORD_FRAMES;
    }
    return sum[R1_WORD_STATES - 1];
}

static int confirm_k1_forward(const r1_word_path *path, uint64_t frame, unsigned slot,
                              unsigned age_limit, uint64_t *first)
{
    const unsigned age = best_age(path, 0, age_limit);
    const uint64_t start = frame - age;
    const uint32_t peaks = path->peaks[0][R1_WORD_STATES - 1][age];
    if (path->cost[0][R1_WORD_STATES - 1][age] > forward_k1_loss ||
        !can_supplement(path, 0, frame, start) ||
        !plausible_spacing(peaks, 0)) {
        return 0;
    }
    /* Require greeting evidence independent of the closing "xiao wo". */
    const unsigned hao_slot = (peaks >> 8) & 0xffu;
    double margin = 4.0;
    if (path->losses[HAO][hao_slot] >= path->losses[BLANK][hao_slot]) {
#ifdef R1_ADLA_RESEARCH_K1_WEAK_HAO
        const unsigned ni_slot = peaks & 0xffu;
        const unsigned xiao_slot = (peaks >> 16) & 0xffu;
        const double ending_margin = fmin(fmin(path->losses[HOUSE][slot], path->losses[WU][slot]),
                                           fmin(path->losses[NOON][slot], path->losses[WATERY][slot]));
        if (path->losses[BLANK][hao_slot] != 0.0 || path->losses[HAO][hao_slot] <= 0.0 ||
            path->losses[HAO][hao_slot] > 3.5 || path->losses[NI][ni_slot] != 0.0 ||
            path->losses[XIAO][xiao_slot] != 0.0 || ending_margin < 8.0) {
            return 0;
        }
        margin = 6.0;
#else
        return 0;
#endif
    }
    const double target = forward_mass(path, 0, slot, age_limit);
#ifdef R1_ADLA_RESEARCH_K1_WEAK_HAO
    if (margin > 4.0 && !(target - forward_mass(path, 1, slot, age_limit) >= margin)) {
        return 0;
    }
#endif
    for (unsigned rival = FIRST_K1_RIVAL; rival < FIRST_K2_RIVAL; ++rival) {
        if (!(target - forward_mass(path, rival, slot, age_limit) >= margin)) {
            return 0;
        }
    }
    *first = start;
    return 1;
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
static void track_repeat(r1_word_path *path, uint64_t frame, unsigned best,
                         const float *logits, int terminal)
{
    const unsigned previous = path->repeat_previous;
    path->repeat_previous = best;
    if (!best || best == previous) {
        return;
    }
    if (path->repeat_used == 5) {
        for (unsigned i = 1; i < 5; ++i) {
            path->repeat_peaks[i - 1] = path->repeat_peaks[i];
        }
        --path->repeat_used;
    }
    const unsigned i = path->repeat_used++;
    path->repeat_peaks[i].frame = frame;
    path->repeat_peaks[i].token = best;
    path->repeat_peaks[i].wo_contrast = best == token_ids[WO] ? r1_k2_wo_contrast(logits) : 0.0f;
    if (!terminal || path->repeat_used != 5) {
        return;
    }
    const unsigned expected[] = {XIAO, WO, WO, XIAO, WO};
    for (unsigned j = 0; j < 5; ++j) {
        if (path->repeat_peaks[j].token != token_ids[expected[j]]) {
            return;
        }
    }
    const uint64_t first = path->repeat_peaks[0].frame;
    const uint64_t wo = path->repeat_peaks[1].frame;
    const uint64_t duplicate = path->repeat_peaks[2].frame;
    const uint64_t second_xiao = path->repeat_peaks[3].frame;
    const uint64_t left = wo - first;
    const uint64_t right = frame - second_xiao;
    const uint64_t gap = second_xiao - duplicate;
    if (frame - first <= 40 && duplicate - wo <= 5 && left >= 3 && left <= 12 &&
        gap >= 3 && gap <= 14 && right >= 3 && right <= 12 &&
        left <= right + 5 && right <= left + 5 &&
        fmaxf(path->repeat_peaks[1].wo_contrast, path->repeat_peaks[2].wo_contrast) >= 3.0f) {
        path->repeat_pending = 1;
        path->repeat_first = first;
    }
}
#endif

#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
static int confirm_terminal_preview(const r1_word_path *path, unsigned word, uint64_t frame,
                                    unsigned slot, unsigned age_limit, uint64_t *first)
{
    double best = INFINITY;
    unsigned best_age = 0;
    for (unsigned age = MIN_AGE; age <= age_limit; ++age) {
        const unsigned prefix = path->cost[word][4][age - 1] < path->cost[word][5][age - 1] ? 4 : 5;
        const double cost = path->cost[word][prefix][age - 1];
        const uint32_t peaks = (path->peaks[word][prefix][age - 1] & UINT32_C(0x00ffffff)) |
                               ((uint32_t)slot << 24);
        if (cost <= 1.0 && cost < best && can_supplement(path, word, frame, frame - age) &&
            plausible_spacing(peaks, word)) {
            best = cost;
            best_age = age;
        }
    }
    if (!best_age)
        return 0;
    const unsigned previous = (slot + R1_WORD_FRAMES - 1) % R1_WORD_FRAMES;
    const double previous_wo = path->losses[WO][previous];
    if (previous_wo > 12.0 || path->losses[HOUSE][previous] - previous_wo < 2.0 ||
        path->losses[WU][previous] - previous_wo < 2.0 || path->losses[NOON][previous] - previous_wo < 2.0 ||
        path->losses[WATERY][previous] - previous_wo < 2.0)
        return 0;

    const double target = best + path->losses[WO][slot];
    const unsigned lower = word == 0 ? FIRST_K1_RIVAL : FIRST_K2_RIVAL;
    const unsigned upper = word == 0 ? FIRST_K2_RIVAL : sizeof(paths) / sizeof(paths[0]);
    for (unsigned rival = lower; rival < upper; ++rival) {
        if (rival_cost(path, rival, slot, age_limit) - target < 4.0)
            return 0;
    }
    if (rival_cost(path, 1 - word, slot, age_limit) - target < 4.0)
        return 0;
    *first = frame - best_age;
    return (int)word + 1;
}

int r1_word_path_step_with_preview(r1_word_path *path, uint64_t frame, unsigned best,
    const float *logits, int original, uint64_t *first, r1_word_preview_permit permit, void *user)
#else
int r1_word_path_step(r1_word_path *path, uint64_t frame, unsigned best,
                      const float *logits, int original, uint64_t *first)
#endif
{
    const unsigned slot = (unsigned)(frame % R1_WORD_FRAMES);
    const unsigned age_limit = frame < R1_WORD_FRAMES ? (unsigned)frame : R1_WORD_FRAMES - 1;
    for (unsigned token = 0; token < R1_WORD_EVIDENCE; ++token) {
        path->losses[token][slot] = (double)logits[best] - logits[token_ids[token]];
    }
    for (unsigned token = 0; token < R1_WORD_TOKENS; ++token) {
        path->target_scores[token][slot] = logits[token_ids[token]];
    }
    int keyword = 0;
#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
    if (permit && !original && age_limit >= MIN_AGE && best == token_ids[BLANK] &&
        path->losses[WO][slot] <= 8.0 && wo_confirmed(logits)) {
        for (unsigned word = 0; word < R1_WORD_TARGETS && !keyword; ++word)
            keyword = confirm_terminal_preview(path, word, frame, slot, age_limit, first);
        if (keyword && !permit(user, (unsigned)keyword, *first))
            keyword = 0;
    }
#endif
    for (unsigned word = 0; word < R1_WORD_TARGETS; ++word) {
        advance_path(path, word, slot, age_limit);
    }
    const int terminal = best == token_ids[WO] && age_limit >= MIN_AGE && wo_confirmed(logits);
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    const int forward_pending = path->forward_pending;
    path->forward_pending = 0;
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
    path->forward_emitted = 0;
#endif
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
    const int soft_pending = path->soft_pending;
    path->soft_pending = 0;
#endif
#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
    const int pending = path->repeat_pending;
    const uint64_t repeat_first = path->repeat_first;
    path->repeat_pending = 0;
    track_repeat(path, frame, best, logits, terminal);
#endif
    if (original) {
        const unsigned word = (unsigned)original - 1;
        path->next_allowed[word] = frame + FSMN_REFRACTORY_FRAMES;
        if ((path->supplemental_words & (1u << word)) && *first <= path->supplemental_end[word]) {
            return 0;
        }
        path->has_event = 1;
        path->last_end = frame;
        return original;
    }
    if (terminal) {
        for (unsigned word = 0; word < R1_WORD_TARGETS && !keyword; ++word) {
            keyword = confirm_path(path, word, -1.0, strict_loss, frame, slot, age_limit, first);
        }
    }
#ifdef R1_ADLA_RESEARCH_K2_REPEAT_PENDING
    if (!keyword && pending && can_supplement(path, 1, frame, repeat_first)) {
        keyword = 2;
        *first = repeat_first;
    }
#endif
#ifdef R1_ADLA_RESEARCH_K2_SOFT_PATH
    if (!keyword && soft_pending && can_supplement(path, 1, frame, path->soft_first)
#ifdef R1_ADLA_RESEARCH_K2_SOFT_RIVAL
        /* A deferred weak path can revisit a vowel the current blank frame contradicts. */
        && !(best == token_ids[BLANK] &&
             (logits[token_ids[HOUSE]] - logits[token_ids[WO]] > 6.0f ||
              logits[token_ids[WU]] - logits[token_ids[WO]] > 6.0f))
#endif
    ) {
        keyword = 2;
        *first = path->soft_first;
    }
    /* Give the normal detector the next frame before emitting a weaker K2. */
    if (!keyword && terminal &&
        confirm_path(path, 1, strict_loss, soft_k2_loss, frame, slot, age_limit, &path->soft_first)) {
        path->soft_pending = 1;
    }
#endif
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
    if (!keyword && !path->soft_pending && !path->repeat_pending) {
        if (forward_pending && can_supplement(path, 0, frame, path->forward_first)) {
            keyword = 1;
            *first = path->forward_first;
#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
            path->forward_emitted = 1;
#endif
        } else if (terminal && confirm_k1_forward(path, frame, slot, age_limit, &path->forward_first)) {
            path->forward_pending = 1;
        }
    }
#endif
    if (keyword) {
        const unsigned word = (unsigned)keyword - 1;
        path->has_event = 1;
        path->last_end = frame;
        path->supplemental_words |= 1u << word;
        path->supplemental_end[word] = frame;
        path->next_allowed[word] = frame + FSMN_REFRACTORY_FRAMES;
    }
    return keyword;
}

#ifdef R1_ADLA_RESEARCH_NATIVE_TERMINAL_PREVIEW
int r1_word_path_step(r1_word_path *path, uint64_t frame, unsigned best,
                      const float *logits, int original, uint64_t *first)
{
    return r1_word_path_step_with_preview(path, frame, best, logits, original, first, NULL, NULL);
}
#endif
