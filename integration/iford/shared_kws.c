/* Single PCR02 wake worker. Vision retains device and MI_SYS ownership. */
#define _POSIX_C_SOURCE 200809L
#define IFORD_SHARED_CHANNEL
#include "shared_kws.h"
#include "pcm_ctc.h"
#include "ipu_client.h"
#include <pthread.h>
#include <stdatomic.h>
#ifdef IFORD_GATE49
#ifndef IFORD_GATE48
#error Gate49 requires the Gate48 path accumulator
#endif
#include "config49.h"
#include "confirm49.h"
static confirm49 confirmation;
#endif
#if defined(IFORD_GATE48) && (!defined(IFORD_GATE46) || defined(IFORD_GATE47))
#error Gate48 requires Gate46 without Gate47 decision rules
#endif
#if defined(IFORD_GATE47) || defined(IFORD_GATE48)
#define IFORD_FBANK47
#endif
#if defined(IFORD_GATE47) && !defined(IFORD_GATE46)
#error Gate47 requires Gate46
#endif
#if defined(IFORD_GATE46) && !defined(IFORD_GATE45)
#error Gate46 requires Gate45
#endif
#ifdef IFORD_GATE45
#ifndef IFORD_GATE44B
#error Gate45 requires the Gate44B baseline
#endif
#ifdef IFORD_HDI45
#include "hdi_ai.h"
#endif
#endif

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
/* Only the worker and its shutdown path take loader_lock. Loading and
 * device teardown serialize on lock, never on the PCM queue mutex. */
static pthread_mutex_t loader_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_t loader;
static int loading, loaded_channel;
static atomic_int done_loading;
static int vision_ready, active;
static MI_IPU_CHN channel;
static r5_pcm pcm;
#ifdef IFORD_GATE42
#if !defined(IFORD_GATE41) || !defined(IFORD_RESEARCH_CASCADE)
#error Gate42 needs Gate41 and the shared verifier
#endif
static unsigned late_run;
#ifdef IFORD_GATE42B
static unsigned skipped_input;
#endif
#endif
#if defined(IFORD_JOINT37) && !defined(IFORD_WORD35)
#error IFORD_JOINT37 requires IFORD_WORD35
#endif
#ifdef IFORD_WORD35
#include "word35.h"
static word35_state word_state;
#endif
#ifdef IFORD_SIX_TRIAL
static float context[FEATURES];
static unsigned competition_run;
#endif
#ifdef IFORD_COMPETITION_TRIAL
#include "competition.h"
static competition_state acoustic;
#endif
static MI_IPU_SubNet_InputOutputDesc_t desc;

MI_S32 __real_MI_IPU_CreateCHN(MI_IPU_CHN *, MI_IPUChnAttr_t *, SerializedReadFunc, char *);
MI_S32 __real_MI_IPU_DestroyDevice(void);
#ifdef IFORD_RESEARCH_CASCADE
#include <stdlib.h>
#include "cascade_ipu.h"
#ifdef IFORD_GATE43
#ifndef IFORD_GATE42B
#error Gate43 requires Gate42B
#endif
#include "stream_ipu43.h"
#endif
#endif

MI_S32 __wrap_MI_IPU_CreateCHN(MI_IPU_CHN *ch, MI_IPUChnAttr_t *attr,
                               SerializedReadFunc read_fn, char *path) {
    pthread_mutex_lock(&lock);
    MI_S32 rc = __real_MI_IPU_CreateCHN(ch, attr, read_fn, path);
    if (!rc) vision_ready = 1;
    pthread_mutex_unlock(&lock);
    return rc;
}

static void release_channel(void) {
#ifdef IFORD_GATE43
    s43_close();
#endif
#ifdef IFORD_RESEARCH_CASCADE
    detach_verify();
#endif
    if (active) {
        FAILED(MI_IPU_DestroyCHN(channel));
        active = 0;
    }
}

MI_S32 __wrap_MI_IPU_DestroyDevice(void) {
    pthread_mutex_lock(&lock);
    vision_ready = 0;
    release_channel();
    MI_S32 rc = __real_MI_IPU_DestroyDevice();
    pthread_mutex_unlock(&lock);
    return rc;
}

void shared_kws_close(void) {
    pthread_mutex_lock(&loader_lock);
    if (loading) {
        pthread_join(loader, NULL);
        loading = 0;
    }
    pthread_mutex_lock(&lock);
    release_channel();
    pthread_mutex_unlock(&lock);
    pthread_mutex_unlock(&loader_lock);
}

static void clear_history(void) {
#ifdef IFORD_GATE49
    memset(&confirmation,0,sizeof confirmation);
#endif
#ifdef IFORD_FBANK47
    memset(w47.tag,0,sizeof w47.tag);
    w47.computed=w47.reused=0;
#endif
#ifdef IFORD_GATE43
    if (stream_active && s43_init(&stream_state)) s43_close();
    stream_retry=0;
    memset(stream_last,0,sizeof stream_last);
    memset(stream_extra,0,sizeof stream_extra);
#endif
#ifdef IFORD_SIX_TRIAL
    memset(context,0,sizeof context);
    competition_run=0;
#endif
#ifdef IFORD_COMPETITION_TRIAL
    memset(&acoustic,0,sizeof acoustic);
#endif
#ifdef IFORD_RESEARCH_CASCADE
    staged = 0;
    cascade_reset(&pending);
#endif
    r5_reset(&pcm);
#ifdef IFORD_WORD35
    word_state = (word35_state){0};
    for (int i=0;i<80;++i) r5_push(&pcm,0);
#endif
    memset(state, 0, sizeof state);
}

static int open_channel(int background) {
    (void)background;
#if defined(IFORD_JOINT37) && !defined(IFORD_GATE38)
    static char path[] = "/customer/kws-ipu-1214/word37.img";
#elif defined(IFORD_GATE55)
    static char path[] = "/customer/kws-ipu-1214/word55.img";
#elif defined(IFORD_WORD35)
    static char path[] = "/customer/kws-ipu-1214/word35.img";
#elif defined(IFORD_SIX_TRIAL)
    static char path[] = "/customer/kws-ipu-1214/compact6.img";
#else
    static char path[] = "/customer/kws-ipu-1214/compact.img";
#endif
    MI_IPUChnAttr_t attr = {0};
    int rc = -1;
    pthread_mutex_lock(&lock);
#ifdef IFORD_RESEARCH_CASCADE
    uint64_t started = nanos(CLOCK_MONOTONIC);
    if (vision_ready && active && prepared) {
        prepared = 0;
        clear_history();
        rc = (int)channel;
        goto done;
    }
#endif
    if (!vision_ready || active) goto done;
    attr.u32InputBufDepth = attr.u32OutputBufDepth = 1;
    if (FAILED(__real_MI_IPU_CreateCHN(&channel, &attr, NULL, path))) goto done;
    active = 1;
#ifdef IFORD_GATE42
    late_run=0;
#ifdef IFORD_GATE42B
    skipped_input=0;
#endif
#endif
    if (FAILED(MI_IPU_GetInOutTensorDesc(channel, &desc)) ||
        desc.u32InputTensorCount != 2 || desc.u32OutputTensorCount != 2 ||
        !tensor(&desc.astMI_InputTensorDescs[0], INPUT_FRAMES, 32) ||
        !tensor(&desc.astMI_InputTensorDescs[1], CACHE_FRAMES, 64) ||
        !tensor(&desc.astMI_OutputTensorDescs[0], 2, OUTPUT_CLASSES) ||
        !tensor(&desc.astMI_OutputTensorDescs[1], CACHE_FRAMES, 64)) {
        release_channel();
        goto done;
    }
#ifdef IFORD_RESEARCH_CASCADE
    checks = matches = 0;
    refresh_limits(1);
    if (attach_verify() || ((background || !access("/tmp/pcr02-kws-selftest", F_OK)) && verify_silence())) {
        release_channel();
        goto done;
    }
#ifdef IFORD_GATE43
    s43_open();
#endif
    /* Keep a cold attach off the first IPU feed's 160 ms budget. The
     * existing worker handles the backlog with R1 until its next open. */
    uint64_t elapsed = nanos(CLOCK_MONOTONIC)-started;
    prepared = !background && elapsed > 100000000;
    cascade_log(prepared ? "warming" : "ready", 0, elapsed);
#ifdef IFORD_WORD35
#ifdef IFORD_GATE56
    static const char word_profile[] = "[KWS] profile=gate56 classes=11 pair=50,50 " PROFILE49 "\n";
#elif defined(IFORD_GATE55)
    static const char word_profile[] = "[KWS] profile=gate55 classes=11 pair=50,70 " PROFILE49 "\n";
#elif defined(IFORD_GATE52)
    static const char word_profile[] = "[KWS] profile=gate52 " PROFILE49 " head2=3407\n";
#elif defined(IFORD_GATE50)
    static const char word_profile[] = "[KWS] profile=gate50 " PROFILE49 " joint_word=0.98 joint_soft=0.40\n";
#elif defined(IFORD_GATE49)
    static const char word_profile[] = "[KWS] profile=gate49 " PROFILE49 "\n";
#elif defined(IFORD_GATE48)
    static const char word_profile[] = "[KWS] profile=gate48 soft_path=0.65 cache=1\n";
#elif defined(IFORD_GATE47)
    static const char word_profile[] = "[KWS] profile=gate47 repeat_support=0.60 adjacent=0.70\n";
#elif defined(IFORD_GATE46)
    static const char word_profile[] = "[KWS] profile=gate46 stream_ms=300 temporal=3 word46=0.999\n";
#elif defined(IFORD_GATE45)
    static const char word_profile[] = "[KWS] profile=gate45 stream_ms=300 overlay=0.60,0.70 repeat=0.45,0.30,0.50\n";
#elif defined(IFORD_GATE44B)
    static const char word_profile[] = "[KWS] profile=gate44b stream_ms=300 overlay=0.60,0.70 repeat=0.45,0.30,0.50\n";
#elif defined(IFORD_GATE44)
    static const char word_profile[] = "[KWS] profile=gate44 stream_ms=300 overlay=0.60,0.70 pair_min=0.25 seq_min=0.55\n";
#elif defined(IFORD_GATE43)
    static const char word_profile[] = "[KWS] profile=gate43 stream_ms=300 overlay=0.60,0.70\n";
#elif defined(IFORD_GATE42B)
    static const char word_profile[] = "[KWS] profile=gate42b classes=9 cache=126 confirm_ms=240 scan_ms=600 soft=0.75 correct=0.60\n";
#elif defined(IFORD_GATE42)
    static const char word_profile[] = "[KWS] profile=gate42 classes=9 cache=126 confirm_ms=240 scan_ms=600 soft=0.75 correct=0.60\n";
#elif defined(IFORD_GATE41)
    static const char word_profile[] = "[KWS] profile=gate41 classes=9 cache=126 confirm_ms=240 scan_ms=600\n";
#elif defined(IFORD_GATE40)
    static const char word_profile[] = "[KWS] profile=gate40 classes=9 cache=126 confirm_ms=240 rescue=0.35,0.40\n";
#elif defined(IFORD_GATE39)
    static const char word_profile[] = "[KWS] profile=gate39 classes=9 cache=126 confirm_ms=240\n";
#elif defined(IFORD_GATE38)
    static const char word_profile[] = "[KWS] profile=gate38 classes=9 cache=126 confirm_ms=240\n";
#elif defined(IFORD_JOINT37)
    static const char word_profile[] = "[KWS] profile=joint37 classes=9 cache=126 confirm_ms=240\n";
#else
    static const char word_profile[] = "[KWS] profile=word35 classes=9 cache=126 confirm_ms=240\n";
#endif
    log_line(word_profile,sizeof word_profile-1);
#ifdef IFORD_SCAN56_CALIBRATED
#ifdef IFORD_GATE57
    static const char scan_profile[] = "[KWS] repeat_scan=calibrated57 classes=9\n";
#else
    static const char scan_profile[] = "[KWS] repeat_scan=calibrated56\n";
#endif
    log_line(scan_profile,sizeof scan_profile-1);
#endif
#endif
#ifdef IFORD_WORD_TRIAL
#if defined(IFORD_ACOUSTIC_TRIAL) && defined(IFORD_SEQUENCE_TRIAL)
    static const char profile[] = "[KWS] profile=acoustic28 classes=6 sequence=ctc whole_word=1\n";
#elif defined(IFORD_SOFT_TRIAL) && defined(IFORD_RECALL_TRIAL)
    static const char profile[] = "[KWS] profile=recall26 classes=6 repeat_score=soft frames=13\n";
#else
    static const char profile[] = "[KWS] profile=word24 classes=6 repeat_score=paired frames=13\n";
#endif
    log_line(profile, sizeof profile-1);
#endif
    if (prepared) goto done;
#endif
    clear_history();
    rc = (int)channel;
done:
    pthread_mutex_unlock(&lock);
    return rc;
}

int shared_kws_open(void) { return open_channel(0); }

static void *load_channel(void *unused) {
    (void)unused;
    loaded_channel = open_channel(1);
    atomic_store_explicit(&done_loading, 1, memory_order_release);
    return NULL;
}

int shared_kws_poll_open(void) {
    int rc = -2;
    pthread_mutex_lock(&loader_lock);
    if (!loading) {
        atomic_store_explicit(&done_loading, 0, memory_order_relaxed);
        if (pthread_create(&loader, NULL, load_channel, NULL)) rc = -1;
        else loading = 1;
    } else if (atomic_load_explicit(&done_loading, memory_order_acquire)) {
        pthread_join(loader, NULL);
        loading = 0;
        rc = loaded_channel;
        if (rc >= 0) {
            pthread_mutex_lock(&lock);
            if (!active || !vision_ready || (int)channel != rc) rc = -1;
            pthread_mutex_unlock(&lock);
        }
    }
    pthread_mutex_unlock(&loader_lock);
    return rc;
}

int shared_kws_feed(const void *data, size_t bytes, uint64_t due, int reset, shared_result *out) {
    int rc = -1;
    if (!data || !out || bytes != 1280 || !due) return -1;
    *out = (shared_result){0};
    pthread_mutex_lock(&lock);
#ifdef IFORD_GATE42
    /* Expired detections never dispatch. */
    if (!active || nanos(CLOCK_MONOTONIC)-due > 320000000) goto done;
#else
    if (!active || nanos(CLOCK_MONOTONIC)-due > 160000000) goto done;
#endif
#ifdef IFORD_RESEARCH_CASCADE
    if (prepared) goto done;
#endif
#ifdef IFORD_GATE42B
    /* Feeding an already expired block to a busy IPU grows the backlog.
     * Preserve the same maximum age and streak as a late completion. */
    uint64_t input_age=nanos(CLOCK_MONOTONIC)-due;
    if (input_age>160000000) {
        if (++late_run<=4 && input_age<=320000000) {
            skipped_input++;
            rc=0;
        }
        goto done;
    }
    if (skipped_input) {
        char line[128];
        int len=snprintf(line,sizeof line,"%lld [KWS] resync skipped_pcm=%u late_run=%u\n",
                         (long long)time(NULL),skipped_input,late_run);
        log_line(line,len);
        skipped_input=0;
        reset=1;
    }
#endif
    if (reset) clear_history();
#ifdef IFORD_RESEARCH_CASCADE
    if (pending.blocks && pending.blocks % 25 == 0) refresh_limits(0);
#ifdef IFORD_WORD35
    unsigned strong=0,mask=0;
#else
    unsigned char tokens[2] = {0};
    unsigned count = 0, strong = 0;
    uint64_t strong_end = 0;
    unsigned reason = R5_NONE, proposed = 0;
    float observed = -1;
#endif
#endif
#ifdef IFORD_GATE39
    unsigned input_sum=0;
#endif
    for (unsigned i = 0; i < 640; ++i) {
        int16_t sample;
        memcpy(&sample, (const unsigned char *)data + 2*i, sizeof sample);
#ifdef IFORD_GATE39
        gate_input(&word_state,sample,&input_sum);
#endif
        int full = r5_push(&pcm, sample);
        if (full < 0) goto done;
        if (!full) continue;
        float scores[LOGITS];
        uint64_t elapsed;
#ifdef IFORD_SIX_TRIAL
        memcpy(context+11*32,pcm.block,sizeof pcm.block);
        if (invoke(channel,context,scores,&elapsed)) goto done;
        memmove(context,context+64,11*32*sizeof(float));
#else
        if (invoke(channel, pcm.block, scores, &elapsed)) goto done;
#endif
#ifdef IFORD_WORD35
#ifdef IFORD_JOINT37
        unsigned was_weak=word_state.weak;
#ifdef IFORD_GATE40
        uint64_t previous_due=word_state.due;
#endif
#endif
        mask=word35_step(&word_state,scores,&out->confidence);
#ifdef IFORD_GATE40
        /* A new due block changes the origin of the staged FSMN window. */
        if (previous_due!=word_state.due) staged=0;
#endif
#ifdef IFORD_GATE39
        if (input_sum/640 > word_state.block_mean_max)
            word_state.block_mean_max=input_sum/640;
        if (word_state.frame%150==0) {
            word35_state *s=&word_state;
#ifdef IFORD_GATE42
            heads41 *h=&s->heads;
            if (h->recent_scans || h->recent_correctable || h->soft_max[0] || h->soft_max[1] ||
                h->hard_max[0] || h->hard_max[1]) {
                char line[160];
                int n=snprintf(line,sizeof line,
                    "%lld [KWS] verify3s scans=%u conflict=%u hard=%.3f,%.3f soft=%.3f,%.3f\n",
                    (long long)time(NULL),h->recent_scans,h->recent_correctable,
                    h->hard_max[0],h->hard_max[1],h->soft_max[0],h->soft_max[1]);
                if (n>0 && (size_t)n<sizeof line) log_line(line,n);
                h->recent_scans=h->recent_correctable=0;
                h->soft_max[0]=h->soft_max[1]=h->hard_max[0]=h->hard_max[1]=0;
            }
#endif
            if (s->pair_max[0]>=.15f || s->pair_max[1]>=.15f || s->primary_count ||
                s->rescue_count || s->recheck_count || s->block_mean_max>=256 ||
                s->input_clips || s->frame%1500==0) {
                char line[256];
                int n=snprintf(line,sizeof line,
                    "%lld [KWS] peak3s pair=%.3f,%.3f gate=%.3f,%.3f primary=%u rescue=%u recheck=%u pcm_peak=%u max_ma40=%u clips=%u\n",
                    (long long)time(NULL),s->pair_max[0],s->pair_max[1],
                    1.f/(1.f+expf(-s->gate_max[0])),1.f/(1.f+expf(-s->gate_max[1])),
                    s->primary_count,s->rescue_count,s->recheck_count,
                    s->input_peak,s->block_mean_max,s->input_clips);
                log_line(line,n);
            }
            s->pair_max[0]=s->pair_max[1]=0;
            s->primary_count=s->rescue_count=s->recheck_count=0;
            s->input_peak=s->block_mean_max=s->input_clips=0;
        }
#endif
#ifdef IFORD_JOINT37
        if (was_weak && !word_state.weak) staged=0;
#endif
#else
        for (unsigned j = 0; j < 2; ++j) {
#ifdef IFORD_RESEARCH_CASCADE
            int other=0;
            const float *row=scores+j*OUTPUT_CLASSES;
#ifdef IFORD_SIX_TRIAL
            other=six_other(&competition_run,row);
#endif
#ifdef IFORD_COMPETITION_TRIAL
            other=competition_step(&acoustic,pcm.block+32*j,scores+5*j);
#endif
            if (count >= 2) goto done;
            unsigned best = 0;
            for (unsigned k=1; k<5; ++k)
                if (row[k] > row[best]) best = k;
            tokens[count++] = cascade_evidence(row, best);
            int onset = best == 4 && pcm.decoder.previous != best;
            uint64_t end = 400 + (uint64_t)pcm.decoder.frame * 320;
            unsigned id = r5_scored_class(&pcm.decoder,row,limits,&out->confidence,other);
#ifdef IFORD_ACOUSTIC_TRIAL
            acoustic_step(&pending,row,pcm.decoder.reason==R5_TIMING && pcm.decoder.proposed &&
                pcm.decoder.minimum>=limits[pcm.decoder.proposed-1] ? pcm.decoder.proposed : 0);
#endif
            if (id) { strong = id; strong_end = end; }
            if (onset) {
                const r5_decoder *d = &pcm.decoder;
                proposed = d->proposed;
                reason = d->reason;
                observed = proposed ? d->minimum :
                    fminf(d->confidence[1],fminf(d->confidence[2],d->confidence[3]));
            }
#else
            uint64_t end = 400 + (uint64_t)pcm.decoder.frame * 320;
            unsigned id = r5_scored(&pcm.decoder, scores + j*5, NULL, &out->confidence);
            if (id) { out->word = id; out->end = end; }
#endif
        }
#endif
        pcm.pending = 0;
    }
#ifdef IFORD_RESEARCH_CASCADE
    int16_t block[CASCADE_BLOCK];
    memcpy(block, data, sizeof block);
#ifdef IFORD_WORD35
    cascade_push(&pending,block,NULL,0);
#ifdef IFORD_GATE41
    heads41 *branch=&word_state.heads;
    unsigned request=h41_schedule(branch,pending.blocks-1,input_sum/640,
                                  mask || word_state.word,&staged);
    if (branch->pending) {
        unsigned left=(unsigned)(branch->due+1-pending.blocks);
        if (!left || left>6 || stage_window(left,NULL)<0) goto done;
    } else if (request) {
        mask=request;
        branch->scans+=request==3;
        branch->learned+=request!=3;
        out->confidence=-1;
    } else
#endif
    /* Amortize the R1 frontend across the six trailing blocks. Discard
     * speculative features if the candidate later qualifies for bypass. */
    if (word_state.word && word_state.peak<limits[word_state.word-1]) {
        unsigned left=(unsigned)(word_state.due+1-pending.blocks);
        if (!left || left>6 || stage_window(left,NULL)<0) goto done;
    } else if (!mask) staged=0;
    if (mask && mask<=2 && out->confidence>=limits[mask-1]) strong=mask;
    out->word=strong;
    uint64_t strong_end=pending.blocks*CASCADE_BLOCK;
#else
#ifdef IFORD_K2_REPEAT_TRIAL
    unsigned speculative = pending.isolated;
#endif
    unsigned mask = cascade_push(&pending, block, tokens, count);
#ifdef IFORD_K2_REPEAT_TRIAL
    /* A replaced proposal changes the start of the eventual PCM window. */
    if (speculative && !pending.isolated && !mask) staged = 0;
#endif
    out->word = cascade_direct(&pending, strong);
    if (!mask && !pending.countdown) staged = 0;
    if (pending.countdown && stage_window(pending.countdown, NULL) < 0) goto done;
    if (!out->word && proposed)
        candidate_log(0,proposed,reason == R5_LOW ? "low" :
                      reason == R5_TIMING ? "timing" : "cooldown",observed,limits[proposed-1]);
    else if (!out->word && pending.proposed)
        candidate_log(0,pending.proposed,"partial",observed,-1);
#endif
#ifdef IFORD_GATE43
    float stream_score=0;
#ifdef IFORD_GATE44B
    unsigned previous_calls=stream_calls;
#endif
    unsigned streaming=s43_step(data,due,mask && !out->word,&stream_score);
#ifdef IFORD_GATE47
    scan47=0;
#endif
#ifdef IFORD_GATE44B
    if (previous_calls!=stream_calls)
        repeat_observe(branch,0,pending.blocks,word_state.pair44,stream_state.sequence);
#endif
#ifdef IFORD_GATE44
    /* A late periodic scan must not consume the next input's latency budget.
     * Explicit candidates, direct hits and continuous state still advance. */
    if (skip_opportunistic(mask,branch->source,nanos(CLOCK_MONOTONIC)-due)) {
        mask=0;
        staged=0;
        ++pressure_skips;
    }
#endif
#endif
    if (out->word) {
        staged = 0;
        out->end = strong_end;
    }
    else if (mask) {
        uint64_t start = nanos(CLOCK_MONOTONIC);
        int status = verify_candidate(mask, due, out);
        ++checks;
        if (!status && out->word) ++matches;
        if (status || out->word || checks == 1 || !(checks % 64))
            cascade_log("verify", status, nanos(CLOCK_MONOTONIC)-start);
#ifdef IFORD_GATE42
        if (status==1) goto expired;
#endif
        if (status) goto done;
    }
#ifdef IFORD_GATE41
#ifdef IFORD_GATE42
    if (nanos(CLOCK_MONOTONIC)-due > 160000000) goto expired;
#endif
    if (out->word && !h41_accept(branch,pending.blocks,out->word)) {
        ++branch->duplicates;
        out->word=0;
    }
    if (!(pending.blocks%750)) {
#ifdef IFORD_FBANK47
        char cache_log[128];
        int count47=snprintf(cache_log,sizeof cache_log,
            "%lld [KWS] fbank47 computed=%u reused=%u\n",
            (long long)time(NULL),w47.computed,w47.reused);
        if (count47>0 && (size_t)count47<sizeof cache_log) log_line(cache_log,count47);
#endif
        char summary[160];
        int len=snprintf(summary,sizeof summary,
            "%lld [KWS] branches blocks=%llu scans=%u learned=%u duplicates=%u\n",
            (long long)time(NULL),(unsigned long long)pending.blocks,
            branch->scans,branch->learned,branch->duplicates);
        if (len>0 && (size_t)len<sizeof summary) log_line(summary,len);
#ifdef IFORD_GATE44
        len=snprintf(summary,sizeof summary,"%lld [KWS] pressure44 skipped_scans=%u\n",
                     (long long)time(NULL),pressure_skips);
        if (len>0 && (size_t)len<sizeof summary) log_line(summary,len);
#ifdef IFORD_HDI45
        VSHDIAI_ProfileStatus_t status={.u32StructSize=sizeof status};
        int ret=VSHDIAI_GetProfileStatus(&status);
        char front[192];
        len=snprintf(front,sizeof front,
            "%lld [KWS] frontend45 rc=%d profile=%u/%u ready=%u warm=%u err=%d ref=%u echo=%u/%u gaps=%u p99_us=%u misses=%u\n",
            (long long)time(NULL),ret,status.u32ActiveProfile,status.u32DesiredProfile,
            status.u32Ready,status.u32Warmup,status.s32LastError,status.u32RefDelaySamples,
            status.u32EchoPathApplyCount,status.u32EchoPathApplyFailureCount,
            status.u32DiscontinuityCount,status.u32P99ProcessUs,status.u32DeadlineMissCount);
        if (len>0 && (size_t)len<sizeof front) log_line(front,len);
#endif
#endif
    }
#endif
#ifdef IFORD_GATE43
    /* Preserve the original branch's echo guard independently. */
    if (out->word && branch->source==H41_BASE) gate38_accepted(&word_state,out->word);
#ifdef IFORD_GATE44B
    int repeat44=!out->word && !streaming && stream_active &&
                 repeat_agrees(branch,pending.blocks,limits);
    if (repeat44) {
        streaming=2;
        stream_score=branch->repeat_score[1];
    }
#ifdef IFORD_GATE45
    unsigned source45=0;
    if (previous_calls!=stream_calls && !out->word && !streaming)
        streaming=rescue45(stream_state.temporal,stream_state.sequence,word_state.pair44,
                           limits,&source45,&stream_score);
#endif
#endif
#ifdef IFORD_GATE47
    unsigned source47=0;
    if (!out->word && !streaming) {
        unsigned k=stream_state.cross[1]>stream_state.cross[0];
        if (scan47>0) {
            streaming=2;
            stream_score=scan47;
            source47=1;
        } else if (previous_calls!=stream_calls && stream_state.cross[k]>=.70f &&
                   stream_state.cross[k]<=1.f && limits[k]<=(k?.70f:.50f) &&
                   limits[k+2]<=(k?.50f:.60f)) {
            streaming=k+1;
            stream_score=stream_state.cross[k];
            source47=2;
        }
    }
#endif
#ifdef IFORD_GATE49
    unsigned source49=0;
    float score49=0;
    int fresh49=previous_calls!=stream_calls;
    unsigned hit49=step49(&confirmation,pending.blocks,
                          fresh49 ? stream_state.soft : NULL,
                          fresh49 ? stream_state.temporal[3].word : NULL,
                          limits,&source49,&score49);
    if (!out->word && !streaming && hit49) {
        streaming=hit49;
        stream_score=score49;
    } else source49=0;
#elif defined(IFORD_GATE48)
    unsigned soft48=0;
    if (previous_calls!=stream_calls && !out->word && !streaming) {
        soft48=select48(stream_state.soft,limits,&stream_score);
        streaming=soft48;
    }
#endif
    unsigned addition=!out->word && streaming;
    if (addition) {
        out->word=streaming;
        out->confidence=stream_score;
        out->end=pending.blocks*CASCADE_BLOCK;
    }
    if (out->word) {
        unsigned k=out->word-1;
        if (stream_last[k] && pending.blocks-stream_last[k]<30 && (addition || stream_extra[k])) {
            ++branch->duplicates;
            out->word=0;
        } else {
            stream_last[k]=pending.blocks;
            stream_extra[k]=addition;
        }
    }
#endif
    if (out->word) {
#ifndef IFORD_GATE43
#ifdef IFORD_GATE41
        if (branch->source==H41_BASE) gate38_accepted(&word_state,out->word);
#elif defined(IFORD_GATE38)
        gate38_accepted(&word_state,out->word);
#endif
#endif
        char line[192];
        int direct = strong == out->word;
        float threshold=limits[out->word-1+(direct ? 0 : 2)];
        const char *stage=direct ? "direct" : "verify";
#ifdef IFORD_GATE41
        if (branch->source==H41_SCAN) stage="scan";
        if (branch->source==H41_LEARNED) stage="learned";
#ifdef IFORD_GATE42
        if (branch->source==H42_SCAN_SOFT) {
            stage="scan_soft";
            threshold=fmaxf(.75f,threshold);
        }
        if (branch->source==H42_CORRECTED) {
            stage="corrected";
            threshold=fmaxf(.60f,threshold);
        }
#endif
        if (branch->source==H41_SOFT) {
            stage="sequence";
            threshold=fmaxf(.60f,threshold);
        }
#endif
#ifdef IFORD_GATE43
        if (addition) {
            stage="stream";
            threshold=s43_floor(out->word-1);
#ifdef IFORD_GATE49
            if (source49) {
                stage=source49==1 ? "confirmed49" : "word49";
                threshold=source49==1 ? PATH49_MIN : WORD49_MIN;
#ifdef IFORD_GATE50
                if (source49==3) { stage="joint50"; threshold=WORD50_MIN; }
#endif
            }
#elif defined(IFORD_GATE48)
            if (soft48) { stage="soft48"; threshold=.65f; }
#endif
#ifdef IFORD_GATE44
            if (agreement44) {
                stage="agreement";
                threshold=.55f;
            }
#ifdef IFORD_GATE44B
            if (repeat44) {
                stage="repeat_agreement";
                threshold=.50f;
            }
#ifdef IFORD_GATE45
            if (source45) {
                stage=source45==PATH45 ? "path45" : source45==WORD45 ? "word45" : "pair45";
                threshold=source45==WORD45 ? .999f : .70f;
                if (source45==WORD46) { stage="word46"; threshold=.999f; }
#ifdef IFORD_GATE52
                if (source45==WORD46) stage="word52";
#endif
            }
#ifdef IFORD_GATE47
            if (source47) {
                stage=source47==1 ? "repeat47" : "adjacent47";
                threshold=source47==1 ? .50f : .70f;
            }
#endif
#endif
#endif
#endif
        }
#endif
        int n = snprintf(line,sizeof line,
#ifdef IFORD_GATE45
            "%lld [KWS] decision stage=%s word=%u confidence=%.6f threshold=%.3f\n",
#else
            "%lld [KWS] decision stage=%s word=%u confidence=%.6f threshold=%.2f\n",
#endif
            (long long)time(NULL),stage,out->word,
            out->confidence,threshold);
        log_line(line,n);
    }
#endif
#ifdef IFORD_GATE42
    if (nanos(CLOCK_MONOTONIC)-due > 160000000) {
expired:
        *out=(shared_result){0};
        uint64_t age=nanos(CLOCK_MONOTONIC)-due;
        if (++late_run<=4 && age<=320000000) {
            cascade_log("late_discard",0,age);
            rc=0;
        }
    } else {
        late_run=0;
        rc=0;
    }
#else
    if (nanos(CLOCK_MONOTONIC)-due <= 160000000) rc = 0;
#endif
done:
    pthread_mutex_unlock(&lock);
    return rc;
}
