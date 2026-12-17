/* Research build only. Included by shared_kws.c under the same channel lock. */
#pragma once
#include "cascade.h"
#include "sha256.h"
#include <sys/stat.h>

int window_features(const unsigned char *, size_t, const double *, float *);
int window_chunk(const int16_t *, size_t, const double *, int, float *);
int window_scored(const float *, size_t, unsigned char *, float *);
int window_scored_tail(const float *, size_t, unsigned char *, float *, unsigned *);
static float limits[4] = CASCADE_DEFAULTS;

static cascade pending;
#ifndef IFORD_GATE46
static int16_t snapshot[CASCADE_WINDOW];
#endif
static float norm[800];
static double table[20960];
static MI_IPU_CHN verifier;
static int attached, prepared;
static unsigned checks, matches;
static size_t staged;
#ifdef IFORD_FBANK47
#include "window47.h"
#define window_chunk chunk47
#endif
#ifdef IFORD_GATE47
static float scan47;
#endif

/* Anchor every chunk to the eventual window start, even across ring wrap.
 * At countdown zero the complete input must match cascade_copy exactly. */
static int stage_window(unsigned left, float *dst) {
    size_t have = pending.filled;
    size_t future = left*CASCADE_BLOCK;
    size_t total = have+future < CASCADE_WINDOW ? have+future : CASCADE_WINDOW;
    size_t skip = have+future-total;
    if (skip > have || staged > have-skip) return -1;
    size_t take = (total-staged)/(left+1);
    if (take > have-skip-staged) take = have-skip-staged;
#ifdef IFORD_FBANK47
    if (!staged) {
        if (!pending.blocks) memset(w47.tag,0,sizeof w47.tag);
        w47.next=pending.blocks ? pending.blocks*CASCADE_BLOCK-have+skip : 0;
    }
#endif
#ifdef IFORD_GATE46
    /* Consume only the newly due slice under the channel lock. On ring wrap
     * keep the same filterbank and only export features after the second span. */
    size_t start = have==CASCADE_WINDOW ? pending.cursor : 0;
    size_t at = (start+skip+staged)%CASCADE_WINDOW;
    size_t first = CASCADE_WINDOW-at;
    int n;
    if (first<take) {
        n = window_chunk(pending.ring+at,first,table,!staged,NULL);
        if (n>=0) n = window_chunk(pending.ring,take-first,table,0,dst);
    } else {
        n = window_chunk(pending.ring+at,take,table,!staged,dst);
    }
#else
    cascade_copy(&pending,snapshot);
    int n = window_chunk(snapshot+skip+staged, take, table, !staged, dst);
#endif
    staged = n < 0 || !left ? 0 : staged+take;
    return n;
}
#ifdef IFORD_FBANK47
#undef window_chunk
#endif

static void log_line(const char *line, int n) {
    if (n <= 0 || n >= 192) return;
    fputs(line, stderr);
#ifdef IFORD_GATE43
    /* Bounded diagnostic history, independent of the application's 64 KiB
     * log. Only aggregate levels, scores, event times and status. */
    int history_fd=open("/tmp/kws43-events.log",O_WRONLY|O_CREAT|O_APPEND|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK,0600);
    if (history_fd>=0) {
        struct stat file;
        if (!fstat(history_fd,&file) && S_ISREG(file.st_mode) && file.st_uid==geteuid() &&
            file.st_nlink==1 && !(file.st_mode&077)) {
            ssize_t count=write(history_fd,line,(size_t)n);
            if (count>0 && file.st_size+count>=524288)
                (void)rename("/tmp/kws43-events.log","/tmp/kws43-events.1.log");
        }
        close(history_fd);
    }
#endif
    int fd = open("/tmp/pcr02-kws.log", O_WRONLY|O_APPEND|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd < 0) return;
    struct stat st;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        st.st_nlink == 1 && st.st_size < 65536) {
        ssize_t written = write(fd, line, (size_t)n);
        (void)written;
    }
    close(fd);
}

static void cascade_log(const char *stage, int rc, uint64_t elapsed) {
    char line[192];
    int n = snprintf(line, sizeof line,
        "%lld [KWS] FSMN %s channel=%d rc=%d us=%llu checks=%u matches=%u\n",
        (long long)time(NULL), stage, (int)verifier, rc,
        (unsigned long long)(elapsed/1000), checks, matches);
    log_line(line,n);
}

/* Never log PCM or token streams. Limit repeats per stage and word. */
static void candidate_log(unsigned verify, unsigned mask, const char *reason,
                          float score, float threshold) {
    static uint64_t next[2][4];
    static unsigned skipped[2][4];
    if (!mask || mask>3 || verify>1) return;
    uint64_t now = nanos(CLOCK_MONOTONIC);
    if (now < next[verify][mask]) {
        ++skipped[verify][mask];
        return;
    }
    next[verify][mask] = now + 1000000000ULL;
    char line[192], detail[72];
    if (score < 0) snprintf(detail,sizeof detail,"confidence=na");
    else if (threshold < 0) snprintf(detail,sizeof detail,"partial_min=%.6f",score);
    else snprintf(detail,sizeof detail,"confidence=%.6f threshold=%.2f",score,threshold);
    int n = snprintf(line,sizeof line,
        "%lld [KWS] candidate stage=%s mask=%u reason=%s %s suppressed=%u\n",
        (long long)time(NULL),verify ? "verify" : "direct",mask,reason,detail,
        skipped[verify][mask]);
    skipped[verify][mask] = 0;
    log_line(line,n);
}

static void log_rejection(unsigned mask, const unsigned char *ids,
                          const float *values, unsigned frames) {
    int other = 0, stale = 0;
    for (unsigned i=frames; i>0; --i) {
        unsigned id = ids[i-1];
        if (id != 1 && id != 2) continue;
        if (frames-i >= 20) { stale |= !!(mask & id); continue; }
        if (!(mask & id)) { other = 1; continue; }
        candidate_log(1,id,pending.blocks < pending.next[id] ? "cooldown" : "low",
                      values[i-1],limits[id+1]);
        return;
    }
    candidate_log(1,mask,other ? "other_word" : stale ? "expired" : "no_match",-1,-1);
}

static int parse_limits(const char *s, size_t n, float out[4]) {
    float tmp[4];
    size_t p = 0;
    for (int i=0; i<4; ++i) {
        while (p<n && (s[p]==' ' || s[p]=='\t')) ++p;
        size_t start = p;
        unsigned value = 0;
        while (p<n && s[p]>='0' && s[p]<='9') {
            if (p-start >= 3) return -1;
            value = value*10 + (unsigned)(s[p++]-'0');
        }
        if (value<50 || value>100) return -1;
        tmp[i] = value/100.f;
    }
    while (p<n && (s[p]==' ' || s[p]=='\t' || s[p]=='\r' || s[p]=='\n')) ++p;
    if (p != n) return -1;
    memcpy(out, tmp, sizeof tmp);
    return 0;
}

/* Temporary overrides persistent. Missing both restores compiled defaults. */
static void refresh_limits(int force) {
    static int previous = -2;
#ifdef IFORD_GATE38
    static const char *paths[] = {"/tmp/pcr02-gate38-thresholds", "/data/pcr02-gate38-thresholds"};
#elif defined(IFORD_JOINT37)
    static const char *paths[] = {"/tmp/pcr02-word37-thresholds", "/data/pcr02-word37-thresholds"};
#elif defined(IFORD_WORD35)
    static const char *paths[] = {"/tmp/pcr02-word35-thresholds", "/data/pcr02-word35-thresholds"};
#else
    static const char *paths[] = {"/tmp/pcr02-kws-thresholds", "/data/pcr02-kws-thresholds"};
#endif
    float next[4] = CASCADE_DEFAULTS;
    int source = 2;
    for (int i=0; i<2; ++i) {
        int fd = open(paths[i], O_RDONLY|O_NONBLOCK|O_NOFOLLOW|O_CLOEXEC);
        if (fd < 0 && errno == ENOENT) continue;
        source = -1;
        if (fd >= 0) {
            struct stat st;
            char buf[64];
            if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
                !(st.st_mode & 022) && st.st_size > 0 && st.st_size < (off_t)sizeof buf &&
                read(fd,buf,sizeof buf) == st.st_size && !parse_limits(buf,(size_t)st.st_size,next))
                source = i;
            close(fd);
        }
        break;
    }
    if (!force && source == previous && (source<0 || !memcmp(limits,next,sizeof next))) return;
    if (source>=0) memcpy(limits,next,sizeof next);
    previous = source;
    char line[192];
    int n = snprintf(line,sizeof line,
        "%lld [KWS] thresholds source=%s direct=%.2f,%.2f verify=%.2f,%.2f\n",
        (long long)time(NULL), source<0 ? "invalid-kept" : source==0 ? "tmp" :
        source==1 ? "data" : "default", limits[0],limits[1],limits[2],limits[3]);
    log_line(line,n);
}

static void detach_verify(void) {
    staged = 0;
    prepared = 0;
    if (attached) {
        FAILED(MI_IPU_DestroyCHN(verifier));
        attached = 0;
    }
}

static int attach_verify(void) {
    static char path[] = "/customer/kws-ipu-1214/fsmn.img";
    static const char expected[] = "0356d935096aa37934ec2d18bc98df8fc40b524bcb4cf6622b82a9d3e6622bf9";
    FILE *f = fopen("/customer/kws-ipu-1214/r1_frontend.bin", "rb");
    if (!f) return -1;
    float *raw = malloc(21760*sizeof(float));
    int ok = raw && fread(raw, sizeof(float), 21760, f) == 21760 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (ok) {
        char hash[65];
        r1d_sha256_memory_hex((const uint8_t *)raw, 21760*4, hash);
        ok = !memcmp(hash, expected, sizeof expected);
    }
    if (ok) {
        memcpy(norm, raw, sizeof norm);
        for (unsigned i=0; i<20960; ++i) table[i] = raw[800+i];
    }
    free(raw);
    if (!ok) return -1;
    MI_IPUChnAttr_t attr = {0};
    attr.u32InputBufDepth = attr.u32OutputBufDepth = 1;
    if (FAILED(__real_MI_IPU_CreateCHN(&verifier, &attr, NULL, path))) return -1;
    attached = 1;
    if (FAILED(MI_IPU_GetInOutTensorDesc(verifier, &desc)) ||
        desc.u32InputTensorCount != 1 || desc.u32OutputTensorCount != 1 ||
        !tensor(desc.astMI_InputTensorDescs, 80, 400) ||
        !tensor(desc.astMI_OutputTensorDescs, 80, 2601)) {
        detach_verify();
        return -1;
    }
    return 0;
}

static int verify_candidate(unsigned mask, uint64_t due, shared_result *result) {
    MI_IPU_TensorVector_t in = {0}, out = {0};
    unsigned char events[80] = {0};
    float values[80] = {0};
#ifdef IFORD_GATE41
    float learned[2]={0}, hard[2]={0};
#endif
    unsigned prefix = 0;
    int failed = 1, n = 0;
#ifdef IFORD_GATE42
    int expired = 0;
#endif
    if (FAILED(MI_IPU_GetInputTensors(verifier, &in))) return -1;
    float *x = in.astArrayTensors[0].ptTensorData[0];
    if (in.u32TensorCount != 1 || !x) goto release;
    n = stage_window(0, x);
    if (n < 1 || n > 80) goto release;
    for (int i=0; i<n*400; ++i) x[i] = (x[i]-norm[i%400])*norm[400+i%400];
    memset(x+n*400, 0, (80-n)*400*sizeof(float));
    if (!valid(x, n*400) || FAILED(MI_SYS_FlushInvCache(x, 80*400*sizeof(float))) ||
#ifdef IFORD_GATE42
        (expired = nanos(CLOCK_MONOTONIC)-due > 160000000) ||
#else
        nanos(CLOCK_MONOTONIC)-due > 160000000 ||
#endif
        FAILED(MI_IPU_GetOutputTensors(verifier, &out))) goto release;
    if (out.u32TensorCount == 1 && out.astArrayTensors[0].ptTensorData[0] &&
        !FAILED(MI_IPU_Invoke(verifier, &in, &out)))
        failed = window_scored_tail(out.astArrayTensors[0].ptTensorData[0], n, events, values, &prefix) != 0;
#ifdef IFORD_GATE41
    if (!failed) {
        for (int i=n-1;i>=0 && n-i<=20;--i) {
            unsigned id=events[i];
            if (id==1 || id==2) hard[id-1]=fmaxf(hard[id-1],values[i]);
        }
        /* Consume posteriors before returning the tensor. Do not score the
         * startup probe or spend extra work on a regular hard match. */
        if (
#ifdef IFORD_GATE42
            (word_state.heads.source==H41_SCAN && !hard[0] && !hard[1]) ||
#endif
            (mask!=3 && !hard[0] && !hard[1]) ||
            (word_state.heads.source==H41_SCAN && hard[1]>hard[0]))
            failed=h41_secondary(out.astArrayTensors[0].ptTensorData[0],n,learned)!=0;
    }
#endif
    failed |= FAILED(MI_IPU_PutOutputTensors(verifier, &out));
release:
#ifdef IFORD_GATE42
    if (expired) failed=0; /* skipped invoke, still check tensor return */
#endif
    failed |= FAILED(MI_IPU_PutInputTensors(verifier, &in));
#ifdef IFORD_GATE42
    if (failed) return -1;
    if (expired || nanos(CLOCK_MONOTONIC)-due > 160000000) return 1;
    if (pending.blocks) {
        heads41 *h=&word_state.heads;
#ifdef IFORD_GATE49
        check49(&confirmation,pending.blocks,hard,learned);
#endif
#ifdef IFORD_GATE44B
        if (!hard[0] && !hard[1])
            repeat_observe(h,1,pending.blocks,word_state.pair44,learned);
#endif
        h->recent_scans+=h->source==H41_SCAN;
        h->recent_correctable+=(mask==1 || mask==2) && !hard[mask-1] && hard[2-mask]>0.f;
        for (unsigned k=0;k<2;k++) {
            h->soft_max[k]=fmaxf(h->soft_max[k],learned[k]);
            h->hard_max[k]=fmaxf(h->hard_max[k],hard[k]);
        }
        unsigned id=h42_select(mask,&word_state.heads.source,hard,learned,limits,&result->confidence);
#ifdef IFORD_GATE47
        scan47=repeat47(h->source,hard,learned,limits);
#endif
        if (id) {
            result->word=id;
            result->end=pending.blocks*CASCADE_BLOCK;
            return 0;
        }
    }
#else
    if (failed || nanos(CLOCK_MONOTONIC)-due > 160000000) return -1;
#endif
#ifdef IFORD_WORD35
#ifdef IFORD_GATE41
    if (word_state.heads.source==H41_SCAN) {
        mask=hard[1]>hard[0] ? 2 : 1;
        if (hard[mask-1]<limits[mask+1]) return 0;
#ifdef IFORD_SCAN56_CALIBRATED
        if (mask==2 && !scan56_supported(hard,learned)) return 0;
#else
        if (mask==2 && learned[1]<.90f) return 0;
#endif
    } else if (mask>=1 && mask<=2 && learned[mask-1]>=fmaxf(.60f,limits[mask+1])) {
        result->word=mask;
        result->confidence=learned[mask-1];
        result->end=pending.blocks*CASCADE_BLOCK;
        word_state.heads.source=H41_SOFT;
        return 0;
    }
#endif
    /* The proposal already consumed the shared refractory interval. */
    for (int i=n-1;i>=0 && n-i<=20;--i) {
        unsigned id=events[i];
        if ((id==1 || id==2) && (mask&id) && values[i]>=limits[id+1] && values[i]<=1.f) {
            result->word=id;
            result->confidence=values[i];
            result->end=pending.blocks*CASCADE_BLOCK;
            break;
        }
    }
    if (!result->word) log_rejection(mask,events,values,(unsigned)n);
#else
    result->word = cascade_scored(&pending, mask, events, (unsigned)n, values,
                                  limits, &result->confidence);
    if (result->word) result->end = pending.blocks*CASCADE_BLOCK;
    else if (pending.blocks) {
        cascade_retry(&pending, mask, prefix);
        if (!pending.mask) log_rejection(mask,events,values,(unsigned)n);
    }
#endif
    return 0;
}

/* Preheat the cold verifier off the audio worker. Never dispatch probe output. */
static int verify_silence(void) {
    staged = 0;
    cascade_reset(&pending);
    pending.filled = CASCADE_WINDOW;
    shared_result probe = {0};
    checks = matches = 0;
    uint64_t peak = 0;
    int rc = -1;
    for (unsigned left=CASCADE_DELAY; left; --left) {
        uint64_t start = nanos(CLOCK_MONOTONIC);
        if (stage_window(left, NULL) < 0) goto finish;
        uint64_t elapsed = nanos(CLOCK_MONOTONIC)-start;
        if (elapsed > peak) peak = elapsed;
    }
    cascade_log("chunk_peak", 0, peak);
    uint64_t start = nanos(CLOCK_MONOTONIC);
    rc = verify_candidate(3, start, &probe);
    if (probe.word) rc = -1;
    cascade_log("silence", rc, nanos(CLOCK_MONOTONIC)-start);
finish:
    staged = 0;
    cascade_reset(&pending);
    return rc;
}
