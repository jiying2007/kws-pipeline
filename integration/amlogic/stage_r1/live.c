#include "kws-v452-live.h"
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "v412_weights.h"

enum { INPUT = 256, WIDTH = 48, TAPS = 3, RING = 32 };

struct path {
    float score, bottom;
    uint64_t first;
    uint64_t positions[3];
};

struct callback {
    int due, word, lo, hi;
};

struct state {
    float history[4][RING][WIDTH];
    struct path lattice[4][3][RING];
    uint64_t frame;
};

static float dot(const float *a, const float *b, size_t n)
{
    float sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += a[i]*b[i];
    return sum;
}

static float silu(float x)
{
    return x/(1.f+expf(-x));
}

static void infer(struct state *s, const float input[INPUT], float output[9],float adapted[9])
{
    const uint64_t frame = s->frame;
    const int offset = frame % RING;
    float h[WIDTH];
    for (size_t i = 0; i < WIDTH; ++i)
        h[i] = silu(proj_b[i]+dot(proj_w[i],input,INPUT)*.25f);
    for (int block = 0; block < 4; ++block) {
        int dilation = 1 << block;
        float time_values[WIDTH], residual[WIDTH];
        memcpy(s->history[block][offset],h,sizeof(h));
        for (size_t i = 0; i < WIDTH; ++i) {
            float cell = time_b[block][i];
            for (int tap = 0; tap < TAPS; ++tap) {
                uint64_t lag = (uint64_t)((TAPS-1-tap)*dilation);
                if (frame >= lag)
                    cell += s->history[block][(frame-lag) % RING][i]*time_w[block][i][tap];
            }
            time_values[i] = silu(cell);
        }
        for (size_t i = 0; i < WIDTH; ++i)
            residual[i] = h[i]+mix_b[block][i]+dot(mix_w[block][i],time_values,WIDTH);
        float mean = 0, variance = 0;
        for (size_t i = 0; i < WIDTH; ++i)
            mean += residual[i];
        mean /= WIDTH;
        for (size_t i = 0; i < WIDTH; ++i) {
            float x = residual[i]-mean;
            variance += x*x;
        }
        float scale = 1.f/sqrtf(variance/WIDTH+1.e-5f);
        for (size_t i = 0; i < WIDTH; ++i)
            h[i] = norm_b[block][i]+norm_w[block][i]*(residual[i]-mean)*scale;
    }
    for (size_t i = 0; i < 9; ++i)
        output[i] = output_b[i]+dot(output_w[i],h,WIDTH);
    memcpy(adapted,output,5*sizeof(float));
    for (size_t i = 0; i < 4; ++i)
        adapted[i+5] = k2_b[i]+dot(k2_w[i],h,WIDTH);
}

static struct path advance(struct state *s,unsigned lane,const float *odds)
{
    const uint64_t frame = s->frame;
    const int offset = frame % RING;
    struct path partial[4] = {{.score=odds[0],.bottom=odds[0],.first=frame,.positions={frame}}};
    for (int stage = 1; stage < 4; ++stage) {
        struct path best = {.score=-INFINITY,.bottom=-INFINITY,.first=frame};
        for (int gap = 3; gap <= 32 && (uint64_t)gap <= frame; ++gap) {
            struct path prior = s->lattice[lane][stage-1][(frame-gap) % RING];
            float adjusted = prior.score-.04f*abs(gap-10);
            if (adjusted > best.score) {
                best = prior;
                best.score = adjusted;
            }
        }
        best.bottom = fminf(best.bottom,odds[stage]);
        best.score += odds[stage];
        if (stage < 3)
            best.positions[stage]=frame;
        partial[stage] = best;
    }
    for (int stage = 0; stage < 3; ++stage)
        s->lattice[lane][stage][offset] = partial[stage];
    struct path final = partial[3];
    uint64_t length = frame-final.first;
    final.score = length >= 12 && length <= 93 ? final.score*.25f+.4f*final.bottom : -INFINITY;
    return final;
}

#include <inttypes.h>
#include <float.h>

enum { PACKET = 320, RMS_BLOCK = 160, ENERGY_RING = 320, CONFIRM_PACKETS = 8 };

struct projection {
    uint64_t available;
    float values[INPUT];
};

struct confirmation {
    uint64_t ready;
    uint64_t prefix[3];
    uint64_t first, last;
};

static const double classifier_mean[2][15] = {{-3.1314655133656095,-0.2,30.457142857142856,-17.8,8.69368647166661,-0.737728762626648,-5.1360007728849135,-6.904953343527658,2.5212418147495814,-2.9917735031672885,11.628571428571428,10.0,3.0161665984562465,159.96870237077985,250.19557669503348},{-3.2672572601800676,-0.5057471264367817,24.839080459770116,-14.517241379310345,8.246501004558871,-0.19358456819907002,-6.644884600036446,-7.464495941140186,4.542115207376151,-4.688664448672328,11.310344827586206,7.862068965517241,2.7744743056680963,150.88793614266933,265.805212262033}};
static const double classifier_scale[2][15] = {{0.8828951862279436,1.0085350054127307,15.42417926900647,9.010470100309494,2.563267846895635,4.0241922994935475,3.5186876373950065,2.3179959332432625,6.324441541397548,4.473092981166194,6.44575481243592,9.850308189522368,3.4490248371701986,78.76643074647602,52.51956854976467},{0.8860760250803663,1.886878850939807,13.160261992307372,7.582287388722765,3.325502899633519,4.2690017107264575,3.2868946656785534,2.534031903721919,7.115815693748513,4.736549169469977,5.6310109029498365,7.942570321098112,3.2301074220654655,71.91742877639189,52.559680617802115}};
static const double classifier_weight[2][16] = {{-0.05455859635970574,-0.03520409332319085,-0.09747252292446704,-0.17085518924961304,0.12721575289759204,0.22060479646448367,0.0623117500413176,-0.005398165154970853,-0.024773885811774577,-0.0031381630800121486,0.19992600840279787,-0.0406419401268025,0.060313369499707115,-0.4008850293592961,0.10556465270546418,0.5168161898863978},{0.050700610285240665,-0.004549022856705702,0.003354447995161834,-0.1675558314864817,0.21463960439701327,0.0065018953441861715,-0.18632469158414242,-0.10931506345313512,0.14928336910347445,-0.0919161361596651,0.05334300239781042,-0.030589735821154564,0.09398045274990417,-0.2041606599089604,0.18880519952340524,0.4179181767386251}};
static const double classifier_floor[2] = {-0.6768088423707125,-0.4489274558685896};
enum { FEATURE_DIMENSIONS=15, FEATURE_RING=96, SCORE_RING=32, PROJECTION_RING=64 };

struct classifier_history {
    float projection[PROJECTION_RING][INPUT];
    uint8_t projection_slot[FEATURE_RING],projection_pair_available[FEATURE_RING];
    unsigned distinct_projections;
    uint64_t projection_dependency;
    uint8_t current_slot;
    float odds[FEATURE_RING][3][4];
    float scores[SCORE_RING][2];
};

static float slope(const struct classifier_history *h, uint64_t a, uint64_t b)
{
    float sum=0.f;
    for (size_t i=0;i<INPUT;++i) {
        const float left=fminf(20.f,fmaxf(-20.f,h->projection[h->projection_slot[a%FEATURE_RING]][i]));
        const float right=fminf(20.f,fmaxf(-20.f,h->projection[h->projection_slot[b%FEATURE_RING]][i]));
        const float diff=left-right;
        sum+=diff*diff;
    }
    return sum/INPUT;
}

static float recent_max(const struct classifier_history *h, uint64_t first, uint64_t end, size_t index)
{
    float result=-20.f;
    for (uint64_t at=first;at<end;++at)
        result=fmaxf(result,h->scores[at%SCORE_RING][index]);
    return result;
}

static float gap(uint64_t left,uint64_t right)
{
    return (float)(left>=right ? left-right : right-left);
}

static void classifier_features(const struct classifier_history *h, uint64_t frame,
                                const struct path *joint,const struct path *original,const struct path *adapted,
                                double features[FEATURE_DIMENSIONS])
{
    float aligned[4], weakest=INFINITY, drift=0.f, longest=0.f;
    const uint64_t *a=joint->positions;
    for (unsigned i=0;i<4;++i) {
        const uint64_t key=(i==3 ? frame : a[i])%FEATURE_RING;
        aligned[i]=h->odds[key][0][i];
        weakest=fminf(weakest,fminf(h->odds[key][1][i],h->odds[key][2][i]));
        if (i<3)
            drift=fmaxf(drift,gap(original->positions[i],adapted->positions[i]));
        if (i>0)
            longest=fmaxf(longest,gap(i==3 ? frame : a[i],a[i-1]));
    }
    features[0]=fminf(original->score,adapted->score);
    features[1]=-drift;
    features[2]=gap(frame,a[0]);
    features[3]=-longest;
    features[4]=joint->score-recent_max(h,frame>16 ? frame-16 : 0,frame+1,0);
    features[5]=fminf(aligned[0],aligned[1]);
    features[6]=fminf(aligned[2],aligned[3]);
    features[7]=weakest;
    features[8]=aligned[0]+aligned[1];
    features[9]=aligned[2]+aligned[3];
    features[10]=gap(frame,a[2]);
    features[11]=gap(a[2],a[1]);
    features[12]=joint->score-recent_max(h,frame>8 ? frame-8 : 0,frame,1);
    features[13]=slope(h,a[0],a[1]);
    features[14]=slope(h,a[2],frame);
}

static double classification_score(const double features[FEATURE_DIMENSIONS],unsigned fold)
{
    double score=classifier_weight[fold][FEATURE_DIMENSIONS];
    for (unsigned i=0;i<FEATURE_DIMENSIONS;++i) {
        const double scaled=(features[i]-classifier_mean[fold][i])/classifier_scale[fold][i];
        score+=classifier_weight[fold][i]*fmin(5.,fmax(-5.,scaled));
    }
    return score;
}

static const double repeat_mean[2][21] = {{-3.1314655133656095,-0.2,30.457142857142856,-17.8,8.69368647166661,-0.737728762626648,-5.1360007728849135,-6.904953343527658,2.5212418147495814,-2.9917735031672885,11.628571428571428,10.0,3.0161665984562465,159.96870237077985,250.19557669503348,0.10760708127054386,0.24201831570369126,0.5375359865541218,0.6387507749335921,-9.942857142857143,-0.04467296948049417},{-3.2672572601800676,-0.5057471264367817,24.839080459770116,-14.517241379310345,8.246501004558871,-0.19358456819907002,-6.644884600036446,-7.464495941140186,4.542115207376151,-4.688664448672328,11.310344827586206,7.862068965517241,2.7744743056680963,150.88793614266933,265.805212262033,0.09926745221393461,0.2055708483950738,0.42167241467260813,0.5902971634180495,-8.333333333333334,-0.08017448802751585}};
static const double repeat_scale[2][21] = {{0.8828951862279436,1.0085350054127307,15.42417926900647,9.010470100309494,2.563267846895635,4.0241922994935475,3.5186876373950065,2.3179959332432625,6.324441541397548,4.473092981166194,6.44575481243592,9.850308189522368,3.4490248371701986,78.76643074647602,52.51956854976467,0.10069496337008005,0.11543415206905977,0.3105065776083147,0.26460894839136323,7.226707834308025,0.13065269330549273},{0.8860760250803663,1.886878850939807,13.160261992307372,7.582287388722765,3.325502899633519,4.2690017107264575,3.2868946656785534,2.534031903721919,7.115815693748513,4.736549169469977,5.6310109029498365,7.942570321098112,3.2301074220654655,71.91742877639189,52.559680617802115,0.11160531531025719,0.12461138430043249,0.3966308292070448,0.27129134241721053,5.652111123576455,0.13065069542115268}};
static const double repeat_weight[2][22] = {{-0.052287305727462645,-0.026752360097015485,-0.03239288045248944,-0.22043695956264053,0.13934250342176716,0.1859733847005912,0.07929935671018708,-0.042502624537855166,0.013024027966613954,-0.016385405926482022,0.1789277031725547,-0.028426285994819094,0.07656045985100786,-0.3955395537231329,0.10207193554106936,-0.0739198816570898,0.09219846111873715,0.03381916347981173,0.07208818160964392,0.1193129428610418,-0.07579861339973727,0.5407774033479704},{0.07080211513354698,0.007076634014609503,0.002991127344119246,-0.09670355344699752,0.2128162559841995,-0.012551355295620218,-0.17789513580876148,-0.0947608145793618,0.1531659022119568,-0.1066295769811701,-0.003072054773605868,0.04645952221475754,0.1040443771097696,-0.18477939100095805,0.17308008695621302,-0.0036493741941183936,0.11386792713006036,-0.02009702787435704,0.0575998565588935,-0.13750239833125077,-0.11512314510861743,0.4366791891168909}};
static const double repeat_floor[2] = {-0.16646517633241154,-0.023855051292168472};
enum { PCM_RING=32768, FFT_LENGTH=512, SPECTRAL_BANDS=17, WINDOW_SAMPLES=400 };

static void power_spectrum(double re[FFT_LENGTH], double im[FFT_LENGTH])
{
    unsigned reversed=0;
    for (unsigned i=1;i<FFT_LENGTH;++i) {
        unsigned bit=FFT_LENGTH>>1;
        while (reversed&bit) {
            reversed^=bit;
            bit>>=1;
        }
        reversed^=bit;
        if (i<reversed) {
            const double old=re[i];
            re[i]=re[reversed];
            re[reversed]=old;
        }
    }
    for (unsigned length=2;length<=FFT_LENGTH;length*=2) {
        const double angle=-6.28318530717958647693/length;
        const double cr=cos(angle), ci=sin(angle);
        double ur=1., ui=0.;
        for (unsigned j=0;j<length/2;++j) {
            for (unsigned left=j;left<FFT_LENGTH;left+=length) {
                const unsigned right=left+length/2;
                const double vr=re[right]*ur-im[right]*ui;
                const double vi=re[right]*ui+im[right]*ur;
                re[right]=re[left]-vr;
                im[right]=im[left]-vi;
                re[left]+=vr;
                im[left]+=vi;
            }
            const double prior=ur;
            ur=prior*cr-ui*ci;
            ui=prior*ci+ui*cr;
        }
    }
}

static void spectrum(const int16_t *pcm,uint64_t at,double out[SPECTRAL_BANDS])
{
    static const unsigned bands[SPECTRAL_BANDS+1]={3,4,5,7,9,11,14,18,22,28,35,45,56,70,88,111,139,175};
    double re[FFT_LENGTH]={0},im[FFT_LENGTH]={0};
    const size_t count=at<WINDOW_SAMPLES ? (size_t)at : WINDOW_SAMPLES;
    for (size_t i=0;i<count;++i) {
        const double hann=.5-.5*cos(6.28318530717958647693*i/(count-1));
        re[i]=hann*pcm[(at-count+i)%PCM_RING];
    }
    power_spectrum(re,im);
    double mean=0.;
    for (size_t band=0;band<SPECTRAL_BANDS;++band) {
        double power=0.;
        for (unsigned k=bands[band];k<bands[band+1];++k)
            power+=re[k]*re[k]+im[k]*im[k];
        out[band]=log1p(power/(bands[band+1]-bands[band]));
        mean+=out[band];
    }
    for (size_t band=0;band<SPECTRAL_BANDS;++band)
        out[band]-=mean/SPECTRAL_BANDS;
}

static double cosine(const double *a,const double *b,size_t n)
{
    double ab=0., aa=0., bb=0.;
    for (size_t i=0;i<n;++i) {
        ab+=a[i]*b[i];
        aa+=a[i]*a[i];
        bb+=b[i]*b[i];
    }
    const double norm=sqrt(aa*bb);
    return norm>1.e-8 ? ab/norm : 0.;
}

static void repeat_features(const struct classifier_history *h,const int16_t *pcm,
                            const struct path *path,uint64_t frame,double out[6])
{
    double projections[4][INPUT], spectra[4][SPECTRAL_BANDS];
    const uint64_t anchor[4]={path->positions[0],path->positions[1],path->positions[2],frame};
    for (unsigned i=0;i<4;++i) {
        const unsigned packet=anchor[i]%FEATURE_RING;
        const unsigned slot=h->projection_slot[packet];
        const unsigned preceding=(slot+PROJECTION_RING-1)%PROJECTION_RING;
        for (unsigned k=0;k<INPUT;++k) {
            const float value=h->projection[slot][k];
            projections[i][k]=h->projection_pair_available[packet] ? (value+h->projection[preceding][k])*.5f : value;
        }
        spectrum(pcm,(anchor[i]+1)*PACKET,spectra[i]);
    }
    const double p0=cosine(projections[0],projections[2],INPUT),p1=cosine(projections[1],projections[3],INPUT);
    const double s0=cosine(spectra[0],spectra[2],SPECTRAL_BANDS),s1=cosine(spectra[1],spectra[3],SPECTRAL_BANDS);
    out[0]=fmin(p0,p1);
    out[1]=.5*(p0+p1);
    out[2]=fmin(s0,s1);
    out[3]=.5*(s0+s1);
    out[4]=-fabs((double)(anchor[1]-anchor[0])-(double)(anchor[3]-anchor[2]));
    out[5]=.5*(p0+p1-cosine(projections[0],projections[3],INPUT)-cosine(projections[1],projections[2],INPUT));
}

static double repeat_confidence(const double base[FEATURE_DIMENSIONS],const double repeated[6],unsigned fold)
{
    double score=repeat_weight[fold][21];
    for (unsigned i=0;i<21;++i) {
        const double feature=i<FEATURE_DIMENSIONS ? base[i] : repeated[i-FEATURE_DIMENSIONS];
        const double scaled=(feature-repeat_mean[fold][i])/repeat_scale[fold][i];
        score+=repeat_weight[fold][i]*fmin(5.,fmax(-5.,scaled));
    }
    return score;
}

struct detector {
    struct state model;
    struct confirmation pending[2];
    struct confirmation energy_retry;
    int strict_on_previous;
    int trace_retry;
    struct classifier_history classifier;
    int16_t pcm_history[PCM_RING];
    float rms[ENERGY_RING];
    uint64_t rms_blocks, last_emit;
    int was_above;
};

static float token_odds(const float logits[9], unsigned index)
{
    float rival = -INFINITY;
    for (unsigned i = 0; i < 9; ++i) {
        if (i != index)
            rival = fmaxf(rival, logits[i]);
    }
    return fminf(10.f, fmaxf(-15.f, logits[index] - rival));
}

static void push_pcm(struct detector *d, const int16_t *pcm)
{
    uint64_t sample=d->rms_blocks*RMS_BLOCK;
    for (size_t i=0;i<PACKET;++i)
        d->pcm_history[(sample+i)%PCM_RING]=pcm[i];
    for (size_t offset = 0; offset < PACKET; offset += RMS_BLOCK) {
        uint64_t squares = 0;
        for (size_t i = offset; i < offset + RMS_BLOCK; ++i) {
            int32_t value = pcm[i];
            squares += (uint64_t)(value * value);
        }
        d->rms[d->rms_blocks++ % ENERGY_RING] = sqrtf((float)squares / RMS_BLOCK);
    }
}

static int ascending(const void *a, const void *b)
{
    const float left = *(const float *)a, right = *(const float *)b;
    return (left > right) - (left < right);
}

static double quantile(const struct detector *d, uint64_t lo, uint64_t hi, double p)
{
    float buffer[ENERGY_RING];
    const size_t count = (size_t)(hi-lo);
    if (!count || count > ENERGY_RING || hi > d->rms_blocks || d->rms_blocks-lo > ENERGY_RING)
        return NAN;
    for (size_t i = 0; i < count; ++i)
        buffer[i] = d->rms[(lo+i) % ENERGY_RING];
    qsort(buffer,count,sizeof(buffer[0]),ascending);
    const double position = p * (count-1);
    const size_t first = (size_t)position;
    const size_t next = first+1 < count ? first+1 : first;
    return buffer[first] + (buffer[next]-buffer[first])*(position-first);
}

static double relative_energy(const struct detector *d, uint64_t start, uint64_t now)
{
    const uint64_t first = start / RMS_BLOCK;
    const uint64_t stop = now / RMS_BLOCK;
    const uint64_t lo = first > 100 ? first-100 : 0;
    const uint64_t fallback = stop > 150 ? stop-150 : 0;
    const double background = first ? quantile(d,lo,first,.50) : quantile(d,fallback,stop,.15);
    return quantile(d,first,stop,.80) / fmax(8.,background);
}

static int same_prefix(const struct path *path, const struct confirmation *previous)
{
    for (unsigned i = 0; i < 3; ++i) {
        const uint64_t a = path->positions[i], b = previous->prefix[i];
        if ((a >= b ? a-b : b-a) > 1)
            return 0;
    }
    return 1;
}

static void consume(struct detector *d, const float input[INPUT], float raw_floor, float confirmation_floor,
                    double energy_floor, uint64_t origin,uint64_t now,uint64_t dependency,unsigned selected,struct v452_event *event)
{
    float current[9], adapted[9], odds[3][4], greeting_odds[4], clamped[INPUT];
    const uint64_t frame=d->model.frame;
    struct classifier_history *history=&d->classifier;
    for (unsigned i=0;i<INPUT;++i)
        clamped[i]=fminf(20.f,fmaxf(-20.f,input[i]));
    if (dependency != history->projection_dependency) {
        history->current_slot=(history->current_slot+1)%PROJECTION_RING;
        memcpy(history->projection[history->current_slot],input,sizeof(clamped));
        if (history->distinct_projections<2)
            ++history->distinct_projections;
        history->projection_dependency=dependency;
    }
    history->projection_slot[frame%FEATURE_RING]=history->current_slot;
    history->projection_pair_available[frame%FEATURE_RING]=history->distinct_projections>=2;
    infer(&d->model,clamped,current,adapted);
    for (unsigned i=0;i<4;++i) {
        odds[1][i]=token_odds(current,i+5);
        odds[2][i]=token_odds(adapted,i+5);
        odds[0][i]=.5f*(odds[1][i]+odds[2][i]);
        greeting_odds[i]=token_odds(current,i+1);
    }
    memcpy(history->odds[frame%FEATURE_RING],odds,sizeof(odds));
    const struct path path=advance(&d->model,0,odds[0]);
    const struct path original=advance(&d->model,1,odds[1]);
    const struct path adapted_path=advance(&d->model,2,odds[2]);
    history->scores[frame%SCORE_RING][0]=advance(&d->model,3,greeting_odds).score;
    history->scores[frame%SCORE_RING][1]=path.score;
    for (unsigned fold=0;fold<2;++fold) {
        struct confirmation *pending=&d->pending[fold];
        if (pending->ready && now<=pending->ready+CONFIRM_PACKETS*PACKET &&
            path.score>=confirmation_floor && same_prefix(&path,pending)) {
            if (fold==selected)
                *event=(struct v452_event){origin+pending->first,origin+pending->last,origin+now};
            pending->ready=0;
        } else if (pending->ready && now>=pending->ready+CONFIRM_PACKETS*PACKET) {
            pending->ready=0;
        }
    }

    const int above=path.score>raw_floor;
    const int stronger=path.score>raw_floor+.25f;
    const int onset=above && !d->was_above && (!d->last_emit || now-d->last_emit>=10400);
    if (d->energy_retry.ready && now-d->energy_retry.ready>CONFIRM_PACKETS*PACKET)
        d->energy_retry.ready=0;
    const int crossing=d->energy_retry.ready && stronger && !d->strict_on_previous;
    const int retry=!onset && crossing && same_prefix(&path,&d->energy_retry);
    if (d->trace_retry && crossing)
        fprintf(stderr,"v457-cross %" PRIu64 " %" PRIu64 " %d\n",d->energy_retry.ready,now,retry);
    if (crossing || onset)
        d->energy_retry.ready=0;
    if (onset || retry) {
        const uint64_t lo=path.positions[0]*PACKET, hi=d->model.frame*PACKET;
        const double energy=relative_energy(d,lo,now);
        /* Match inclusive calibration ties within the FP32 RMS rounding tolerance. */
        const double tolerance=8.*FLT_EPSILON*fmax(1.,fabs(energy_floor));
        const int accepted=isfinite(energy) && energy>=energy_floor-tolerance;
        double features[FEATURE_DIMENSIONS];
        classifier_features(history,frame,&path,&original,&adapted_path,features);
        double repeated[6];
        repeat_features(history,d->pcm_history,&path,frame,repeated);
        for (unsigned fold=0;fold<2;++fold) {
            const double confidence=classification_score(features,fold);
            /* The calibration threshold is inclusive and features use FP32 accumulation. */
            const double rounding=16.*FLT_EPSILON*fmax(1.,fabs(classifier_floor[fold]));
            const int admitted=confidence>=classifier_floor[fold]-rounding;
            const double similarity=repeat_confidence(features,repeated,fold);
            const double tie_rounding=4.*FLT_EPSILON*fmax(1.,fabs(repeat_floor[fold]));
            const int repeated_word=similarity>=repeat_floor[fold]-tie_rounding;
            const int weak_signal = isfinite(energy) &&
                                    energy >= 1.5331168174743652 - tolerance && confidence >= 0.;
            if (fold==selected && onset && !stronger && !(accepted || weak_signal) && admitted && repeated_word) {
                d->energy_retry.ready=now;
                memcpy(d->energy_retry.prefix,path.positions,sizeof(d->energy_retry.prefix));
            }
            if ((onset || fold==selected) && (accepted || weak_signal) && admitted && repeated_word) {
                struct confirmation *pending=&d->pending[fold];
                pending->ready=now;
                pending->first=lo;
                pending->last=hi;
                memcpy(pending->prefix,path.positions,sizeof(pending->prefix));
            }
        }
        if (onset)
            d->last_emit=now;
    }
    d->was_above=above;
    d->strict_on_previous=stronger;
    ++d->model.frame;
}
#define V452_RAW_FLOOR (-4.198626518249512)
#define V452_CONFIRM_FLOOR (-4.948626518249512)
#define V452_ENERGY_FLOOR (1.6176934242248535)
#include "kws-v452-live.h"

struct v452_stream {
    struct detector detector;
    uint64_t dependency, watermark;
    float latest[INPUT], raw_floor;
    unsigned fold;
};

struct v452_stream *v452_open(const char *projection_path,unsigned fold,float raw_floor_offset)
{
    if (projection_path || fold > 1)
        return NULL;
    struct v452_stream *s=calloc(1,sizeof(*s));
    if (!s)
        return NULL;
    s->fold=fold;
    s->detector.trace_retry=getenv("R1_V457_TRACE")!=NULL;
    s->raw_floor=V452_RAW_FLOOR+raw_floor_offset;
    return s;
}

int v455_projection(struct v452_stream *s,const float *values,uint64_t available,uint64_t watermark)
{
    if (!s || !values || !available || available < s->dependency || available > watermark)
        return -1;
    if (available == s->dependency)
        return 0;
    if (s->dependency && (available - s->dependency != 480 || available <= s->watermark))
        return -1;
    memcpy(s->latest,values,sizeof(s->latest));
    s->dependency=available;
    return 0;
}

int v452_feed(struct v452_stream *s,const unsigned char *bytes,size_t size,
              uint64_t watermark,struct v452_event *event)
{
    if (!s || !bytes || !event || size!=2*PACKET || watermark<s->watermark || watermark-s->watermark!=PACKET)
        return -1;
    int16_t packet[PACKET];
    for (unsigned i=0;i<PACKET;++i) {
        const int value=(int)bytes[2*i]|((int)bytes[2*i+1]<<8);
        packet[i]=(int16_t)(value<32768 ? value : value-65536);
    }
    s->watermark=watermark;
    *event=(struct v452_event){0};
    push_pcm(&s->detector,packet);
    consume(&s->detector,s->latest,s->raw_floor,V452_CONFIRM_FLOOR,V452_ENERGY_FLOOR,
            0,watermark,s->dependency,s->fold,event);
    return event->ready!=0;
}

void v452_close(struct v452_stream *s)
{
    free(s);
}
