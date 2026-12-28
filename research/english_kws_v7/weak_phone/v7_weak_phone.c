#include "v7_weak_phone.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "Weak phone parity requires NaN/Inf checks; disable fast-math and finite-math-only"
#endif
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE754 binary32 required");
_Static_assert(sizeof(int16_t)==2 && CHAR_BIT==8,"PCM16 and 8-bit bytes required");
#define WP_MODEL_MAGIC UINT32_C(0x57504d31)
#define WP_STREAM_MAGIC UINT32_C(0x57505331)
#define WP_DECODER_MAGIC UINT32_C(0x57504431)
#define WP_INPUT_BIAS (EN_WP_MELS*EN_WP_HIDDEN)
#define WP_BLOCK_START (WP_INPUT_BIAS+EN_WP_HIDDEN)
#define WP_LINEAR (EN_WP_HIDDEN*EN_WP_HIDDEN)
#define WP_MEMORY (EN_WP_HIDDEN*(EN_WP_LEFT+1u))
#define WP_BLOCK_STRIDE (WP_LINEAR+EN_WP_HIDDEN+WP_MEMORY+EN_WP_HIDDEN)
#define WP_OUTPUT_START (WP_BLOCK_START+EN_WP_BLOCKS*WP_BLOCK_STRIDE)
_Static_assert(WP_OUTPUT_START+EN_WP_HIDDEN*EN_WP_CLASSES+EN_WP_CLASSES==EN_WP_PARAMS,"46010 geometry");
_Static_assert(EN_WP_PARAMS+EN_WP_MEL_WEIGHTS+80u==EN_WP_FLOATS,"56370 payload");
_Static_assert(EN_WP_HEADER_BYTES+4u*EN_WP_FLOATS==EN_WP_PACK_BYTES,"225640 bytes");
static const uint8_t vocabulary_digest[32]={
    0xef,0xea,0x7d,0xaf,0xa2,0x39,0x3f,0x2e,0xc0,0xb0,0x6e,0xee,0x37,0x1d,0xa0,0x2d,
    0x83,0x28,0x12,0x37,0x8e,0xa2,0xf6,0x1d,0x80,0xce,0x48,0xe9,0x09,0xac,0xc6,0x8b};
static const uint32_t target_vosen[7]={5u,3u,16u,11u,13u,21u,10u};
static const uint32_t target_mero[6]={5u,3u,9u,22u,23u,11u};
static uint32_t little32(const uint8_t *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
size_t en_wp_model_bytes(void) {return sizeof(en_wp_model);}
size_t en_wp_stream_bytes(void) {return sizeof(en_wp_stream);}
size_t en_wp_decoder_bytes(void) {return sizeof(en_wp_decoder);}
size_t en_wp_frame_result_bytes(void) {return sizeof(en_wp_frame_result);}
int en_wp_model_load(en_wp_model *m,const void *bytes,size_t length,uint32_t candidate,
                     const uint8_t expected_vocab[32],const uint8_t expected_protocol[32]) {
    const uint8_t *src=(const uint8_t *)bytes;
    const uint32_t fields[15]={1u,160u,candidate,26u,0u,46010u,56370u,16000u,512u,400u,160u,40u,96u,4u,4u};
    uint32_t positive[EN_WP_MELS]={0u};
    if (!m||!bytes||!expected_vocab||!expected_protocol) return EN_WP_BAD_ARGUMENT;
    m->magic=0u;m->candidate_id=0u;
    if ((candidate!=1u&&candidate!=2u)||length!=EN_WP_PACK_BYTES||memcmp(src,"KWSPH001",8u)!=0||
        memcmp(expected_vocab,vocabulary_digest,32u)!=0) return EN_WP_BAD_MODEL;
    for (unsigned i=0u;i<15u;++i) if (little32(src+8u+4u*i)!=fields[i]) return EN_WP_BAD_MODEL;
    if (memcmp(src+68u,expected_vocab,32u)!=0||memcmp(src+100u,expected_protocol,32u)!=0) return EN_WP_BAD_MODEL;
    for (unsigned i=132u;i<160u;++i) if (src[i]!=0u) return EN_WP_BAD_MODEL;
    for (unsigned i=0u;i<EN_WP_FLOATS;++i) {
        uint32_t bits=little32(src+EN_WP_HEADER_BYTES+4u*i);float v;
        memcpy(&v,&bits,sizeof(v));
        if (!isfinite(v)) return EN_WP_BAD_MODEL;
        if (i<EN_WP_PARAMS) m->params[i]=v;
        else if (i<EN_WP_PARAMS+EN_WP_MEL_WEIGHTS) {
            unsigned j=i-EN_WP_PARAMS;
            if (v<0.0f||v>1.0f) return EN_WP_BAD_MODEL;
            if (v>0.0f) ++positive[j%EN_WP_MELS];
            m->mel[j]=v;
        } else if (i<EN_WP_PARAMS+EN_WP_MEL_WEIGHTS+EN_WP_MELS)
            m->mean[i-EN_WP_PARAMS-EN_WP_MEL_WEIGHTS]=v;
        else {
            if (v<=0.0f) return EN_WP_BAD_MODEL;
            m->scale[i-EN_WP_PARAMS-EN_WP_MEL_WEIGHTS-EN_WP_MELS]=v;
        }
    }
    for (unsigned i=0u;i<EN_WP_MELS;++i) if (!positive[i]) return EN_WP_BAD_MODEL;
    memcpy(m->vocabulary_sha256,expected_vocab,32u);memcpy(m->protocol_sha256,expected_protocol,32u);
    m->candidate_id=candidate;m->magic=WP_MODEL_MAGIC;return EN_WP_OK;
}
int en_wp_decoder_init(en_wp_decoder *d,uint32_t candidate) {
    if (!d||(candidate!=1u&&candidate!=2u)) return EN_WP_BAD_ARGUMENT;
    memset(d,0,sizeof(*d));d->magic=WP_DECODER_MAGIC;d->candidate_id=candidate;return EN_WP_OK;
}
int en_wp_decoder_reset(en_wp_decoder *d,uint64_t origin) {
    uint32_t candidate;
    if (!d||d->magic!=WP_DECODER_MAGIC||(d->candidate_id!=1u&&d->candidate_id!=2u)) return EN_WP_BAD_STATE;
    candidate=d->candidate_id;(void)en_wp_decoder_init(d,candidate);d->segment_start=origin;return EN_WP_OK;
}
int en_wp_decoder_discontinuity(en_wp_decoder *d,uint64_t origin) {
    if (!d||d->magic!=WP_DECODER_MAGIC) return EN_WP_BAD_STATE;
    if (!d->has_last_available||origin<=d->last_available_sample) return EN_WP_BAD_CLOCK;
    return en_wp_decoder_reset(d,origin);
}
int en_wp_decoder_accept(en_wp_decoder *d,const float logits[EN_WP_CLASSES],uint64_t frame,
                          uint64_t available,en_wp_frame_result *result) {
    en_wp_frame_result out;en_wp_run *current=NULL;
    unsigned top=0u,second=1u;size_t kept=0u,required;const uint32_t *target;
    uint64_t expected;double margin;
    if (!d||d->magic!=WP_DECODER_MAGIC||(d->candidate_id!=1u&&d->candidate_id!=2u)||d->run_count>7u)
        return EN_WP_BAD_STATE;
    if (!logits||!result) return EN_WP_BAD_ARGUMENT;
    if (frame!=d->next_frame||d->segment_start>UINT64_MAX-512u||
        frame>(UINT64_MAX-d->segment_start-512u)/160u) return EN_WP_BAD_CLOCK;
    expected=d->segment_start+512u+160u*frame;
    if (available!=expected) return EN_WP_BAD_CLOCK;
    for (unsigned i=0u;i<EN_WP_CLASSES;++i) if (!isfinite(logits[i])) return EN_WP_BAD_NUMERIC;
    for (size_t i=0u;i<d->run_count;++i) if (d->runs[i].first_frame>frame) return EN_WP_BAD_STATE;
    if (logits[1]>logits[0]) {top=1u;second=0u;}
    for (unsigned i=2u;i<EN_WP_CLASSES;++i) {
        if (logits[i]>logits[top]) {second=top;top=i;}
        else if (logits[i]>logits[second]) second=i;
    }
    margin=(double)logits[top]-(double)logits[second];
    memset(&out,0,sizeof(out));out.argmax=top;out.margin=margin;out.candidate_id=d->candidate_id;
    for (size_t i=0u;i<d->run_count;++i)
        if (frame-d->runs[i].first_frame<EN_WP_MAX_SPAN) d->runs[kept++]=d->runs[i];
    d->run_count=kept;
    if (top!=0u) {
        if (!d->has_previous||top!=d->previous_argmax) {
            if (d->run_count==7u) {memmove(d->runs,d->runs+1u,6u*sizeof(d->runs[0]));d->run_count=6u;}
            current=&d->runs[d->run_count++];memset(current,0,sizeof(*current));
            current->token=top;current->first_frame=frame;current->latest_frame=frame;current->peak_margin=margin;
        } else if (d->run_count&&d->runs[d->run_count-1u].token==top) {
            current=&d->runs[d->run_count-1u];current->latest_frame=frame;
            if (margin>current->peak_margin) current->peak_margin=margin;
        }
    }
    d->previous_argmax=top;d->has_previous=1u;++d->next_frame;
    d->last_available_sample=available;d->has_last_available=1u;
    target=d->candidate_id==1u?target_vosen:target_mero;required=d->candidate_id==1u?7u:6u;
    if (current&&d->run_count>=required&&!current->match_opportunity_consumed) {
        size_t start=d->run_count-required;int matches=1;
        for (size_t i=0u;i<required;++i)
            if (d->runs[start+i].token!=target[i]||d->runs[start+i].peak_margin<EN_WP_MARGIN) matches=0;
        if (matches&&frame-d->runs[start].first_frame<EN_WP_MAX_SPAN) {
            current->match_opportunity_consumed=1u;
            if (!d->has_last_event||available-d->last_event_sample>=EN_WP_COOLDOWN) {
                out.emitted=1u;out.available_after_sample=available;out.trigger_frame=frame;
                out.first_target_phone_frame=d->runs[start].first_frame;
                out.span_frames=(uint32_t)(frame-d->runs[start].first_frame+1u);out.run_count=(uint32_t)required;
                for (size_t i=0u;i<required;++i) out.run_peak_margins[i]=d->runs[start+i].peak_margin;
                d->last_event_sample=available;d->has_last_event=1u;
                if (d->events<UINT64_MAX) ++d->events;
            } else {out.cooldown_suppressed=1u;if (d->suppressed<UINT64_MAX) ++d->suppressed;}
        }
    }
    *result=out;return EN_WP_OK;
}
int en_wp_stream_init(en_wp_stream *s,const en_wp_model *m) {
    const double pi=3.1415926535897932384626433832795;
    if (!s||!m||m->magic!=WP_MODEL_MAGIC||(m->candidate_id!=1u&&m->candidate_id!=2u)) return EN_WP_BAD_ARGUMENT;
    memset(s,0,sizeof(*s));s->model=m;
    if (en_wp_decoder_init(&s->decoder,m->candidate_id)!=EN_WP_OK) return EN_WP_BAD_ARGUMENT;
    for (unsigned i=0u;i<EN_WP_FFT/2u;++i) {
        double phase=2.0*pi*(double)i/(double)EN_WP_FFT;
        s->tw_cos[i]=(float)cos(phase);s->tw_sin[i]=(float)-sin(phase);
    }
    for (unsigned i=0u;i<EN_WP_WINDOW;++i)
        s->hann[i]=(float)(0.5-0.5*cos(2.0*pi*(double)i/(double)EN_WP_WINDOW));
    s->magic=WP_STREAM_MAGIC;return EN_WP_OK;
}
int en_wp_stream_reset(en_wp_stream *s) {
    if (!s||s->magic!=WP_STREAM_MAGIC) return EN_WP_BAD_STATE;
    if (en_wp_decoder_reset(&s->decoder,0u)!=EN_WP_OK) return EN_WP_BAD_STATE;
    s->buffered=0u;s->next_sample=0u;s->frame_index=0u;
    memset(s->pending,0,sizeof(s->pending));memset(s->memory,0,sizeof(s->memory));return EN_WP_OK;
}
int en_wp_stream_discontinuity(en_wp_stream *s,uint64_t origin) {
    if (!s||s->magic!=WP_STREAM_MAGIC) return EN_WP_BAD_STATE;
    if (origin<=s->next_sample) return EN_WP_BAD_CLOCK;
    if (en_wp_decoder_discontinuity(&s->decoder,origin)!=EN_WP_OK) return EN_WP_BAD_CLOCK;
    s->next_sample=origin;s->buffered=0u;s->frame_index=0u;
    memset(s->pending,0,sizeof(s->pending));memset(s->memory,0,sizeof(s->memory));return EN_WP_OK;
}
static void fft512(en_wp_stream *s) {
    unsigned j=0u;
    for (unsigned i=1u;i<EN_WP_FFT;++i) {
        unsigned bit=EN_WP_FFT/2u;
        while (j&bit) {j^=bit;bit>>=1;}
        j^=bit;
        if (i<j) {
            float v=s->re[i];s->re[i]=s->re[j];s->re[j]=v;
            v=s->im[i];s->im[i]=s->im[j];s->im[j]=v;
        }
    }
    for (unsigned size=2u;size<=EN_WP_FFT;size<<=1u) {
        for (unsigned start=0u;start<EN_WP_FFT;start+=size) {
            for (unsigned k=0u;k<size/2u;++k) {
                unsigned a=start+k,b=a+size/2u,t=k*(EN_WP_FFT/size);
                float wr=s->tw_cos[t],wi=s->tw_sin[t];
                float re=s->re[b]*wr-s->im[b]*wi;
                float im=s->re[b]*wi+s->im[b]*wr;
                float ar=s->re[a],ai=s->im[a];
                s->re[a]=ar+re;s->im[a]=ai+im;
                s->re[b]=ar-re;s->im[b]=ai-im;
            }
        }
    }
}

static int frame_logits(en_wp_stream *s, float logits[EN_WP_CLASSES]) {
    const en_wp_model *m=s->model;
    float energy[EN_WP_MELS]={0.0f},mel[EN_WP_MELS];
    float activ[EN_WP_HIDDEN],proj[EN_WP_HIDDEN];
    float next[EN_WP_HIDDEN];
    unsigned i,j,k,layer;
    for (i=0u;i<EN_WP_FFT;++i) {
        /* torch.stft(center=False,n_fft=512,win_length=400) centers the
         * periodic Hann400 inside 512 samples, 56 zeros on each side.
         * Input is signed PCM16 divided by 32768 (NO DC or preemphasis). */
        float win=(i>=56u && i<456u)?s->hann[i-56u]:0.0f;
        s->re[i]=((float)s->pending[i]/32768.0f)*win;
        s->im[i]=0.0f;
    }
    fft512(s);
    for (i=0u;i<=EN_WP_FFT/2u;++i) {
        float power=s->re[i]*s->re[i]+s->im[i]*s->im[i];
        for (j=0u;j<EN_WP_MELS;++j)
            energy[j]+=power*m->mel[i*EN_WP_MELS+j];
    }
    for (j=0u;j<EN_WP_MELS;++j) {
        mel[j]=(log1pf(energy[j])-m->mean[j])/m->scale[j];
        if (!isfinite(mel[j])) return EN_WP_BAD_NUMERIC;
    }
    /* Exact PyTorch Linear(40,96), four residual depthwise temporal memory
     * blocks (kernel 5, causal zero-padding left 4), Linear(96,26). */
    for (i=0u;i<EN_WP_HIDDEN;++i) {
        float value=m->params[WP_INPUT_BIAS+i];
        for (j=0u;j<EN_WP_MELS;++j)
            value+=m->params[i*EN_WP_MELS+j]*mel[j];
        /* The trained input Linear has no activation. Its signed output
         * feeds the first block; ReLU applies only after each residual. */
        if (!isfinite(value)) return EN_WP_BAD_NUMERIC;
        activ[i]=value;
    }
    for (layer=0u;layer<EN_WP_BLOCKS;++layer) {
        unsigned begin=WP_BLOCK_START+layer*WP_BLOCK_STRIDE;
        const float *linear=m->params+begin;
        const float *linear_bias=linear+WP_LINEAR;
        const float *memory_weight=linear_bias+EN_WP_HIDDEN;
        const float *memory_bias=memory_weight+WP_MEMORY;
        for (i=0u;i<EN_WP_HIDDEN;++i) {
            float value=linear_bias[i];
            for (j=0u;j<EN_WP_HIDDEN;++j)
                value+=linear[i*EN_WP_HIDDEN+j]*activ[j];
            if (!isfinite(value)) return EN_WP_BAD_NUMERIC;
            proj[i]=value;
        }
        /* Preserve ordered projected history, oldest at slot 0. */
        memmove(s->memory[layer],s->memory[layer]+1,
                EN_WP_LEFT*EN_WP_HIDDEN*sizeof(float));
        memcpy(s->memory[layer][EN_WP_LEFT],proj,
               EN_WP_HIDDEN*sizeof(float));
        for (i=0u;i<EN_WP_HIDDEN;++i) {
            float value=activ[i]+memory_bias[i];
            for (k=0u;k<=EN_WP_LEFT;++k)
                value+=s->memory[layer][k][i]*
                       memory_weight[i*(EN_WP_LEFT+1u)+k];
            if (!isfinite(value)) return EN_WP_BAD_NUMERIC;
            next[i]=value>0.0f?value:0.0f;
        }
        memcpy(activ,next,sizeof(activ));
    }
    for (i=0u;i<EN_WP_CLASSES;++i) {
        float value=m->params[WP_OUTPUT_START+EN_WP_CLASSES*EN_WP_HIDDEN+i];
        for (j=0u;j<EN_WP_HIDDEN;++j)
            value+=m->params[WP_OUTPUT_START+i*EN_WP_HIDDEN+j]*activ[j];
        if (!isfinite(value)) return EN_WP_BAD_NUMERIC;
        logits[i]=value;
    }
    return EN_WP_OK;
}

int en_wp_feed(en_wp_stream *s,const int16_t *pcm,size_t count,uint64_t first_sample,
                en_wp_frame_callback callback,void *user) {
    if (!s||s->magic!=WP_STREAM_MAGIC||!s->model||s->model->magic!=WP_MODEL_MAGIC||s->buffered>=EN_WP_FFT)
        return EN_WP_BAD_STATE;
    if (!pcm||!callback||!count||count>EN_WP_MAX_FEED) return EN_WP_BAD_ARGUMENT;
    if (first_sample!=s->next_sample||(uint64_t)count>UINT64_MAX-s->next_sample) return EN_WP_BAD_CLOCK;
    for (size_t i=0u;i<count;++i) {
        s->pending[s->buffered++]=pcm[i];++s->next_sample;
        if (s->buffered==EN_WP_FFT) {
            en_wp_frame_result result;float logits[EN_WP_CLASSES];
            int status=frame_logits(s,logits);
            if (status!=EN_WP_OK) {(void)en_wp_stream_reset(s);return status;}
            status=en_wp_decoder_accept(&s->decoder,logits,s->frame_index,s->next_sample,&result);
            if (status!=EN_WP_OK) {(void)en_wp_stream_reset(s);return status;}
            callback(user,logits,s->frame_index,s->next_sample,&result);++s->frame_index;
            memmove(s->pending,s->pending+EN_WP_HOP,(EN_WP_FFT-EN_WP_HOP)*sizeof(int16_t));
            s->buffered=EN_WP_FFT-EN_WP_HOP;
        }
    }
    return EN_WP_OK;
}
