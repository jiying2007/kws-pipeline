/* File I/O wrapper for independently registered real native replay.
 * Merely compiling this file does not load or run a model. */
#include "v7_weak_phone.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MAX_CLIP_SAMPLES 256000u
#define MAX_FRAMES 1600u
#define MAX_EVENTS 64u

typedef struct {
    FILE *logits;
    uint64_t frames;
    uint32_t previous_argmax,has_previous;
    uint32_t collapsed[MAX_FRAMES];
    size_t collapsed_count,event_count;
    en_wp_frame_result events[MAX_EVENTS];
    int failed;
} capture;
static int parse_digest(const char *text,uint8_t digest[32]) {
    if (!text||strlen(text)!=64u) return 0;
    for (unsigned i=0u;i<32u;++i) {
        unsigned value=0u;
        for (unsigned k=0u;k<2u;++k) {
            char c=text[2u*i+k];unsigned digit;
            if (c>='0'&&c<='9') digit=(unsigned)(c-'0');
            else if (c>='a'&&c<='f') digit=(unsigned)(c-'a'+10);
            else return 0;
            value=value*16u+digit;
        }
        digest[i]=(uint8_t)value;
    }
    return 1;
}
static int write_f32(FILE *f,float value) {
    uint32_t bits;uint8_t bytes[4];memcpy(&bits,&value,sizeof(bits));
    for (unsigned i=0u;i<4u;++i) bytes[i]=(uint8_t)(bits>>(8u*i));
    return fwrite(bytes,1u,4u,f)==4u;
}
static void on_frame(void *user,const float logits[EN_WP_CLASSES],uint64_t frame,
                      uint64_t available,const en_wp_frame_result *result) {
    capture *c=(capture *)user;
    (void)available;
    if (c->failed) return;
    if (frame!=c->frames||c->frames>=MAX_FRAMES) {c->failed=1;return;}
    for (unsigned i=0u;i<EN_WP_CLASSES;++i)
        if (!write_f32(c->logits,logits[i])) {c->failed=1;return;}
    if (result->argmax!=0u&&(!c->has_previous||result->argmax!=c->previous_argmax)) {
        if (c->collapsed_count>=MAX_FRAMES) {c->failed=1;return;}
        c->collapsed[c->collapsed_count++]=result->argmax;
    }
    c->previous_argmax=result->argmax;c->has_previous=1u;
    if (result->emitted) {
        if (c->event_count>=MAX_EVENTS) {c->failed=1;return;}
        c->events[c->event_count++]=*result;
    }
    ++c->frames;
}
static int write_report(FILE *f,const capture *c,const en_wp_stream *stream,uint64_t samples,
                         const char *vocab,const char *protocol) {
    if (fprintf(f,"{\n  \"schema\":\"kws-weak-phone-native-replay-v1\",\n  \"decoder\":\"%s\",\n  \"candidate_id\":%u,\n  \"vocabulary_sha256\":\"%s\",\n  \"protocol_sha256\":\"%s\",\n  \"classes\":26,\n  \"frames\":%" PRIu64 ",\n  \"pcm_samples\":%" PRIu64 ",\n  \"logits_dtype\":\"little-endian-float32\",\n  \"event_count\":%zu,\n  \"cooldown_suppressed_count\":%" PRIu64 ",\n  \"argmax_sequence\":[",EN_WP_DECODER_ID,stream->model->candidate_id,vocab,protocol,c->frames,samples,c->event_count,stream->decoder.suppressed)<0) return 0;
    for (size_t i=0u;i<c->collapsed_count;++i)
        if (fprintf(f,"%s%u",i?",":"",c->collapsed[i])<0) return 0;
    if (fprintf(f,"],\n  \"events\":[")<0) return 0;
    for (size_t i=0u;i<c->event_count;++i) {
        const en_wp_frame_result *e=&c->events[i];
        if (fprintf(f,"%s{\"candidate_id\":%u,\"available_after_sample\":%" PRIu64 ",\"trigger_frame\":%" PRIu64 ",\"first_target_phone_frame\":%" PRIu64 ",\"span_frames\":%u,\"run_peak_margins\":[",i?",":"",e->candidate_id,e->available_after_sample,e->trigger_frame,e->first_target_phone_frame,e->span_frames)<0) return 0;
        for (unsigned j=0u;j<e->run_count;++j)
            if (fprintf(f,"%s%.17g",j?",":"",e->run_peak_margins[j])<0) return 0;
        if (fprintf(f,"]}")<0) return 0;
    }
    return fprintf(f,"]\n}\n")>=0&&!ferror(f);
}
int main(int argc,char **argv) {
    FILE *model_file=NULL,*pcm_file=NULL,*logit_file=NULL,*report_file=NULL;
    en_wp_model *model=NULL;en_wp_stream *stream=NULL;capture *c=NULL;uint8_t *pack=NULL;
    uint8_t vocab[32],protocol[32],raw[2048];int16_t pcm[1024];
    uint32_t candidate;uint64_t offset=0u;long model_length,pcm_length;int result=2;
    if (argc!=8) {fprintf(stderr,"usage: %s PACK PCM16 CANDIDATE_ID VOCAB_SHA PROTOCOL_SHA LOGITS_F32 REPORT_JSON\n",argv[0]);return 2;}
    if ((strcmp(argv[3],"1")!=0&&strcmp(argv[3],"2")!=0)||!parse_digest(argv[4],vocab)||!parse_digest(argv[5],protocol)) goto done;
    candidate=(uint32_t)(argv[3][0]-'0');
    model_file=fopen(argv[1],"rb");pcm_file=fopen(argv[2],"rb");
    if (!model_file||!pcm_file||fseek(model_file,0,SEEK_END)!=0||fseek(pcm_file,0,SEEK_END)!=0) goto done;
    model_length=ftell(model_file);pcm_length=ftell(pcm_file);
    if (model_length!=(long)EN_WP_PACK_BYTES||pcm_length<1664L||pcm_length>(long)(2u*MAX_CLIP_SAMPLES)||(pcm_length%2L)!=0||
        fseek(model_file,0,SEEK_SET)!=0||fseek(pcm_file,0,SEEK_SET)!=0) goto done;
    pack=(uint8_t *)malloc(EN_WP_PACK_BYTES);model=(en_wp_model *)malloc(sizeof(*model));
    stream=(en_wp_stream *)malloc(sizeof(*stream));c=(capture *)calloc(1,sizeof(*c));
    if (!pack||!model||!stream||!c||fread(pack,1u,EN_WP_PACK_BYTES,model_file)!=EN_WP_PACK_BYTES) goto done;
    if (en_wp_model_load(model,pack,EN_WP_PACK_BYTES,candidate,vocab,protocol)!=EN_WP_OK||en_wp_stream_init(stream,model)!=EN_WP_OK) goto done;
    logit_file=fopen(argv[6],"wbx");report_file=fopen(argv[7],"wx");
    if (!logit_file||!report_file) goto done;
    c->logits=logit_file;
    for (;;) {
        size_t count=fread(raw,1u,sizeof(raw),pcm_file);
        if (!count) {if (ferror(pcm_file)) goto done;break;}
        if ((count%2u)!=0u) goto done;
        for (size_t i=0u;i<count/2u;++i) {
            uint16_t bits=(uint16_t)raw[2u*i]|(uint16_t)((uint16_t)raw[2u*i+1u]<<8);
            memcpy(&pcm[i],&bits,sizeof(bits));
        }
        if (en_wp_feed(stream,pcm,count/2u,offset,on_frame,c)!=EN_WP_OK||c->failed) goto done;
        offset+=(uint64_t)(count/2u);
    }
    if (offset!=(uint64_t)(pcm_length/2L)||c->frames!=1u+(offset-512u)/160u||
        !write_report(report_file,c,stream,offset,argv[4],argv[5])||fflush(logit_file)!=0||fflush(report_file)!=0) goto done;
    result=0;
done:
    if (model_file&&fclose(model_file)!=0) result=2;
    if (pcm_file&&fclose(pcm_file)!=0) result=2;
    if (logit_file&&fclose(logit_file)!=0) result=2;
    if (report_file&&fclose(report_file)!=0) result=2;
    free(pack);free(model);free(stream);free(c);
    if (result) fprintf(stderr,"weak-phone replay failed; no retry or artifact deletion performed (errno=%d)\n",errno);
    return result;
}
