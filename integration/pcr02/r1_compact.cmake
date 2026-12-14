# Only used with the hash-pinned stream, network and SDK in r1_i16.cmake.
target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_COMPACT=1)
string(REPLACE "ny != R1DFSMN_OUTPUTS" "ny != (screen ? R1_PACKED_COUNT : R1DFSMN_OUTPUTS) || (screen && t)" network "${network}")
string(REPLACE "yb = R1DFSMN_OUTPUTS *" "yb = ny *" network "${network}")
string(REPLACE "finite_values(y, R1DFSMN_OUTPUTS)" "finite_values(y, ny)" network "${network}")
string(REPLACE "trace_stage(t, 20, y, R1DFSMN_OUTPUTS)" "trace_stage(t, 20, y, ny)" network "${network}")

string(PREPEND stream "#include \"r1_scores.h\"\n")
string(REPLACE "double logits[R1D_OUTPUTS];" "double logits[];" stream "${stream}")
string(REPLACE "return sizeof(r1d_stream);" "return sizeof(r1d_stream)+R1D_OUTPUTS*sizeof(double);" stream "${stream}")
string(REPLACE "s->logits,R1D_OUTPUTS,NULL" "s->logits,s->screen.quant_rows ? R1_PACKED_COUNT : R1D_OUTPUTS,NULL" stream "${stream}")
string(REPLACE "calloc(1,sizeof(*s))" "calloc(1,sizeof(*s)+(packed ? R1_PACKED_COUNT : R1D_OUTPUTS)*sizeof(double))" stream "${stream}")
string(REPLACE "r1d_sink sink,void *user){" "r1d_sink sink,void *user,int packed){" stream "${stream}")
# Initialize the screen before publishing a short allocation. Raw streams
# always use the public constructors and retain full output capacity.
string(REPLACE "s->sink=sink;" [=[
    if(packed && r1_i16_init(&s->screen,s->net.qhead,s->net.scales,s->net.biases)){
        free(s->weights);free(s);return NULL;
    }
    s->sink=sink;]=] stream "${stream}")
foreach(fn r1d_create r1d_create_view)
  string(REPLACE "r1d_stream *${fn}(" "r1d_stream *pcr02_${fn}(" stream "${stream}")
  string(APPEND stream "
r1d_stream *${fn}(const unsigned char *p,size_t n,const unsigned char *t,size_t m,r1d_sink sink,void *user){
    return pcr02_${fn}(p,n,t,m,sink,user,0);
}
")
  string(REPLACE "${fn}(model,bytes,tables,table_bytes,emit,s)" "pcr02_${fn}(model,bytes,tables,table_bytes,emit,s,!frame_fn)" sdk "${sdk}")
  string(REPLACE "#include \"r1d_stream.h\"" "#include \"r1d_stream.h\"\nr1d_stream *pcr02_${fn}(const unsigned char *,size_t,const unsigned char *,size_t,r1d_sink,void *,int);" sdk "${sdk}")
endforeach()
string(PREPEND sdk "#include \"r1_scores.h\"\n")
string(REPLACE "for (unsigned i=0;i<FSMN_LOGIT_COUNT;i++) {" "if (!s->frame_fn) best=r1_packed_best(logits);\n    else for (unsigned i=0;i<FSMN_LOGIT_COUNT;i++) {" sdk "${sdk}")
if(NOT sdk MATCHES "r1_packed_best" OR NOT network MATCHES "yb = ny" OR NOT stream MATCHES "s->logits,s->screen")
  message(FATAL_ERROR "Incomplete compact event transformation")
endif()
