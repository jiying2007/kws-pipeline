# Preserve the original SDK frontend for standalone callers and differential tests.
include("${CMAKE_CURRENT_LIST_DIR}/../common/r1_compact_mel.cmake")
r1_generate_compact_mel("${q}" "${PCR02_R1_INPLACE_FFT}" PCR02 r1_mel.h mel)
string(REPLACE "    r1d_fbank_fbank bank;\n    r1d_fbank_tables tables;" "    r1_mel_bank bank;" stream "${stream}")
string(REPLACE "    double table_data[R1D_TABLE_FLOATS];" "" stream "${stream}")
string(REPLACE "r1d_fbank_fbank_frame(" "r1_mel_frame(" stream "${stream}")
string(REPLACE [=[    for(unsigned i=0;i<R1D_TABLE_FLOATS;i++){float v;memcpy(&v,tables+4u*i,4u);s->table_data[i]=(double)v;}
    s->tables=(r1d_fbank_tables){R1DCF_TABLE_SCHEMA,400,80*257,s->table_data,s->table_data+400};
    if(!rc)rc=r1d_fbank_fbank_init(&s->bank,&s->tables);]=]
  "    if(!rc)rc=r1_mel_init(&s->bank,tables,table_bytes);" stream "${stream}")
string(PREPEND stream "#include \"r1_mel.h\"\n")
string(REGEX MATCHALL "r1_mel_init" inits "${stream}")
list(LENGTH inits init_count)
if(NOT init_count EQUAL 2 OR stream MATCHES "table_data" OR mel MATCHES "s->tables")
  message(FATAL_ERROR "Unexpected R1 compact frontend template")
endif()
if(PCR02_R1_NOISE_FLOOR)
  string(PREPEND stream "#include \"r1_noise_floor.h\"\n")
  string(REPLACE "    r1_mel_bank bank;" "    r1_mel_bank bank;\n    r1_noise_floor noise;" stream "${stream}")
  string(REPLACE "return r1_mel_frame(&((r1d_stream *)user)->bank,pcm,row,NULL);" [=[r1d_stream *s = user;
    int rc = r1_mel_frame(&s->bank, pcm, row, NULL);
    if (!rc) r1_noise_apply(&s->noise, row);
    return rc;]=] stream "${stream}")
  string(REPLACE "int rc=r1dfsmn_reset(&s->net);" "s->noise = (r1_noise_floor){0};\n    int rc=r1dfsmn_reset(&s->net);" stream "${stream}")
  if(NOT stream MATCHES "r1_noise_apply" OR NOT stream MATCHES "s->noise =")
    message(FATAL_ERROR "Unexpected noise frontend template")
  endif()
  add_executable(r1_noise_test r1_noise_test.c)
  target_compile_options(r1_noise_test PRIVATE -Wall -Wextra -Werror)
  add_test(NAME r1_noise_contract COMMAND r1_noise_test)
endif()
if(PCR02_R1_DECAY)
  string(PREPEND stream "#include \"r1_decay.h\"\n")
  string(REPLACE "    r1_mel_bank bank;" "    r1_mel_bank bank;\n    r1_decay decay;" stream "${stream}")
  string(REPLACE "return r1_mel_frame(&((r1d_stream *)user)->bank,pcm,row,NULL);" [=[r1d_stream *s = user;
    int rc = r1_mel_frame(&s->bank, pcm, row, NULL);
    if (!rc) r1_decay_apply(&s->decay, row);
    return rc;]=] stream "${stream}")
  string(REPLACE "int rc=r1dfsmn_reset(&s->net);" "s->decay = (r1_decay){0};\n    int rc=r1dfsmn_reset(&s->net);" stream "${stream}")
  if(NOT stream MATCHES "r1_decay_apply" OR NOT stream MATCHES "s->decay =")
    message(FATAL_ERROR "Unexpected decay frontend template")
  endif()
  add_executable(r1_decay_test r1_decay_test.c)
  target_compile_options(r1_decay_test PRIVATE -Wall -Wextra -Werror)
  add_test(NAME r1_decay_contract COMMAND r1_decay_test)
endif()
set(mel_path "${CMAKE_CURRENT_BINARY_DIR}/pcr02_mel.c")
file(WRITE "${mel_path}" "${mel}")
list(APPEND sources "${mel_path}")
add_executable(r1_mel_test r1_mel_test.c)
target_include_directories(r1_mel_test PRIVATE "${q}/core" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(r1_mel_test PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
target_link_libraries(r1_mel_test PRIVATE fsmn_sdk_static)
add_test(NAME r1_mel_contract COMMAND r1_mel_test --self-test)
