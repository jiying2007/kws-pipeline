# Private little-endian research pack. Extract the last two precise rows
# and their original biases, without embedding a second network.
set(original_pack "${q}/weights/model.r1hq8")
file(SHA256 "${original_pack}" original_digest)
if(NOT original_digest STREQUAL "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4")
  message(FATAL_ERROR "Unexpected K1 reference package")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original_pack}")
file(READ "${original_pack}" rows OFFSET 1959020 LIMIT 1120 HEX)
foreach(id 1462 2093)
  math(EXPR pos "1960140 - 2800 - 2601*4 + ${id}*4")
  file(READ "${original_pack}" bias OFFSET ${pos} LIMIT 4 HEX)
  string(APPEND rows "${bias}")
endforeach()
if(PCR02_R1_PROTECTED_WO)
  set(protected_digest "4e143291e0b407372011ea398f90bf8dca8ca1d1f67f7c2d1c3dc747ec01c198")
  file(SHA256 "${PCR02_R1_PROTECTED_WO}" actual)
  if((PCR02_R1_SUFFIX_FIT OR PCR02_R1_TERMINAL_PACK) AND NOT actual STREQUAL "c87cf9e7fe3313d309d355407990d68fe2356119482482aff54db9a07984d2c9")
    message(FATAL_ERROR "Suffix fit requires phase guard")
  endif()
  if(actual STREQUAL "2e7cb2186837ee5b797c8696dd7b54c6c1508748179b49a2fa237ce167e42b97" OR
     actual STREQUAL "6ab089739c6a1b94b0f1092e0061ecac9c62a16cee222908dd740c688ce60368" OR
     actual STREQUAL "70b268c3d0ac02585e2d97957e546df7fb18d7d58eb899ca0ef6de3309b97225" OR
     actual STREQUAL "49c28648eab125d50134cd2fd89b56dc552456735a6b347b5013405a163a3c23" OR
     actual STREQUAL "c17ddb665f4c4aa784b68d553209dd1e2f1aca0b0c0d7e0aa922a6383d2a33d5" OR
     actual STREQUAL "c87cf9e7fe3313d309d355407990d68fe2356119482482aff54db9a07984d2c9")
    # Pinned 1/8 residual and constrained projections.
    set(protected_digest "${actual}")
  elseif(NOT actual STREQUAL protected_digest)
    message(FATAL_ERROR "Unexpected protected K1 WO row")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PCR02_R1_PROTECTED_WO}")
  # Layout is two 140-float rows followed by two biases. Keep XIAO unchanged.
  string(SUBSTRING "${rows}" 0 1120 xiao)
  string(SUBSTRING "${rows}" 2240 8 xiao_bias)
  file(READ "${PCR02_R1_PROTECTED_WO}" wo OFFSET 0 LIMIT 560 HEX)
  file(READ "${PCR02_R1_PROTECTED_WO}" wo_bias OFFSET 560 LIMIT 4 HEX)
  set(rows "${xiao}${wo}${xiao_bias}${wo_bias}")
  string(SHA256 event_digest "pcr02-protected-v1:${r1_model_digest}:${original_digest}:${protected_digest}")
endif()
string(REGEX REPLACE "(..)" "0x\\1," rows "${rows}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/r1_original.inc"
  "_Alignas(4) static const unsigned char r1_original_bytes[] = {${rows}};\n"
  "_Static_assert(sizeof(r1_original_bytes)==1128 && sizeof(float)==4, \"K1 rows\");\n")
if(PCR02_R1_TERMINAL_PACK)
  file(SHA256 "${PCR02_R1_TERMINAL_PACK}" terminal_digest)
  if(NOT terminal_digest STREQUAL "7d19727f8d7302170915650cb9cf8f4287775ad926ca56f1c83604a5924d209a")
    message(FATAL_ERROR "Unexpected terminal WO source")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PCR02_R1_TERMINAL_PACK}")
  math(EXPR bias_pos "1960140 - 2800 - 2601*4 + 2093*4")
  file(READ "${PCR02_R1_TERMINAL_PACK}" terminal OFFSET 1959580 LIMIT 560 HEX)
  file(READ "${PCR02_R1_TERMINAL_PACK}" terminal_bias OFFSET ${bias_pos} LIMIT 4 HEX)
  string(REGEX REPLACE "(..)" "0x\\1," terminal "${terminal}${terminal_bias}")
  file(APPEND "${CMAKE_CURRENT_BINARY_DIR}/r1_original.inc"
    "_Alignas(4) static const unsigned char r1_terminal_bytes[] = {${terminal}};\n"
    "_Static_assert(sizeof(r1_terminal_bytes)==564, \"terminal WO row\");\n")
  string(SHA256 event_digest "pcr02-terminal-v1:${event_digest}:${terminal_digest}")
  foreach(target fsmn_sdk_static r1_repair_test)
    target_compile_definitions(${target} PRIVATE R1_K2_TERMINAL=1)
  endforeach()
endif()
target_include_directories(fsmn_sdk_static PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
foreach(target fsmn_sdk_static r1_repair_test)
  target_compile_definitions(${target} PRIVATE R1_K1_ORIGINAL=1)
endforeach()

# Per-stream selection. The full-score observer and standalone features
# still use the one package they were given.
string(REPLACE "pcr02_step(r1_i16_head *screen," "pcr02_step(int original, r1_i16_head *screen," network "${network}")
string(REPLACE "pcr02_step(NULL," "pcr02_step(0,NULL," network "${network}")
string(REPLACE "screen_output(screen, m, a, y)" "screen_output(screen, m, original, a, y)" network "${network}")
string(REPLACE "pcr02_step(r1_i16_head *," "pcr02_step(int, r1_i16_head *," stream "${stream}")
string(REPLACE "    r1_i16_head screen;" "    r1_i16_head screen; int original;" stream "${stream}")
string(REPLACE "pcr02_step(s->screen.quant_rows" "pcr02_step(s->original,s->screen.quant_rows" stream "${stream}")
string(REPLACE "int rc=r1dfsmn_reset(&s->net);" "s->original=0; int rc=r1dfsmn_reset(&s->net);" stream "${stream}")
string(APPEND stream "\nvoid pcr02_select_original(r1d_stream *s,int value){ s->original=value; }\n")
string(PREPEND sdk "struct r1d_stream;\nvoid pcr02_select_original(struct r1d_stream *,int);\n")
string(REPLACE "if (keyword<0) return FSMN_BACKEND_ERROR;" [=[if (keyword<0) return FSMN_BACKEND_ERROR;
    if (!s->frame_fn) pcr02_select_original(s->core,r1_original_suffix(&s->history,frame+1));]=] sdk "${sdk}")
if(NOT sdk MATCHES "r1_original_suffix" OR NOT stream MATCHES "s->original=0" OR
   NOT stream MATCHES "s->original,s->screen" OR NOT network MATCHES "m, original, a")
  message(FATAL_ERROR "Unexpected suffix selection template")
endif()
