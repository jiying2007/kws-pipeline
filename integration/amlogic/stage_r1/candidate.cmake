# Included only by the isolated materializer. The baseline SDK build is unchanged.
if(NOT TARGET r1_sherpa_delivery OR NOT R1_ADLA_STATEFUL OR NOT R1_ADLA_RESEARCH_REPEAT_REVIEW
   OR NOT R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE)
  message(FATAL_ERROR "F20 stage requires the stateful SDK, bounded gate and repeat review")
endif()
set(R1_STAGE_ORT_INCLUDE "" CACHE PATH "AArch64-compatible ONNX Runtime C headers")
if(NOT EXISTS "${R1_STAGE_ORT_INCLUDE}/onnxruntime_c_api.h")
  message(FATAL_ERROR "Set R1_STAGE_ORT_INCLUDE to the pinned ONNX Runtime headers")
endif()
set(stage_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(stage_sources "${CMAKE_CURRENT_SOURCE_DIR}/stage_r1")
set(stage_generated "${CMAKE_CURRENT_BINARY_DIR}/stage-generated")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${stage_root}/tools/gen_parameter_limits.py"
  "${stage_root}/configs/parameter-contract.json" "${stage_generated}"
  RESULT_VARIABLE stage_generation_result)
if(NOT stage_generation_result EQUAL 0)
  message(FATAL_ERROR "Could not generate the compact CTC frontend parameter header")
endif()
add_library(r1_f20_stage_head STATIC "${stage_sources}/kws-v456-capture-head.c"
  "${stage_sources}/live.c" "${stage_root}/src/frontend.c")
target_include_directories(r1_f20_stage_head PUBLIC "${stage_sources}"
  PRIVATE "${stage_root}/src" "${stage_root}/include" "${stage_sources}/iford" "${stage_generated}"
          "${R1_STAGE_ORT_INCLUDE}")
target_compile_features(r1_f20_stage_head PUBLIC c_std_11)
target_compile_definitions(r1_f20_stage_head PRIVATE _POSIX_C_SOURCE=200809L)
target_compile_options(r1_f20_stage_head PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
target_link_libraries(r1_f20_stage_head PUBLIC r1_sherpa_delivery "${R1_SHERPA_ORT_LIBRARY}" m)
