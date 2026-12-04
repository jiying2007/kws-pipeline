cmake_minimum_required(VERSION 3.16)
project(EnglishKwsV7 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(EnglishKwsV7 STATIC
    v7_ctc.c
    v7_kws_stream.c
    v7_device_binding.c
    ../../tools/sha256.c
)
add_library(EnglishKwsV7::runtime ALIAS EnglishKwsV7)
set_target_properties(EnglishKwsV7 PROPERTIES EXPORT_NAME runtime)
target_compile_features(EnglishKwsV7 PUBLIC c_std_11)
target_include_directories(EnglishKwsV7 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(UNIX)
    target_link_libraries(EnglishKwsV7 PUBLIC m)
endif()

target_compile_options(EnglishKwsV7 PRIVATE
    -Wall -Wextra -Werror
    -ffp-contract=off
    -fno-fast-math
)

# The BSP supplies the real AFE, clock and original-byte sinks. Acquisition
# uses the unchanged runtime API and has no model or vendor-driver fallback.
add_library(EnglishKwsV7Capture STATIC v7_capture.c)
add_library(EnglishKwsV7::capture ALIAS EnglishKwsV7Capture)
set_target_properties(EnglishKwsV7Capture PROPERTIES EXPORT_NAME capture)
target_link_libraries(EnglishKwsV7Capture PUBLIC EnglishKwsV7)
target_compile_options(EnglishKwsV7Capture PRIVATE -Wall -Wextra -Werror)

if(UNIX)
    add_library(v7_capture_posix_example OBJECT EXCLUDE_FROM_ALL
        examples/v7_capture_posix.c)
    target_link_libraries(v7_capture_posix_example PRIVATE EnglishKwsV7Capture)
    target_compile_options(v7_capture_posix_example PRIVATE -Wall -Wextra -Werror)
endif()

add_executable(v7_c11_dump_logits v7_c11_dump_logits.c)
target_link_libraries(v7_c11_dump_logits PRIVATE EnglishKwsV7)
target_compile_options(v7_c11_dump_logits PRIVATE
    -Wall -Wextra -Werror
    -ffp-contract=off
    -fno-fast-math
)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_v7_ctc_state test_v7_ctc_state.c)
    target_link_libraries(test_v7_ctc_state PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_ctc_state PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_ctc_candidate_identity COMMAND test_v7_ctc_state)
    add_executable(test_v7_model_load test_v7_model_load.c)
    target_link_libraries(test_v7_model_load PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_model_load PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_model_pack_candidate_identity COMMAND test_v7_model_load)
    add_executable(test_v7_stream_frames test_v7_stream_frames.c)
    target_link_libraries(test_v7_stream_frames PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_stream_frames PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_stream_frame_geometry COMMAND test_v7_stream_frames)
endif()

foreach(directory IN ITEMS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)
    if(IS_ABSOLUTE "${${directory}}" OR "${${directory}}" STREQUAL "" OR
       "${${directory}}" MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR
            "${directory} must be a nonempty prefix-relative directory without '..' for a relocatable SDK")
    endif()
endforeach()

install(TARGETS EnglishKwsV7 EnglishKwsV7Capture EXPORT EnglishKwsV7Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES v7_ctc.h v7_kws_stream.h v7_device_binding.h v7_capture.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
configure_package_config_file(
    cmake/EnglishKwsV7Config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsV7Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EnglishKwsV7)
install(EXPORT EnglishKwsV7Targets FILE EnglishKwsV7Targets.cmake
    NAMESPACE EnglishKwsV7::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EnglishKwsV7)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsV7Config.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EnglishKwsV7)
