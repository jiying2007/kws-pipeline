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
    v7_ctc_scored.c
    v7_kws_scored.c
    v7_capture_epoch.c
    v7_capture_binding.c
    v7_device_binding_scored.c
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

add_executable(v7_c11_dump_logits v7_c11_dump_logits.c)
target_link_libraries(v7_c11_dump_logits PRIVATE EnglishKwsV7)
target_compile_options(v7_c11_dump_logits PRIVATE
    -Wall -Wextra -Werror
    -ffp-contract=off
    -fno-fast-math
)

add_executable(v7_c11_dump_scored_logits v7_c11_dump_scored_logits.c)
target_link_libraries(v7_c11_dump_scored_logits PRIVATE EnglishKwsV7)
target_compile_options(v7_c11_dump_scored_logits PRIVATE
    -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Check the BSP's own headers and linker, including clock_gettime time64
    # redirection on 32-bit glibc. Older BSPs may expose the clock in librt.
    function(en_v7_check_linux_clock)
        include(CheckCSourceCompiles)
        include(CMakePushCheckState)
        cmake_push_check_state(RESET)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        set(source [=[
            #define _POSIX_C_SOURCE 200809L
            #include <time.h>
            int main(void) {
                struct timespec t;
                return clock_gettime(CLOCK_MONOTONIC, &t);
            }
        ]=])
        check_c_source_compiles("${source}" EN_V7_MONOTONIC_IN_LIBC)
        if(NOT EN_V7_MONOTONIC_IN_LIBC)
            set(CMAKE_REQUIRED_LIBRARIES rt)
            check_c_source_compiles("${source}" EN_V7_MONOTONIC_IN_LIBRT)
            if(NOT EN_V7_MONOTONIC_IN_LIBRT)
                message(FATAL_ERROR "Linux scored resource capture requires linkable CLOCK_MONOTONIC")
            endif()
            target_link_libraries(EnglishKwsV7 PUBLIC rt)
        endif()
        cmake_pop_check_state()
    endfunction()
    en_v7_check_linux_clock()
    target_sources(EnglishKwsV7 PRIVATE v7_scored_resource_capture.c)
    install(FILES v7_scored_resource_capture.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(paired_stream)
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
    add_executable(test_v7_scored_state test_v7_scored_state.c)
    target_link_libraries(test_v7_scored_state PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_scored_state PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_scored_state_and_clock COMMAND test_v7_scored_state)
    add_executable(test_v7_capture_epoch test_v7_capture_epoch.c)
    target_link_libraries(test_v7_capture_epoch PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_capture_epoch PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_capture_epoch_pcm_continuity COMMAND test_v7_capture_epoch)
    add_executable(test_v7_capture_binding test_v7_capture_binding.c)
    target_link_libraries(test_v7_capture_binding PRIVATE EnglishKwsV7)
    target_compile_options(test_v7_capture_binding PRIVATE -Wall -Wextra -Werror)
    add_test(NAME v7_capture_secure_start_and_pcm COMMAND test_v7_capture_binding)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(test_v7_capture_binding PRIVATE EN_V7_LINUX_RESOURCE_CAPTURE)
    endif()
endif()

foreach(directory IN ITEMS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)
    if(IS_ABSOLUTE "${${directory}}" OR "${${directory}}" STREQUAL "" OR
       "${${directory}}" MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR
            "${directory} must be a nonempty prefix-relative directory without '..' for a relocatable SDK")
    endif()
endforeach()

install(TARGETS EnglishKwsV7 EXPORT EnglishKwsV7Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES v7_ctc.h v7_kws_stream.h v7_device_binding.h
    v7_ctc_scored.h v7_kws_scored.h v7_device_binding_scored.h v7_capture_epoch.h
    v7_capture_binding.h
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
