cmake_minimum_required(VERSION 3.16)
project(EnglishKwsWeakPhone VERSION 1.0.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(KWS_WEAK_PHONE_BUILD_REPLAY "Build the host/target file replay utility" ON)

add_library(EnglishKwsWeakPhone STATIC v7_weak_phone.c)
add_library(EnglishKwsWeakPhone::runtime ALIAS EnglishKwsWeakPhone)
set_target_properties(EnglishKwsWeakPhone PROPERTIES
    OUTPUT_NAME english_kws_weak_phone
    EXPORT_NAME runtime)
target_compile_features(EnglishKwsWeakPhone PUBLIC c_std_11)
target_include_directories(EnglishKwsWeakPhone PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(UNIX)
    target_link_libraries(EnglishKwsWeakPhone PUBLIC m)
endif()
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(EnglishKwsWeakPhone PRIVATE
        -Wall -Wextra -Werror -pedantic -ffp-contract=off -fno-fast-math)
endif()

if(KWS_WEAK_PHONE_BUILD_REPLAY)
    add_executable(v7_weak_phone_replay v7_weak_phone_replay.c)
    target_link_libraries(v7_weak_phone_replay PRIVATE EnglishKwsWeakPhone::runtime)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(v7_weak_phone_replay PRIVATE
            -Wall -Wextra -Werror -pedantic -ffp-contract=off -fno-fast-math)
    endif()
    install(TARGETS v7_weak_phone_replay RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

foreach(directory IN ITEMS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_BINDIR)
    if(IS_ABSOLUTE "${${directory}}" OR "${${directory}}" STREQUAL "" OR
       "${${directory}}" MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR "${directory} must be a nonempty prefix-relative directory without '..'")
    endif()
endforeach()
install(TARGETS EnglishKwsWeakPhone EXPORT EnglishKwsWeakPhoneTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES v7_weak_phone.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES C11-CONTRACT.md DEPLOYMENT.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/EnglishKwsWeakPhone)
install(EXPORT EnglishKwsWeakPhoneTargets
    FILE EnglishKwsWeakPhoneTargets.cmake
    NAMESPACE EnglishKwsWeakPhone::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EnglishKwsWeakPhone)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsWeakPhoneConfig.cmake"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/EnglishKwsWeakPhoneTargets.cmake\")\n")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsWeakPhoneConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsWeakPhoneConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/EnglishKwsWeakPhoneConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EnglishKwsWeakPhone)
