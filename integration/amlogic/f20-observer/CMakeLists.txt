cmake_minimum_required(VERSION 3.16)
project(f20_wakeup_observer LANGUAGES CXX)

set(GROS_RELEASE "" CACHE PATH "F20 GROS release with common and proto libraries")
set(GROS_SYSROOT "" CACHE PATH "F20 GROS A123X sysroot")
if(NOT IS_DIRECTORY "${GROS_RELEASE}/include" OR NOT IS_DIRECTORY "${GROS_SYSROOT}/usr/lib")
  message(FATAL_ERROR "Set GROS_RELEASE and GROS_SYSROOT to the matching F20 build inputs")
endif()

add_executable(f20_wakeup_observer observer.cpp)
target_compile_features(f20_wakeup_observer PRIVATE cxx_std_17)
target_compile_options(f20_wakeup_observer PRIVATE -Wall -Wextra -Werror)
target_include_directories(f20_wakeup_observer PRIVATE "${GROS_RELEASE}/include" "${GROS_SYSROOT}/usr/include")
target_link_directories(f20_wakeup_observer PRIVATE "${GROS_SYSROOT}/usr/lib")
target_link_options(f20_wakeup_observer PRIVATE "LINKER:-rpath-link,${GROS_SYSROOT}/usr/lib")
target_link_libraries(f20_wakeup_observer PRIVATE
  "${GROS_RELEASE}/lib/libcommon.a" "${GROS_RELEASE}/lib/libproto.a"
  zmq protobuf spdlog fmt absl_time absl_synchronization crypto pthread rt)
set_target_properties(f20_wakeup_observer PROPERTIES SKIP_BUILD_RPATH ON)
