cmake_minimum_required(VERSION 3.16)
project(EnglishKwsV7Consumer LANGUAGES C)

find_package(EnglishKwsV7 CONFIG REQUIRED)

add_executable(v7_sdk_consumer main.c)
target_link_libraries(v7_sdk_consumer PRIVATE EnglishKwsV7::runtime)
