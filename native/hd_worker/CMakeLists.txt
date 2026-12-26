cmake_minimum_required(VERSION 3.22.1)
cmake_policy(SET CMP0077 NEW)

project(hd_worker LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/Zc:__cplusplus>)
add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/utf-8>)

set(HOSHIDICTS_CLI OFF CACHE BOOL "" FORCE)
set(HOSHIDICTS_BENCHMARK OFF CACHE BOOL "" FORCE)

add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/../../external/hoshidicts
    ${CMAKE_CURRENT_BINARY_DIR}/hoshidicts
)

add_executable(hd_worker
    main.cpp
)

target_link_libraries(hd_worker PRIVATE
    hoshidicts
    glaze::glaze
)
