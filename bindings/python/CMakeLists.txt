# ============================================================================
# apeiron_native — nanobind extension for the apeiron engine (T2-13)
#
# Configured in two modes:
#
#   1. Standalone (documented path):
#        cmake -S bindings/python -B bindings/python/build-ext \
#            -DPython_EXECUTABLE=<venv python>
#      or simply: ./bindings/python/build_native.sh
#
#   2. In-tree, from the repo root:
#        cmake -B build -DAPEIRON_BUILD_PYTHON=ON \
#            -DPython_EXECUTABLE=<venv python>
#
# Only the standalone invocation is its own CMake project, so project() and
# the global warning flags live behind the top-level guard. Python and
# nanobind discovery runs in both modes.
# ============================================================================

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.25)
    project(apeiron_native LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE "Release" CACHE STRING
            "Build type" FORCE)
        set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
            "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
    endif()

    # Same strictness the engine's root build imposes on its own sources.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR
       CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_options(-Wall -Wextra -Wpedantic -Werror=return-type
                           -Wconversion -Wsign-conversion)
    endif()
endif()

# ---------------------------------------------------------------------------
# Python + nanobind (both modes)
# ---------------------------------------------------------------------------
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE _nanobind_cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _nanobind_result)
if(NOT _nanobind_result EQUAL 0 OR NOT _nanobind_cmake_dir)
    message(FATAL_ERROR
        "The configured Python (${Python_EXECUTABLE}) has no nanobind "
        "package — install it with: ${Python_EXECUTABLE} -m pip install "
        "nanobind numpy pytest")
endif()
list(APPEND CMAKE_PREFIX_PATH "${_nanobind_cmake_dir}")
find_package(nanobind CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# The apeiron engine: headers from the repo root, symbols from libapeiron.so
# ---------------------------------------------------------------------------
# bindings/python always sits at <repo>/bindings/python, so the repo root
# (which carries include/apeiron) is two levels up from this file.
get_filename_component(APEIRON_SOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(APEIRON_LIBRARY "" CACHE FILEPATH
    "Path to a prebuilt libapeiron.so (standalone builds link this; in-tree builds link the apeiron target instead)")

nanobind_add_module(_native src/nanobind_module.cpp NB_SUPPRESS_WARNINGS)

target_include_directories(_native PRIVATE "${APEIRON_SOURCE_ROOT}/include")

if(TARGET apeiron)
    # In-tree mode: link the real target (usage requirements + build-tree
    # rpath come along automatically).
    target_link_libraries(_native PRIVATE apeiron)
else()
    # Standalone mode: locate libapeiron.so by walking parent directories,
    # unless the caller pinned -DAPEIRON_LIBRARY=... explicitly.
    if(NOT APEIRON_LIBRARY)
        set(_walk_dir "${CMAKE_CURRENT_SOURCE_DIR}")
        while(TRUE)
            file(GLOB _hit_primary "${_walk_dir}/build/libapeiron.so")
            file(GLOB _hit_other "${_walk_dir}/build-*/libapeiron.so")
            list(APPEND _hit_primary ${_hit_other})
            if(_hit_primary)
                list(GET _hit_primary 0 APEIRON_LIBRARY)
                break()
            endif()
            get_filename_component(_parent "${_walk_dir}" DIRECTORY)
            if(_parent STREQUAL _walk_dir)
                break() # reached the filesystem root
            endif()
            set(_walk_dir "${_parent}")
        endwhile()
    endif()
    if(NOT APEIRON_LIBRARY)
        message(FATAL_ERROR
            "libapeiron.so not found — build the engine first "
            "(cmake -B build && cmake --build build -j), or pass "
            "-DAPEIRON_LIBRARY=/path/to/libapeiron.so")
    endif()
    message(STATUS "apeiron_native: linking ${APEIRON_LIBRARY}")
    target_link_libraries(_native PRIVATE "${APEIRON_LIBRARY}")
    get_filename_component(_apeiron_lib_dir "${APEIRON_LIBRARY}" DIRECTORY)
    set_target_properties(_native PROPERTIES
        BUILD_RPATH "${_apeiron_lib_dir}")
endif()

# Drop _native.<tag>.so straight into the Python package directory so the
# source tree is importable without an install step.
set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/apeiron_native")
