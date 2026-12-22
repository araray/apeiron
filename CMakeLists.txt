# ============================================================================
# Apeiron — An Autopoietic Architecture for Semantic Data Discovery
# ============================================================================
#
# Phase 1a: Core Substrate (Memory & Entity Management)
#
# Requirements:
#   - C++23 compiler (GCC 13+, Clang 17+, MSVC 2022 17.7+, Apple Clang 16+)
#   - CMake 3.25+
#
# Platforms: Linux, macOS, Windows  |  Architectures: x86_64, ARM64
#
# Usage:
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# ============================================================================

cmake_minimum_required(VERSION 3.25)

project(apeiron
    VERSION 0.10.0
    DESCRIPTION "Autopoietic engine for semantic data discovery"
    LANGUAGES CXX
)

# ============================================================================
# Global Settings
# ============================================================================

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# PIC so static dependency archives (confy, ftxui) can link into libapeiron.so.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build type default
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

# ============================================================================
# Compiler Checks & Flags
# ============================================================================

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
        message(FATAL_ERROR "GCC 13+ required for C++23 support (found ${CMAKE_CXX_COMPILER_VERSION})")
    endif()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror=return-type -Wconversion -Wsign-conversion)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
        message(FATAL_ERROR "Clang 17+ required for C++23 support (found ${CMAKE_CXX_COMPILER_VERSION})")
    endif()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror=return-type -Wconversion -Wsign-conversion)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
        message(FATAL_ERROR "Apple Clang 16+ required (found ${CMAKE_CXX_COMPILER_VERSION})")
    endif()
    add_compile_options(-Wall -Wextra -Wpedantic -Werror=return-type -Wconversion -Wsign-conversion)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    if(MSVC_VERSION LESS 1937)
        message(FATAL_ERROR "MSVC 2022 17.7+ required (found ${MSVC_VERSION})")
    endif()
    add_compile_options(/W4 /permissive- /Zc:__cplusplus)
endif()

# ============================================================================
# Architecture & SIMD Detection (Function Multiversioning, spec v1r1 §Graph)
# ============================================================================

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# Detect architecture
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(APEIRON_ARCH "x86_64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(APEIRON_ARCH "arm64")
else()
    set(APEIRON_ARCH "generic")
    message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR} — SIMD disabled")
endif()

# SIMD strategy — runtime dispatch instead of compile-time-only tiers:
#
#   - The baseline kernels are plain scalar code, so a binary runs on any
#     CPU of its architecture (no blanket -mavx2 anywhere).
#   - On x86-64 with GCC/Clang, the probes below check whether the
#     *compiler* can build target-attributed clones (AVX2+FMA,
#     AVX-512F+DQ) WITHOUT global SIMD flags. Each passing probe becomes
#     an APEIRON_FMV_AVX2 / APEIRON_FMV_AVX512 compile definition, meaning
#     exactly "this clone is compiled into the runtime dispatch table".
#     SimdVec.cpp picks between the clones at RUNTIME via
#     __builtin_cpu_supports, resolved once per process.
#   - The probes say nothing about the host CPU; the binary works on
#     hosts with or without the feature.
#   - ARM64: NEON is architecture baseline, so the NEON tier is
#     compiled unconditionally (APEIRON_FMV_NEON, compile-time selection).
#   - MSVC has no target-attribute multiversioning: such builds stay
#     scalar unless /arch:AVX2 is passed globally, in which case
#     SimdVec.cpp uses a compile-time AVX2 tier (and the binary then
#     requires an AVX2 host).
set(APEIRON_FMV_BACKENDS "scalar")
if(APEIRON_ARCH STREQUAL "x86_64")
    if(NOT MSVC)
        check_cxx_source_compiles("
            #include <immintrin.h>
            __attribute__((target(\"avx2,fma\")))
            float probe(const float* a, const float* b) {
                __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(a),
                                          _mm256_loadu_ps(b),
                                          _mm256_setzero_ps());
                return _mm256_cvtss_f32(v);
            }
            int main() { return __builtin_cpu_supports(\"avx2\") ? 0 : 1; }
        " APEIRON_FMV_AVX2)
        check_cxx_source_compiles("
            #include <immintrin.h>
            __attribute__((target(\"avx512f,avx512dq\")))
            float probe(const float* a, const float* b) {
                __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(a),
                                          _mm512_loadu_ps(b),
                                          _mm512_setzero_ps());
                return _mm512_reduce_add_ps(v);
            }
            int main() { return __builtin_cpu_supports(\"avx512f\") ? 0 : 1; }
        " APEIRON_FMV_AVX512)
        if(APEIRON_FMV_AVX2)
            list(APPEND APEIRON_FMV_BACKENDS "avx2")
        endif()
        if(APEIRON_FMV_AVX512)
            list(APPEND APEIRON_FMV_BACKENDS "avx512")
        endif()
    endif()
elseif(APEIRON_ARCH STREQUAL "arm64")
    # NEON is baseline on ARM64 — no extra flags needed
    set(APEIRON_FMV_NEON TRUE)
    list(APPEND APEIRON_FMV_BACKENDS "neon")
endif()
list(JOIN APEIRON_FMV_BACKENDS ", " APEIRON_FMV_BACKENDS_STR)

# ============================================================================
# Build Options
# ============================================================================

# Embedding dimension compiled into components::kEmbedDim / VectorComponent
# (spec 6.1). Components.hpp falls back to 128 via #ifndef when this is not
# passed, but defining it here keeps the CLI, tests and consumers consistent.
set(APEIRON_EMBED_DIM 128 CACHE STRING "Embedding dimension for VectorComponent (spec 6.1)")

# Tier-3 (viz spec §2.3): the FTXUI dashboard becomes its own optional
# layer. OFF builds a fully working `aprn` without the `tui` command (and
# without the shell's :tui escape); core consumers — libapeiron.so, plugins,
# bench — stop transitively depending on FTXUI.
option(APEIRON_BUILD_TUI "Build the FTXUI terminal dashboard (TuiApp) and the `tui` command" ON)

# Tier-3 (viz spec §10.3): the graphical visualizer (aprn-viz). OFF is the
# default — CI and headless consumers pull no SDL3/ImGui toolchain — while
# the pure-geometry pieces it needs (Camera2D) still build everywhere so
# the camera tests run in every tree.
option(APEIRON_BUILD_VIZ "Build the aprn-viz graphical visualizer (SDL3 + Dear ImGui)" OFF)

# ============================================================================
# Dependencies
# ============================================================================

include(FetchContent)

# --- confy-cpp: Configuration management ---
FetchContent_Declare(
    confy
    GIT_REPOSITORY https://github.com/araray/confy-cpp.git
    GIT_TAG        8965c2158f880f63f450ce554fe074d50e60b884 # pinned for reproducible builds; was: main
    GIT_SHALLOW    FALSE # shallow clones cannot fetch a bare commit hash
)
FetchContent_MakeAvailable(confy)

# --- msgpack-c: binary serialization for GraphSnapshot (viz spec §2.2) ---
# The cpp branch's CMake defines only the header-only INTERFACE library
# msgpack-cxx (<msgpack.hpp>) — no compiled code. Its CMakeLists still
# declares cmake_minimum_required(3.1), which CMake >= 4.0 refuses unless
# CMAKE_POLICY_VERSION_MINIMUM is raised; the variable is scoped to the
# FetchContent'd project's own minimum-required call, not ours (3.25).
#
# MSGPACK_USE_BOOST defaults ON upstream, which makes the subproject's
# configure call find_package(Boost REQUIRED) — a hard failure on any
# machine without Boost headers (every CI runner, a clean checkout). We use
# none of msgpack's Boost-only adaptors (boost::optional/variant/fusion/
# string_ref), so it is forced OFF; msgpack-cxx then carries the
# MSGPACK_NO_BOOST interface definition and stays pure header-only. It has
# to be a FORCEd cache entry, not a plain variable: msgpack's old
# cmake_minimum_required leaves CMP0077 at OLD, so its option() would
# ignore a normal variable of the same name.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_Declare(
    msgpack
    GIT_REPOSITORY https://github.com/msgpack/msgpack-c.git
    GIT_TAG        cpp-6.1.1
    GIT_SHALLOW    TRUE
)
set(MSGPACK_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(MSGPACK_USE_BOOST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(msgpack)
unset(CMAKE_POLICY_VERSION_MINIMUM)

# --- FTXUI: Terminal User Interface library (Phase 3; optional layer) ---
if(APEIRON_BUILD_TUI)
    FetchContent_Declare(
        ftxui
        GIT_REPOSITORY https://github.com/ArthurSonzogni/FTXUI.git
        GIT_TAG        v5.0.0
        GIT_SHALLOW    TRUE
    )
    set(FTXUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(ftxui)
endif()

# --- SDL3 + Dear ImGui: graphical visualizer layer (viz spec §11; optional) ---
# Fetched only for APEIRON_BUILD_VIZ builds. SDL3 is pinned to the 3.2.0
# release; imgui ships no CMake project, so its sources (plus the SDL3 and
# OpenGL3 backends) are compiled into a plain static library here. The
# static/quiet pins keep the subproject from installing or building a .so
# inside our tree; libapeiron.so is unaffected (explicit SHARED keyword).
if(APEIRON_BUILD_VIZ)
    FetchContent_Declare(
        sdl3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
        GIT_TAG        release-3.2.0
        GIT_SHALLOW    TRUE
    )
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(sdl3)

    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.5
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui)

    find_package(OpenGL REQUIRED)
    add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
    )
    target_include_directories(imgui PUBLIC
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
    )
    target_link_libraries(imgui PUBLIC SDL3::SDL3 OpenGL::GL)
    # GLVND: libOpenGL.so's internal __glDispatch* symbols live in
    # libGLdispatch, and binutils >= 2.36 no longer resolves them through
    # the shared object's DT_NEEDED — the dispatch library joins the link
    # line explicitly (it ships in libglvnd-dev, the same package that
    # provides libOpenGL.so).
    find_library(GLDISPATCH_LIBRARY NAMES GLdispatch)
    if(GLDISPATCH_LIBRARY)
        target_link_libraries(imgui PUBLIC ${GLDISPATCH_LIBRARY})
    endif()

    # ImPlot v0.16 for the 9a persistence diagram/barcode panel. Pinned to
    # v0.16 (not v0.17+): later releases moved to ImGui 1.92-only APIs
    # (ImTextureRef) while our imgui is v1.91.5. Like imgui, implot ships
    # no CMake project, so its sources compile into a plain static library.
    FetchContent_Declare(
        implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG        v0.16
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(implot)

    add_library(implot STATIC
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp
        ${implot_SOURCE_DIR}/implot_demo.cpp
    )
    target_include_directories(implot PUBLIC ${implot_SOURCE_DIR})
    target_link_libraries(implot PUBLIC imgui)

    # Phase 10 item 4: stb_image_write — the PNG screenshot encoder.
    # stb ships single headers with no CMake project, so MakeAvailable
    # only populates stb_SOURCE_DIR (the implementation TU is
    # src/viz/GraphExport.cpp). stb publishes no tags, so the pin is
    # the upstream master commit; GIT_SHALLOW FALSE because a bare hash
    # is unfetchable from a shallow clone (the confy precedent). The
    # include dir + APEIRON_HAS_STB_IMAGE_WRITE switch are wired onto
    # apeiron_viz_core below (the target does not exist yet here).
    FetchContent_Declare(
        stb
        GIT_REPOSITORY https://github.com/nothings/stb.git
        GIT_TAG        21866938dc8288aec83f31bb02e655a0d3847cd7 # pinned for reproducible builds; stb has no tags
        GIT_SHALLOW    FALSE # shallow clones cannot fetch a bare commit hash
    )
    FetchContent_MakeAvailable(stb)
endif()

# ============================================================================
# Library: libapeiron
# ============================================================================

add_library(apeiron_core_obj OBJECT
    # Platform abstraction
    src/platform/MemoryMap.cpp

    # Core substrate
    src/core/Superblock.cpp
    src/core/Workers.cpp
    src/core/Metrics.cpp
    src/core/Trace.cpp
    src/core/HyperArena.cpp
    src/core/EntityManager.cpp
    src/core/ComponentRegistry.cpp
    src/core/SimdVec.cpp
    src/core/HNSWIndex.cpp
    src/core/SearchHarness.cpp
    src/core/GraphQuality.cpp
    src/core/Graph.cpp
    src/core/Digest.cpp
    src/core/ProjectionCache.cpp
    src/core/FormatV2.cpp
    src/core/FormatV2Writer.cpp
    src/core/FormatV2Snapshot.cpp
    src/core/Collection.cpp
    src/core/AtomicFile.cpp
    src/ConfigKeys.cpp
    src/BuildInfo.cpp
    # T2-01: persisted graph-edge store
    src/core/EdgeStore.cpp
    src/core/WriterLock.cpp
    src/core/WriteJournal.cpp
    # Tier-3: viz interchange snapshot (viz spec §2.2; seeded stub —
    # implementation lands with the wave)
    src/core/GraphSnapshot.cpp
    # Tier-3: graph-evolution event log (viz spec §5.5; seeded stub)
    src/core/EventLog.cpp
    src/core/Interrupt.cpp

    # Phase 2: Dynamics (systems)
    src/systems/PhysarumSolver.cpp
    src/systems/CannistraciHebb.cpp

    # Phase 2+: TDA Subsystem
    src/systems/DBSCAN.cpp
    src/systems/Mapper.cpp
    src/systems/PersistentHomology.cpp
    src/systems/Louvain.cpp
    src/systems/LayerMix.cpp
    src/systems/GraphComparison.cpp
    src/systems/TopologyPersistence.cpp
    src/systems/SheafConsistency.cpp
    src/systems/UnitSheaf.cpp
    src/systems/Monitors.cpp
    src/systems/Exposure.cpp
    src/systems/CapacityPlan.cpp

    # Phase 5: Data Pipeline (Ingestion)
    src/systems/Ingest.cpp
    src/systems/Lineage.cpp
    src/systems/Lexical.cpp
    src/systems/Explore.cpp
    src/systems/CommunityAlign.cpp
    src/systems/GraphSpaces.cpp
    src/systems/DiagramDistance.cpp
    src/systems/Grapheme.cpp
    src/systems/Assertions.cpp
    src/systems/LinkScores.cpp
    src/systems/Routes.cpp
    src/systems/Proposals.cpp
    src/systems/Families.cpp
    src/mcp/McpServer.cpp
    src/query/Shadow.cpp
    src/query/Bundle.cpp
    src/systems/Packet.cpp
    src/systems/Branches.cpp
    src/systems/Compact.cpp
    src/systems/ExportV2.cpp
    src/systems/Migrate.cpp
    # T2-06: schema discovery
    src/systems/SchemaDiscoverer.cpp
    # T2-11: curation commands
    src/systems/Curation.cpp
    # T2-16: plugin architecture (registry + C-ABI loader)
    src/systems/PluginManager.cpp

    # Phase 6: Cross-Language Bindings (C API)
    src/bindings/apeiron_c.cpp
    src/bindings/apeiron_v2.cpp

    # Phase 3: Experience (UI) — TuiApp.cpp lives in the optional
    # apeiron_tui layer (APEIRON_BUILD_TUI, viz spec §2.3)
    src/ui/BrailleCanvas.cpp
    # Tier-3: headless graph rendering split out of TuiApp (no FTXUI)
    src/ui/GraphRender.cpp
    src/ui/ForceLayout.cpp
    # 11-bh: viz spec §2.5 Barnes-Hut quadtree + drop-in layout wrapper
    src/ui/ForceLayoutBH.cpp
    # T2-09: shell REPL core (routing/history/NL hook; terminal in main.cpp)
    src/ui/Shell.cpp

    # Phase 4: Interface (CQL Query Language)
    src/query/Lexer.cpp
    src/query/Parser.cpp
    src/query/Cql2Parser.cpp
    src/query/Cql2Check.cpp
    src/query/Cql2Session.cpp
    src/query/Executor.cpp

    # v0.9.0: Audit remediation — shared init helper, background automata
    src/ArenaSession.cpp
    src/PinnedView.cpp
    src/systems/AutomataRunner.cpp
)

# PIC so the same objects can back libapeiron.so (shared C API for FFI).
set_target_properties(apeiron_core_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)

# No blanket SIMD flags: every source is compiled at the architecture
# baseline and reaches SIMD only through the runtime-dispatched kernels
# in src/core/SimdVec.cpp (Function Multiversioning — see the probes
# above).

# One summation order for every x86 backend (conformance review 6ae6cee):
# the kernels spell out each product and sum, and a contraction into a
# fused multiply-add would round differently in one clone than in another.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/core/SimdVec.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

target_include_directories(apeiron_core_obj PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(apeiron_core_obj PUBLIC
    confy
    msgpack-cxx
)

# Compile definitions for platform/arch and the embedding dimension.
# APEIRON_FMV_* mean "this SIMD backend is compiled into the runtime
# dispatch table" (compiler capability only — never a host CPU claim).
target_compile_definitions(apeiron_core_obj PUBLIC
    APEIRON_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    APEIRON_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    APEIRON_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    APEIRON_EMBED_DIM=${APEIRON_EMBED_DIM}
    $<$<STREQUAL:${APEIRON_ARCH},x86_64>:APEIRON_ARCH_X86_64>
    $<$<STREQUAL:${APEIRON_ARCH},arm64>:APEIRON_ARCH_ARM64>
    $<$<BOOL:${APEIRON_FMV_AVX2}>:APEIRON_FMV_AVX2=1>
    $<$<BOOL:${APEIRON_FMV_AVX512}>:APEIRON_FMV_AVX512=1>
    $<$<BOOL:${APEIRON_FMV_NEON}>:APEIRON_FMV_NEON=1>
)

# Static core — objects archived in; usage requirements forwarded from the
# object library so aprn / apeiron_tests links are unchanged.
add_library(apeiron_core STATIC $<TARGET_OBJECTS:apeiron_core_obj>)
target_link_libraries(apeiron_core PUBLIC apeiron_core_obj)

# Shared core — libapeiron.so exporting the aprn_* C API for FFI consumers.
add_library(apeiron SHARED $<TARGET_OBJECTS:apeiron_core_obj>)
target_link_libraries(apeiron PUBLIC apeiron_core_obj)

# Tier-3 (viz spec §2.3): the FTXUI dashboard as its own static layer.
# apeiron_tui PUBLIC-exports APEIRON_HAS_TUI so targets that link it
# (aprn, apeiron_tests) compile their TUI code paths; everything else stays
# FTXUI-free.
if(APEIRON_BUILD_TUI)
    add_library(apeiron_tui STATIC src/ui/TuiApp.cpp)
    target_link_libraries(apeiron_tui
        PUBLIC apeiron_core ftxui::screen ftxui::dom ftxui::component)
    target_compile_definitions(apeiron_tui PUBLIC APEIRON_HAS_TUI=1)
endif()

# Tier-3 (viz spec §2.3): the graphical visualizer layers. Camera2D is pure
# geometry and builds unconditionally — its tests must run in CI's GUI-less
# APEIRON_BUILD_VIZ=OFF trees — while the SDL3/ImGui-bound renderer, engine
# and theme plus the aprn-viz binary ride the gated layer. Phase 10 item 4
# adds GraphExport to the pure layer: the GraphML/GEXF/snapshot writers
# link everywhere; its PNG encoder compiles only where stb was fetched.
add_library(apeiron_viz_core STATIC
    src/viz/Camera2D.cpp
    # Phase 10 item 4: export writers (viz spec phase 10 item 4)
    src/viz/GraphExport.cpp
)
target_link_libraries(apeiron_viz_core PUBLIC apeiron_core)
if(APEIRON_BUILD_VIZ)
    # The stb fetch above is guarded by the same option, so GUI-less trees
    # never fetch it. PRIVATE include dir: only GraphExport.cpp includes
    # <stb_image_write.h>. PUBLIC switch: the viz-tree test binary and
    # aprn-viz reach write_png through this always-linked layer, while
    # GUI-less trees keep the honest-false refusal.
    target_include_directories(apeiron_viz_core PRIVATE ${stb_SOURCE_DIR})
    target_compile_definitions(apeiron_viz_core PUBLIC APEIRON_HAS_STB_IMAGE_WRITE=1)
endif()

# Tier-3 (viz spec §6): the engine<->viz wire layer — shared contracts
# (transport interface, message codecs, framing, [ipc] config) for the
# engine-side server and the viz-side client. GUI-free and POSIX-only,
# so it builds and tests in every tree.
add_library(apeiron_ipc STATIC
    src/ipc/FrameCodec.cpp
    src/ipc/UnixConnection.cpp
    # 9c: viz-side IPC client (non-inline poller/send half)
    src/ipc/IpcClient.cpp
    src/ipc/Protocol.cpp
    src/ipc/IpcConfig.cpp
    # 9c: engine-side server — listener, event fan-out, CQL bridge (§6.4)
    src/ipc/IpcServer.cpp
    # wave-11 (viz spec §6.1): WinConnection.cpp — the Win32 named-pipe
    # half of the platform factories — joins under if(WIN32) below
    # (the target_sources precedent apeiron_tests uses); POSIX trees
    # never compile it.
)
if(WIN32)
    target_sources(apeiron_ipc PRIVATE src/ipc/WinConnection.cpp)
endif()
target_link_libraries(apeiron_ipc PUBLIC apeiron_core)

if(APEIRON_BUILD_VIZ)
    add_library(apeiron_viz STATIC
        src/viz/GraphRenderer.cpp
        src/viz/InspectorPanel.cpp
        src/viz/DrilldownPanel.cpp
        src/viz/VizEngine.cpp
        src/viz/LensControls.cpp
        src/viz/PersistencePanel.cpp
        src/viz/MapperPanel.cpp
        src/viz/Theme.cpp
        src/viz/CommandBar.cpp
        src/viz/ReplayPanel.cpp
    )
    target_link_libraries(apeiron_viz PUBLIC apeiron_viz_core apeiron_ipc
                         imgui implot)
    target_compile_definitions(apeiron_viz PUBLIC APEIRON_HAS_VIZ=1)

    add_executable(aprn-viz src/viz/main_viz.cpp)
    target_link_libraries(aprn-viz PRIVATE apeiron_viz)
    set_target_properties(aprn-viz PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endif()

# Platform-specific link dependencies
if(WIN32)
    # Nothing extra — Win32 APIs are always available
elseif(APPLE)
    # mmap is in libc on macOS; dlopen is in libSystem
    target_link_libraries(apeiron_core PRIVATE ${CMAKE_DL_LIBS})
    target_link_libraries(apeiron PRIVATE ${CMAKE_DL_LIBS})
else()
    # Linux: may need -lrt for shm_open (we use file-backed mmap, but just in case)
    target_link_libraries(apeiron_core PRIVATE
        $<$<PLATFORM_ID:Linux>:rt>
        ${CMAKE_DL_LIBS}
    )
    target_link_libraries(apeiron PRIVATE
        $<$<PLATFORM_ID:Linux>:rt>
        ${CMAKE_DL_LIBS}
    )
endif()

# ============================================================================
# CLI: aprn executable
# ============================================================================

add_executable(aprn src/main.cpp)
target_link_libraries(aprn PRIVATE apeiron_core apeiron_ipc)
if(APEIRON_BUILD_TUI)
    target_link_libraries(aprn PRIVATE apeiron_tui)
endif()
set_target_properties(aprn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# ============================================================================
# Tests
# ============================================================================

include(CTest)
if(BUILD_TESTING)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "GoogleTest not found, fetching from source...")
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG        v1.14.0
            GIT_SHALLOW    TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(apeiron_tests
        tests/test_main.cpp
        tests/test_memory_map.cpp
        tests/test_superblock.cpp
        tests/test_entity_manager.cpp
        tests/test_component_registry.cpp
        tests/test_hyper_arena.cpp
        tests/test_simd_vec.cpp
        tests/test_hnsw_index.cpp
        tests/test_graph.cpp
        tests/test_physarum.cpp
        tests/test_cannistraci_hebb.cpp
        tests/test_selection_model.cpp
        tests/test_braille_canvas.cpp
        tests/test_force_layout.cpp
        # 11-bh: §2.5 quadtree + wrapper tests; §4.7 theme persistence
        tests/test_quadtree.cpp
        tests/test_force_layout_bh.cpp
        tests/test_theme_state.cpp
        tests/test_dbscan.cpp
        tests/test_mapper.cpp
        tests/test_persistent_homology.cpp
        tests/test_sheaf_consistency.cpp
        tests/test_unit_sheaf.cpp
        tests/test_monitors.cpp
        tests/test_exposure.cpp
        tests/test_capacity_plan.cpp
        tests/test_cql2_fuzz.cpp
        tests/test_ipc_fuzz.cpp
        tests/test_arena_damage.cpp
        tests/test_homology_oracle.cpp
        tests/test_regression_catalog.cpp
        tests/test_cql_lexer.cpp
        tests/test_cql_parser.cpp
        tests/test_cql_executor.cpp
        tests/test_snapshot_query.cpp
        # 9a: PersistencePanel §4.3/§5.4 model helpers (header-inline)
        tests/test_persistence_panel.cpp
        tests/test_persistence_isolation.cpp
        tests/test_store_states.cpp
        tests/test_projection_cache.cpp
        tests/test_format_v2.cpp
        tests/test_export_v2.cpp
        tests/test_migrate.cpp
        tests/test_collection.cpp
        tests/test_deleted_hits.cpp
        tests/test_link_bounds.cpp
        tests/test_cql_contract.cpp
        tests/test_owner_lane.cpp
        tests/test_append_gate.cpp
        tests/test_op_control.cpp
        tests/test_pinned_view.cpp
        tests/test_session_resolver.cpp
        tests/test_lineage.cpp
        tests/test_grapheme.cpp
        tests/test_search_harness.cpp
        tests/test_typed_reads.cpp
        tests/test_sheaf_triangle.cpp
        tests/test_doctor.cpp
        tests/test_live_views.cpp
        tests/test_hnsw_selection.cpp
        # 9b: MapperPanel §4.5 model helpers (header-inline)
        tests/test_mapper_panel.cpp
        tests/test_ingest.cpp
        # T2-06: schema discovery tests
        tests/test_schema_discoverer.cpp
        tests/test_c_api.cpp
        # v0.9.0: Audit remediation tests
        tests/test_automata_runner.cpp
        tests/test_auto_epsilon.cpp
        tests/test_arena_session.cpp
        # T1B-09: community detection + topology persistence tests
        tests/test_louvain.cpp
        tests/test_layer_mix.cpp
        tests/test_topology_persistence.cpp
        # T1B-11: CH→HNSW feedback loop (graph rerank)
        tests/test_search_rerank.cpp
        # T1E-07: benchmark harness smoke + parallel-CH determinism proof
        tests/test_bench_harness.cpp
        # T2-01: persisted graph-edge store (append/migrate/load/ceiling)
        tests/test_edge_store.cpp
        tests/test_cancel.cpp
        tests/test_graph_quality.cpp
        tests/test_graph_comparison.cpp
        tests/test_relations.cpp
        # Tier-3: GraphSnapshot interchange (viz spec §2.2)
        tests/test_graph_snapshot.cpp
        # Tier-3: EventLog for evolution replay (viz spec §5.5)
        tests/test_event_log.cpp
        # Phase 10 item 4: GraphExport writers (GraphML/GEXF golden,
        # .aprn-snap round-trip, PNG synthetic-frame encoder)
        tests/test_graph_export.cpp
        # Tier-3: IPC framing + codecs loopback (viz spec §6.2/§6.3)
        tests/test_ipc_framing.cpp
        # 9c: IPC transport hardening (split-prefix stitching, timeout
        # deadlines, oversized guard, 10k-frame stress; viz spec §6.5)
        tests/test_ipc_transport.cpp
        # T2-02/T2-03: durability (CoW superblock + resize)
        tests/test_durability.cpp
        tests/test_drilldown_model.cpp
        # 9c: engine-side IPC server over a real arena (viz spec §6.4)
        tests/test_ipc_engine.cpp
        # T2-07/T2-08: structured-field ingestion + ingest ergonomics tests
        tests/test_structured_ingest.cpp
        # T2-11: curation commands (link/unlink/delete/tag/note/edit-meta)
        tests/test_curation.cpp
        tests/test_assertions.cpp
        tests/test_link_scores.cpp
        tests/test_routes.cpp
        tests/test_proposals.cpp
        tests/test_branches.cpp
        tests/test_cql2.cpp
        tests/test_cql2_session.cpp
        tests/test_golden.cpp
        tests/test_packet.cpp
        tests/test_mcp.cpp
        tests/test_rerank.cpp
        tests/test_shadow.cpp
        tests/test_filter.cpp
        tests/test_bundle.cpp
        tests/test_workers.cpp
        tests/test_metrics.cpp
        tests/test_trace.cpp
        tests/test_write_journal.cpp
        tests/test_ingest_checkpoints.cpp
        tests/test_publication_boundary.cpp
        tests/test_lexical.cpp
        tests/test_explore.cpp
        tests/test_community_align.cpp
        tests/test_graph_spaces.cpp
        tests/test_diagram_distance.cpp
        # T2-09: shell REPL (escape routing, history, NL hook, completion)
        tests/test_shell.cpp
        # T2-12: JSON output / export / info introspection tests
        tests/test_json_output.cpp
        # T2-19: monoidal aggregation primitives (laws + ordered parallel reduce)
        tests/test_monoids.cpp
        # T2-16: plugin architecture (C-ABI registry, dlopen roundtrip,
        # component persistence through plugin-registered columns)
        tests/test_plugins.cpp
        # T2-18: programmable data pipelines (steps schema + CLI chain + guards)
        tests/test_pipeline.cpp
        # Tier-3: Camera2D viz geometry (pure math — runs in every tree)
        tests/test_camera2d.cpp
        # 9c: viz-side IPC client (pure apply helpers + loopback round-trips)
        tests/test_ipc_viz.cpp
        tests/test_replay_model.cpp
        # Tier-3: GraphRenderer §4.1 decision math (header-inline — every tree)
        tests/test_graph_renderer_math.cpp
        # Tier-3: InspectorPanel §4.2 model helpers (header-inline)
        tests/test_inspector_model.cpp
    )

    # test_typed_reads checks the shipped config/apeiron.toml against the key registry.

    target_compile_definitions(apeiron_tests PRIVATE APEIRON_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

    target_link_libraries(apeiron_tests PRIVATE
        apeiron_core
        apeiron_ipc
        GTest::gtest_main
        # T2-16: raw dlopen/dlsym probes in test_plugins.cpp
        ${CMAKE_DL_LIBS}
    )
    # Tier-3: the TUI tests ride along only when the dashboard is built.
    if(APEIRON_BUILD_TUI)
        target_sources(apeiron_tests PRIVATE tests/test_tui_app.cpp)
        target_link_libraries(apeiron_tests PRIVATE apeiron_tui)
    endif()
    # Tier-3: camera tests link the pure viz geometry layer (always built).
    target_link_libraries(apeiron_tests PRIVATE apeiron_viz_core)
    # T2-16: where the example plugin .so files are built (see the
    # Plugins section below). Tests guard on the directory existing, so an
    # APEIRON_BUILD_PLUGINS=OFF build skips the dlopen cases cleanly.
    target_compile_definitions(apeiron_tests PRIVATE
        APEIRON_PLUGIN_BUILD_DIR="${CMAKE_BINARY_DIR}/plugins"
    )

    include(GoogleTest)
    gtest_discover_tests(apeiron_tests)

    # API-02: apeiron_v2.h compiles as C with the published struct layout,
    # and a C caller links and runs against the shared library.
    enable_language(C)
    add_executable(c_abi_v2_layout tests/c_abi_v2_layout.c)
    set_target_properties(c_abi_v2_layout PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_include_directories(c_abi_v2_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(c_abi_v2_layout PRIVATE apeiron)
    add_test(NAME c_abi_v2_layout COMMAND c_abi_v2_layout)
endif()

# T22 (spec Part 20): each configured tree checks that it is the profile it
# was configured as (doctor's build report, the optional artifacts, and a
# disabled feature refused by name). See scripts/check_build_profile.py.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND BUILD_TESTING)
    add_test(NAME build_profile
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_build_profile.py
                     ${CMAKE_BINARY_DIR})
endif()

# ==== Begin Plugins (T2-16) ================================================
#
# Example plugins for the drop-in loader (spec v1r1 §Plug-in Mechanisms).
# Each is a tiny MODULE library exporting aprn_plugin_register (the C ABI
# declared in include/apeiron/systems/PluginManager.hpp) and is built
# into build/plugins/ so hosts, tests and drop-in folders can dlopen it:
#
#   cmake -B build -DAPEIRON_BUILD_PLUGINS=ON   (the default)
#   ctest --test-dir build -R Plugin
#
# The plugin sources reference the host only through the C-ABI function
# table, so nothing from the statically linked core is pulled into the
# .so files; ${CMAKE_DL_LIBS} covers platforms where dlopen needs -ldl.

option(APEIRON_BUILD_PLUGINS "Build the example plugins into build/plugins/" ON)

if(APEIRON_BUILD_PLUGINS)
    foreach(_plugin sentiment_component link_predictor)
        add_library(${_plugin} MODULE plugins/${_plugin}.cpp)
        target_link_libraries(${_plugin} PRIVATE apeiron_core ${CMAKE_DL_LIBS})
        set_target_properties(${_plugin} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
        )
    endforeach()
endif()

# ==== End Plugins (T2-16) ==================================================


# ============================================================================
# Benchmarks (T1E-07: scale benchmarks & parallel hot loops)
# ============================================================================
#
# apeiron_bench — standalone measurement harness (HNSW scale, ingest
# throughput, CH predict sequential-vs-threaded, Braille render, force
# layout exact/Barnes-Hut, Louvain, snapshot msgpack, IPC loopback). OFF
# by default so plain builds gain nothing; enable with:
#
#   cmake -B build -DAPEIRON_BUILD_BENCH=ON
#   ./build/bin/aprn_bench            (see benchmarks/README.md)
#
# The scenario implementations live in a small static library so the ctest
# smoke coverage (tests/test_bench_harness.cpp) exercises the same code
# without requiring the executable target.

option(APEIRON_BUILD_BENCH "Build the aprn_bench benchmark executable" OFF)

if(BUILD_TESTING OR APEIRON_BUILD_BENCH)
    add_library(apeiron_bench STATIC benchmarks/bench_scenarios.cpp)
    # Repo root on the public include path: bench sources include their own
    # headers as "benchmarks/bench_scenarios.hpp", and consumers of the
    # library (aprn_bench, apeiron_tests) must resolve that too.
    target_include_directories(apeiron_bench PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_link_libraries(apeiron_bench PUBLIC apeiron_core)
    # §9.3 scenarios: the IPC loopback drives apeiron_ipc's transport,
    # framing and the viz-side IpcClient drain (link-only, no edits there).
    target_link_libraries(apeiron_bench PUBLIC apeiron_ipc)
    # The render scenario drives the TUI canvas; ride the optional layer.
    if(APEIRON_BUILD_TUI)
        target_link_libraries(apeiron_bench PUBLIC apeiron_tui)
    endif()

    if(BUILD_TESTING)
        target_link_libraries(apeiron_tests PRIVATE apeiron_bench)
    endif()
endif()

if(APEIRON_BUILD_BENCH)
    add_executable(aprn_bench benchmarks/aprn_bench.cpp)
    target_link_libraries(aprn_bench PRIVATE apeiron_bench)
    set_target_properties(aprn_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endif()

# ==== End Benchmarks (T1E-07) ==================================================

# ==== Begin Python NL agent tests (T2-14/T2-10) =============================
#
# Optional ctest coverage for the apeiron.agent NL agent package
# (bindings/python/apeiron/). The package is install-free — it runs
# off PYTHONPATH — so this gate only wires a pytest entry point with the
# environment the suite expects:
#
#   cmake -B build -DAPEIRON_BUILD_AGENT=ON
#   ctest --test-dir build -R agent_python_tests
#
# The agent tests are offline-deterministic: a scripted translator
# stands in for the LLM (no provider, no network).

option(APEIRON_BUILD_AGENT "Run the apeiron.agent Python tests through ctest" OFF)

if(BUILD_TESTING AND APEIRON_BUILD_AGENT)
    find_program(PYTHON3_EXECUTABLE python3 REQUIRED)
    add_test(
        NAME agent_python_tests
        COMMAND ${PYTHON3_EXECUTABLE} -m pytest
                    bindings/python/tests/test_agent.py -q
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    set_tests_properties(agent_python_tests PROPERTIES
        ENVIRONMENT
            "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/bindings/python;APRN_LIB=${CMAKE_BINARY_DIR}/libapeiron.so"
    )
endif()

# ==== End Python NL agent tests (T2-14/T2-10) ===============================


# ============================================================================
# Python bindings (T2-13)
# ============================================================================

option(APEIRON_BUILD_PYTHON
    "Build the apeiron_native nanobind extension (needs Python + nanobind)" OFF)

if(APEIRON_BUILD_PYTHON)
    # Requires -DPython_EXECUTABLE=... pointing at an interpreter with
    # nanobind installed (see bindings/python/README.md). The default OFF
    # keeps configure/build entirely Python-free; the standalone path
    # (cmake -S bindings/python, documented in bindings/python/README.md
    # and driven by bindings/python/build_native.sh) does not use this
    # option at all.
    add_subdirectory(bindings/python)
endif()


# ============================================================================
# Status Summary
# ============================================================================

message(STATUS "")
message(STATUS "=== Apeiron Build Configuration ===")
message(STATUS "Version:      ${PROJECT_VERSION}")
message(STATUS "Build type:   ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "Architecture: ${APEIRON_ARCH}")
message(STATUS "SIMD:         runtime dispatch; compiled backends: ${APEIRON_FMV_BACKENDS_STR}")
message(STATUS "Platform:     ${CMAKE_SYSTEM_NAME}")
message(STATUS "Testing:      ${BUILD_TESTING}")
message(STATUS "TUI layer:    ${APEIRON_BUILD_TUI}")
message(STATUS "Viz layer:    ${APEIRON_BUILD_VIZ}")
message(STATUS "")
message(STATUS "Phase 1a: Core Substrate ✓")
message(STATUS "  - Platform MemoryMap abstraction")
message(STATUS "  - HyperArena (memory-mapped file engine)")
message(STATUS "  - EntityManager (bitmask allocation)")
message(STATUS "  - ComponentRegistry (dynamic SoA columns)")
message(STATUS "")
message(STATUS "Phase 1b: Vector Index ✓")
message(STATUS "  - SIMD distance kernels (runtime dispatch: ${APEIRON_FMV_BACKENDS_STR})")
message(STATUS "  - HNSW nearest-neighbor index")
message(STATUS "  - Graph adjacency heap-side (arena region holds HNSW only)")
message(STATUS "")
message(STATUS "Phase 2: Dynamics (Brain) ✓")
message(STATUS "  - Graph adjacency structure")
message(STATUS "  - Physarum flux solver (bio-mimetic pathfinding)")
message(STATUS "  - Cannistraci-Hebb link prediction (epitopological engine)")
message(STATUS "  - Background CH automata runner (std::jthread)")
message(STATUS "")
message(STATUS "Phase 3: Experience (CLI) ✓")
message(STATUS "  - Braille canvas rasterizer")
message(STATUS "  - Fruchterman-Reingold force layout")
message(STATUS "  - FTXUI split-pane dashboard (optional: APEIRON_BUILD_TUI)")
message(STATUS "")
message(STATUS "Phase 4: Interface (CQL) ✓")
message(STATUS "  - Lexer/tokenizer")
message(STATUS "  - Recursive-descent parser")
message(STATUS "  - Query executor (Graph/CH/Physarum/Mapper dispatch)")
message(STATUS "  - Sheaf Consistency Engine (cohomological truth maintenance)")
message(STATUS "")
message(STATUS "Phase 5: Data Pipeline ✓")
message(STATUS "  - Document ingestion (.txt, .csv, .jsonl, .md, .html, .json)")
message(STATUS "  - Stub/File/External embedding providers")
message(STATUS "  - TOML config wiring (confy-cpp): arena/hnsw/ingest/embedding sections")
message(STATUS "  - plus physarum/automata/community/tui/query/ipc/plugins/viz")
message(STATUS "")
message(STATUS "Phase 6: Cross-Language Bindings (Foundation) ✓")
message(STATUS "  - C API header (apeiron_c.h) for Python/Rust FFI")
message(STATUS "  - Shared library (libapeiron.so) exporting the aprn_* C API")
message(STATUS "  - Opaque handle types with C ABI stability")
message(STATUS "")
message(STATUS "v0.9.0 Audit Remediation ✓")
message(STATUS "  - ArenaSession shared init helper (dedup)")
message(STATUS "  - TextOffsetEntry promoted to Types.hpp")
message(STATUS "  - Named constants (snippet_max, homology_cap, history_lines)")
message(STATUS "  - DBSCAN auto-epsilon (k-NN distance heuristic)")
message(STATUS "  - AutomataRunner (background CH via std::jthread)")
message(STATUS "")
message(STATUS "Tier-3: Visualization ✓")
message(STATUS "  - TUI build split: apeiron_tui layer (APEIRON_BUILD_TUI)")
message(STATUS "  - GraphSnapshot (msgpack-c, header-only) + EventLog replay history")
message(STATUS "  - IPC engine/viewer stream (Unix socket; named pipe on Windows)")
message(STATUS "  - GUI layer: apeiron_viz + aprn-viz binary (APEIRON_BUILD_VIZ)")
message(STATUS "")

# OPS-02: the revision at configure time and the build options, on the one
# source that reports them (a new revision recompiles one file).
execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE APEIRON_GIT_REVISION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET RESULT_VARIABLE APEIRON_GIT_RC)
if(NOT APEIRON_GIT_RC EQUAL 0 OR APEIRON_GIT_REVISION STREQUAL "")
    set(APEIRON_GIT_REVISION "unknown")
else()
    execute_process(
        COMMAND git status --porcelain --untracked-files=no
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE APEIRON_GIT_DIRTY
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT APEIRON_GIT_DIRTY STREQUAL "")
        string(APPEND APEIRON_GIT_REVISION "+dirty")
    endif()
endif()
set(APEIRON_BUILD_INFO_DEFS
    APEIRON_GIT_REVISION="${APEIRON_GIT_REVISION}"
    APEIRON_BUILD_TYPE_NAME="${CMAKE_BUILD_TYPE}")
if(APEIRON_BUILD_VIZ)
    list(APPEND APEIRON_BUILD_INFO_DEFS APEIRON_VIZ_CONFIGURED=1)
endif()
if(APEIRON_BUILD_PLUGINS)
    list(APPEND APEIRON_BUILD_INFO_DEFS APEIRON_PLUGINS_CONFIGURED=1)
endif()
set_source_files_properties(src/BuildInfo.cpp PROPERTIES
    COMPILE_DEFINITIONS "${APEIRON_BUILD_INFO_DEFS}")
