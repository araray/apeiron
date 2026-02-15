# Apeiron

**An Autopoietic Architecture for Semantic Data Discovery**

[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)]()
[![Arch](https://img.shields.io/badge/arch-x86__64%20%7C%20ARM64-green.svg)]()

Apeiron is a from-scratch, topology-aware knowledge engine built in modern C++23. It treats data discovery as a biological and mathematical process — not just vector similarity.

> *Apeiron* (ἄπειρον) — Greek for "unlimited," "boundless." From pre-Socratic philosophy, the primordial substance from which all things arise.

---

## Current Status: Phase 2 — Dynamics (The Brain) ✅

The autopoietic systems that give Apeiron its "living" quality:

### Phase 2: Dynamics (new)

| Component | Status | Description |
|-----------|--------|-------------|
| `Graph` | ✅ | Weighted adjacency structure with edge types (Original, HNSW, Hallucinated, Physarum) |
| `PhysarumSolver` | ✅ | Bio-mimetic pathfinding via Physarum polycephalum flux dynamics |
| `CannistraciHebbSystem` | ✅ | CH3-L3 epitopological link prediction — proposes latent edges |
| Graph Tests | ✅ | 27 tests — nodes, edges, neighbors, common neighbors, entity mapping |
| Physarum Tests | ✅ | 17 tests — chain/diamond/grid paths, pressure fields, multi-source |
| CH Tests | ✅ | 21 tests — CH scores, proposals, insertion, closed-loop integration |

### Phase 1b: HNSW + SIMD

| Component | Status | Description |
|-----------|--------|-------------|
| `SimdVec` | ✅ | AVX2+FMA / NEON / scalar distance kernels (L2, cosine, IP) |
| `HNSWIndex` | ✅ | Multi-layer skip-list graph stored in mmap'd arena |
| HNSW Tests | ✅ | 23 tests — recall, persistence, level distribution, edge cases |
| SIMD Tests | ✅ | 30 tests — correctness vs naïve, all metrics, all dimensions |

### Phase 1a: Core Substrate

| Component | Status | Description |
|-----------|--------|-------------|
| `MemoryMap` | ✅ | Cross-platform mmap abstraction (POSIX + Win32) |
| `Superblock` | ✅ | Arena file header with region layout |
| `EntityManager` | ✅ | Bitmask-based entity allocation/recycling |
| `ComponentRegistry` | ✅ | Dynamic SoA column registration and access |
| `HyperArena` | ✅ | Top-level arena manager (ties everything together) |
| `Components` | ✅ | VectorComponent, TopologyComponent, AutomataState, TextRef |
| `aprn` CLI | ✅ | `init`, `info`, `index`, `query` commands |
| Test suite | ✅ | **169 Apeiron tests** + 204 confy-cpp tests, all passing |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    SYSTEMS (Phase 2: Dynamics)                   │
│  ┌───────────────┐  ┌───────────────────┐  ┌────────────────┐   │
│  │   Physarum     │  │  Cannistraci-Hebb │  │     (TDA       │   │
│  │   Solver       │  │  Link Predictor   │  │     Mapper)    │   │
│  │  Bio-mimetic   │  │  Epitopological   │  │   Phase 3+     │   │
│  │  pathfinding   │  │  learning         │  │                │   │
│  └───────┬───────┘  └────────┬──────────┘  └───────┬────────┘   │
│          └──────────────┬────┴──────────────────────┘            │
│                         │                                         │
│  ┌──────────────────────┴──────────────────────────────────────┐ │
│  │                      Graph (Adjacency)                      │ │
│  │       Weighted edges · Edge types · Common neighbors        │ │
│  └──────────────────────┬──────────────────────────────────────┘ │
├──────────────────────────┼───────────────────────────────────────┤
│                    SUBSTRATE (Phase 1)                            │
│  ┌────────┐ ┌──────────────┐ ┌─────────┐ ┌──────────────────┐   │
│  │ Entity │ │  Component   │ │  Blob   │ │   HNSW Index     │   │
│  │Manager │ │  Registry    │ │  Heap   │ │  ┌────────────┐  │   │
│  └───┬────┘ └──────┬───────┘ └────┬────┘ │  │SIMD Kernels│  │   │
│      │             │              │       │  │AVX2|NEON|  │  │   │
│      │             │              │       │  │  Scalar    │  │   │
│      │             │              │       │  └────────────┘  │   │
│  ┌───┴─────────────┴──────────────┴───────┴──────────────────┐   │
│  │             Memory-Mapped Arena File                       │   │
│  │  [Superblock | Bitmask | Registry |                        │   │
│  │   Dense Arrays | Graph Region | Blob Heap ]                │   │
│  └──────────────────────┬─────────────────────────────────────┘   │
│  ┌──────────────────────┴─────────────────────────────────────┐   │
│  │          Platform MemoryMap (mmap / Win32)                 │   │
│  └────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

**Key design principles:**
- **Data-Oriented Design (DOD):** Structure-of-Arrays layout for cache-friendly SIMD processing.
- **Entity Component System (ECS):** Entities are just IDs; components are flat POD arrays.
- **Zero-Copy:** The entire state lives in a single mmap'd file. Python/Rust can bind directly.
- **Persistence:** Close and reopen the file — all state survives.

---

## Build

### Prerequisites

- **C++23 compiler:** GCC 13+, Clang 17+, MSVC 2022 17.7+, Apple Clang 16+
- **CMake 3.25+**
- **Git** (for FetchContent dependencies)

### Quick Start

```bash
# Configure
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build -j$(nproc)

# Test
ctest --test-dir build --output-on-failure

# CLI — arena management
./build/bin/aprn init my_knowledge.aprn
./build/bin/aprn info my_knowledge.aprn

# CLI — vector indexing & search (Phase 1b)
./build/bin/aprn index my_knowledge.aprn vectors.bin
./build/bin/aprn query my_knowledge.aprn query.bin -k 10
```

### Build Script

```bash
./scripts/build.sh build    # Configure + build
./scripts/build.sh test     # Run tests
./scripts/build.sh rebuild  # Clean rebuild
```

---

## Dependencies

All fetched automatically via CMake FetchContent:

| Library | Version | Purpose |
|---------|---------|---------|
| [confy-cpp](https://github.com/araray/confy-cpp) | main | Configuration management |
| [GoogleTest](https://github.com/google/googletest) | 1.14.0 | Testing (dev only) |

---

## Roadmap

| Phase | Name | Scope | Status |
|-------|------|-------|--------|
| **1a** | Core Substrate | Arena, entities, components, blob heap | ✅ Done |
| **1b** | Vector Index | HNSW + SIMD distance kernels on SoA arrays | ✅ Complete |
| **1c** | Python Bindings | Zero-copy numpy views via buffer protocol | Planned |
| **2** | Dynamics | TDA Mapper, CH automata, Physarum solver | Planned |
| **3** | Experience | FTXUI/Notcurses TUI, Braille canvas | Planned |
| **4** | Interface | Query language parser, NL query support | Planned |

---

## License

MIT

---

*"What comes after the vector database? An autopoietic, topology-aware, algebraically-grounded engine that treats knowledge as a living network."*
