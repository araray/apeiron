# Build and test Apeiron

[Documentation](../README.md) · [First run](../../USAGE.md) · [Developer API](../reference/cpp.md)

## Build on Linux

Use CMake 3.25 or newer, Git and a compiler with a C++23 standard library including `std::expected`. CMake refuses GCC older than 13, Clang older than 17, Apple Clang older than 16 and MSVC older than 19.37. Boost is not needed: msgpack-c is configured header-only with `MSGPACK_USE_BOOST=OFF`. The build forces that setting, so a clean machine without Boost headers configures as-is. A successful build of the msgpack codec does not show that the host allows a live listener. That is decided at run time: when `aprn tui` cannot bind `[ipc] socket_path`, it prints one stderr line and runs without IPC. The memory mapper contains POSIX and Win32 branches, but the current external embedder includes POSIX process APIs unconditionally. These instructions cover Linux. The compiler checks alone do not establish native Windows compatibility.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
./build/bin/aprn --version
./build/bin/aprn cql STATS
```

The last command should report a 30-node demo. Use a separate build directory for a different compiler or architecture. Reduce parallelism if compilation exhausts memory.

| Target | Typical Linux output | Use |
| --- | --- | --- |
| `aprn` | `build/bin/aprn` | CLI, CQL and interactive dashboard |
| `apeiron_core` | `build/libapeiron_core.a` | Static C++ target for CMake consumers |
| `apeiron` | `build/libapeiron.so` | Shared library for the C API and bindings |
| `apeiron_tests` | `build/apeiron_tests` | Project GoogleTest executable |
| `aprn_bench` | `build/bin/aprn_bench` | Optional performance scenarios (`APEIRON_BUILD_BENCH`) |
| `aprn-viz` | `build/bin/aprn-viz` | Optional graphical viewer (`APEIRON_BUILD_VIZ`) |
| `sentiment_component`, `link_predictor` | `build/plugins/*.so` | Example plugins (`APEIRON_BUILD_PLUGINS`) |

The [build definition](../../CMakeLists.txt) uses a position-independent object library to build both library variants. Build only a specific target with `cmake --build build --target aprn --parallel 4`. To use Python or Rust as well, build `apeiron`.

## Configure the build

| CMake cache variable | Default | Use |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | `Release` on single-config generators | Use `Debug` or `RelWithDebInfo` for investigation |
| `BUILD_TESTING` | `ON` | Enable project tests and GoogleTest discovery |
| `APEIRON_BUILD_TUI` | `ON` | Build the FTXUI dashboard (`aprn tui`, the shell's `:tui`). `OFF` drops FTXUI entirely |
| `APEIRON_BUILD_VIZ` | `OFF` | Build `aprn-viz` with SDL3, Dear ImGui and ImPlot (fetched; needs OpenGL development files) |
| `APEIRON_BUILD_PLUGINS` | `ON` | Build the example plugins into `build/plugins/` |
| `APEIRON_BUILD_BENCH` | `OFF` | Build the benchmark executable |
| `APEIRON_BUILD_AGENT` | `OFF` | Run the `apeiron.agent` Python tests through CTest |
| `APEIRON_BUILD_PYTHON` | `OFF` | Build the `apeiron_native` nanobind extension in this tree; pass `-DPython_EXECUTABLE=` an interpreter with nanobind |
| `APEIRON_EMBED_DIM` | `128` | Width of typed C++ vector components. Keep consumers compiled consistently. |

**Build profiles.** A minimal build turns the optional parts off (`-DAPEIRON_BUILD_TUI=OFF -DAPEIRON_BUILD_PLUGINS=OFF`); a viewer build turns `APEIRON_BUILD_VIZ` on. Each tree's `build_profile` test (`scripts/check_build_profile.py`) checks that the tree is the profile it was configured as:
- `aprn doctor --json` reports the TUI, viewer and plugin options as configured;
- `aprn-viz`, the example plugins and `aprn_bench` exist exactly when their options are on;
- a disabled TUI is refused by name ("built without TUI support", exit 1), not as an unknown command.

On x86-64 the distance kernels use function multiversioning: CMake probes which SIMD clones the compiler can build (AVX2+FMA, AVX-512F+DQ) and compiles them beside a portable scalar baseline. At runtime the process resolves its CPU's capabilities once and dispatches to the widest available tier, so one binary serves mixed fleets — the probes say nothing about any particular host. ARM64 compiles its baseline NEON tier at compile time. MSVC cannot build runtime-dispatched clones and stays scalar unless `/arch:AVX2` is passed globally (the binary then needs an AVX2 host). The `aprn_bench` header and the index/query commands print the backend chosen at runtime.

The x86-64 tiers are interchangeable in their results, not just close: scalar, AVX2 and AVX-512 compute the same rounded operations in the same order, so a distance, a score and every rank built on them are bit-for-bit equal whichever tier a host selects. The canonical order is sixteen partial sums over whole blocks of 16 elements, one block of 8 into the first eight sums, a fixed fold (`s[j] + s[j+8]`, then four apart, then pairs) and the remaining elements in order. Each product and each sum is rounded on its own, so no tier uses fused multiply-add and `SimdVec.cpp` is compiled with `-ffp-contract=off`. NEON on ARM64 keeps its own fused order, and its results may differ from x86-64 in the last bits.

The first configure fetches pinned confy-cpp (which brings tomlplusplus, cxxopts and nlohmann_json), msgpack-c `cpp-6.1.1`, and FTXUI 5.0.0 when the dashboard is enabled; a viewer build also fetches SDL3, Dear ImGui, ImPlot and stb. CMake first looks for installed GoogleTest, then fetches 1.14.0 when tests are enabled. The [build script](../../scripts/build.sh) is an optional wrapper.

## Reuse a local dependency cache

For an offline build, point CMake to source trees from a compatible prior configure. This example assumes GoogleTest is installed. If needed, supply `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/absolute/path/to/googletest` as well.

```sh
deps="$PWD/build/_deps"
cmake -S . -B build-offline -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_CONFY="$deps/confy-src" \
  -DFETCHCONTENT_SOURCE_DIR_MSGPACK="$deps/msgpack-src" \
  -DFETCHCONTENT_SOURCE_DIR_FTXUI="$deps/ftxui-src" \
  -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS="$deps/tomlplusplus-src" \
  -DFETCHCONTENT_SOURCE_DIR_CXXOPTS="$deps/cxxopts-src" \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$deps/nlohmann_json-src"
cmake --build build-offline --parallel 4
```

A viewer build (`-DAPEIRON_BUILD_VIZ=ON`) also needs `FETCHCONTENT_SOURCE_DIR_SDL3`, `_IMGUI`, `_IMPLOT` and `_STB`. If a source directory is absent, populate the cache first or configure with network access. Check cached dependency revisions when reproducing a build.

## Run tests

```sh
ctest --test-dir build --output-on-failure
./build/apeiron_tests --gtest_brief=1
./build/apeiron_tests --gtest_filter='Superblock.*'
```

CTest may also discover dependency tests. The project binary runs the Apeiron suites alone. PDF extraction tests require `pdftotext` from Poppler. External-provider cases use Python 3. To verify the [language bindings](../reference/bindings.md), install NumPy and pytest in your chosen Python environment and have a Rust toolchain available.

```sh
export APRN_LIB="$PWD/build/libapeiron.so"
python3 -m pytest -q bindings/python/tests
cargo test --locked --manifest-path bindings/rust/Cargo.toml
```

### Hostile CQL input

`Cql2Fuzz.*` mutates every golden request (contracts/golden/fieldnotes.cql) with seeded deletions, insertions of tokens and broken UTF-8, byte changes, duplications, truncations and splices, and adds hand-made extremes: deep nesting, oversized statements, scripts past the statement limit, a NUL byte, a BOM, an encoded surrogate. Each input checks within a second, without throwing, to a checked script or one diagnostic with a documented code and stage and a span inside the text. A script that checks must normalize to text that checks again to the same statements.

`Cql2Ring.ExecutionUnderSeededOptionValuesGivesTypedRecords` runs every statement kind with option values from their edges (zero, one, the population, above it, the integer extremes, fractions) and validates each record against the result contract.

The suite runs 20,000 mutations with a fixed seed. For a wider local search, set the rounds and the seed:

```sh
APRN_FUZZ_ROUNDS=1000000 APRN_FUZZ_SEED=7 ./build/apeiron_tests --gtest_filter='Cql2Fuzz.*'
```

### Reference barcodes

`HomologyOracle.*` compares the engine's barcodes with reference barcodes from Ripser.py and GUDHI, stored in `tests/data/homology_oracle.json`. The file holds seven point sets: complete Euclidean fixtures (circles, a 3-D cloud, a 120-point line in both orders) and two complexes truncated at a radius.

The comparison follows spec Part 12. Distances are computed by the same float64 operations on both sides and rounded to float32. Zero-length bars are dropped. Counts and censoring are compared before values, which must agree within 1e-6 + 1e-5 × |reference|. The test also checks that a full line has no H₁ bar, that a capped run returns a completed prefix or refuses, and that shuffling the point order keeps the multiset.

The test reads the stored file and needs neither oracle. To check the file against the oracles, or to rewrite it after changing the fixtures, use a Python with wheels for both (3.13 or older):

```sh
uv venv -p 3.11 /tmp/oracle && uv pip install -p /tmp/oracle/bin/python numpy ripser gudhi
/tmp/oracle/bin/python scripts/homology_oracle.py --check   # recompute and compare
/tmp/oracle/bin/python scripts/homology_oracle.py           # rewrite the file
```

## Run a small benchmark

```sh
cmake -S . -B build -DAPEIRON_BUILD_BENCH=ON
cmake --build build --target aprn_bench --parallel 4
./build/bin/aprn_bench --quick --out build/quick.md
```

Start with `--quick` before increasing scale. The [benchmark manual](../../benchmarks/README.md) covers scenario selection, recall, parallel prediction, and resource requirements. Keep local output separate from the [published measurements](../../benchmarks/BENCHMARKS.md).
