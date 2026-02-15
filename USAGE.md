# Apeiron Usage Guide

## CLI Commands

### Create a New Arena

```bash
aprn init <path>
```

Creates a new memory-mapped arena file with default settings (256 MiB, 1M entity capacity).

**Example:**
```bash
$ aprn init knowledge.aprn
Creating arena: "knowledge.aprn"
  Size:     256 MiB
  Capacity: 1048576 entities
Arena created successfully.
```

### Inspect an Arena

```bash
aprn info <path>
```

Displays metadata about an existing arena file, including graph region (HNSW) statistics.

**Example:**
```bash
$ aprn info knowledge.aprn
Arena: "knowledge.aprn"
  Version:        1
  Entity capacity: 1048576
  Entity count:    100
  Components:      0
  Graph region:    53656832 / 53656832 bytes
  Blob heap used:  12800 / 80485120 bytes
  File size:       268435456 bytes (256 MiB)
```

### Index Vectors (Phase 1b)

```bash
aprn index <arena> <vectors.bin>
```

Load vectors from a binary file and insert them into the HNSW index. Vectors are persisted in the blob heap for later query access.

**Vector file format** (binary, little-endian):
- `uint32_t count` — number of vectors
- `uint32_t dim` — embedding dimension
- `float[count * dim]` — vector data (row-major)

**Example:**
```bash
$ aprn index knowledge.aprn embeddings.bin
Loaded 1000 vectors (dim=1536)
HNSW index capacity: 298092 nodes
SIMD backend: AVX2+FMA
  Indexed: 1000 / 1000
  Inserted 1000 vectors in 420.5 ms (0.42 ms/vec)
Arena flushed.
```

### Search Nearest Neighbors (Phase 1b)

```bash
aprn query <arena> <query.bin> [-k N]
```

Search for the k nearest neighbors of query vectors. Default k=10.

**Example:**
```bash
$ aprn query knowledge.aprn query.bin -k 5
Index has 1000 nodes (dim=1536)
SIMD backend: AVX2+FMA

Query 0 (182.6 µs, k=5):
  [0] entity=39   dist=0.618056
  [1] entity=60   dist=0.620389
  [2] entity=77   dist=0.623625
  [3] entity=74   dist=0.649998
  [4] entity=97   dist=0.679557
```

### Interactive TUI Dashboard (Phase 3)

```bash
aprn tui [<arena>]
```

Launch the interactive 4-pane terminal dashboard. Without an arena argument, a demo graph is rendered. The TUI features:

- **Lens pane** (left): Layout parameter sliders (iterations, gravity), relayout button, graph stats
- **Map pane** (center): Real-time Braille canvas graph visualization via FTXUI
- **Inspector pane** (right): Node details, degree, community, hallucinated links
- **Command pane** (bottom): REPL for commands (`help`, `stats`)

**Navigation:** Arrow keys ← → cycle through nodes, `q` quits, `Enter` runs commands.

### Headless Braille Render (Phase 3)

```bash
aprn render [-w WIDTH] [-h HEIGHT] [--no-color]
```

Render a graph to Unicode Braille characters on stdout. Useful for scripting, piping to files, or terminals without FTXUI support.

**Example:**
```bash
$ aprn render -w 80 -h 40 --no-color
⠀⠀⡏⠙⡻⠛⠭⠿⣫⣍⣉⠉⣉⣭⣛⡩⠭⠝⠛⠛⠉⠉...
⠀⠀⡗⠉⠀⠀⠀⠀⠀⠀⠈⠹⡫⡀⠀⠀⠀⠀⠀⠀⠀...
```

---

## Library API (C++)

### Opening/Creating an Arena

```cpp
#include <apeiron/Apeiron.hpp>

using namespace apeiron::core;
using namespace apeiron::components;

// Create a new arena (or open existing)
ArenaOptions opts{
    .path = "knowledge.aprn",
    .size_mb = 256,
    .entity_capacity = 1'000'000,
};
HyperArena arena(opts);
```

### Registering Components

```cpp
// Register component types (idempotent — safe to call on reopen)
auto vec_id  = arena.components().register_component<VectorComponent>("Vector");
auto topo_id = arena.components().register_component<TopologyComponent>("Topology");
auto text_id = arena.components().register_component<TextRef>("TextRef");
```

### Entity Lifecycle

```cpp
// Allocate
auto eid = arena.entities().allocate();
if (!eid) { /* arena full */ }

// Check alive
bool alive = arena.entities().is_alive(*eid);

// Destroy (ID is recycled)
arena.entities().destroy(*eid);
```

### Component Data Access

```cpp
// Write
auto* vec = arena.components().get<VectorComponent>(*vec_id, *eid);
vec->embedding[0] = 1.0f;
vec->embedding[1] = 0.5f;

// Read
const auto* topo = arena.components().get<TopologyComponent>(*topo_id, *eid);
float centrality = topo->centrality;

// Bulk access via span
auto vectors = arena.components().array_span<VectorComponent>(*vec_id);
// vectors[entity_id].embedding is directly accessible
```

### Blob Heap (Text Storage)

```cpp
// Store text
std::string doc = "Sheaf cohomology detects global inconsistencies.";
auto offset = arena.blob_append(doc);

// Reference from component
auto* tref = arena.components().get<TextRef>(*text_id, *eid);
tref->offset = *offset;
tref->length = static_cast<uint32_t>(doc.size());

// Retrieve text
std::string_view text = arena.blob_read_string(tref->offset, tref->length);
```

### Entity Iteration

```cpp
// Visit all alive entities
arena.entities().for_each_alive([&](EntityId eid) {
    auto* vec = arena.components().get<VectorComponent>(*vec_id, eid);
    // Process vector...
});
```

### Persistence

```cpp
// Flush to disk (data persists via mmap even without explicit flush,
// but flush ensures durability before process exit)
arena.flush();

// Reopen later — all state is intact
HyperArena arena2(ArenaOptions{
    .path = "knowledge.aprn",
    .create_if_missing = false,
});
```

### HNSW Vector Index (Phase 1b)

```cpp
#include <apeiron/core/HNSWIndex.hpp>

// Register VectorComponent for embeddings
auto vec_id = arena.components().register_component<VectorComponent>("Vector");

// Create a vector-accessor callback (required by HNSWIndex)
auto get_vector = [&](EntityId eid) -> const float* {
    auto* vc = arena.components().get<VectorComponent>(*vec_id, eid);
    return vc ? vc->embedding.data() : nullptr;
};

// Configure HNSW parameters
HNSWConfig config{
    .M               = 16,    // Max connections per upper layer
    .ef_construction = 200,   // Build-time beam width
    .ef_search       = 50,    // Query-time beam width (adjustable)
    .max_layers      = 6,     // Maximum skip-list layers
    .dim             = APEIRON_EMBED_DIM, // Embedding dimension
    .metric          = simd::Metric::Cosine,
};

// Create or reopen the HNSW index (stored in the arena's graph region)
HNSWIndex index(arena, config, get_vector);

// Insert entities (entity must already have a VectorComponent)
EntityId eid = *arena.entities().allocate();
auto* vec = arena.components().get<VectorComponent>(*vec_id, eid);
// ... fill vec->embedding with your embedding ...
auto node_id = index.insert(eid);  // returns std::optional<uint32_t>

// Search for nearest neighbors
std::vector<float> query(APEIRON_EMBED_DIM);
// ... fill query with your query embedding ...
auto results = index.search(query.data(), /*k=*/10);

for (const auto& r : results) {
    std::cout << "Entity " << r.entity_id
              << " distance=" << r.distance << "\n";
}
```

**HNSW Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `M` | 16 | Max edges per node per upper layer. Higher = better recall, more memory |
| `ef_construction` | 200 | Beam width during insert. Higher = better graph quality, slower build |
| `ef_search` | 50 | Beam width during query. Adjustable at runtime via `set_ef_search()` |
| `max_layers` | 6 | Maximum skip-list depth. Log-based on dataset size |
| `dim` | 1536 | Must match your embedding dimension |
| `metric` | Cosine | `Metric::L2`, `Metric::Cosine`, or `Metric::IP` |

**Tuning `ef_search`:**
```cpp
index.set_ef_search(100); // Higher ef → better recall, slower queries
index.set_ef_search(10);  // Lower ef  → faster queries, lower recall
```

### SIMD Distance Kernels (Phase 1b)

The SIMD kernels auto-select at compile time: AVX2+FMA on x86_64, NEON on ARM64, scalar fallback otherwise.

```cpp
#include <apeiron/core/SimdVec.hpp>
using namespace apeiron::core::simd;

// Check which backend is active
std::cout << "SIMD backend: " << simd_backend() << "\n";  // "AVX2+FMA" / "NEON" / "Scalar"

// Distance computations (raw float arrays, any dimension)
float l2  = distance_l2_sq(a, b, dim);    // Squared Euclidean
float cos = distance_cosine(a, b, dim);   // Cosine distance [0, 2]
float ip  = distance_ip(a, b, dim);       // Inner product distance (-dot)
float dot = dot_product(a, b, dim);       // Raw dot product

// Generic dispatcher
float d = distance(a, b, dim, Metric::Cosine);

// Utilities
float nsq = norm_sq(a, dim);              // |a|²
float orig_norm = normalize(a, dim);       // In-place L2 normalization
```

---

## Configuration

Apeiron uses [confy-cpp](https://github.com/araray/confy-cpp) for configuration. See `config/apeiron.toml` for defaults.

Environment variable overrides use the `APRN_` prefix:
```bash
export APRN_ARENA_SIZE_MB=512
export APRN_ARENA_ENTITY_CAPACITY=2000000
```

---

## Build Options

| CMake Variable | Default | Description |
|---------------|---------|-------------|
| `CMAKE_BUILD_TYPE` | `Release` | Build type (Debug/Release/RelWithDebInfo) |
| `APEIRON_EMBED_DIM` | `1536` | Embedding vector dimension |
| `BUILD_TESTING` | `ON` | Build test suite |

Example with custom embedding dimension:
```bash
cmake -B build -DAPEIRON_EMBED_DIM=768
```

---

## Phase 2: Dynamics API

### Graph (Adjacency Structure)

```cpp
#include <apeiron/core/Graph.hpp>
using namespace apeiron::core;

// Create a graph with 100 nodes
Graph graph(100);

// Add weighted undirected edges (both directions created automatically)
graph.add_edge(0, 1, /*weight=*/0.9f, /*length=*/0.5f,
               EdgeType::Original, /*conductivity=*/1.0f);
graph.add_edge(0, 2, 0.7f, 1.0f, EdgeType::HNSW);

// Query neighbors
for (const auto& e : graph.neighbors(0)) {
    std::cout << "→ node " << e.target
              << " weight=" << e.weight
              << " type=" << static_cast<int>(e.type) << "\n";
}

// Find common neighbors of two nodes
auto cn = graph.common_neighbors(0, 2);

// Iterate all edges with mutable access
graph.for_each_edge_mut([](uint32_t src, HalfEdge& e) {
    e.conductivity *= 0.95f; // global decay
});
```

### Physarum Solver (Bio-mimetic Pathfinding)

```cpp
#include <apeiron/systems/PhysarumSolver.hpp>
using namespace apeiron::systems;

// Build a knowledge graph (from HNSW layer-0, citations, etc.)
Graph graph = build_knowledge_graph(arena);

// Configure the slime-mold simulation
PhysarumConfig cfg;
cfg.iterations        = 200;   // Number of relaxation cycles
cfg.decay_rate        = 0.2f;  // Tube decay rate μ
cfg.adapt_rate        = 0.1f;  // Learning rate
cfg.relaxation_sweeps = 10;    // Gauss-Seidel sweeps per iteration

PhysarumSolver solver(cfg);

// Find the "knowledge highway" between two concepts
auto result = solver.solve(graph, source_node, sink_node);

if (!result.primary_path.empty()) {
    std::cout << "Path: ";
    for (auto node : result.primary_path) {
        std::cout << node << " → ";
    }
    std::cout << "(conductivity=" << result.path_conductivity << ")\n";
    std::cout << "Alive edges: " << result.alive_edges << "\n";
}

// Multi-source: find paths from multiple concepts to a target
auto multi = solver.solve_multi(graph, {node_a, node_b, node_c}, target);
```

### Cannistraci-Hebb Link Prediction (Epitopological Engine)

```cpp
#include <apeiron/systems/CannistraciHebb.hpp>
using namespace apeiron::systems;

// Configure the hallucination engine
CannistraciHebbConfig cfg;
cfg.threshold      = 0.5f;   // Minimum CH score to propose a link
cfg.max_proposals  = 100;    // Limit to prevent runaway
cfg.initial_weight = 0.1f;   // New edges start weak
cfg.symmetric      = true;   // Add both directions

CannistraciHebbSystem ch(cfg);

// Option A: Inspect proposals before inserting
auto result = ch.predict(graph);
for (const auto& link : result.proposals) {
    std::cout << link.source << " ↔ " << link.target
              << " (CH=" << link.ch_score << ")\n";
}

// Option B: Predict and insert in one step
auto result = ch.predict_and_insert(graph);
std::cout << "Inserted " << result.links_inserted << " hallucinated edges\n";

// Compute CH score for a specific pair
float s = ch.score(graph, node_a, node_b);
```

### Closed-Loop Autopoiesis

The Physarum solver and CH system form a closed loop:

```cpp
// 1. Build initial graph from HNSW nearest-neighbor edges
Graph graph = build_from_hnsw(arena, index);

// 2. CH discovers latent links (hallucination step)
CannistraciHebbSystem ch({.threshold = 0.3f, .max_proposals = 50});
ch.predict_and_insert(graph);

// 3. Physarum finds robust multi-hop paths through enriched graph
PhysarumSolver solver({.iterations = 200});
auto result = solver.solve(graph, source, sink);

// 4. The new edges change neighborhood structure → next CH round
//    finds different candidates. The system is self-improving.
```

---

## Phase 3: Experience API

### BrailleCanvas (Terminal Pixel Rasterizer)

```cpp
#include "apeiron/ui/BrailleCanvas.hpp"
using namespace apeiron::ui;

// Create a 160×100 pixel canvas (80×25 character cells)
BrailleCanvas canvas(160, 100);

// Draw primitives
canvas.set(10, 20, colors::kRed);           // Single pixel
canvas.draw_line(0, 0, 100, 50, colors::kGreen);  // Bresenham
canvas.draw_circle(80, 50, 20, colors::kBlue);    // Midpoint circle
canvas.fill_circle(80, 50, 10, colors::kCyan);    // Filled disk
canvas.draw_marker(40, 40, colors::kYellow);       // Fill entire Braille cell

// Render to string
std::cout << canvas.render_utf8(true);  // true = ANSI 24-bit color

// Cell-level access (for FTXUI integration)
char32_t ch = canvas.cell_char(0, 0);   // Braille codepoint
Color c = canvas.cell_color(0, 0);       // Cell foreground color

// Community color palette (golden-ratio hue walk)
Color c0 = community_color(0);  // Distinct color per community ID
Color c1 = community_color(1);
```

### ForceLayout (Fruchterman-Reingold)

```cpp
#include "apeiron/ui/ForceLayout.hpp"
using namespace apeiron::ui;

// Configure layout
ForceLayoutParams params;
params.width = 200.0f;
params.height = 200.0f;
params.iterations = 100;
params.seed = 42;        // Deterministic output
params.gravity = 1.0f;   // Center gravity

// Full computation
ForceLayout layout(params);
layout.compute(graph);
auto& pos = layout.positions();  // vector<NodePos>

// Incremental iteration
layout.init(graph);
while (layout.temperature() > 0.1f) {
    float temp = layout.step();
}

// Map to pixel coordinates
auto pixels = layout.to_pixels(160, 100, 5.0f);  // (canvas_w, canvas_h, margin)
// pixels[i] = {uint32_t x, uint32_t y}
```

### TuiApp (Interactive Dashboard)

```cpp
#include "apeiron/ui/TuiApp.hpp"
using namespace apeiron::ui;

TuiApp app;
app.set_graph(graph);
app.set_communities({0, 0, 1, 1, 2, 2});  // Color nodes by cluster

// Custom command handler
app.set_command_handler([](const std::string& cmd) -> std::string {
    if (cmd == "help") return "Commands: help, search <term>";
    return "Unknown: " + cmd;
});

// Custom node info resolver (for Inspector pane)
app.set_node_info_resolver([](uint32_t id) -> NodeInfo {
    NodeInfo info;
    info.node_id = id;
    info.label = "Document #" + std::to_string(id);
    return info;
});

// Launch interactive TUI (blocks until quit)
app.run();

// Headless rendering (no FTXUI event loop)
std::string frame = app.render_frame(80, 25);  // char columns × char rows
std::cout << frame;

// Standalone rendering (no TuiApp needed)
std::string output = render_graph(graph, 160, 100, communities, true);
std::cout << output;
```
