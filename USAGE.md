# Apeiron Usage Guide

## CLI Commands (Phase 1a)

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

Displays metadata about an existing arena file.

**Example:**
```bash
$ aprn info knowledge.aprn
Arena: "knowledge.aprn"
  Version:        1
  Entity capacity: 1048576
  Entity count:    0
  Components:      0
  Blob heap used:  0 / 80485120 bytes
  File size:       268435456 bytes (256 MiB)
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
