# CQL — Categorical Query Language

Apeiron's built-in query language for exploring graph topology, running subsystem
algorithms (link prediction, pathfinding, TDA Mapper, persistent homology,
community detection, sheaf consistency), and filtering results. Keywords are
case-insensitive; strings may use single or double quotes.

## Quick Start

```bash
# One-shot from CLI
aprn cql STATS
aprn cql 'SELECT * FROM nodes WHERE degree > 3'

# With an arena file
aprn cql -f arena.aprn 'PREDICT threshold=0.2'

# Interactive from TUI
aprn tui
> HELP
```

## Commands

Eleven statements are supported: `SELECT`, `PREDICT`, `PATHFIND`, `NEAREST`,
`MAPPER`, `SEARCH`, `HOMOLOGY`, `CONSISTENCY`, `COMMUNITY`, `STATS`, `HELP`.

### SELECT
Query nodes, edges, or Mapper clusters with optional filtering.

```sql
SELECT * FROM nodes
SELECT * FROM edges
SELECT * FROM clusters        -- requires MAPPER in the same session
```

`SELECT` target may be `*`, `nodes`, `edges`, or `clusters`; the `FROM` source
may be `graph`, `nodes`, `edges`, or `clusters`. `FROM clusters` reads the most
recent `MAPPER` run in the same session (see MAPPER).

### WHERE Conditions

Comparisons pick fields from the row source: node fields for `FROM nodes`,
edge fields for `FROM edges`.

| Condition | Description | Example |
|-----------|-------------|---------|
| `field op value` | Comparison (`=`, `!=`, `<>`, `<`, `>`, `<=`, `>=`) | `degree > 3`, `weight < 0.5` |
| `connected_to(N)` | Node is a neighbor of N | `connected_to(0)` |
| `has_type(Name)` | Node has an edge of the given type | `has_type(Hallucinated)` |
| `isolated()` | Node has degree 0 | `isolated()` |
| `hub()` | Node degree is above the graph mean | `hub()` |
| `cond AND cond` | Both must be true | `degree > 2 AND community = 1` |
| `cond OR cond` | Either may be true | `community = 0 OR community = 2` |
| `NOT cond` | Negation (single `NOT`, no chaining) | `NOT isolated()` |
| `(cond)` | Grouping | `(degree > 3 OR hub()) AND community = 0` |

**Node fields**: `degree`, `node_id` (alias `id`), `community` (alias `cluster_id`)
**Edge fields**: `source` (alias `src`), `target` (alias `dst`), `weight`,
`conductivity`, `length`, `type` (`Original` / `HNSW` / `Hallucinated` / `Physarum`)

Unknown fields make a condition evaluate to false rather than failing the query.

### PREDICT
Run Cannistraci-Hebb link prediction. Proposes (and inserts) new edges based on
epitopological learning.

```sql
PREDICT
PREDICT threshold=0.2
PREDICT threshold=0.3 max=100
```

Parameters: `threshold` (float, default **0.1**), `max` (int, default 1000)

### PATHFIND
Find paths between two nodes using the Physarum-inspired bio-mimetic solver.

```sql
PATHFIND 0 TO 15
PATHFIND 0 TO 15 iterations=200
PATHFIND 3 TO 27 iterations=200 decay=0.05
```

Parameters: `iterations` (int, default 100), `decay` (float, default 0.1)

### NEAREST
Find the k-nearest neighbors of a node — HNSW-backed when an index and
neighbor callback are available, otherwise direct graph neighbors.

```sql
NEAREST 5
NEAREST 5 k=10
```

Parameters: `k` (int, default **5**)

When HNSW-backed, NEAREST closes the Cannistraci-Hebb → HNSW feedback
loop by **rerank** (T1B-11): the executor fetches a wider candidate
set — `max(k, ef_search)` — and re-scores every candidate as
`distance − graph_rerank_weight × bonus` before returning the top-k.
The bonus applies to candidates that are graph-neighbors of the query
node: **1.0** for `Hallucinated` links (Cannistraci-Hebb proposals,
the strongest evidence) and **0.5** for any other edge type (`Original`,
`HNSW`, `Physarum`). HNSW itself is never modified — graph structure
influences ranking only, never the index's edges; reported distances
stay the true HNSW distances.

The weight comes from the `[query]` `graph_rerank_weight` config key
(float, default **0.15**); setting it to `0` disables rerank and
restores pure distance order.

### MAPPER
Run the TDA Mapper algorithm: cover a lens function's range with overlapping
intervals, cluster each preimage with DBSCAN, and build a Reeb graph.

```sql
MAPPER
MAPPER intervals=10 overlap=0.4
MAPPER intervals=5 eps=0.5 min_pts=3
MAPPER lens=eccentricity
MAPPER lens=density intervals=8
```

Parameters: `intervals` (int, default 10), `overlap` (float, default 0.3),
`eps` (float, default **0.5**), `min_pts` (int, default **3**),
`lens` (one of `degree` (default), `eccentricity`, `density`, `component`).

An unknown `lens=` value fails with an error listing the valid values.

Each run publishes its result: a subsequent `SELECT * FROM clusters` in the
same session returns the Reeb nodes of the latest `MAPPER` run. Running
`SELECT * FROM clusters` without a prior `MAPPER` in that session reports
"No Mapper result. Run MAPPER first."

### COMMUNITY
Louvain community detection: greedily optimizes Newman-Girvan modularity
over alternating local-moving and aggregation phases, on the session graph.

```sql
COMMUNITY
COMMUNITY iterations=10
COMMUNITY seed=7 iterations=30
```

Parameters: `iterations` (int, default 20 — the `[community]` config
section's `max_iterations`; bounds both local-moving passes and
aggregation levels), `seed` (int, default 0 — the `[community]` config
section; seeds the node visit order, so the same seed on the same graph
always yields the same partition).

On a writable arena the per-node community ids are persisted to the
`TopologyComponent` column (and the session's in-memory labels are
refreshed either way, so `WHERE community = N` works in the same
session). Read-only sessions keep the labels in memory only; the command
reports which mode applied. The command word is matched
case-insensitively, so `community` also parses.

### SEARCH
Semantic search: embeds the query text and searches the HNSW index. Requires a
loaded index and embedding provider; results include a text snippet (truncated
to 120 characters) when node text is available.

```sql
SEARCH "cluster collapse mechanism"
SEARCH "hub nodes" k=20
```

Parameters: `k` (int, default 10)

### HOMOLOGY
Compute persistence barcodes (persistent homology) over node embeddings when
available, otherwise over graph shortest-path distances.

```sql
HOMOLOGY
HOMOLOGY max_dim=1
HOMOLOGY threshold=0.5 sample=200
HOMOLOGY sample=0          -- auto: min(node_count, 500)
```

Parameters: `max_dim` (int, default 1; values clamped to 0–1),
`threshold` (float, default -1 = automatic),
`sample` (int, default 0 = AUTO → min(node_count, 500); explicit values are
clamped to 2–5000 and then to the node count).

### CONSISTENCY
Sheaf-consistency check over embedding vectors. Requires loaded vectors.

```sql
CONSISTENCY
CONSISTENCY threshold=0.5
CONSISTENCY sample=100
```

Parameters: `threshold` (float, default 1.0), `sample` (int, default 0 = use
all nodes), `scope` (`global` | `local`, default `global` — **reserved**,
parsed but not yet acted upon).

### STATS
Graph statistics: node/edge counts, degree distribution, edge-type breakdown.

```sql
STATS
```

### HELP
Show the command reference (with current defaults) inside the REPL.

```sql
HELP
```

## Number literals

Integer and float literals, optionally negative (CQL has no arithmetic, so a
leading `-` is always part of a number):

```sql
HOMOLOGY threshold=-1
PATHFIND 1 TO 2 decay=-0.5
SELECT * FROM edges WHERE weight < -0.0
```

A `-` not followed by a digit or `.` is a lexer error.

## Examples

```bash
# Find hub nodes in community 0
aprn cql 'SELECT * FROM nodes WHERE hub() AND community = 0'

# Find all Physarum-type edges with low weight
aprn cql 'SELECT * FROM edges WHERE type = "Physarum" AND weight < 0.5'

# Isolated nodes that are not connected to node 0
aprn cql 'SELECT * FROM nodes WHERE isolated() AND NOT connected_to(0)'

# Run link prediction with a tight threshold
aprn cql 'PREDICT threshold=0.2 max=50'

# Pathfind between distant nodes
aprn cql 'PATHFIND 0 TO 29 iterations=200'

# Cluster structure with the eccentricity lens, then inspect clusters
aprn cql 'MAPPER lens=eccentricity intervals=8'
aprn cql 'SELECT * FROM clusters'

# Topology + consistency overview
aprn cql 'HOMOLOGY'
aprn cql 'CONSISTENCY threshold=0.5'

# Check graph statistics
aprn cql STATS
```

Note: each `aprn cql` invocation is a fresh session, so `MAPPER` +
`SELECT * FROM clusters` must be run in one query within one session (in the
TUI, run them as consecutive statements in the same REPL session).

## Grammar (EBNF)

```ebnf
statement   = select | predict | pathfind | nearest | mapper | search
            | homology | consistency | community | stats | help

select      = "SELECT" ("*" | "nodes" | "edges" | "clusters") "FROM" source
              ["WHERE" condition]
predict     = "PREDICT" {named_arg}
pathfind    = "PATHFIND" integer "TO" integer {named_arg}
nearest     = "NEAREST" integer {named_arg}
mapper      = "MAPPER" {named_arg}
search      = "SEARCH" string {named_arg}
homology    = "HOMOLOGY" {named_arg}
consistency = "CONSISTENCY" {named_arg}
community  = "COMMUNITY" {named_arg}
stats       = "STATS"
help        = "HELP"

source      = "graph" | "nodes" | "edges" | "clusters"
named_arg   = identifier "=" value

condition   = or_expr
or_expr     = and_expr {"OR" and_expr}
and_expr    = unary {"AND" unary}
unary       = ["NOT"] primary
primary     = comparison | function_pred | "(" condition ")"
comparison  = field op value
function_pred = identifier "(" [value {"," value}] ")"
field       = identifier {"." identifier}
op          = "=" | "!=" | "<" | ">" | "<=" | ">=" | "<>"

value       = number | string | identifier
number      = integer | float        (* optional leading "-" *)
```

Keywords are case-insensitive. A single `NOT` applies to one primary
condition; use parentheses to negate a compound expression. Dotted fields
(`field.subfield`) parse but are not resolved by the executor yet.