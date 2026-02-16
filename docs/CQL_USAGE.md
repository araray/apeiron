# CQL — Categorical Query Language

Apeiron's built-in query language for exploring graph topology, running subsystem algorithms, and filtering results.

## Quick Start

```bash
# One-shot from CLI
aprn cql STATS
aprn cql 'SELECT * FROM nodes WHERE degree > 3'

# Interactive from TUI
aprn tui
> HELP
```

## Commands

### STATS
Display graph statistics (node/edge counts, degree distribution, edge type breakdown).

```sql
STATS
```

### SELECT
Query nodes, edges, or clusters with optional filtering.

```sql
SELECT * FROM nodes
SELECT * FROM edges
SELECT * FROM clusters

-- With filtering
SELECT * FROM nodes WHERE degree > 3
SELECT * FROM nodes WHERE community = 1
SELECT * FROM edges WHERE type = "Hallucinated"
SELECT * FROM edges WHERE weight < 0.5
```

### WHERE Conditions

| Condition | Description | Example |
|-----------|-------------|---------|
| `field op value` | Comparison | `degree > 3`, `weight < 0.5` |
| `connected_to(N)` | Node is neighbor of N | `connected_to(0)` |
| `has_type(Name)` | Node has edge of given type | `has_type(Physarum)` |
| `isolated()` | Node has degree 0 | `isolated()` |
| `hub()` | Node has above-average degree | `hub()` |
| `cond AND cond` | Both must be true | `degree > 2 AND community = 1` |
| `cond OR cond` | Either can be true | `community = 0 OR community = 2` |
| `NOT cond` | Negation | `NOT isolated()` |
| `(cond)` | Grouping | `(degree > 3 OR hub()) AND community = 0` |

**Node fields**: `node_id`, `degree`, `community`  
**Edge fields**: `source`/`src`, `target`/`dst`, `weight`, `conductivity`, `type`

### PREDICT
Run Cannistraci-Hebb link prediction. Proposes new edges based on epitopological learning.

```sql
PREDICT
PREDICT threshold=0.3
PREDICT threshold=0.5 max=100
```

Parameters: `threshold` (float, default 0.1), `max` (int, default 1000)

### PATHFIND
Find paths using Physarum-inspired bio-mimetic solver.

```sql
PATHFIND 0 TO 15
PATHFIND 0 TO 15 iterations=100
PATHFIND 3 TO 27 iterations=200 decay=0.05
```

Parameters: `iterations` (int, default 100), `decay` (float, default 0.1)

### NEAREST
Find k-nearest neighbors of a node (graph-based or HNSW when available).

```sql
NEAREST 5
NEAREST 5 k=10
```

Parameters: `k` (int, default 5)

### MAPPER
Run TDA Mapper algorithm on the graph using degree as the lens function.

```sql
MAPPER
MAPPER intervals=10 overlap=0.4
MAPPER intervals=5 overlap=0.3 eps=0.5 min_pts=3
```

Parameters: `intervals` (int, default 10), `overlap` (float, default 0.3), `eps` (float, default 0.5), `min_pts` (int, default 3)

## Examples

```bash
# Find hub nodes in community 0
aprn cql 'SELECT * FROM nodes WHERE hub() AND community = 0'

# Find all Physarum-type edges with low weight
aprn cql 'SELECT * FROM edges WHERE type = "Physarum" AND weight < 0.5'

# Run link prediction with tight threshold
aprn cql 'PREDICT threshold=0.5 max=50'

# Pathfind between distant nodes
aprn cql 'PATHFIND 0 TO 29 iterations=200'

# Check graph statistics
aprn cql STATS
```

## Grammar (EBNF)

```ebnf
statement   = select | predict | pathfind | nearest | mapper | stats | help
select      = "SELECT" ("*" | target) "FROM" source ["WHERE" condition]
predict     = "PREDICT" {named_arg}
pathfind    = "PATHFIND" integer "TO" integer {named_arg}
nearest     = "NEAREST" integer {named_arg}
mapper      = "MAPPER" {named_arg}
stats       = "STATS"
help        = "HELP"

target      = "*" | "nodes" | "edges" | "clusters"
source      = "nodes" | "edges" | "clusters" | "graph"
named_arg   = identifier "=" value

condition   = or_expr
or_expr     = and_expr {"OR" and_expr}
and_expr    = not_expr {"AND" not_expr}
not_expr    = "NOT" not_expr | primary
primary     = comparison | function_pred | "(" condition ")"
comparison  = identifier op value
function_pred = identifier "(" [value {"," value}] ")"
op          = "=" | "!=" | "<" | ">" | "<=" | ">=" | "<>"

value       = integer | float | string | identifier
```
