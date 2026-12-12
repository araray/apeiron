# CQL — Categorical Query Language

[Documentation](README.md) · [Cheat sheet](cheat-sheet.md) · [CLI](reference/cli.md) · [Algorithms](design/algorithms.md)

Use CQL to inspect nodes and links, find passages and run graph algorithms. Each statement returns formatted text in the CLI and a structured [QueryResult](../include/apeiron/query/Executor.hpp) in C++.

## Quick start

```sh
./build/bin/aprn cql 'SELECT * FROM nodes WHERE hub()'
./build/bin/aprn cql 'NEAREST 0 k=3'
```

These use a demo graph. To work with your own index, use `aprn cql -f FILE 'STATEMENT'` or `aprn tui -f FILE`. For `SEARCH`, include the encoder command used at ingestion. See the [complete exercise](../USAGE.md).

**One statement per submission.** Reuse the dashboard or a single C++ executor for related queries. Separate CLI invocations and separate C ABI calls each construct a fresh executor. An unknown option or trailing text can be ignored. Do not concatenate statements.

## Commands

| Statement | Input | What remains in the session |
| --- | --- | --- |
| [SELECT](#select) | Graph or latest Mapper result | No change |
| [SEARCH](#search) | Quoted text, embedder and HNSW | No change |
| [NEAREST](#nearest) | Node and graph, optionally HNSW | No change |
| [PREDICT](#predict) | Graph | New predicted edges |
| [PATHFIND](#pathfind) | Two nodes | Updated conductivities and eligible path tags |
| [COMMUNITY](#community) | Graph | Community labels when a label vector is attached |
| [MAPPER](#mapper) | Graph | Latest clusters |
| [HOMOLOGY](#homology) | At least two nodes | Can save merge heights with a writable context |
| [CONSISTENCY](#consistency) | At least two nodes with vectors | Report only |
| [STATS](#stats) | Graph | No change |
| [HELP](#help) | None | No change |

### SELECT

```sql
SELECT * FROM nodes WHERE degree >= 3 AND NOT isolated()
SELECT * FROM graph WHERE connected_to(0) OR hub()
SELECT * FROM edges WHERE type = "HNSW" AND weight >= 0.8
SELECT * FROM nodes WHERE has_type(Hallucinated)
```

Use `*` for full rows. The parser also accepts `nodes`, `edges` or `clusters` as targets. The **FROM source** controls the returned row type. There is no arbitrary column projection. `graph` behaves like `nodes`. An undirected edge is shown once with the lower endpoint first. This rule can hide directed edges in reverse order.

### WHERE conditions

| Source | Fields or predicates |
| --- | --- |
| Nodes | `id` or `node_id`, `degree`, `community` or `cluster_id` |
| Nodes | `connected_to(N)`, `has_type(Name)`, `isolated()` for degree zero, `hub()` for degree strictly above the graph mean |
| Edges | `source` or `src`, `target` or `dst`, `weight`, `length`, `conductivity`, `type` |
| Clusters | The latest Mapper rows. This branch does not apply `WHERE`. |

Node field `cluster_id` aliases the community label. To inspect Mapper clusters, use `FROM clusters`. Edge type strings are `Original`, `HNSW`, `Hallucinated` and `Physarum`. Match the spelling and case. The formatter can omit fields that are available to filters.

Use `=`, `!=`, `<>`, `<`, `>`, `<=` or `>=`. Precedence is `NOT`, then `AND`, then `OR`. Use parentheses to make grouping explicit. Missing fields and unknown predicates evaluate false. Check spelling before interpreting an empty result.

### SEARCH

```sql
SEARCH "ice ocean salt" k=3
```

Default `k=10`. Embeds the string, searches HNSW and translates entity IDs to graph node IDs. Rows include degree, available community labels and text snippets. `query.snippet_max_len` defaults to 120 bytes. The default CLI encoder is a stub. The C ABI lacks a text embedding callback, so use the CLI, a configured C++ executor or a direct vector search.

### NEAREST

```sql
NEAREST 0 k=5
```

Default `k=5`. A session uses the selected node's vector, excludes self and returns up to `k` rows. With positive `query.graph_rerank_weight` it retrieves a wider candidate set and sorts by adjusted distance. Weight 0 disables the bonus. The graph-only fallback takes the first adjacent entries. The C ABI callback can include the query node. Use `SELECT` for community labels, since the index-backed `NEAREST` row builder leaves that column at its default.

![A predicted link promotes a candidate by subtracting a bonus from the sorting distance.](assets/rerank.svg)

### PREDICT

```sql
PREDICT threshold=0.2 max=3
SELECT * FROM edges WHERE type = "Hallucinated"
```

Defaults `threshold=0.1` and `max=1000`. Inserts Cannistraci-Hebb proposals into the current graph. The cutoff is inclusive. The cap can stop the scan early, so the list need not contain the globally highest scores. Use the C++ `predict` method to score without inserting. A predicted link is a suggestion for inspection.

### PATHFIND

```sql
PATHFIND 0 TO 7 iterations=40 decay=0.05
```

The CLI defaults to `iterations=100` and `decay=0.5`. A default C++ context uses 0.1 for decay. The Physarum solver updates conductivities, then returns a pressure-guided path and its minimum conductivity. Verify the final node is the requested destination. The formatter counts nodes in its “hops” label and directed half-edges under “Alive edges”. Existing HNSW and predicted edge tags are preserved.

### COMMUNITY

```sql
COMMUNITY seed=7 iterations=20
SELECT * FROM nodes WHERE community = 0
```

Defaults `seed=0` and `iterations=20`, subject to the community configuration. Louvain reports a partition and modularity. Labels are local to that run. In CLI query sessions they remain in memory. A writable C++ context with an arena and node translation can also persist them. Inspect the status message.

### MAPPER

```sql
MAPPER lens=degree intervals=3 overlap=0.4 eps=0.45 min_pts=2
SELECT * FROM clusters
```

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `lens` | `degree` | Also `density`, `eccentricity` or `component` |
| `intervals` | 10 | Number of intervals covering the lens range |
| `overlap` | 0.3 | Fraction shared with adjacent intervals, from 0 up to but excluding 1 |
| `eps` | 0.5 | Minimum edge weight in graph-mode DBSCAN |
| `min_pts` | 3 | Neighborhood size including the point itself |

A cluster row contains an ID, member count, interval center and members in the structured result. The next run replaces the previous one. Submit the two statements in one dashboard, even if your arena has a persisted cluster column.

### HOMOLOGY

```sql
HOMOLOGY max_dim=1 threshold=-1 sample=100
```

`max_dim` (alias `dim`) clamps to 0 or 1, default 1. `threshold=-1` selects the automatic filtration bound. `sample=0` uses the smaller of the node count and `query.homology_sample_cap` (500). A positive explicit sample clamps to 2–5000, then to the node count. The sample takes the first nodes. Vectors use Euclidean distances. The graph fallback uses direct edge lengths and a fixed distance of 100 for missing pairs. See [interpretation and limits](design/algorithms.md#persistent-homology).

### CONSISTENCY

```sql
CONSISTENCY threshold=1.0 sample=0
```

Defaults shown. A zero sample examines all nodes. A positive smaller sample selects evenly spaced nodes. Scores summarize Euclidean disagreement across incident links. A high score is a reason to inspect the passages. `scope=global` and `scope=local` are reserved and currently give the same computation.

### STATS

`STATS` reports node and undirected edge counts, minimum, maximum and average degree, plus a breakdown by edge type. Compare it before and after prediction. Use `aprn info` separately for on-disk capacities.

### HELP

`HELP` displays the built-in command summary. The CLI can override library defaults through [configuration](reference/configuration.md).

## Grammar (EBNF)

Keywords are case-insensitive. Use lowercase field, function and argument names. Quote strings with single or double quotes. Use integer node IDs and positive integer counts except where zero explicitly means automatic. Numbers can have a leading minus. Arithmetic expressions are unsupported.

```ebnf
statement   = select | predict | pathfind | nearest | mapper | search
            | homology | consistency | community | "STATS" | "HELP"
select      = "SELECT" ("*" | "nodes" | "edges" | "clusters") "FROM" source
              ["WHERE" condition]
source      = "graph" | "nodes" | "edges" | "clusters"
predict     = "PREDICT" {named_arg}
pathfind    = "PATHFIND" integer "TO" integer {named_arg}
nearest     = "NEAREST" integer {named_arg}
mapper      = "MAPPER" {named_arg}
search      = "SEARCH" string {named_arg}
homology    = "HOMOLOGY" {named_arg}
consistency = "CONSISTENCY" {named_arg}
community   = "COMMUNITY" {named_arg}
named_arg   = identifier "=" value
condition   = conjunction {"OR" conjunction}
conjunction = unary {"AND" unary}
unary       = ["NOT"] primary
primary     = field op value | identifier "(" [value {"," value}] ")"
            | "(" condition ")"
field       = identifier {"." identifier}
op          = "=" | "!=" | "<" | ">" | "<=" | ">=" | "<>"
value       = integer | float | string | identifier
```

Dotted names parse but have no field resolver. The implementation is split across the [lexer](../src/query/Lexer.cpp), [parser](../src/query/Parser.cpp), [statement types](../include/apeiron/query/AST.hpp) and [executor](../src/query/Executor.cpp).
