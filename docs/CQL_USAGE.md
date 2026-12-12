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
| [DESCRIBE](#describe) | Graph or arena schema | No change |
| [HELP](#help) | None | No change |

### SELECT

```sql
SELECT * FROM nodes WHERE degree >= 3 AND NOT isolated()
SELECT * FROM graph WHERE connected_to(0) OR hub()
SELECT * FROM edges WHERE type = "HNSW" AND weight >= 0.8
SELECT * FROM nodes WHERE has_type(Hallucinated)
SELECT * FROM nodes LIMIT 20 OFFSET 40
```

Use `*` for full rows. The parser also accepts `nodes`, `edges` or `clusters` as targets. The **FROM source** controls the returned row type. `graph` behaves like `nodes`. An undirected edge is shown once with the lower endpoint first. This rule can hide directed edges in reverse order.

`LIMIT n` caps the rows returned and `OFFSET m` skips the first `m` of them; `OFFSET` requires a `LIMIT`, `LIMIT 0` means unlimited, and both counts must be non-negative. `LIMIT` applies to plain rows and to aggregate groups alike.

#### Aggregates

```sql
SELECT COUNT(*) FROM nodes
SELECT COUNT(*), community FROM nodes GROUP BY community
SELECT AVG(weight), MIN(weight), MAX(weight) FROM edges
SELECT SUM(degree) FROM nodes WHERE community = 0
SELECT COUNT(type) FROM edges
```

The select list holds aggregates (`COUNT`, `AVG`, `SUM`, `MIN`, `MAX`) over `*` or a single field, and optionally the one `GROUP BY` key. `COUNT(*)` counts rows; `COUNT(field)` counts rows where the field resolves; `AVG`/`SUM`/`MIN`/`MAX` need a numeric field (`COUNT` also accepts string fields such as `type`). A plain field item must be the `GROUP BY` key itself, and `*` cannot mix with items, aggregates or `GROUP BY`. Aggregate output renders as a text table, like `STATS`; the structured result carries no rows for it.

Per-source aggregate fields: nodes — `degree`, `community`/`cluster_id`, `node_id`/`id`; edges — `weight`, `conductivity`, `length`, `source`/`src`, `target`/`dst`, `type`; clusters (after `MAPPER`) — `cluster_id`, `member_count`, `center_value`.

### WHERE conditions

| Source | Fields or predicates |
| --- | --- |
| Nodes | `id` or `node_id`, `degree`, `community` or `cluster_id` |
| Nodes | `text CONTAINS "s"` against the node's stored text |
| Nodes | `metadata["key"]` against a top-level metadata JSON key |
| Nodes | `connected_to(N)`, `has_type(Name)`, `isolated()` for degree zero, `hub()` for degree strictly above the graph mean |
| Edges | `source` or `src`, `target` or `dst`, `weight`, `length`, `conductivity`, `type` |
| Clusters | The latest Mapper rows. This branch does not apply `WHERE`. |

Node field `cluster_id` aliases the community label. To inspect Mapper clusters, use `FROM clusters`. Edge type strings are `Original`, `HNSW`, `Hallucinated`, `Physarum` and `Manual`. Match the spelling and case. The formatter can omit fields that are available to filters.

Use `=`, `!=`, `<>`, `<`, `>`, `<=`, `>=` or `CONTAINS`. `CONTAINS` is a case-insensitive substring test: `text CONTAINS "ICE"` matches “the ice ocean”. On nodes it reads the stored text through the session's text callback; on any other field it matches against the rendered field value, so numeric fields compare as formatted text. Edges accept `CONTAINS` too (there is no edge text). Precedence is `NOT`, then `AND`, then `OR`. Use parentheses to make grouping explicit. Missing fields and unknown predicates evaluate false. Check spelling before interpreting an empty result.

#### Metadata predicates

```sql
SELECT * FROM nodes WHERE metadata["year"] > 2020
SELECT * FROM nodes WHERE metadata.author = "Grace"
SELECT * FROM nodes WHERE metadata["title"] CONTAINS "ocean"
```

`metadata["key"]` (or the dotted synonym `metadata.key`) compares a query literal against the top-level key of the node's metadata JSON, written at ingestion. Numbers compare numerically and a quoted literal coerces when it parses as a number; strings compare exactly except under `CONTAINS`; `true`/`false` compare as the strings `"true"`/`"false"`; a missing key, a `null`, or a node without metadata filters the row out; nested objects and arrays compare as their raw JSON text. A session without a metadata callback matches nothing.

### SEARCH

```sql
SEARCH "ice ocean salt" k=3
SEARCH "ice ocean salt" k=10 FILTER IN community[0]
```

Default `k=10`. Embeds the string, searches HNSW and translates entity IDs to graph node IDs. Rows include degree, available community labels and text snippets. `query.snippet_max_len` defaults to 120 bytes. The default CLI encoder is a stub. The C ABI lacks a text embedding callback, so use the CLI, a configured C++ executor or a direct vector search.

`FILTER IN community[M]` post-filters the `k` candidates by their community label, keeping only label `M`. The filter runs **after** the HNSW retrieval, so a result can hold fewer than `k` rows — retrieve a larger `k` when you need a minimum row count. It requires community labels; without them the statement fails with a reminder to run `COMMUNITY` first.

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

### DESCRIBE

```sql
DESCRIBE
```

Reports the schema in text form. With an arena-backed session it lists the entity census (live of capacity), the registered component columns (name, element size, alignment, live/total slots), the graph's node and undirected edge counts with a per-type breakdown, and the number of distinct community labels. Graph-only contexts gracefully omit the arena sections, and a context with neither graph nor arena schema fails with a diagnostic. The structured result carries no rows; like `STATS`, the text is the deliverable.

### HELP

`HELP` displays the built-in command summary. The CLI can override library defaults through [configuration](reference/configuration.md).

## Natural-language questions

`aprn ask PATH "QUESTION"` — and, in an arena-backed `aprn shell`, any line that fails CQL parsing — routes through the Python NL agent. It prompts a translation model with this grammar, the arena's schema context and worked examples, executes the returned statement through the C ABI, and feeds the executor's exact error text back to the model when a statement is rejected, for up to `--max-rounds` attempts (default 3) before failing honestly. The backend runs without text or metadata callbacks, so generated statements leaning on `SEARCH` or `metadata[...]` predicates are rejected in that path; the validator loop then steers the model back toward the working grammar. See [`ask` in the CLI reference](reference/cli.md#ask) and the [agent README](../bindings/python/apeiron/README.md).

## Grammar (EBNF)

Keywords are case-insensitive. Use lowercase field, function and argument names. Quote strings with single or double quotes. Use integer node IDs and positive integer counts except where zero explicitly means automatic. Numbers can have a leading minus. Arithmetic expressions are unsupported.

```ebnf
statement     = select | predict | pathfind | nearest | mapper | search
              | homology | consistency | community | "STATS"
              | "HELP" | "DESCRIBE"
select        = "SELECT" select_list "FROM" source
              ["WHERE" condition] ["GROUP" "BY" field]
              ["LIMIT" integer ["OFFSET" integer]]
select_list   = "*" | target_word | item {"," item}
item          = aggregate | field
aggregate     = ("COUNT" | "AVG" | "SUM" | "MIN" | "MAX")
                "(" ("*" | field) ")"
target_word   = "nodes" | "edges" | "clusters"
source        = "graph" | "nodes" | "edges" | "clusters"
predict       = "PREDICT" {named_arg}
pathfind      = "PATHFIND" integer "TO" integer {named_arg}
nearest       = "NEAREST" integer {named_arg}
mapper        = "MAPPER" {named_arg}
search        = "SEARCH" string {named_arg}
              ["FILTER" "IN" "community" "[" integer "]"]
homology      = "HOMOLOGY" {named_arg}
consistency   = "CONSISTENCY" {named_arg}
community     = "COMMUNITY" {named_arg}
describe      = "DESCRIBE"
named_arg     = (identifier | keyword) "=" value
condition     = conjunction {"OR" conjunction}
conjunction   = unary {"AND" unary}
unary         = ["NOT"] primary
primary       = field op value | identifier "(" [value {"," value}] ")"
              | "(" condition ")"
field         = identifier {"." identifier}
              | "metadata" "[" string "]"
              | "metadata" "." identifier
op            = "=" | "!=" | "<" | ">" | "<=" | ">=" | "<>" | "CONTAINS"
value         = integer | float | string | identifier
```

The words `count`, `avg`, `sum`, `min`, `max`, `group`, `by`, `limit`, `offset`, `contains`, `filter`, `in` and `describe` are reserved keywords: they cannot serve as field or function names. As named-argument names they still parse (the parser accepts a keyword token before `=`, so `PREDICT max=100` keeps working). A legacy lone `*` or target word still parses as a one-item select list. Dotted names other than the `metadata.key` synonym parse but have no field resolver. The implementation is split across the [lexer](../src/query/Lexer.cpp), [parser](../src/query/Parser.cpp), [statement types](../include/apeiron/query/AST.hpp) and [executor](../src/query/Executor.cpp).
