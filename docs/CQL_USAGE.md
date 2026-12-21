# CQL — Categorical Query Language

[Documentation](README.md) · [Cheat sheet](cheat-sheet.md) · [CLI](reference/cli.md) · [Algorithms](design/algorithms.md)

Use CQL to inspect nodes and links, find passages and run graph algorithms. Each statement returns formatted text in the CLI and a structured [QueryResult](../include/apeiron/query/Executor.hpp) in C++.

## Quick start

```sh
./build/bin/aprn cql 'SELECT * FROM nodes WHERE hub()'
./build/bin/aprn cql 'NEAREST 0 k=3'
```

These use a demo graph. To work with your own index, use `aprn cql -f FILE 'STATEMENT'` or `aprn tui -f FILE`. For `SEARCH`, include the encoder command used at ingestion (and `--emodel` if the ingest declared one). When the arena's ledger names another encoder, `SEARCH` fails with status `unavailable` and a message starting `encoder_unavailable` rather than ranking with incomparable vectors; `NEAREST <id>` uses stored vectors and needs no encoder. See the [complete exercise](../USAGE.md).

**One statement per submission.** Reuse the dashboard or a single C++ executor for related queries. Separate CLI invocations and separate C ABI calls each construct a fresh executor. An unknown option or trailing text can be ignored. Do not concatenate statements.

## Commands

| Statement | Input | What remains in the session |
| --- | --- | --- |
| [SELECT](#select) | Graph or latest Mapper result | No change |
| [SEARCH](#search) | Quoted text, embedder and HNSW | No change |
| [NEAREST](#nearest) | Node and graph, optionally HNSW | No change |
| [PREDICT](#predict) | Graph | New predicted edges, or proposals only (`apply=false`) |
| [EXPLAIN LINK](#explain-link) | Graph | One pair's score with every path and external neighbor |
| [PATHFIND](#pathfind) | Two nodes | Updated conductivities and eligible path tags |
| [COMMUNITY](#community) | Graph | Community labels when a label vector is attached |
| [MAPPER](#mapper) | Graph | Latest clusters |
| [HOMOLOGY](#homology) | At least two nodes | Can save merge heights with a writable context |
| [CONSISTENCY](#consistency) | Embedding mode: vectors. Metadata mode: metadata component | Report only |
| [STATS](#stats) | Graph | No change |
| [DESCRIBE](#describe) | Graph or arena schema | No change |
| [HELP](#help) | None | No change |
| [MATCH](#match) | Graph | No change |
| [EXPORT](#export) | Any SELECT and a writable path | No change in the session; a file on disk |
| [EXPORT SNAPSHOT](#export-snapshot) | An arena-backed session and a writable path | No change in the session; a snapshot file on disk |
| [SUBGRAPH](#subgraph) | Graph | No change |
| [LAYOUT](#layout) | Graph | No change |
| [LOAD](#load) | Documents and the session's embedder | New entities, chunks and kNN edges |
| [LINK](#link) | Two nodes | New edge and a provenance line |
| [UNLINK](#unlink) | Two nodes | Severed edges and a provenance line |
| [DELETE](#delete) | One entity | Destroyed entity and a provenance line |
| [INSERT](#insert) | A text passage | New node and a provenance line |
| [UPDATE](#update) | One entity | New field value and a provenance line |

### Numbers

A numeric literal must fit the field it fills, or the statement is a parse error at that literal; nothing is cut down to fit.

| Literal | Range |
| --- | --- |
| node and entity ids, incarnations (`@n`), community labels | 0 to 4294967295 |
| `LIMIT`, `OFFSET` | 0 to 4294967295 |
| `DIM` | 1 to 1048576 |
| other integers (`WHERE` values, named arguments) | 64-bit signed |
| decimals (`WEIGHT`, `VECTOR` values, `WHERE` values) | finite doubles; a value too small to represent reads as the nearest one |

The messages are `LIMIT must be at most 4294967295 (got 5000000000)` and `LIMIT is out of range (got 18446744073709551616)`. Before this check, a literal past 64 bits ended the process that parsed it: `aprn shell` aborted, and `aprn cql` reported it as an arena that failed to load. A literal past 32 bits wrapped instead, so `PATHFIND 0 TO 4294967296` searched to node 0. In `aprn shell`, a line that raises any other exception (from a host callback, say) answers `Error: internal error: ...`, and the shell goes on. The library's `Executor::run` still lets such exceptions through, so a binding can raise its own (Python's `ValueError` for an embedding callback of the wrong length).

### Writable sessions

`aprn cql -f FILE` and `aprn shell -f FILE` open the arena read-only by default; pass `--write` on the command line to enable mutation. `LOAD`, `LINK`, `UNLINK`, `DELETE`, `INSERT` and `UPDATE` then run through the Curation system, which appends a JSON provenance line for every operation to the arena's `.log` file. Without `--write` each of them fails with `arena opened read-only: use --write to enable DML`. Reading statements — including `MATCH`, `EXPORT` and `EXPORT SNAPSHOT`, which write only their target files — never need `--write`. Deletion is a rewrite in place: destroying an entity that is not the highest live id leaves a gap in the id range. `LOAD` into such an arena is refused before anything is written: the message names the first free id, and the arena is unchanged. `INSERT` adds exactly one row, so it may fill a single gap; with more than one gap it is refused the same way. Deleting from the top of the range leaves no gap, whatever the order: new rows take the lowest free id. To add to an arena with gaps, compact it into a new arena first with [`aprn compact`](reference/cli.md#compact): the rows become dense and an old-to-new map is written beside the copy. `LOAD` and `INSERT` are all or nothing: they run under the arena's [write journal](design/storage.md#write-journal), so a failure midway reports that the arena was rolled back, and a session killed midway leaves a journal that the next writable open applies. Until then, read-only opens refuse the arena.

#### Protected references

A bare integer in `LINK`, `UNLINK`, `DELETE` and `UPDATE` is a node ordinal, local to the current view: a delete shifts later ordinals, and a deleted id can be recycled by `INSERT`. A protected reference `E@I` names entity `E` at incarnation `I` instead. `SELECT * FROM nodes` gives each row's reference in its `ref` column (`null` outside an arena session or for a row without an indexed vector). The incarnation counts the earlier rows that held the same id, so it starts at 0 and changes when the id is recycled. A statement with a reference whose entity is deleted, or whose id now holds a different row, fails with status `stale` and writes nothing:

```sql
SELECT * FROM nodes            -- row 0 has ref 0@0
DELETE 0@0
INSERT NODE "unrelated text"   -- takes id 0 again, now 0@1
UPDATE 0@0 SET NOTE "old"      -- stale: entity 0 is now a different row
```

Use references for anything saved or delayed: a selection, agent output, a replayed edit. Outside an arena session a reference fails with status `unavailable`. The reference does not yet carry the arena identity and generation; a reference from another arena is checked against this one's ids.

### SELECT

```sql
SELECT * FROM nodes WHERE degree >= 3 AND NOT isolated()
SELECT * FROM graph WHERE connected_to(0) OR hub()
SELECT * FROM edges WHERE type = "HNSW" AND weight >= 0.8
SELECT * FROM nodes WHERE has_type(Hallucinated)
SELECT * FROM nodes LIMIT 20 OFFSET 40
```

Use `*` for full rows. The parser also accepts `nodes`, `edges` or `clusters` as targets. The **FROM source** controls the returned row type. `graph` behaves like `nodes`. In an arena session a node row also carries `ref`, its [protected reference](#protected-references) `E@I`. A symmetric relation (both arcs carry the same type) is shown once with the lower endpoint first; a one-sided arc is always shown, from its own source.

Edge rows carry eight columns: `source`, `target`, `weight`, `conductivity`, `type`, `key`, `suppressed` and `assertions`.

- `key` is the relation's stable key, 16 hex digits. It is derived from the endpoints (entity ids when the graph maps them), the type and the direction, so it does not change between sessions or builds. Both arcs of a symmetric relation share it.
- `suppressed` names the other relation types on the same arc, as in `HNSW+Hallucinated`.
- `assertions` lists the ids of the active assertions behind the relation, comma-separated (`1,4`), or is empty when none is recorded: a derived relation, or one that predates the assertion ledger. See [`aprn relations`](reference/cli.md#relations).

Relations of different types on one pair coexist. The analytic view, and every operator that walks the graph, sees one relation per arc, chosen by precedence: `Manual`, then `Original`, `Physarum`, `HNSW` and `Hallucinated`. A `LINK` over a derived kNN edge therefore keeps that edge underneath, and it persists with the store. A repeated `LINK` of a relation already present adds an assertion, not an arc: the relation's weight is the largest weight among its active assertions.

`LIMIT n` caps the rows returned and `OFFSET m` skips the first `m` of them; `OFFSET` requires a `LIMIT`, `LIMIT 0` means unlimited, and both counts are 0 to 4294967295 ([numbers](#numbers)). `LIMIT` applies to plain rows and to aggregate groups alike.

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

**The fixture badge.** When the stub produced the stored vectors, a `SEARCH` or `NEAREST` message ends with `[FIXTURE: vectors from the deterministic test encoder StubEmbeddingProvider; rankings reflect the fixture, not meaning]`. If the arena never recorded a lineage ledger, the badge appears when the query encoder is the stub. If it recorded one that is now missing or not its own, the encoder of its vectors is unknown: a text query without a named encoder is refused with `encoder_unavailable` (an error in dialect 2) rather than ranked by the stub. In dialect 2 the same text is a warning on `hits` results. The status stays `OK`. A purely lexical ranking (`mode=lexical`) uses no vector and carries no badge. `aprn info` shows the same flag under `Profile`.

`FILTER IN community[M]` post-filters the `k` candidates by their community label, keeping only label `M`. The filter runs **after** the HNSW retrieval, so a result can hold fewer than `k` rows — retrieve a larger `k` when you need a minimum row count. It requires community labels; without them the statement fails with a reminder to run `COMMUNITY` first.

### NEAREST

```sql
NEAREST 0 k=5
```

Default `k=5`. A session uses the selected node's vector, excludes self and returns up to `k` rows. With positive `query.graph_rerank_weight` it retrieves a wider candidate set and sorts by adjusted distance, favouring observed links. Predicted links earn nothing unless `query.graph_rerank_predicted_bonus` is set. Weight 0 disables the bonus. The graph-only fallback takes the first adjacent entries. The C ABI callback can include the query node. Use `SELECT` for community labels, since the index-backed `NEAREST` row builder leaves that column at its default.

![A predicted link promotes a candidate by subtracting a bonus from the sorting distance.](assets/rerank.svg)

### PREDICT

```sql
PREDICT threshold=0.2 max=3
PREDICT threshold=0.2 support=all
PREDICT method=ch3_l2_v1 max=10 apply=false
PREDICT method=ch3_l3_v1 universe=local seeds="4,17" apply=false
PREDICT method=ch3_l3_v1 universe=rerank pairs="0-3,2-9" apply=false
```

Proposes links between non-adjacent nodes from the paths that join them, on the graph's simple projection: parallel links count once, self-loops are ignored, and each unordered pair is scored once. `method=` chooses the score (spec Part 09). Each one is a sum over the internal nodes `z` of the paths of length two (`C₂`, the common neighbors) or, for `ch3_l3_v1`, over the paths `u–a–b–v` of length three. `d(z)` is a node's degree; `d_i(z)` counts its neighbors among the internal nodes and `d_e(z)` its neighbors outside them and outside `u`, `v`.

| `method=` | Score |
|---|---|
| `legacy_cn_v1` (default) | Σ 1/(1 + max(0, d(z) − \|C₂\|)) |
| `common_neighbors` | \|C₂\| |
| `resource_allocation` | Σ 1/d(z) |
| `ch2_l2_v1` | Σ (1 + d_i(z))/(1 + d_e(z)) |
| `ch3_l2_v1` | Σ 1/(1 + d_e(z)) |
| `ch3_l3_v1` | Σ over paths 1/√((1 + d_e(a))(1 + d_e(b))) |

For L3, `d_e` is taken against the internal nodes of **all** the pair's paths, and a node on several paths counts on each. `legacy_cn_v1` is the older common-neighbor score with an external-degree discount; it is not a reference CH score, and it is computed in single precision as before. Scores above 1 are normal, and thresholds are specific to each method. On the path 0–1–2–3, the pair (0,3) scores 1 under `ch3_l3_v1` and 0 under `ch3_l2_v1`.

Defaults: `threshold=0.1` for `legacy_cn_v1` and 0 for the other methods; `max=1000`; `max_work` unlimited. A pair is eligible when its score is positive and at or above the inclusive threshold. `max` keeps the exact top `max`, ordered by score, then by the smaller node IDs, the same for any number of workers. `max=0` examines nothing and inserts nothing. `max_work=N` stops before the source whose candidates would take the count past N. The first line then reads `[partial]` and names the first unexamined source, and nothing is inserted, because the list is not a global top `max`.

`universe=` chooses the pairs examined. `global` (default) means every non-adjacent pair joined by a path of the method's length. `local` keeps the pairs with an endpoint in `seed_node=N` or `seeds="a,b"`. `rerank` scores only the listed `pairs="a-b,c-d"`, and an adjacent listed pair is not a candidate. Seeds and pairs are refused with another universe. `max_paths=N` marks a pair with more than N paths incomplete. It is reported and never proposed, rather than scored from part of its paths, which would change `d_e`.

Each proposal carries its path count, its internal-node count and its strongest witness paths (`witnesses=N`, default 3): `[u, z, v]` or `[u, a, b, v]`, largest contribution first. The text table shows `paths=` and the top witness as `via 3` or `via 1-2`. The structured result also gives `universe`, `wedge_estimate` (Σ C(d, 2), the bound for paths of length two), `l3_estimate` (Σ over edges (d_a − 1)(d_b − 1)) and `incomplete_pairs`. [`EXPLAIN LINK`](#explain-link) shows how one pair's score was computed.

Only evidence is scored. Predicted (`Hallucinated`) edges are left out of the graph a scan reads, so one prediction never supports another. Running `PREDICT` again over unchanged evidence proposes the same pairs with the same scores and inserts nothing new (`Links inserted: 0`). `support=all` is the older recursive mode, in which earlier predictions count as support; repeated on a path of 12 nodes, it reaches the complete graph. The first line names the method and the mode (`support=evidence` or `support=all`). A complete run inserts its new proposals into the session's working graph. `apply=false` is the pure form: it reports the proposals, changes nothing, and needs no effect permission. Inserted links are not saved to the arena, even when a later write such as `UPDATE … SET NOTE` or `LINK` runs in the same `--write` session. A predicted link is a suggestion for inspection. A run cancelled or past `query.deadline_ms` reads `[stopped]`, fails, and proposes and inserts nothing. To keep a scan for review, run [`aprn propose`](reference/cli.md#propose). It records the same scores as an immutable proposal set beside the arena and changes no graph. [`aprn review`](reference/cli.md#review) then records decisions on it.

### EXPLAIN LINK

```sql
EXPLAIN LINK 0 3 method=ch3_l3_v1
EXPLAIN LINK 0 3 method=ch3_l3_v1 exclude_nodes="4"
EXPLAIN LINK 0 3 exclude_edges="1-2"
```

The complete record behind one pair's score (spec LNK-03). Default `method=ch3_l2_v1`. For each internal node it lists the degree, `d_i` and `d_e`, and which neighbors counted as external. It then lists every path in canonical order and its contribution: per path for L3, per internal node for the L2 methods. Together these are enough to recompute the score by hand. `exclude_nodes=` and `exclude_edges=` drop nodes or links from the projection and recompute the whole family, so you can see whether removing a witness changes the decision. The result then also gives `baseline_score`, the score without the exclusions. An endpoint cannot be excluded. A pair that is already linked is reported as not a candidate. `support=all` counts predicted edges, as in `PREDICT`. Read-only. `EXPLAIN` is not reserved; dialect 1 accepts only `EXPLAIN LINK`.
### PATHFIND

```sql
PATHFIND 0 TO 7 iterations=400 eta=0.2
PATHFIND 0 TO 7 mode=shortest
PATHFIND 0 TO 7 mode=shortest cost=neglog inferred_penalty=1 exclude_types="Physarum"
PATHFIND 0 TO 7 mode=alternatives k=3
PATHFIND 0 TO 7 mode=widest max_work=10000
```

`mode=` states the question (spec Part 11):

| `mode=` | Finds | Guarantee |
|---|---|---|
| `flow` (default) | A route in an adaptive conductance field | Diagnostic: residuals and convergence status |
| `shortest` | The least total cost | Dijkstra with stable ties |
| `hops` | The fewest relations | Breadth-first over unit costs |
| `widest` | The greatest minimum weight, then the fewest hops | Max-min search, then fewest hops over the arcs that reach that width |
| `alternatives` | The `k` cheapest loopless routes (default 3, at most 100) | Yen's algorithm; exact when it completes |

`flow` stays the default in dialect 1, so existing scripts keep their meaning. The spec makes `shortest` the default of dialect 2.

The search modes follow arcs as they are stored: a symmetric relation both ways, a directed one only forward. `exclude_types="Hallucinated,Physarum"` leaves relation types out. Where an excluded relation sits over another on the same arc, such as a `Manual` link over a k-NN edge, the one underneath is used. For `shortest` and `alternatives`, `cost=length` (default) charges each step its stored length. `cost=neglog` treats the weight as a utility p in (0, 1] and charges −log p, leaving out arcs with zero utility; this is a cost, not a path probability. Both add `hop_penalty=` per step and `inferred_penalty=` per predicted step, and both penalties must be ≥ 0. Every eligible arc is checked first: a negative or non-finite length, or a weight outside (0, 1] under `neglog`, fails with `invalid_input` and names the arc. No substitute value is used. `widest` reads the weight as capacity.

Ties are stable. Among equally good ways to reach a node, the route keeps the predecessor with the smaller id, whatever order the edges were added in. Alternatives come in nondecreasing cost, and their costs are the exact k smallest. When fewer loopless routes exist, all of them are returned and the message says so. Each route reports its edge overlap with the first route (Jaccard over relations) and its number of predicted steps.

`max_work=N` bounds the nodes settled across the whole request. Reaching it before the sink is decided fails with status `limit`, because reachability is unknown. `alternatives` that hit the bound keep the routes found so far and succeed with status `partial`, without claiming a top-k. Identical endpoints give a one-node route with cost 0 and no bottleneck. A complete search that never reaches the sink is `no_path`, which is still a successful query. Options a mode would ignore are refused: `iterations` and `eta` belong to `flow`, `k` to `alternatives`, `cost` and the penalties to `shortest` and `alternatives`, and `exclude_types` and `max_work` to the search modes.

Every mode lists its steps: the relation type, whether it is symmetric, its stable key (as in edge rows), length, weight and the cost charged. The result also carries `mode`, `cost_model`, `cost` (for `widest`, the bottleneck), `bottleneck` (the smallest step weight), `routes`, `settled`, `exact` and `excluded_types`.

For `flow`: defaults `iterations=200` (the cap on field updates) and `eta=0.2` (the update step, 0 < eta ≤ 1), from `physarum.iterations` and `physarum.eta`. The retired `decay=` argument is refused with a pointer to `eta=`. The solver pushes one unit of flow from the source to the sink, adapts conductivities until they stop changing, then extracts the route along the flow. The first line carries a status: `found`, `identical` (source equals sink), `no_path` (no route exists; still a successful query), or a failure — `not_converged` (the cap was reached; raise `iterations=` or `eta=`), `numerical_failure`, `invalid_input`, `route_disconnected` or `stopped` (cancelled or past `query.deadline_ms`; no route) — which makes the query fail with that reason. A failed `PATHFIND` still carries its typed result: the solver status, the updates used and the last conservation error, with no route (an unverified route is never shown). Its status is `limit` for `not_converged`, `numerical` for `numerical_failure` and `route_disconnected`, `invalid_input` for `invalid_input`, and `canceled` or `limit` for `stopped`. A found route shows `Path (N hops)` counting traversed edges, its total length, its bottleneck conductivity, the edges still above the conductivity threshold, the updates used and the flow-conservation error. `PATHFIND` reads the graph and never changes it: edge conductivities and tags stay as they were.

### COMMUNITY

```sql
COMMUNITY seed=7 iterations=20
SELECT * FROM nodes WHERE community = 0
```

Defaults `seed=0` and `iterations=20`, subject to the community configuration. Louvain reports a partition and modularity. It reads the graph through a symmetric projection: a relation weighs the larger of its two directions, so a one-way relation counts at its weight and reversing every relation gives the same partition. A graph with no relations gives singleton labels. Labels are local to that run. In CLI sessions opened without `--write` they remain in memory; under `--write` (and in a writable C++ context with an arena and node translation) they are saved to the arena. Inspect the status message. A run cancelled or past `query.deadline_ms` fails with `stopped` and leaves the labels unchanged.

Modularity is defined over nonnegative weights. A relation of negative weight, such as a disputing assertion carried as a weight, is refused (spec Part 08, "Typed composition"): the query fails, naming the number of such arcs, and leaves the labels unchanged. Choose a named transformation to run anyway:

- `signed=drop` leaves those relations out;
- `signed=absolute` uses their magnitude.

A non-finite weight is always refused.

`layers="Type:coefficient,..."` runs on a **mixed-layer projection** instead of the precedence view (spec Part 08, "Typed composition"). The relation types are the layers: `Original`, `HNSW`, `Hallucinated`, `Physarum` and `Manual`. A bare name weighs 1.

`seeds=K` (1–64, default 1) also runs Louvain at seeds seed+1 … seed+K−1 and reports `stability` (spec Part 13, STR-01). Memberships are compared over the visible rows; numeric labels are never compared.

- `ari` and `nmi`: the adjusted Rand index and normalized mutual information of each run against the reported one, given as `mean` and `min`.
- `communities`: for each reported community, its `size`, and its matched overlap with each other run (the Jaccard of its best match) as `jaccard_mean` and `jaccard_min`.
- A community is `unstable` when its `jaccard_mean` falls below `stability_threshold` (default 0.5). Any unstable community adds the warning `UNSTABLE_COMMUNITIES`.
- The reported partition is always the one at `seed`.

`resolutions="0.5|1|2"` (up to 8 values, each above 0, no repeats) reruns Louvain at each resolution with the same seed (spec Part 13: run multiple seeds and resolutions for an investigative report). Each run in `resolution_sweep` reports its resolution, its community count over the visible rows, its modularity, levels and disconnected count, and its ARI and NMI against the reported partition. The reported partition does not change.

`split=components` also reports `split`: every community cut into its connected parts (spec Part 13), with modularity recomputed on the same projection and signed policy.

- `count`: the communities after the split.
- `split`: how many communities were cut.
- `modularity`: the recomputed modularity.
- `memberships`: the new labels, numbered by community and then by smallest member.

The unmodified partition, with its `disconnected` count, stays in the result for comparison. A relation joins its ends in either direction, both for this split and for `disconnected`, as in the symmetric projection Louvain reads.

- Within a layer, parallel evidence on a pair (its two directions, visible or suppressed) aggregates by maximum weight.
- Across the selected layers, a pair weighs Σ c·w / Σ c. The denominator is fixed over every selected coefficient, so a layer the pair lacks counts zero, not a renormalisation.
- The composed relation takes the type and length of its winning witness: the layer with the largest contribution, ties going to the higher precedence.
- The result's `layers` object reports `composition` (`arithmetic`), the `denominator`, each selected layer's `coefficient` and `pairs`, the composed `pairs`, the `unselected` arcs of layers not chosen and the `parallel` arcs that lost a maximum. These are the suppressed alternatives.

This is an arithmetic projection, not a walk that picks a layer by what a node offers. Compare against single-layer runs (`layers="HNSW"`) before mixing. An unknown or repeated type, or a coefficient that is negative, not finite or all zero, fails with `RANGE`. A negative or non-finite weight in a selected layer fails with `INVALID_WEIGHTS`.

### MAPPER

```sql
MAPPER lens=degree intervals=3 overlap=0.4 eps=0.45 min_pts=2
SELECT * FROM clusters
```

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `lens` | `degree` | Also `density`, `eccentricity`, `component`, `time` (with `time_field`), `disagreement` or `relevance` (with `query`) |
| `intervals` | 10 | Number of intervals covering the lens range |
| `overlap` | 0.3 | Fraction shared with adjacent intervals, from 0 up to but excluding 1 |
| `eps` | 0.5 | Minimum edge weight in graph-mode DBSCAN |
| `min_pts` | 3 | Neighborhood size including the point itself |

Three lenses from spec Part 13 take their values from outside the graph:

- **`time`** reads the declared event time in the metadata field named by `time_field`, in days since 1970-01-01T00:00:00Z. The value can be an ISO 8601 date (midnight UTC), a date-time with `Z` or an offset, or a number taken as days. A date-time without a zone, an impossible date or any other text is unmeasurable, as is a passage without the field. Uneven sampling shows in the cover.
- **`disagreement`** is CONSISTENCY's weighted RMS residual of the identity sheaf on stored vectors. A passage without valid relation weight is unmeasurable.
- **`relevance`** is the cosine similarity of each passage vector to the embedded `query`, frozen for the run. Different queries induce different coordinate systems.

Unmeasurable passages are listed in `lens_excluded`, and `lens_formula` names the field or the query.

A cluster row contains an ID, member count, interval center and members in the structured result. The next run replaces the previous one. Submit the two statements in one dashboard, even if your arena has a persisted cluster column.

### HOMOLOGY

```sql
HOMOLOGY max_dim=1 threshold=-1 sample=100
```

`max_dim` (alias `dim`) is 0 or 1, default 1; other values are refused. `threshold` is the filtration radius: omitted (or the v1 spelling `-1`) is the full range, `0` is grade zero (only coincident points join), a positive value bounds the filtration, and any other negative value is refused. `sample=0` uses the smaller of the node count and `query.homology_sample_cap` (500). A positive explicit sample clamps to 2–5000, then to the node count. The sample takes the first nodes, and the message says so (`the first 12 of 40`). Vectors use Euclidean distances; a sampled node with no vector makes the query fail rather than being read as the origin. Without vectors the graph is a flag complex: an edge enters at its length and a missing edge stays missing. The first line reports a status — `complete`, `truncated` (the edge cap stopped the filtration; it is exact through the reported completed radius), `h1_refused` (more triangles than `max_triangles`; H₀ is still exact and the detail suggests a threshold that fits), `stopped` (cancelled or past `query.deadline_ms`; the query fails, keeps H₀ when the filtration was complete, publishes no H₁ and saves no merge heights) or, for NaN or negative distances, a failed query. The second line gives the completed radius, edge and triangle counts and the field (Z/2). When H₁ was not computed (`h1_refused`, `stopped`), the JSON row gives `betti_1` and `max_persistence_1` as `null`, not 0: no loop bars then means unknown, not absent. See [interpretation and limits](design/algorithms.md#persistent-homology).

### CONSISTENCY

```sql
CONSISTENCY threshold=1.0 sample=0
CONSISTENCY mode=metadata fields="year,author"
```

Defaults shown. A zero sample examines all nodes. A positive smaller sample selects evenly spaced nodes. `mode=metadata` compares metadata fields instead of vectors; `fields=` takes a quoted, comma-separated list and applies only in that mode. `scope=global` is the only scope; `scope=local` is refused as not implemented.

`mode=embedding` (the default) scores Euclidean disagreement across incident links; a high score is a reason to inspect the passages. `mode=metadata` compares the entities' metadata JSON blobs instead — no vectors are needed, but the arena must carry a metadata component (see [ingestion](guides/ingestion.md)) or the statement fails. `fields=` (metadata mode) restricts the comparison to a comma-separated list of comparable fields; without it every shared scalar or string field participates. A field present on only one endpoint imposes no constraint. The report's metadata section counts disagreeing edges, lists the fields with an odd-parity cycle, and names nested fields it skipped. Odd parity means the field takes three or more values around a cycle, such as three different dates on three linked documents. It is not a contradiction. Values stored on nodes always glue, because each node holds one value.

The report keeps three numbers apart:

- **Residual** (`frobenius_norm`): ‖δ₀F‖ for this data, 0 when the stalks agree.
- **H¹ dimension** (`h1_dimension`): dim C¹ − rank δ₀. It is a property of the graph and the restriction maps, not of the data. In embedding mode with identity maps it is d·β₁, the embedding dimension times the cycle rank. In metadata mode it is the cycle rank of each field's constraint graph, summed over fields. It measures room for obstructions, not evidence of one.
- **Parity** (`parity_classes`, `parity_fields`): metadata mode only, as described above.

The result also states the field (`real` or `Z2`), the active rows (dim C¹), the rank method and any skipped fields. A filled `HOMOLOGY` complex is a separate measurement. Three equal vectors on a triangle give residual 0, identity-sheaf H¹ dimension d and H₁ = 0, under three different labels. Restriction maps default to the identity; see [the algorithm guide](design/algorithms.md#sheaf-consistency).

### STATS

`STATS` reports node and undirected edge counts, minimum, maximum and average degree, plus a breakdown by edge type. Compare it before and after prediction. Use `aprn info` separately for on-disk capacities.

### DESCRIBE

```sql
DESCRIBE
```

Reports the schema in text form. With an arena-backed session it lists the entity census (live of capacity), the registered component columns (name, element size, alignment, live/total slots), the graph's node and undirected edge counts with a per-type breakdown, and the number of distinct community labels. Graph-only contexts gracefully omit the arena sections, and a context with neither graph nor arena schema fails with a diagnostic. The structured result carries no rows; like `STATS`, the text is the deliverable.

### HELP

`HELP` displays the built-in command summary. The CLI can override library defaults through [configuration](reference/configuration.md).

### MATCH

```sql
MATCH (a)-[e]->(b) WHERE a.degree > 2 LIMIT 5
MATCH (a)-[e:Hallucinated]-(b)
```

A graph pattern over the open graph; rows reuse the edges table. The **trailing** connector decides the direction: `->` lists every half-edge, so each edge appears in both directions, while a trailing `-` follows the `SELECT * FROM edges` rule. `:[TYPE]` keeps only edges of that type. It also reaches relations of that type that a higher-precedence relation suppresses; their `suppressed` cell reads `by` and the visible type, as in `by Manual`.

`WHERE` binds the pattern variables: a prefixed field resolves against that row's endpoint (`a.degree`, `b.community`), an edge-prefixed field against the row's edge (`r.weight`), a bare field against the source node, and `n.metadata["key"]` against either endpoint's metadata. The `has_edge` predicate takes one id against the prefixed node — `b.has_edge(5)` is the per-node adjacency alias of `connected_to` — or two constant ids (`has_edge(0, 5)`); a pattern variable inside the argument list does not resolve. `LIMIT n` caps the rows.

### EXPORT

```sql
EXPORT SELECT * FROM edges INTO "edges.csv"
EXPORT SELECT * FROM nodes WHERE degree >= 3 INTO "nodes.json" FORMAT json
```

Runs the embedded `SELECT` and writes its rows to the given path. An explicit `FORMAT` wins; otherwise a `.csv` extension means CSV and any other extension means JSON. CSV carries the table headers — `source,target,weight,conductivity,type` for edges, `node_id,degree,community,ch_score,text_snippet,ref` for nodes — and JSON is the structured result in compact form. Aggregate output carries no rows and exports as its message text. The path must open for writing; a failure reports `cannot write '<path>'`. `EXPORT` reads the session only, so it needs no `--write`.

### EXPORT SNAPSHOT

```sql
EXPORT SNAPSHOT INTO "run.aprn-snap"
EXPORT SNAPSHOT format=json layout=true
```

Writes the live session to a viz snapshot file — the interchange payload an external viewer loads. `format=msgpack` (the default) is the compact form, `format=json` the readable one. Without `INTO` the path follows the format — `snapshot.aprn-snap` or `snapshot.aprn-snap.json` — and a path that already carries one of those two extensions must agree with the requested format; any other extension passes through. The flags pick optional blocks, defaulting to `layout=true`, `persistence=false`, `mapper=false`. `persistence=true` and `mapper=true` export the session's latest `HOMOLOGY` barcode and `MAPPER` skeleton (Reeb nodes with their members, each Reeb edge once).

Each exported result also gets a `persistence` or `mapper` member: the statement as run, the rows it covered (for `HOMOLOGY`, its sample: the first `rows` nodes) and, for persistence, the `radius` it asked for. The radius is null for the full range; at a finite radius, a bar still alive is recorded as infinite. In JSON an infinite death is written as null and read back as +∞. MessagePack carries it exactly.

When the requested result cannot be exported, the statement fails and writes nothing:

- No such result was run in the session: status `unavailable`.
- The graph changed since it ran: status `stale`, with a hint to run it again.
- The barcode is not complete (`truncated`, `h1_refused` or `stopped`): status `unavailable`.

An empty or partial array would otherwise read as a computed result.

`layout_from="earlier.aprn-snap"` keeps an earlier snapshot's coordinates, so two exports compared side by side line up:

- Every node the two share takes its earlier position exactly.
- A new node is placed at the centroid of its already placed neighbours, in ascending id.
- A node with none keeps its fresh position.

The message reports how many nodes kept their coordinates. The earlier file may be MessagePack or JSON (a `.json` path). `layout_from` needs `layout=true`. An unreadable file is refused with status `unavailable`, and nothing is written.

```sql
EXPORT SNAPSHOT INTO "before.aprn-snap"
-- … link, insert or branch …
EXPORT SNAPSHOT INTO "after.aprn-snap" layout_from="before.aprn-snap"
```

Alongside the optional blocks, the file always carries the session's recent event history — a bounded window — so the viewer's replay timeline is populated from load.

The statement reads the session and writes only its target file, so it needs no `--write`. It does need an arena session behind the executor's snapshot hook: without one — the C ABI surface, graph-only contexts — it fails with `Snapshot export unavailable in this context: EXPORT SNAPSHOT requires a live arena session`. With a hook bound, the hook's own message reports the outcome, so a path that cannot open fails honestly.

### SUBGRAPH

```sql
SUBGRAPH 3
SUBGRAPH 0 depth=2
```

Default `depth=1`. Breadth-first reachability from one node over the open graph: the result holds the nodes within `depth` hops and the edges among them. Node rows carry `degree` and the community label when one is attached; edge rows follow the `SELECT * FROM edges` rule — each symmetric pair once with the lower endpoint first, one-sided arcs from their source. Text output prints a node table then an edge table, each capped at 50 rows. The structured result carries two columns, `nodes` and `edges`, one row holding the two nested arrays.

A node id outside the graph fails with the graph's node count; a context without a graph fails with `No graph loaded`. `depth` must be an integer of at least 1.

### LAYOUT

```sql
LAYOUT iterations=50
LAYOUT algorithm=bh theta=0.7
```

Runs the force-directed layout over the open graph and reports one coordinate row per node. Defaults `algorithm=fr`, `iterations=100`. `fr` is the exact all-pairs Fruchterman-Reingold path; `algorithm=bh` switches to Barnes-Hut approximated repulsion, opening cells at `theta=0.5` unless given. `theta` with `fr` fails with a reminder that fr keeps the exact path. Coordinates land on a 200×200 canvas, and runs are deterministic — the solver seeds its RNG with a fixed default, so the same graph with the same arguments always yields the same positions. Text output is a `NODE`/`X`/`Y` table (50-row cap); the structured result carries one column, `positions`, one row holding `(node_id, x, y)` triples.

A graph with no nodes fails with `Need at least 1 node for layout`; `iterations` must be an integer of at least 1.

### LOAD

```sql
LOAD "papers.jsonl" AS docs
LOAD "rows.csv" AS extra MAPPING "map.toml"
```

Reads a document file and ingests it into the open arena through the session's embedding provider: texts are chunked (512-byte chunks with 64-byte overlap by default), embedded, adopted as entities and joined with kNN edges. `AS name` labels the load in the status message and the provenance line. `MAPPING "toml"` — an `aprn analyze`-shaped file — names the CSV text column, the metadata columns and optionally a float-array vector column. `DIM n` pins the embedding dimension: it must match the arena's, and it is required when neither the arena nor the provider carries one. A missing file or a dimension mismatch fails the statement, as does a `LOAD` after a mid-range `DELETE` (see [writable sessions](#writable-sessions)).

`LOAD` takes the statement's stop request (Ctrl-C in the shell, an IPC cancel) and `query.deadline_ms`. They are checked after chunking and before each embedding, up to the point where the load publishes. A stopped `LOAD` fails with status `canceled` (or `limit` for the deadline) and a message starting `ingest stopped`. The arena and session are unchanged and no provenance line is written. Once the load has published, it runs to the end.

### LINK

```sql
LINK 3 7
LINK 3 7 WEIGHT 0.5 TYPE Hallucinated
```

Adds an edge between two node ids — default `WEIGHT 1`, `TYPE Manual`. The type names are the `SELECT` edge types; an unknown name fails. The edge, its [assertion](reference/cli.md#link) (actor `cql`) and its provenance line go through Curation. The message names the assertion id. A relation of another type already on the pair is kept: the one with the higher precedence is visible (see [SELECT](#select)).

### UNLINK

```sql
UNLINK 3 7
UNLINK 3 7 TYPE Physarum
UNLINK 3 7 ALL
UNLINK ASSERTION 4
```

Removes one relation between the two nodes, in both directions: by default the `Manual` one that `LINK` adds, or the one named by `TYPE`. Relations of other types on the pair stay, and the one with the highest precedence left becomes visible again, so removing a manual link over a proximity edge brings the proximity edge back. The message reports the half-edges removed and how many other relations remain. `ALL` severs every relation on the pair, visible or suppressed, of all types. The assertions behind a removed relation are withdrawn. Unlinking a relation that is not there changes nothing; an unknown type name fails.

`UNLINK ASSERTION n` withdraws one assertion (the `assertions` column of `SELECT * FROM edges` lists them). The relation stays while another active assertion supports it, at the largest weight left; the last withdrawal removes it. An unknown or already withdrawn id fails and changes nothing.

### DELETE

```sql
DELETE 4
```

Destroys one entity: every incident edge is severed, the store is rewritten in place and the id stops being alive. Its HNSW node is marked retired, so no search — `SEARCH`, `NEAREST`, `aprn query`, the C, Python or Rust bindings — returns the deleted id, even after the id is reused. Destroying the highest live id keeps the remaining ids contiguous; a mid-range deletion leaves a hole that blocks a later `LOAD` (see [writable sessions](#writable-sessions)).

### INSERT

```sql
INSERT NODE "ice ocean salt passage"
INSERT NODE "ice ocean salt passage" VECTOR [0.1, 0.2, 0.3] METADATA "{\"author\": \"Grace\"}"
```

Appends a node with the given text and reports the new id. `VECTOR` supplies an explicit embedding instead of running the provider; its length must match the arena's dimension. `METADATA` attaches a JSON object. The empty text is rejected.

### UPDATE

```sql
UPDATE 4 SET METADATA "{\"year\": 2024}"
UPDATE 4 SET TAG "seedling"
UPDATE 4 SET NOTE "check citations"
```

Sets exactly one field of one entity: `SET METADATA` replaces the metadata JSON object, `SET TAG` replaces the tag list with the given tag, and `SET NOTE` appends the text to the entity's note log.

## Dialect 2

Dialect 2 ([spec Part 15](../include/apeiron/query/Cql2.hpp)) is a smaller, strict language for investigations: named immutable results, branches over a pinned baseline, and scripts. It sits beside dialect 1 and is selected explicitly with `--dialect 2`; a statement is never retried in the other dialect. A submission is checked whole (parse, validate, plan) before anything runs, then executed statement by statement against an arena; each statement prints one result envelope.

```sh
aprn cql -f notes.aprn --dialect 2 'PATHFIND 0 TO 7 mode=alternatives alternatives=4'
aprn run -f notes.aprn --dialect 2 --format jsonl --script fieldnotes.cql
aprn cql --dialect 2 --check --script fieldnotes.cql   # check and plan only, no arena needed
aprn cql --dialect 2 --registry                        # statements, options, defaults, domains, tables
```

```ebnf
submission = statement, EOF ;
script     = statement, { ";", statement }, [ ";" ], EOF ;
statement  = query | "EXPLAIN", options, query | "FORK", name, "FROM", name
           | "USE", name | "DISCARD", name | "APPLY", name, options
           | "EXCLUDE", kind, string, options
           | "COMPARE", name, "WITH", name, options
           | "SUBSTITUTE", name, option
           | "SAVE", name, "AS", string | "RESTORE", name, "FROM", string
           | "UNDO" | "REDO" ;
query      = operation, [ "AS", name ] ;
operation  = "SEARCH", string, options | "NEAREST", node, options
           | "EXPLORE", string, options | "PATHFIND", node, "TO", node, options | "LINK", node, "TO", node, options
           | "PREDICT", options | "HOMOLOGY", options | "COMMUNITY", options
           | "MAPPER", options | "CONSISTENCY", options
           | "STATS", options | "HELP", [ name ] | "PACKET", string, options | "RERANK", string, options | select ;
select     = "SELECT", "*", "FROM", table, [ "WHERE", expr ], [ "LIMIT", uint ] ;
table      = "nodes" | "edges" | "clusters" | "proposals" | "evidence" ;
kind       = "EDGE" | "PASSAGE" | "FAMILY" ;
expr       = term, { "OR", term } ;
term       = factor, { "AND", factor } ;
factor     = "NOT", factor | "(", expr, ")" | name, cmp, value
           | name, "(", [ value, { ",", value } ], ")" ;
cmp        = "=" | "!=" | "<>" | "<" | "<=" | ">" | ">=" ;
options    = { name, "=", value } ;
node       = uint | string ;
value      = number | string | name | "TRUE" | "FALSE" | "NULL" ;
```

**Lexical rules.** Keywords are case-insensitive ASCII; names (branches, results, enum values such as `mode=dense`) are case-sensitive. Strings are double-quoted JSON strings and must decode to valid UTF-8; there are no single quotes, comments or interpolation. Numbers have no leading zeros. Semicolons separate statements only in a script (`--script FILE`): a single submission with a semicolon outside a string is a syntax error, and `SEARCH "a;b"` keeps its semicolon as text. `TRUE`, `FALSE`, `NULL` and `AS` cannot be names or option values. A quoted node is a durable key: a passage ID (`"passage:<64 hex>"`, or the bare hex) or, for a row whose lineage is not verified, the `"row:<64 hex>"` key results give it; a number is a row of the pinned node table.

**Options are closed and typed.** Each statement accepts only its registry options. An unknown name, a duplicate (after case folding), a wrong type, a value outside its domain, a negative count (refused before any unsigned conversion: `PREDICT max=-1`), a non-finite number and an option that does not apply in the chosen mode (`PATHFIND 0 TO 1 iterations=5` without `mode=flow`) are errors, never ignored. Omitted options take the registry defaults, which `--check --json` prints with `"explicit": false`. `PREDICT max=0` is valid and asks for nothing.

| Statement | Options (default) |
| --- | --- |
| `SEARCH "text"` | `k` (10, 1–10000), `mode` (dense; exact; lexical; hybrid), `ef` (with mode=dense or hybrid), `filter` (the name of a host-bound filter), `rerank` (`none`; `approved`: the same k reordered by their approved relations to one another) |
| `NEAREST node` | `k` (5), `ef`, `rerank` (none, approved) |
| `EXPLORE "text"` | `k` (10), `hops` (2, 0–8), `additions` (128), `mode` (`hybrid`, `dense`, `lexical`) |
| `PATHFIND node TO node` | `mode` (shortest, hops, widest, alternatives, flow), `view` (current, baseline), `direction` (out, in, both), `iterations` (200, flow only), `alternatives` (3, alternatives only) |
| `LINK node TO node` | `method` (ch3_l2_v1, ch3_l3_v1, ch2_l2_v1, common_neighbors, resource_allocation, legacy_cn_v1), `threshold` (0), `exclude` (rows or passage keys, `\|`-separated), `exclude_edges` (`"A-B"` row pairs, `\|`-separated) |
| `PREDICT` | `method` (ch3_l2_v1, ch3_l3_v1, ch2_l2_v1, common_neighbors, resource_allocation, legacy_cn_v1), `max` (100, may be 0), `max_work` (unlimited), `threshold` (0), `universe` (global, local with `seed_node`, rerank with `pairs` = a named proposal result), `target_relation` (useful_bridge) |
| `HOMOLOGY` | `space` (`vectors`, `graph_distance`, `flag`), `mode` (`exact`, `prefix`, `landmarks`), `max_dim` (1, 0–1), `sample`, `threshold` (0 is the zero grade; omitted is the full range), `seed` (42), `seeds` (1–32; omitted: none) |
| `COMMUNITY` | `method` (louvain), `seed` (42), `resolution` (1, above 0: γ in Q = Σ σin/2m − γ(σtot/2m)², applied to every move and to the reported `modularity`; higher favours smaller communities). `count` and the labels cover communities with a visible member: a masked row is cut off and its singleton is not counted |
| `MAPPER` | `lens` (degree, eccentricity, density, component, time, disagreement, relevance), `time_field` (lens=time), `query` (lens=relevance), `intervals` (8), `overlap` (0.3, in [0,1)), `min_affinity` (0.5), `min_pts` (3), `overlaps` (a sweep: `"0.1\|0.3"`, at most 8), `lenses` (a sweep: `"degree\|density"`, at most 4; at most 16 settings in all) |
| `CONSISTENCY` | `mode` (identity, coordinates, metadata), `maps` (with `mode=coordinates`: a restriction map the host bound by name), `threshold` |
| `STATS` | `scope` (available, graph) |
| `SELECT * FROM table` | `WHERE` over the table's fields, `LIMIT` (100, 0 returns the empty schema) |
| `PACKET "question"` | `budget` (required, 1–10,000,000), `reserve` (0, below `budget`), `facets` (`"a\|b"`, at most 32; default: the question), `against` (a contrary claim), `task`, `depth` (5, 1–100), `tokenizer` (estimate, bytes), `tokenizers` (a comma-separated list of the same; default none), `mode` (hybrid, dense, lexical), `sources` (check, skip), `candidates` (a fixed pool: passage keys, comma-separated) |
| `RERANK "query"` | `candidates` (required: the upstream ranked list, passage keys best first, comma-separated, at most 1000, none repeated), `upstream` (the upstream revision, recorded), `k` (10), `weight` (of the upstream order, 1, 0–100), `expand` (0: the graph expansion budget, at most 128), `mode` (`hybrid`, `dense`, `lexical`), `sources` (`check`, `skip`) | `reranked`: the receipt, `bypass` and its `reason`, and rows with their origin, upstream rank, fused score, channel ranks, citations and expansion witnesses |
| `APPLY name` | `max` (1), `edge` (`"A-B"`) |
| `EXCLUDE EDGE\|PASSAGE\|FAMILY "target"` | `mode` (mask, recompute; recompute is for a passage or a family), `max_work` (recompute only) |
| `COMPARE a WITH b` | `measures` (`"edges"`; paths and source_coverage need `reference` = a named path result; ranks needs `reference` = a named hits result, so it is compared in its own statement; communities needs none; topology takes an optional `reference` = a named homology result) |
| `SUBSTITUTE name option` | exactly one option of the named hits result's statement, checked against that statement |

A dialect 2 PREDICT result states what its scores answer and how they were obtained (spec Part 09, LNK-01, LNK-02):

- **`target`**: the `relation` (`target_relation`, default `useful_bridge`), the eligible `population` of the chosen universe, and `horizon` and `label_source`. Both stay null until a labelled target exists.
- **`universe`** and **`projection`**: the candidate universe, and the projection the scores read (the unweighted, undirected, simple projection of the committed evidence).
- **`work`**: the `max_work` bound, `complete`, the eligible count, the two cost estimates (`wedge_estimate` Σ C(d,2) and `l3_estimate` Σ (d_a−1)(d_b−1)) and `incomplete_pairs`.
- **Each row**: its `paths` and `internal` vertex counts.

Reaching `max_work` makes the result PARTIAL. `next_row` then names the first row not examined, and the proposals are no global top-k.

`SELECT` tables expose `nodes(id, passage_id, degree, community)`, `edges(edge_id, src, dst, layer, relation, affinity, length, disposition, rank_out, rank_in)`, `clusters(id, size, cell)` (the Mapper interval), `proposals(id, src, dst, score, eligible)` and `evidence(id, kind, family, status)`. Numbers compare with all six operators, strings and booleans with `=` and `!=`. A comparison with `NULL` is unknown and never selects a row; use `missing("field")`. `connected_to(node)` and `isolated()` need `FROM nodes`. Unknown fields and functions are errors. `rank_out` and `rank_in` are the two input ranks of a derived k-NN arc (spec GRA-02). `rank_out` is the destination's 1-based place among the source row's own k choices, and `rank_in` the source's place among the destination's; 0 means that row did not choose the other. So a union arc chosen from one side has one 0, and a mutual arc none. Both are null where the graph does not know them: a committed edge store, or a layer other than `hnsw`.

**Planning a script.** The whole script is checked before its first statement would run: a result name (`AS name`) is immutable and cannot be reused, `APPLY` needs a named proposal result defined earlier, `COMPARE reference=` a named path result, `FORK`, `USE` and `DISCARD` track the branches the script creates, and `APPLY`, `EXCLUDE`, `UNDO` and `REDO` on `base` are `IMMUTABLE_BASELINE` errors. Result names and branch names are separate namespaces; `base` is reserved. `SAVE name AS "path"` needs a destination granted with `--output-dir DIR`; the path must stay inside it, must not exist, and is never overwritten. `RESTORE name FROM "path"` reads under the same grant; the file must exist (or be written by an earlier `SAVE` of the script) and the branch name must be free. Capabilities this engine does not implement are refused here, before any work.

**Errors.** A failure is one diagnostic: `code`, `stage` (lex, parse, validate or plan), `message`, the byte range `begin`–`end` (authoritative), `line` and `column` (1-based, counting code points), `expected`, `hint` and the 0-based `statement` of a script. Codes: `SYNTAX`, `ENCODING`, `DUPLICATE_OPTION`, `UNKNOWN_OPTION`, `TYPE`, `RANGE`, `WRONG_MODE`, `REQUIRED`, `UNKNOWN_FIELD`, `UNKNOWN_FUNCTION`, `UNDEFINED_NAME`, `NAME_IN_USE`, `RESERVED_NAME`, `AMBIGUOUS`, `IMMUTABLE_BASELINE`, `DESTINATION_EXISTS`, `NOT_FOUND` (a RESTORE file that does not exist), `UNSUPPORTED`, `CAPABILITY` and `LIMIT`. The text form prints the line with a caret under the span. Exit status: 2 for syntax and validation errors, 3 for a missing file, 4 for unsupported capabilities, 5 for limits, 6 for conflicts with existing state. The `[query]` limits `max_statement_bytes` (per statement), `max_tokens`, `max_ast_depth`, `max_rows` (largest `LIMIT`) and `max_results` (named results a session keeps) apply; 0 disables one, except `max_ast_depth`, where 0 or any value above 128 means 128. The parser recurses once per level, so nesting stays bounded and fits a small thread stack.

### Running dialect 2

**The session.** `aprn cql -f ARENA --dialect 2` runs one statement, `aprn run -f ARENA --dialect 2 --script FILE` a script, against a read-only session of the arena. The session holds the experiment (the immutable `base` and the branches forked from it), the named results and, per branch and kind, the latest result. Nothing it does writes to the arena: branches live in the session, `PREDICT` scores without recording a proposal set, and only `SAVE` writes, and only a new file under `--output-dir`; `RESTORE` reads a saved experiment back as a branch. A runtime error stops a script at that statement; the statements before it keep their effects. A check error runs nothing. The same session is available from [C](reference/c.md#cql-dialect-2), [Python and Rust](reference/bindings.md#cql-dialect-2), and from C++ as `query::cql2::Session`; every client yields the same records for the same script, apart from the operation ids and the evaluation time.

**The envelope.** Every statement prints one `aprn.result/2.0` record — `{"schema","operation_id","status","context","warnings","result"}` — with status `OK`, `DEGRADED` (computed under a declared fallback, named in `warnings`), `PARTIAL` or `ERROR`. `context` pins what the result was computed from: `corpus`, `snapshot` (the branch head), `projection`, `scope` (branch and view), `recipe` (the normalized statement and its options) and `at`; it is `null` when the submission failed its check. Node references in results are durable keys (`passage:…`, or `row:…` without verified lineage); edges are `edge:…` keys, the same in a path, a comparison and `SELECT * FROM edges`. The schema is [contracts/result.schema.json](../contracts/result.schema.json): the spec's five variants (`hits`, `path`, `proposals`, `homology`, `error`) and the variants for the other statements — `routes` (alternatives), `communities`, `mapper`, `consistency`, `stats`, `help`, `table` (SELECT), `explain` (the plan, the trail and the inner result), `branch` (FORK, USE, DISCARD, APPLY, EXCLUDE, UNDO, REDO), `comparison`, `saved`, `restored`, `packet` and `reranked`. [contracts/fixtures](../contracts/fixtures/) holds one record of each variant, produced by the [golden requests](../contracts/golden/README.md) every client runs. [scripts/check_result.py](../scripts/check_result.py) checks records against the schema and its semantic rules:

```sh
aprn run -f notes.aprn --dialect 2 --format jsonl --script fieldnotes.cql > out.jsonl
python3 scripts/check_result.py out.jsonl
```

**What each statement does.**

- `SEARCH` encodes the text with the session's encoder (`--embed-cmd`; without one, `UNAVAILABLE`, exit 4) and ranks by cosine; `mode=exact` scans every row. `mode=lexical` needs no encoder: it ranks by BM25 (`k1=1.2`, `b=0.75`, each distinct query term once) over the passage text, with analyzer `aprn.lex/1` — ASCII letters lowercased, accents and non-ASCII case kept, no stemming or stop words — and statistics over the passages the branch can see; rows have `score_kind` `bm25` and a null distance. `mode=hybrid` fuses the dense and lexical lists (up to 100 candidates each, or `k` if larger) by reciprocal rank fusion, `F = Σ 1/(60 + rank)`: `score_kind` `rrf`, and the dense distance when the dense channel found the passage, else null. Equal scores are ordered by passage key. `EXPLAIN` lists the analyzer, the statistics, the fusion recipe and each hit's channel ranks and contributions. Without an encoder, hybrid search ranks by the lexical channel alone and the record is `DEGRADED`. `EXPLORE` (RET-02) retrieves up to 8 seeds in its mode, then walks the active branch's visible links breadth-first from each seed — strongest link first, at most 16 eligible neighbours per seed per step, `hops` steps, at most `additions` new passages, so never more than 128 links followed per hop; the statement's time budget stops it too — and ranks the seeds and additions together by their direct relevance to the query in the same mode (the exact distance, BM25, or the fusion of both). Expansion alone never ranks a passage: an addition that has no direct relevance in the active channels (no shared term, in lexical mode) is dropped, and `EXPLAIN` says how many. A passage the expansion found carries, as `witnesses`, the edge ids of the links that reached it from its seed; seeds have none. Without an encoder, hybrid exploration is `DEGRADED` like hybrid search. `NEAREST` ranks a row's neighbours, itself excluded. Rows masked on the active branch never appear, and expansion does not walk through them.
- A `MAPPER` result carries a `summary` of what the cover did with the visible points (STR-02). It reports `points`, `assigned` and `assigned_fraction`, `noise_only` (labelled noise and in no cluster), `unassigned` (in no cluster, noise-only points included), memberships per assigned point (`mean_memberships`, `max_memberships`, and `multi_member` for points in two or more clusters), `cells` and `empty_cells` (intervals no visible point falls in; a constant lens collapses the cover to one cell), and the nerve: `clusters` with a visible member, their connected `components`, and `isolated_clusters`. With `overlaps=` or `lenses=` the same cover is computed again for each setting, lens by lens and overlap by overlap. Each `sweep` row gives the setting, whether it is this cover (`base`), its own summary, and `co_membership_with_base`. That is the Jaccard index of the point pairs sharing a cluster, so it compares overlapping memberships without collapsing them; it is null when neither cover has such a pair, or past 5,000,000 pairs. The cluster lists stay the complete, lossless export with original-node drill-down; no primary-cluster column is produced.
- MAPPER also reports its nerve, built by inverting memberships (spec Part 13).
  - `overlaps`: one entry per pair of clusters that share visible points, with `shared` (each point counted once) and `jaccard` (shared over the visible points in either).
  - `simplices.triangles`: the 2-simplices. Three clusters form one only when a visible point belongs to all three, never because the three pairs overlap.
  - `simplices.hollow_triples`: how many triples overlap pairwise with no common point and are left unfilled.
  - If the triples examined pass `max_triples` (default 1,000,000), `complete` is false, `hollow_triples` is null and the result is `PARTIAL` with `NERVE_TRUNCATED`.
  - `links` keeps the plain pairs of the Reeb graph.
- MAPPER's clustering within a cell is deterministic and does not depend on row order (spec Part 13).
  - A node's neighbors are the distinct other cell members it reaches by a relation of affinity at least `min_affinity`.
  - A node is a core when it and its neighbors number at least `min_pts`, the node itself counted once.
  - Cores joined by such a relation form a cluster. Each cluster's key is the smallest row among its cores, and clusters are numbered by key. So a chain of non-core points never joins two dense groups.
  - A border point reached from several clusters' cores joins the one with the smallest key. `border_alternatives` lists each such point with its `cluster` and the `alternatives`.
- MAPPER clusters a cell in one of two modes, both under the same rule; the result reports which one in `clustering`.
  - **Graph mode** (the default): neighbors are joined by a relation of affinity at least `min_affinity`.
  - **Point mode**: `eps_distance=D` clusters the stored vectors instead. Neighbors lie within L2 distance `D`.
  - Point mode reports `min_affinity` as null and `eps_distance` as given. Graph mode reports the reverse.
  - In point mode, a node with no stored vector is left out of the clustering and listed in `unmeasured`, not counted as noise.
  - Naming both `eps_distance` and `min_affinity` is refused with `INVALID_INPUT`, and point mode needs stored vectors (`UNAVAILABLE`).
- MAPPER builds its cover as the spec gives it (Part 13).
  - On the lens range [a, b], with m intervals and overlap o, the width is w = (b − a)/(m − (m − 1)o) and the step is w(1 − o). The last upper end is pinned to b.
  - Cells are left-closed and right-open, except that the last one is closed.
  - A constant lens gives one closed cell [a, a].
- The result also states the lens.
  - `lens_formula` gives the formula, and `lens_domain` gives [a, b], or null when nothing is measurable.
  - `lens_excluded` lists the nodes whose lens value is not finite. Those nodes fall in no cell and stay out of the range. The summary, and each sweep row, counts them as `lens_excluded`: unassigned, but not noise.
- The `density` lens uses an undirected convention. A node's neighbors are the distinct other nodes joined to it in either direction, and its density is the share of neighbor pairs that are joined, each pair counted once. A node with fewer than two neighbors is unmeasurable.
- `SEARCH ... rerank=approved` is arm D of the retrieval ablations (RET-02, "fixed candidates"): it keeps the same `k` rows the mode found and only reorders them. A row's support is its count of approved relations to the other rows: an observed relation, a prediction applied on this branch, or an accepted proposal whose acceptance grants `rank` (ID-03; `aprn review --grant rank`), never one left unapplied or accepted for navigation only. The rows with support, by support then channel order, form a second order. It is fused with the channel order by reciprocal rank fusion (`F = sum 1/(60 + rank)`), and a row without support keeps only its channel term. Each relation is a witness on both rows, and the `score_kind` is `approved_rerank(...)` around the channel's. A relation to a masked passage or to a row outside the `k` counts for nothing.
- `half_life=H` (days) with `rerank=approved` on `SEARCH` or `NEAREST` lets an accepted rank grant fade (spec Part 10, "Forgetting without rewriting history").
  - The grant weighs w = 2^(−max(0, t − t₀)/H), where t₀ is its latest acceptance. A fresh review resets t₀; reading or retrieving the grant does not.
  - Observed relations and predictions applied on the branch keep weight 1.
  - `SEARCH` sums the weights as a row's support. `NEAREST` scales the bonus by them.
  - `as_of="2026-03-01T00:00:00Z"` pins the evaluation time for replay. It needs a zone; the default is now.
  - The trail gives the least weight. A grant without a readable acceptance time weighs 1, with the warning `UNDATED_GRANT`.
- `SEARCH ... filter=NAME` applies a filter the host binds, never code: `aprn cql --filter NAME=TERMS`, `aprn mcp --filter`, or `SessionOptions::filters`. A filter has comma-separated terms. `tag:NAME` matches an entity tag (`aprn tag`), `family:<64 hex>` a cited source family, and `source:PREFIX` a prefix of the cited source's path. A `-` in front excludes. Terms of one kind are alternatives, the kinds present must all hold, and an excluded term removes a row whatever else holds. The rows a filter rejects are left out of every channel before retrieval, on top of the branch's masks. The trail names the filter, its `filter:` digest (SHA-256 of the sorted terms), the terms, and how many visible rows passed and were filtered out, so a lost neighbour can be attributed to filtering. Warning `FILTERED` says when fewer than `k` rows pass. A name the session does not bind is `UNDEFINED_NAME`.
- `PATHFIND` returns `path` (or `routes` for `mode=alternatives`) on the active branch's graph, or the base's with `view=baseline`. A directed relation is never reversed silently (spec Part 08, "Typed composition"). `direction=out`, the default, follows relations as stored. `direction=in` follows every relation against its stored direction, answering what reaches the source. `direction=both` is an explicit symmetrization. The result reports `direction`. Its `edges` still name the stored relations, so a route walked backwards gives the same edge ids as the forward route and the `edges` table. No route is `OK` with an empty path, a `null` cost and the warning `NO_PATH`.
- `PATHFIND ... mode=alternatives` also states what each route rests on (spec Part 11, "Alternatives that actually differ"). The pool is labelled `pool`: loopless routes in cost order, not diversity-filtered.
  - `evidence` has one entry per route:
    - `inferred` steps;
    - `edge_overlap`, the edge Jaccard with the shortest route;
    - `families`, the source families of its internal passages (the endpoints are shared by every route, so they are left out);
    - `unknown_family_rows`;
    - `shared_with_shortest`.
  - `roles` names:
    - the `shortest` route;
    - the best `independent` route, which shares the fewest families with the shortest, then the fewest relations;
    - the first route `avoiding_inferred` steps.
  - `shared_families` are the families every route needs. When there is one, the alternatives do not escape it, and the warning `SHARED_FAMILY` says so. Excluding that family is the decisive experiment.
- `PATHFIND a TO b mode=fragility [ceiling=c] [max_set=2] [max_searches=256]` runs that experiment (spec Part 14, "Worked dependency analysis"). It returns `fragility`.
  - The baseline is the shortest route. Its `families` are those of its internal passages; the endpoints are the question and are never removed.
  - Each family is masked alone, with every other relation held fixed, and the same solver runs again. Each entry of `removals` gives:
    - whether the removal `destroyed` every route within `ceiling` (no ceiling: any route);
    - the `failure` (`no_route` or `above_ceiling`);
    - the new `route` and its `families`;
    - the internal passages it `lost` and `gained`.
  - `fragility` is `destroyed` over `tested`.
    - With fewer searches than families it covers the tested subset: `capped`, and PARTIAL.
    - It is null for a route with no attributed support (`UNSUPPORTED`).
    - It is null when the baseline already costs more than the ceiling (`ABOVE_CEILING`).
  - `minimum` is the smallest set of up to `max_set` families whose removal leaves no route within the ceiling.
    - It is searched by branching on the families of the best remaining route, which every sufficient set must touch.
    - `exact` is true when every smaller set was refuted. `refuted_below` says how far that holds.
    - A budget that runs out gives an upper bound (`UPPER_BOUND`), or no guarantee at all (`NO_GUARANTEE`).
    - When no set within `max_set` suffices, the warning is `ROBUST_TO`.
  - The finding is a computational dependency, not real-world causation.
- `STATS scope=graph` adds `monitors` (spec Part 10, "Monitors and interventions"), which is null under the default scope. `current` measures the visible graph:
  - its rows and distinct relations (loops excluded);
  - `density`;
  - `isolates` and `components`;
  - `degree_gini` and `degree_entropy` (bits);
  - `cross_family_share`: of the relations whose two ends both have a source family, the share joining different families;
  - `nonfinite`: half-edges with a weight, length or conductivity that is not finite.

  On a branch, `base` measures the base graph the same way. `signals` lists what the table names, each also as a `MONITOR` warning marked as a hypothesis to evaluate:
  - `redundant_shortcuts`: denser than the base with a lower cross-family share;
  - `fragmentation`: more isolates than the base;
  - `same_origin`: under half of the known relations cross families.

  A non-finite value is the hard invariant `nonfinite_weights`, warned as `INVARIANT`.
- `PREDICT` scores candidate links and returns a report, never recorded. On a branch with operations it still scores the base evidence and says so (`SCORED_ON_BASELINE`).
- `LINK a TO b` is the complete record behind one pair's score (spec LNK-03), as `link`. It reads the same projection as `PREDICT`, and lists:
  - each internal passage with its degree, `d_internal`, `d_external` and the external neighbours (under the L2 methods, also its contribution);
  - each path, with its contribution under L3.

  The terms add up to the score. An already linked pair is explained but is not `eligible`.

  `exclude="5|passage:…"` (rows or passage keys) and `exclude_edges="1-2|3-4"` leave witnesses out and recompute the family. The record then adds the `baseline` score and eligibility without them, and `decision_changed`, which says whether leaving them out moves the pair across `threshold`. Excluding an endpoint is `INVALID_INPUT`. Like `PREDICT`, it reads the committed evidence even on a branch with operations, and says so.
- `HOMOLOGY` draws its `sample` by seed among the eligible rows (more than there are is `RANGE`). `space=vectors` is Vietoris–Rips on the Euclidean distances of the stored vectors (eligible: rows with a vector); the graph spaces use the active branch's visible relations, and every visible row is eligible. `space=graph_distance` uses shortest-path lengths (in relation-length units, never through a masked row, the shorter direction of a directed pair); rows in different components are never joined, so each component keeps its own essential H0 bar, and no stand-in distance is used. `space=flag` treats the branch graph as a flag complex filtered by relation length: a pair without a visible relation stays absent and a triangle enters only when its three relations exist. A negative or non-finite relation length is `NUMERICAL`. Graph edits leave the `vectors` barcode unchanged. A bounded `threshold` marks bars alive at the cutoff `right_censored`. `mode=exact` returns the requested range or nothing: when the edge cap (or, for dimension 1, the triangle cap) would cut it, the statement fails with `LIMIT`, naming the candidate pairs and the radius or threshold that would fit (`max_dim=0` never needs triangles). `mode=prefix` returns the last whole filtration grade that fits instead — `PARTIAL`, `cutoff_complete` false, bars alive there `right_censored`; a triangle cap narrows dimension 1 to the largest radius whose triangles fit. `mode=landmarks sample=N` replaces the random sample with N max-min landmarks in the space's metric (vectors or graph_distance; the seed picks the first) and then runs exact; `EXPLAIN` reports the selection and its coverage radius (every eligible row lies within it of a landmark) apart from the barcode. The caps are the session limits `homology_max_edges` (500,000) and `homology_max_triangles` (200,000).
- `HOMOLOGY ... seeds=N` reports sensitivity to the seed (spec Part 12: "report maximum nearest-landmark distance and sensitivity to seed"). The same request also runs under seeds `seed+1` to `seed+N-1`. The primary barcode is the one the request gives alone, and `seed_sensitivity` (null without the option) lists each further seed with:
  - its `sample` id, `status` and `landmark_coverage`;
  - its bar count per dimension;
  - the `bottleneck` distance per dimension from the primary barcode, compared through their `common_radius` when either is cut short.

  `max_bottleneck` is the largest per dimension; it is null when some seed's barcode has a different number of unbounded bars. Only a selection the seed makes can depend on it: `seeds` needs a `sample` below the eligible rows, drawn as landmarks or in the seeded or stratified frame, and is `WRONG_MODE` otherwise.
- `HOMOLOGY space=unit_vectors` reads the stored vectors normalized to unit length (spec Part 12, "Unit vectors: chord distance or angle").
  - `distance=chord` (the default) is the Euclidean distance between the unit vectors. `distance=angle` is the angle between them, in radians.
  - A zero or non-finite vector has no direction. It is excluded and counted, with the warning `ZERO_VECTOR`.
- `frame=` chooses how `sample` rows are drawn:
  - `seeded` (the default): a seeded draw without replacement;
  - `stratified`: each source family (rows without one form their own stratum) gets its share by largest remainder, drawn by the seed within it;
  - `prefix`: the first rows in insertion order. It is explicitly biased and warns `BIASED_SAMPLE`.

  Landmarks choose their own sample, so they take no `frame`.
- The result's `report` (TDA-01) names:
  - the `distance`, its `units` and the `normalization`;
  - the `frame`, the `eligible` and `sampled` counts, and the `excluded_zero_vectors`;
  - the coefficient `field` (F2) and the `requested_radius`;
  - the `edges` and `triangles` reduced, against the `caps`;
  - for landmarks, the `landmark_coverage`: every eligible row lies within it of a landmark.
- `CONSISTENCY mode=coordinates maps=NAME` compares, on each relation, chosen stalk coordinates of its two ends instead of whole vectors: coordinate `source[i]` of the lower row against `target[i]` of the other, scaled by `weights[i]` (a zero weight drops that comparison from the residual, from `active_rows` and from `h1_dimension`). The host binds the map — `--map NAME=0,1[/1,0[/1,0.5]]` on the command line, `bind_map` in Python and Rust, `aprn_cql2_bind_map` in C — and the result reports it under `coordinates` (null in the other modes). An unbound name is `UNDEFINED_NAME`; a map with a coordinate at or above the stalk dimension is `INVALID_INPUT`, never a silent identity fallback. `h1_dimension` is exact: one less than the rows of each component of the coordinate blow-up, so equal coordinates on a connected graph give `k·β₁` and crossed ones can differ.
- `NEAREST … rerank=approved` keeps the same `k` rows and reorders them: a row joined to the query row by an approved relation — an observed one, a prediction applied on the active branch, or an accepted proposal granted `rank`; a prediction that was never applied counts for nothing — gains `query.graph_rerank_weight × 0.5` (0.075 by default) on its score, and that relation's key is its witness. `distance` stays the measured one, `score_kind` reads `approved_rerank(<the plain kind>)`, and ties keep the dense order. Unlike dialect 1's rerank, it never widens the candidates (the spec's fixed-candidate ablation arm).
- `COMMUNITY` exports what STR-01 asks for: `objective` (`modularity`), `projection` (`symmetric_max`: a relation weighs the larger of its two directions), `seed`, `resolution`, `levels`, `achieved_gain` (the modularity minus that of the singleton start), `end` (`converged`; `pass_cap` or `level_cap` when a bound stopped it; `no_relations`), `disconnected` (communities not connected within themselves, also warned as `DISCONNECTED_COMMUNITIES`), `signed` (`reject`, `drop` or `absolute`) with `negative_relations` (the arcs of negative weight it met). Without a transformation, a negative weight fails with `SIGNED_RELATIONS` and a non-finite one with `INVALID_WEIGHTS`; the trail names any transformation applied and the memberships. With no visible relation (m = 0) every row is its own community, `modularity` and `achieved_gain` are null and the warning `NO_RELATIONS` says why. `COMPARE … measures="communities"` reports a null side modularity the same way.
- `SELECT` reads the tables above with three-valued `WHERE`. `community` comes from the latest `COMMUNITY` on this branch at its current head, `proposals` from the latest `PREDICT`. A latest result from an older head is ignored with the warning `STALE_IMPLICIT_RESULT`; with none, the warning is `NO_CURRENT_RESULT`.
- `APPLY name` adds up to `max` eligible proposals of the named result to the branch overlay; `EXCLUDE` masks a passage (a row or a key), an edge (`"A-B"` by rows, or an `edge:` key) or a family (its `family:` key from `SELECT * FROM evidence`). An operation that changes nothing is `changed: false` and leaves nothing to `UNDO`.
- Every branch record (`FORK`, `USE`, `DISCARD`, `APPLY`, `EXCLUDE`, `UNDO`, `REDO`), and the `saved` and `restored` records, carry an `effect` with the `object` the statement changed and the `lifetime` of the change (spec PRD-04).
  - Branch operations change the branch's view, never the arena, and last for the session until `UNDO` or `DISCARD`.
  - `SAVE` writes a new file that is never overwritten.
  - `RESTORE` builds a new branch for this session.
    It rebuilds each saved operation and checks it against its recorded digest, then checks the rebuilt head against the record's. A record that was edited where it matters fails with `RECORD_MISMATCH`, naming the operation or the head. One saved on another baseline fails with `REPLAY_UNAVAILABLE`, naming what differs. Edits to its labels or timestamps change nothing that replays.
- `COMPARE a WITH b` describes `a` against `b`: `added` edges are in `a` and not in `b`. Before any measure, `changes` lists the inputs that differ between the two sides (spec PRD-02):
  - each side's baseline, when they were forked from different ones (its head, generation and profile; the comparison is then conditional);
  - each operation in one side's view and not in the other's, matched one for one by the digest of its resolved content. An operation inherited by both, or the same exclusion made separately on each, is not listed.

`CONSISTENCY mode=units field=NAME` is the unit-aware typed sheaf of STR-03. It reads the metadata field as a quantity: either a string such as `"3000 ms"`, `"3 s"` or `"2.5 GiB"`, or a number whose unit is in `NAME_unit`.

- `COMPARE a WITH b against=r` adds `three_way` (spec Part 14: "a three-way report is two pairwise comparisons with the same original reference"); without `against` it is null. `left` and `right` each compare one side with `r`:
  - `changes`: its operations beyond `r` (`in: branch`) or missing from it (`in: reference`), each `shared` when the other side made the same operation by content;
  - the `added` and `removed` relation counts;
  - with `measures` paths or source_coverage and a `reference` path, the `path` status, cost, hops and whether it `changed`.

  `missing_roots` lists every bridge that one side's route rests on (an inferred root of an applied proposal) whose family the other side excludes. Such a proposal must be recomputed before it is eligible there, and the warning is `MISSING_ROOT`. `r` must be a third branch.
- `SUBSTITUTE name option=value` is spec Part 14's third intervention: it replaces one declared parameter of a named hits result's question (`SEARCH`, `NEAREST`, `EXPLORE`, `RERANK`) and keeps the evaluation cohort matched. Both the original and the substituted question run now, on the result's branch at one head, so they differ only in that parameter. The option is checked against the original statement's own options: an unknown one is `UNKNOWN_OPTION` and a value out of its domain is refused there. A result whose branch was discarded is `UNDEFINED_NAME`. Nothing is written and no result is named. The `substitution` result gives:
  - `parameter`: `name`, and `from` and `to` as effective values (a default counts), with `SAME_VALUE` warned when they are equal;
  - `original` and `substituted`: both statements, normalized;
  - `head` and `same_head`: whether the branch is still where it was when the result was named;
  - `dependencies`: the trail lines of one run that the other lacks (`removed` from the original, `added` by the substitution), naming what the parameter changed, such as a channel or a search beam (lines about a single row are left out: the rows are compared on their own);
  - `left` and `right`: each run's status and ranked rows;
  - `entered`, `dropped`, `moved` (with both ranks) and `kept`.

  A warning both runs raise is said once; one raised by one run alone is prefixed `original:` or `substituted:`. Like masking and recomputing, a substitution reveals a computational dependency, not a cause in the world.
- **Restriction maps.** Each end of a relation is scaled by its unit's exact factor into the canonical unit of its dimension: s for time, m for length, kg for mass, B for data. As in the spec's worked comparison, 3,000 ms against 3 s leaves a residual of 0, and 5 s against 3,000 ms leaves 2.
- **Supported units.** ns, us, µs, ms, s, sec, min, h, d; mm, cm, m, km; mg, g, kg, t; B, kB, KB, MB, GB, TB, KiB, MiB, GiB, TiB. Symbols are case-sensitive.
- **Threshold.** The default is 0, plus a relative tolerance of 1e-12, so exact conversions agree.
- **Exclusions.** A relation whose ends hold quantities of different dimensions is incomparable and excluded, with an INCOMPARABLE_UNITS warning. A relation whose end has no readable quantity is excluded too.
- **The `quantity` object.** It reports the field, its dimension (or `mixed`), the canonical unit, the rows holding a quantity, the rows holding the field unreadably, and the compared and incomparable relations.
- **H¹.** With nonzero scalar maps that telescope around every cycle, dim H¹ is edges − nodes + components on the compared relations.

Modality is not read: a value written as *usually* 3 s needs a policy before it can be compared.

Every CONSISTENCY result names its `base_space` (a graph: passages as vertices, relations as edges, no faces) and the `normalization` the stalks were compared under (STR-03).

In `mode=metadata`, `metadata_fields` adds one row per compared field (spec Part 13, "Metadata caveat"):

- `rows` and `coverage`: the visible rows holding the field, and their share.
- `relations`: the relations whose two ends both hold the field.
- `cardinality`: the number of distinct values.
- `dimension`: the field's structural H¹ dimension.
- `parity_classes`: the components carrying an odd cycle of disagreements.
- `witness`: the first relation, in forest order, that closes such a cycle.
- `binary_encoding_mismatch`: set when such a cycle runs through a field with three or more values. The disagreement bit is then a binary encoding of a categorical field: the cycle shows that the field varies, not that it contradicts itself. A BINARY_ENCODING_MISMATCH warning says so.

An excluded passage holds no metadata.

CONSISTENCY evaluates every relation once, whichever way it points (spec Part 13: swapping orientation flips the residual's sign but keeps its energy).

- The relation's weight is the larger of its two directions; a negative or non-finite weight counts as 0.
- `evaluated_relations` counts the relations evaluated. `excluded_relations` counts those left out because an end has no stalk.
- `node_scores` ranks the passages by the weighted RMS residual, √(Σ w‖r‖² / Σ w) over their evaluated relations, and lists the ten highest. Each entry also carries the legacy unweighted mean as `mean_norm`, with the number of `relations` and their total `weight`.
- A passage with no valid weight has no score and is counted as `unscored`.

  Each entry names its `side`. An operation gives its `op` (`apply` or `exclude`), `digest` and `target` (the proposal set applied, or the excluded kind and target as written). `a`'s entries come first, each side's in view order. With no changes there is no delta. `measures="ranks" reference=s` replays the statement that produced the hits result `s` (SEARCH, NEAREST or EXPLORE, with its options) on both branches and joins the two lists by passage identity: each row has `left_rank` and `right_rank` (null where the passage is missing on that side) and both scores, left-ranked rows first; `both`, `moved`, `left_only` and `right_only` count them. A replay that is `DEGRADED` or `PARTIAL` makes the comparison conditional, and its warnings are repeated with the branch name. `measures="communities"` runs Louvain on each branch with the `COMMUNITY` defaults (seed 42) and compares the partitions without their numeric labels: communities are paired one to one by shared members (then Jaccard), each named by its anchor — its first passage in key order — and unpaired ones are listed with a null partner. Per side it reports `count`, `covered` (unmasked passages), `disconnected` (communities whose members are not linked among themselves on that branch) and `modularity`; across sides `shared` passages, `moved` (shared passages outside their community's pair) and the `adjusted_rand` index over the shared passages (null below two). `measures="topology"` replays the homology statement of `reference` (or plain `HOMOLOGY` without one) on both branches over the rows both can use — the same space, the same seeded sample — so a difference is the branches' and not the sampling's; `left_eligible`, `right_eligible` and `shared` say how the domain was narrowed. Per dimension it reports the bar counts, the unbounded ones, and the exact bottleneck distance between the two diagrams (unbounded bars match among themselves; different counts are infinitely far, `null`). When either barcode stopped short, bars are compared through the smaller completed radius (`common_radius`) and the comparison is conditional. A graph edit never changes a `vectors` barcode; use `space=graph_distance` or `flag` to see one.
- `PACKET` builds an evidence packet for a host (spec "Evidence packet", S4): the passages a model should see for one question, never above a hard token cap. The cap is `budget - reserve`: the host reserves what its instructions, retained context, output and overhead need (the spec's worked budget, `budget=8192 reserve=5632`, leaves 2,560). Each facet (`facets="salt water freeze|ice brine"`; without it, the question) and the question are ranked in `mode` over the passages the active branch can see, the top 20 (or `depth` if larger) each; a passage *supports* a facet when it ranks within `depth` for it. Recipe `aprn.pack/1` then chooses: a passage whose text equals an earlier candidate's is a mirror and left out; a greedy cover takes, while it fits, the passage that supports the most uncovered facets (ties: fewer tokens, then relevance); with `against`, the best-ranked passage for the contrary claim that fits is reserved as counterevidence; then context is added by utility per token — relevance (1/rank) plus 0.5 per facet it supports from a source family not yet supporting it, less 0.5 for a family already in, the fraction of its span already in, and 0.5 when stale — while anything positive fits. A passage wholly inside a chosen passage's span adds no text: it is left out, or replaced if chosen first, and the container takes its facets and reasons. The result lists `items` (`passage_id`, `role` support, counter or context, the facets it covers, `tokens`, `family`, citation status, `source_check`, `stale`, locators, `reasons` and the whole `excerpt`: quotes are never cut), the serialized `segment` the host inserts (per item the key, `(stale)` when stale, a newline, the excerpt and a blank line), `missing` facets (`no_candidate`, warning `NO_EVIDENCE`; `over_budget`, warning `OVER_BUDGET`), `counter` (whether the contrary claim is represented, else why: `CONFLICT_UNREPRESENTED`), every candidate left out in `omissions` with its reason (mirror, contained, over_budget, redundant), `stale` passages, `larger_budget` (when mandatory evidence did not fit: an estimate of the evidence tokens that would hold the cover and the counterexample; the status is then `PARTIAL`), the request's `fingerprint` and a `replay` id over the corpus, the branch, its head and the recipe. `tokenizer=bytes` counts UTF-8 bytes, a bound for byte-level tokenizers; `estimate` counts ceil(bytes / 3) and sets `recheck`, so the host recounts with its model's tokenizer. Both count a segment at most as the sum of its blocks, so `used` never exceeds the cap. `tokenizers="estimate,bytes"` adds `costs` (spec Part 18, routing: "packet differences and token costs for each requested tokenizer"; null without it). Each listed tokenizer recounts the same candidate blocks and chooses again under the same cap, and its entry gives:
  - `segment_tokens` and `used`: that packet's segment and the sum of its blocks;
  - `status` (`PARTIAL` with `larger_budget` when its mandatory evidence does not fit) and its `missing` facets;
  - `items`, with the passages `entered` and `dropped` relative to the primary packet;
  - `primary_tokens` and `primary_fits`: what the primary packet's segment counts under that tokenizer, and whether it is still within the cap.

  The host decides whether to switch models; the primary packet is unchanged. `sources=check` reads each cited source file back once: a changed or missing file marks its passages stale (warning `STALE_SOURCE`). `candidates="passage:…,passage:…"` fixes the pool, for example to the rows an earlier `EXPLORE` returned (arm G of the retrieval ablations packs exactly what arm E retrieved): only its members are ranked, each scored directly rather than through a global window, a member masked on the branch is dropped, and an unknown key is `UNKNOWN_NODE`. A passage masked on the branch, by `EXCLUDE PASSAGE` or `EXCLUDE FAMILY`, is never a candidate, so a host that scopes a branch before asking cannot get a forgotten source back.
- `PACKET ... previous=t1` keeps a stable context across turns (spec Part 18). The selection is the same as without it; only the order changes.
  - The blocks that `t1`, an earlier named packet, already carried byte for byte lead, in `t1`'s order. Newly selected or changed blocks follow.
  - `turn` lists the passages `kept`, `changed`, `added` and `removed`.
  - `prefix_tokens` and `suffix_tokens` count the two parts. `prefix` is the digest of the prefix bytes and the tokenizer id.
  - `reusable_tokens` counts the blocks that this segment and `t1`'s share from their start. That is what a host cache can reuse.
  - Another tokenizer reuses nothing (`PREVIOUS_TOKENIZER`). Another branch is reused by bytes only (`PREVIOUS_SCOPE`).
- A host that logs exposures (spec Part 18, "Feedback with an exposure record"; `aprn cql --dialect 2 --log-exposure`, or the session option `exposure_log`) has every packet record what it showed before returning. The record goes to `<arena>.exposures.jsonl`:
  - each passage in order, with its position, its role and a selection probability of 1 (the recipe is deterministic);
  - the omitted candidates, as skipped alternatives;
  - the task, the query fingerprint, the branch and the replay id.

  The packet's `exposure` names the record. It is null when nothing is logged, and the warning `EXPOSURE_NOT_RECORDED` says why a requested log failed. Outcomes are recorded by the host with `aprn exposure` (see the CLI reference).
- `RERANK` is the smallest integration seam (spec INT-01): an upstream system supplies its own ranked list of passage keys, and Apeiron reranks it instead of searching. The `receipt` binds the request to what it ran on: its `id` digests the `upstream` revision, the ordered `candidates`, the corpus, the branch and its head (`snapshot`). Each candidate must resolve to a passage the branch can see whose citation is not stale. A candidate the scope does not hold is `missing` (a forgotten or masked passage among them). One whose citation is stale, or whose source file changed or is gone, is `stale`: each cited source file is read back once, unless `sources=skip`. On any drift the adapter is bypassed: `bypass` is true, `reason` says what drifted, the status is `DEGRADED` with warning `BYPASS`, and the rows are the upstream order unchanged, the first `k`, with no scores. Otherwise the upstream order is fused with the `mode` channels over the candidates by weighted reciprocal rank fusion (the upstream order weighted `weight`, each channel 1), and the first `k` are kept. Each row reports its `upstream_rank` and its rank in each channel. `expand=N` then enables graph expansion under its own budget: one hop over the branch graph's visible links from the kept rows, at most N passages that are not candidates. Each needs direct relevance in a channel. They are ranked among themselves and appended after the reranked rows with `origin` `expansion` and the link `witnesses` they were reached by. Nothing is recorded.
- `EXPLAIN` runs the read and wraps its result with the plan and the trail of decisions. The wrapper also carries two lists (spec PRD-01).
  - `quantities` names each number the result reports, with its unit and direction. Examples:
    - a route's `cost` is the sum of relation lengths, where a neighbour relation's length is the index metric's distance between its passages' vectors; lower is closer;
    - `mode=widest` reports the least affinity on the route instead; higher is wider;
    - a proposal's `score` ranks pairs and is not a probability;
    - homology radii give their metric space.
  - `limitations` lists what the result cannot vouch for:
    - a status other than OK;
    - masked rows on the branch;
    - relations or rankings that come from the approximate index;
    - uncalibrated proposal scores;
    - missing provenance: rows the result names that have no verified source passage (`row:` keys).

  The rest of the explanation's provenance is in the record already: the context's snapshot, projection and recipe, and the plan's branch, view, method and options. Its own options come before the read: `EXPLAIN budget=N [after="cursor:…"] query` (spec EXP-02).
  - Within `budget` bytes, the result is included as usual.
  - Over it, `result` is null and `chunk` carries part of it. The chunk gives the result's kind, total `bytes`, `digest`, `budget`, `index` and `count`, its byte range (`begin`, `end`), its `text` (a byte range of the complete result text, cut only between UTF-8 characters), and `next`, the cursor of the following chunk (null on the last).
  - A warning `CHUNKED: …` says so. The plan, the trail and the other warnings are never cut: every chunk carries all of them.
  - `after=` with the same budget and statement continues. Joining the chunks' texts gives the complete result, whose SHA-256 is the digest.
  - The cursor is bound to this explanation: the statement (without its cursor), the corpus, the branch and its head, the view, the result's digest and the budget. Reused on another head or branch, with another budget or statement, or after the result changed, it is `STALE` (exit 6) and nothing is returned in its place.
  - `budget` is 64 to 10,000,000. `after` needs `budget`.
- `SAVE name AS "file"` writes the named result's envelope, or a branch's experiment, to a new file (`O_EXCL`, fsync) and reports its `sha256:` digest and size.
- `RESTORE name FROM "file"` reopens a saved experiment as the new branch `name`, in this session or in any other client (the terminal, Python, Rust, C): the record names the baseline it was saved on, and when this session pins that same baseline the operations are rebuilt from the record, each one's digest and the branch head are recomputed and must equal the recorded ones (`RECORD_MISMATCH` otherwise). The `restored` result gives the record's `sha256:` digest, the head, the number of operations, and the source witnesses: every row an operation touched, ascending, with its lineage passage key and its roles (`linked` by an applied link, `witness` on a link's witness path, `masked`, `unlinked` by a hidden relation, `recomputed`). Two clients that restore the same file report the same head and the same witnesses. A record saved on another baseline is `REPLAY_UNAVAILABLE`, and the message names what differs (arena, projection, generation, lineage, profile); a record written before the replay fields (`aprn/experiment-replay/1`) is also `REPLAY_UNAVAILABLE`. Neither is re-executed; both remain readable. The restored branch is an ordinary branch: `USE` it, compare it, `UNDO` its operations, save it again (the same head). Restoring does not change the active branch.

A list longer than `query.max_rows` is cut to that many: the record is `PARTIAL` with the warning `ROWS_CUT: N of M`. Exit status of a run: the first error's class (2 syntax, validation or an unknown node; 3 a file, such as `IO` or `NOT_FOUND`; 4 a capability; 5 a limit; 6 a conflict with state, such as `NOTHING_TO_UNDO`, `NAME_IN_USE`, `STALE`, `REPLAY_UNAVAILABLE` or `RECORD_MISMATCH`; 7 numerical; 130 interrupted), else 5 when a result is `PARTIAL` unless `--allow-partial` accepts it, else 8 when a result is `DEGRADED` unless `--allow-degraded` accepts it, else 0.

## Natural-language questions

`aprn ask PATH "QUESTION"` — and, in an arena-backed `aprn shell`, any line that fails CQL parsing — routes through the Python NL agent. It prompts a translation model with this grammar, the arena's schema context and worked examples, executes the returned statement through the C ABI, and feeds the executor's exact error text back to the model when a statement is rejected, for up to `--max-rounds` attempts (default 3) before failing honestly. The backend runs without text or metadata callbacks, so generated statements leaning on `SEARCH` or `metadata[...]` predicates are rejected in that path; the validator loop then steers the model back toward the working grammar. See [`ask` in the CLI reference](reference/cli.md#ask) and the [agent README](../bindings/python/apeiron/README.md).

## Grammar (EBNF)

Keywords are case-insensitive. Use lowercase field, function and argument names. Quote strings with single or double quotes. Use integer node IDs and positive integer counts except where zero explicitly means automatic. Numbers can have a leading minus. Arithmetic expressions are unsupported.

```ebnf
statement     = select | predict | pathfind | nearest | mapper | search
              | homology | consistency | community | "STATS"
              | "HELP" | "DESCRIBE"
              | match | export | load | link | unlink | delete
              | insert | update
              | snapshot_export | subgraph | layout_cmd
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
explain_link  = "EXPLAIN" "LINK" integer integer {named_arg}
pathfind      = "PATHFIND" integer "TO" integer {named_arg}
nearest       = "NEAREST" integer {named_arg}
mapper        = "MAPPER" {named_arg}
search        = "SEARCH" string {named_arg}
              ["FILTER" "IN" "community" "[" integer "]"]
homology      = "HOMOLOGY" {named_arg}
consistency   = "CONSISTENCY" {named_arg}
community     = "COMMUNITY" {named_arg}
match        = "MATCH" "(" identifier ")" edge "(" identifier ")"
              ["WHERE" condition] ["LIMIT" integer]
edge         = ("->" | "-") "[" identifier [":" identifier] "]" ("->" | "-")
export      = "EXPORT" select "INTO" string ["FORMAT" ("csv" | "json")]
snapshot_export = "EXPORT" "SNAPSHOT" ["INTO" string] {named_arg}
subgraph    = "SUBGRAPH" integer {named_arg}
layout_cmd  = "LAYOUT" {named_arg}
load        = "LOAD" string ["AS" identifier] ["MAPPING" string] ["DIM" integer]
ref         = integer ["@" integer]
link        = "LINK" ref ref ["WEIGHT" float] ["TYPE" identifier]
unlink      = "UNLINK" ( ref ref [ "TYPE" identifier | "ALL" ] | "ASSERTION" integer )
delete      = "DELETE" ref
insert      = "INSERT" "NODE" string ["VECTOR" "[" float {"," float} "]"] ["METADATA" string]
update      = "UPDATE" ref "SET" ("METADATA" | "TAG" | "NOTE") string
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

Named options are checked against each command's list. An unknown name, a repeated option or a value of the wrong kind (`max=1.5`) is a parse error naming the accepted options; names are case-insensitive. Out-of-range values are refused when the statement runs, and `iterations=0` for `COMMUNITY` changes nothing.

Every result has a status: `ok`, `degraded` (reserved; no statement returns it today) or `partial` (truncated or refused HOMOLOGY, a PREDICT that hit its work cap, a row list cut at `query.max_rows`) on success. On failure the status is one of the following:

- `invalid_input`: the statement or its arguments.
- `unavailable`: the context lacks a graph, index, embedder or permission.
- `io`: an export target.
- `numerical`: a failed solve (PATHFIND `numerical_failure` or `route_disconnected`).
- `limit`: `query.deadline_ms`, a PATHFIND that reached its iteration cap (`not_converged`: reachability undecided), a statement over a size limit, or a `SUBGRAPH` or `LAYOUT` result over `query.max_rows` (below).
- `canceled`: stopped by the caller.

A failure also carries an error with the stage that refused it (`limits`, `parse`, `authorize` or `execute`) and the statement's number. For parse errors it adds the byte range `[begin, end)` of the offending text, its 1-based line and column (counted in characters), what was expected there and, for a near-miss option name, a hint:

```text
PREDICT treshold=0.5    →  invalid_input, bytes 8–20 "treshold=0.5",
                           expected "threshold, max or max_work",
                           hint "did you mean threshold?"
```

Size limits are checked before a statement is parsed or run, and nothing runs when one is exceeded. The status is `limit`, the stage is `limits`, and the byte range points at the excess. The [configuration](reference/configuration.md) keys and their CLI defaults (a library `ExecutorContext` without configuration uses the second value):

- statement text above `query.max_statement_bytes` (65,536; 1 MiB);
- more than `query.max_tokens` tokens (100,000);
- more rows asked for with `k=` or `LIMIT` than `query.max_rows` (10,000; 1,000,000) (`LIMIT 0` still means no limit);
- a `WHERE` condition nested deeper than `query.max_ast_depth` parentheses (64; at most 128).

Returned rows are limited too. A row list longer than `query.max_rows`, such as `SELECT * FROM nodes` on a large graph, comes back cut to that many with status `partial` and the total in the message. A `SUBGRAPH` or `LAYOUT` result over it is refused with status `limit` at stage `execute`, since cutting it would leave edges without their nodes. A setting of 0 turns a limit off.

Plan work is limited as well. Before a `SELECT`, `MATCH` or `LAYOUT` runs, its work is estimated from the graph: nodes or arcs scanned, and for `LAYOUT` the iterations times the repulsion pairs (n² exact, about n log n with `algorithm=bh`) plus the arcs. An estimate above `query.max_plan_work` (4,000,000,000 in both cases) is refused with status `limit` at stage `plan`, and nothing is computed. The hint suggests fewer iterations or `algorithm=bh`. Operators with their own work caps keep them: `PREDICT max_work=`, the `HOMOLOGY` budgets and `PATHFIND` iterations.

Embedders change the first three through `ExecutorContext::limits` (0 disables one). The depth bound is fixed: it protects the parser's stack.

`aprn cql --json`, Python's `QueryResult.status` and `.error`, and the C and Rust sessions' JSON all carry these fields. Branch on them; message text may change.

The words `count`, `avg`, `sum`, `min`, `max`, `group`, `by`, `limit`, `offset`, `contains`, `filter`, `in`, `describe`, `match`, `export`, `into`, `format`, `load`, `as`, `mapping`, `dim`, `link`, `unlink`, `delete`, `insert`, `node`, `vector`, `update`, `set`, `tag`, `note`, `type`, `weight`, `snapshot`, `subgraph`, `layout`, `depth`, `algorithm`, `iterations`, `theta` and `persistence` are reserved keywords. They still parse wherever a name is expected — field names, function names, MATCH variables and named-argument names — so `PREDICT max=100`, `SELECT * FROM edges WHERE type = "HNSW"` and `MATCH (type)-[e]->(m)` keep working; `metadata` deliberately stays a plain identifier and doubles as a field name. A legacy lone `*` or target word still parses as a one-item select list. Dotted names other than the `metadata.key` synonym parse but have no field resolver. The implementation is split across the [lexer](../src/query/Lexer.cpp), [parser](../src/query/Parser.cpp), [statement types](../include/apeiron/query/AST.hpp) and [executor](../src/query/Executor.cpp).
