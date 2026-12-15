# How to interpret the algorithms

[Documentation](../README.md) · [Query reference](../CQL_USAGE.md) · [Field notes exercise](../../USAGE.md)

Apeiron combines vector distances, graph edge attributes and topology summaries. Before interpreting a number, identify its units, which direction is better, and which dataset or session produced it.

| Quantity | Meaning | Direction |
| --- | --- | --- |
| Index distance | Separation of two encoded passages under the index metric | Smaller ranks first |
| HNSW-derived graph weight | `1 / (1 + distance)` in the session graph | Larger means a stronger link |
| CH score | Evidence from common neighbors | Larger favors proposing a link |
| Conductivity | Strength of an adaptive tube in the path solver | Changes during a solve |
| Modularity | Within-group connection weight relative to a degree-based baseline | Larger is the Louvain objective on this graph |
| Persistence | Distance range over which a topological feature survives | Longer means survival across more scales |
| Node consistency score | Mean Euclidean difference from adjacent embeddings | Higher means more disagreement |

## Search and graph reconstruction

[HNSW](../../src/core/HNSWIndex.cpp) assigns levels randomly, with exponentially fewer nodes in upper layers. A search descends greedily through the upper layers and explores a beam at layer zero. A zero explicit beam uses the stored `ef_search`, then the search ensures the width is at least `k`. Insertion uses `ef_construction` and chooses neighbors under the index's stored selection policy. `diversified` (the default for new indexes) visits candidates by increasing distance to the new node. It admits a candidate only when each one already admitted is at least as far from the candidate as the new node is. When a neighbor's list is full, the same rule runs over the whole list plus the new link. `simple`, the policy of every older index, keeps the nearest candidates and replaces the farthest link on overflow. On clustered data the difference is large. In one measurement (4,000 vectors in 40 clusters, M = 8, ef_construction = 64), simple left 80 nodes reachable at layer zero and reached recall@10 of 0.51. Diversified reached 3,995 nodes and recall 0.98 at ef 10 and 1.00 at ef 64. Every comparison uses the order (distance, node ID), so ties and duplicates build the same graph each run. The farthest link is found among the real links, because inner-product distances can all be negative. Parameters are checked before a new index is created: M from 2 to 127 (layer zero stores 2M links in one byte), `ef_construction` at least M, and 1 to 32 layers. Check the [measured recall](../../benchmarks/BENCHMARKS.md) on your own data before choosing settings, or measure it directly with `aprn recall`. Results are ordered by distance, then by entity ID, and each entity appears once at its best distance. A search whose beam reaches the node count, whether requested or after widening against underfill, scores every eligible node instead. That covers what a walk can miss, such as high-norm vectors under `IP`, which is not a metric, and nodes isolated by deletions. `SearchStats` reports distance evaluations, the final beam and underfill.

The [metric dispatcher](../../include/apeiron/core/SimdVec.hpp) uses squared Euclidean distance for `Metric::L2`, one minus cosine similarity for `Cosine`, and negative dot product for `IP`. IP distances go negative, below −1 for vectors longer than unit length. So kNN edges never use them as lengths: under `IP` the edge length is the recomputed cosine distance of the two vectors, in [0, 2]. The other metrics use their distance clamped at 0. The affinity is 1/(1+length), which stays finite and positive. A near-zero vector norm yields cosine distance 1. The CLI uses cosine for new indexes. Standalone `distance_l2` returns ordinary Euclidean length. The kernels themselves are multiversioned: one binary carries a scalar baseline plus AVX2 and AVX-512 clones and dispatches, once per process, to the widest tier the host CPU supports.

Ingestion builds the graph and stores it in the arena; a session loads those stored edges on open. The construction below runs at ingestion, and on open only for an arena without stored edges. Each available vector asks the index for `graph_k` hits. This can include itself. The builder drops self and unmapped results, converts each remaining distance to a weight and stores that distance as the edge length. It adds both directions and merges duplicate endpoint pairs. A node may receive links from other nodes, so `graph_k` is neither a minimum nor a maximum degree.

In the [sample](../examples/fieldnotes.jsonl), notes 0 and 1 have equal vectors. Their distance is zero and their link weight is 1. Note 2 shares two terms with note 0. Its cosine similarity is `2 / √6`, giving a distance near 0.184 and a weight near 0.845.

## Prediction and reranking

[Link prediction](../../src/systems/LinkScores.cpp) scores candidate pairs on the graph's simple projection: parallel links count once, self-loops are ignored, predicted (`Hallucinated`) links are left out unless `support=all`, and each unordered non-adjacent pair is scored once. For a pair `u < v`, `P_h` is the set of simple paths from `u` to `v` with exactly `h` edges, and `C_h` is the union of their internal nodes. For an internal node `z`, `d_i(z)` counts its neighbors in `C_h` and `d_e(z)` its neighbors outside `C_h ∪ {u, v}`:

```text
common_neighbors     |C2|
resource_allocation  sum over z in C2 of 1 / d(z)
legacy_cn_v1         sum over z in C2 of 1 / (1 + max(0, d(z) - |C2|))
ch2_l2_v1            sum over z in C2 of (1 + d_i(z)) / (1 + d_e(z))
ch3_l2_v1            sum over z in C2 of 1 / (1 + d_e(z))
ch3_l3_v1            sum over paths (u,a,b,v) of 1 / sqrt((1 + d_e(a)) (1 + d_e(b)))
```

`C_3` collects the internal nodes of every path before any `d_e` is counted, so a node shared by several paths sees them all, and contributes once per path. Each ordered internal pair `(a, b)` counts once with the endpoints fixed. Sums run in double precision in canonical order: ascending `z`, or ascending `(a, b)`. `legacy_cn_v1` is rounded to single precision, as the original engine did. The spec's worked controls hold. On 0–1–2–3, (0, 2) scores 0.5 under legacy, 1 under CH3-L2 and 0 under CH3-L3, and (0, 3) scores 1 under CH3-L3, falling to 1/√2 once a leaf joins node 1. A diamond whose middle nodes are linked scores 2 under both CH3 forms; without that link, L3 drops to 0.

The scan groups candidates by their smaller endpoint. Global candidates come from a walk of the method's length out of each source. Blocks of 64 sources go to workers, each source keeps its own bounded top-k, and the merge runs in source order, so the proposal list (descending score, ascending endpoints) is the same for every worker count. A work limit (`max_work`) cuts the scan at a whole source and marks the result partial; a partial list is never inserted. A pair with more paths than `max_paths` is not scored from a truncated family, which would change `C_h` and every `d_e`; it is counted incomplete instead. Two bounds are reported before scoring: the wedge count Σ C(d, 2) and the L3 estimate Σ over edges (d_a − 1)(d_b − 1). Each proposal keeps its strongest witness paths, and `explain_link` rebuilds the full record — every path, every internal node's counts and external neighbors — optionally with nodes or links excluded. The test suite checks all six methods against a separate brute-force enumerator, and checks `legacy_cn_v1` against the original engine ([CannistraciHebb.cpp](../../src/systems/CannistraciHebb.cpp), which the TUI automata still use). Applying a complete list tags new links `Hallucinated`, with default weight 0.1, conductivity 0.5 and length `1 / (1 + score)`. The score itself is not the new edge weight.

**Why rerank?** Inserting a topical shortcut into the navigation index would change the search paths used for unrelated queries. [GraphReranker](../../include/apeiron/core/GraphReranker.hpp) instead changes the ordering of an already retrieved candidate set.

![Under the legacy setting, candidate C moves from third to first when a predicted link subtracts 0.15 from its sort key.](../assets/rerank.svg)

For positive weight `w` the executor requests `max(k, ef_search)` candidates in an indexed session. The session asks for one extra hit to remove self. The sort key is `distance − w × bonus`. An observed direct link (original, kNN, Physarum or manual) has bonus 0.5, and no link has bonus 0. A predicted link from `PREDICT` also has bonus 0 by default, because a hypothesis is not evidence for the answer it would promote. `query.graph_rerank_predicted_bonus = 1.0` restores the earlier behaviour for reproduction. The figure shows that legacy setting with `w=0.15`: candidate C's distance stays 0.290 while its sort key becomes 0.140. By default C keeps its place. Ties preserve incoming order. The final list takes at most k entries.

This applies to `NEAREST`. Text `SEARCH` and binary `query` use the index directly. A graph bonus cannot retrieve an item outside the candidate set.

**Proposals and the overlay budget.** A [proposal set](../../src/systems/Proposals.cpp) keeps one scan's output for review, and accepted proposals are a separate inferred overlay, never evidence. The overlay is bounded by the EVO-02 budget. Over a baseline with n nodes and m undirected evidence edges, at most B = min(B_abs, ⌊0.05 m⌋, C(n, 2) − m) links are shown (B_abs is 64 by default). A node of degree d takes at most min(4, ⌈0.1 d⌉). Candidates go greedily by score, then by relation key. Each refused one gets its reason: already in the baseline, already admitted, budget reached, or which node is at its cap. A baseline of 22 edges permits one link and a chain of 11 edges none. A leaf (degree 1) takes one, and a node needs degree above 30 to take four. The budget keeps a reviewed overlay from turning the graph into its own shortcut network, the saturation the legacy recursive mode reaches on a 12-node path.

### Evidence families

Support is counted by provenance root, never by row (spec Part 05, "Independence is conservative"). Two rows belong to one **family** when they come from the same source stream or when their passage texts are identical, and the relation is transitive. A source stream is one ingested document, a revision of one structured record, or the same file ingested twice. So chunks of one document form one family, and a copy of a passage under another source joins the original's family. A row has a family only when the lineage companion records it and the arena text still matches the recorded digest. Without lineage, or after its text changed, a row has unknown provenance and earns no credit. A family is named `fam:` and 16 hex digits after its earliest live row, so a copy ingested later never renames it. Identity is exact: a paraphrase, a translation or a shared upstream feed is not detected and still counts as independent. Treat a root count as a screening test, not as proof of independence.

A proposal's **independent roots** are the families of its internal witness rows, leaving out the endpoints' own families. On the field notes every note is its own record and source, so 2–10 has three roots, via 0, 1 and 9. A copied note joining a witness adds a path and raises the CH score, but the root count stays the same. That is why a rejection keyed on roots holds against copies (T03).

### Branches: overlay, mask and recompute

A branch is the pinned committed evidence plus resolved operations, replayed in order. Its head is a digest chained from the baseline's, so two equal views have equal heads. **Apply** takes a complete proposal set scored on the same baseline, or the accepted proposals of the store, and examines candidates in rank order until `max` are added. A candidate is skipped, with its reason, when an endpoint is not in the baseline or is masked, the pair is already applied or related by evidence, no witness path is whole in the view, the EVO-02 budget of the baseline is spent, or an endpoint is at its cap. Added links are `Hallucinated` relations of weight 1 and length 0.5. **Mask** hides an entity pair's relations (or one relation by key), a passage or a family. It also hides every overlay link whose witness paths are all broken, and names the missing root. **Recompute** (passage or family) also re-derives the k-NN relations of each row that lost one. It runs an exact search over the remaining rows with the session's `graph_k`, the row itself counting as one of k as at ingestion. Its cost, the affected rows times the index size, is declared first and refused above `max_work`. Unaffected rows keep their approximate neighbours, so a recompute isolates the excluded source rather than re-deriving the whole graph. **Compare** joins relations by logical key and reports the shortest route on each side with its overlay steps and the evidence families along it. A route that gets shorter by losing source coverage shows both changes.

## Pathfinding

A path answers a stated question ([Routes](../../src/systems/Routes.cpp), spec Part 11). `hops`, `shortest`, `widest` and `alternatives` are label-setting searches over the arcs as stored. The queue is ordered by (label, node id). A node's predecessor is the smallest-id one among the equally good ones that reach it before it settles, so a route does not depend on the order the edges were added. Excluded relation types fall through to the highest-precedence allowed relation on the same arc. Every eligible arc's length (or utility, or capacity) is validated before the search, and none is replaced.

`widest` runs in two phases. A max-min search finds the best bottleneck W, then a fewest-hops search runs over the arcs whose capacity is at least W. One pass that breaks width ties by hops is wrong: a node reached through a wider, longer prefix can hide a shorter route whose width drops to the same W later. Every path of width W uses only arcs of capacity ≥ W, so the second phase is exact.

`alternatives` is Yen's algorithm. Each new route deviates from the previous one at a spur node. The spur search bans the root's nodes and the next arcs of every known route sharing that root, then the pool's cheapest candidate is accepted. Costs come out as the exact k smallest over loopless routes, and equal-cost routes are chosen deterministically. A work bound over the whole request (settled nodes) distinguishes `no_path`, where the search finished, from `limit`, where the sink is undecided. Tests compare every mode with an oracle that enumerates all simple paths.

The default `flow` mode is the conductance field below.

[PhysarumSolver](../../src/systems/PhysarumSolver.cpp) solves a fixed-throughput flow problem on a private copy of the edge data; the graph itself is never modified. Parallel links collapse to the shortest one, links of length zero merge their endpoints, and lengths are scaled by their median. The source injects one unit of flow, the sink removes it, and each iteration solves the grounded Laplacian for pressures in double precision (Jacobi-preconditioned conjugate gradient), checks flow conservation, then updates every conductivity:

```text
G = D / L                         conductance of a link of length L
Q = G × (p_u − p_v)               flow, with Σ Q = +1 at the source and −1 at the sink
D_next = clip((1 − eta) × D + eta × |Q|, d_min, d_max)
```

The field has converged when the largest relative change in `D` stays below `change_tol` for three consecutive updates. The route is then extracted with Dijkstra over links that carry flow from source to sink, and verified against the original graph. A result always carries a status: `found`, `identical`, `no_path`, `not_converged` (the iteration cap was reached; nothing is extracted), `numerical_failure`, `invalid_input` or `route_disconnected`. When several routes have equal length the flow splits between them and the field settles slowly, so the cap may need raising. The path score is the smallest conductivity on the route. Each solve starts afresh; no conductivity carries over between queries and no edge tag changes.

## Communities and overlapping clusters

[Louvain](../../src/systems/Louvain.cpp) starts with singleton groups, visits nodes in seeded order and tests moves into nearby groups. It favors gains in weighted modularity, comparing observed internal weights to those expected from weighted degrees. It aggregates groups into supernodes and repeats. The iteration limit bounds both local passes and levels. Retain the seed and graph when comparing runs. Numeric community IDs have no inherent rank.

[Mapper](../../src/systems/Mapper.cpp) asks a different question. How does local connectivity change across a scalar measurement, called a **lens**?

![Three lens intervals share two nodes, giving a chain of three summary clusters.](../assets/mapper.svg)

1. Assign a value with `degree` (normalized degree), `density` (local neighbor connectivity), `eccentricity` (breadth-first distances) or `component` (normalized component ID). Eccentricity can require a traversal from every node.
2. Cover the range with overlapping intervals. Greater overlap allows more shared points. A constant lens yields one interval.
3. Run [DBSCAN](../../src/systems/DBSCAN.cpp) on each induced subset. A neighbor must have edge weight at least `eps`. The node itself counts toward `min_pts`. Noise points join no Reeb node (spec STR-02): an all-noise subset produces no node, so an absence of connection never appears as a group. `MapperResult::noise_points` lists the nodes labeled noise in some subset and `unassigned` those in no node at all; `MAPPER` reports both counts. `MapperConfig::group_noise` restores the former fallback, which kept an all-noise subset as one group, for comparison.
4. Build the summary graph. Each group becomes a Reeb node. Two groups connect when they share original members. Their edge weight counts those members.

Point-mode DBSCAN instead uses a maximum distance and can estimate a radius from a percentile of k-neighbor distances. This has the opposite threshold direction from the graph subset test. A saved cluster ID loses overlapping memberships. Use the full Mapper result for overlap analysis.

## Persistent homology

[PersistentHomology](../../src/systems/PersistentHomology.cpp) builds a filtration by increasing distance. Components begin separately and merge as edges arrive. Cycles can form and later close as triangles fill them. A barcode interval records the birth and death scales. In the report, `β₀` and `β₁` count infinite bars in dimensions zero and one under the computed filtration. A finite loop can appear even with `β₁ = 0`.

For the field notes, `HOMOLOGY sample=12` produced one remaining component, no surviving loops and four finite dimension-one intervals in the reference run. This says no loop survived the full computed range. It does not imply every intermediate graph was acyclic.

The executor measures Euclidean distances between the sampled vectors and refuses the query when a sampled node has no vector. Without vectors it builds a flag complex: an edge enters at its length, and a pair with no edge never enters. Distances must be finite or absent; NaN or negative values are refused. The computation is grade-complete. The default limits are 500,000 edges and 200,000 triangles. When the edge cap is reached, the whole grade at the cutoff is dropped and the report says `truncated`, with the radius through which the result is exact. Triangles are counted before any are built; if they exceed the cap, H₁ is refused (`h1_refused`), H₀ is still returned exactly, and the report suggests the largest threshold whose triangles fit. Ties are broken by vertex indices, so the barcode does not depend on input order. Sampling and the threshold still change which bars appear. Start small and vary one bound at a time.

## Sheaf consistency

[SheafConsistency](../../src/systems/SheafConsistency.cpp) uses the difference of endpoint embeddings on each undirected edge. Both endpoints must be in the active sample. Edge disagreement is the Euclidean norm of that difference. The node score averages incident disagreements without edge-weight scaling. A score strictly above the threshold flags a node. The global Frobenius statistic is the square root of the sum of squared edge disagreements.

A restriction map chooses what each stalk compares. The default identity map compares full embeddings, so H¹ has the closed form d·β₁: embedding dimension times the cycle rank of the underlying graph, summed per component. This dimension depends on the graph and the maps only. The data enter through the residual ‖δ₀F‖, which can be zero when the dimension is large. A `coordinates` restriction projects each endpoint onto chosen axes before comparing, optionally weighting axes; per-endpoint index lists allow a twisted map, such as source axis 0 against target axis 1, and a zero weight drops an axis. Projections keep the difference map on ±1 incidence rows, so H¹ stays combinatorial: touched node-axis pairs minus the connected components of the blown-up graph joining those pairs along edges. Zero-weight axes are absent from C¹. A repeated axis adds separate rows and can raise the dimension. An invalid projection is refused: an empty list, an index at or above the dimension, mismatched lengths or a non-finite weight. Only the C++ option `SheafConfig::strict = false` reproduces the old identity fallback.

`CONSISTENCY mode=metadata` compares no embeddings at all. Stalks become the comparable top-level fields of each node's JSON metadata blob, and each edge carries a Z₂ label per field: 1 when both endpoints hold the field with differing values, 0 when they agree. A field present at only one endpoint imposes no comparison. Around a cycle the labels add modulo 2. H¹ has dimension β₁ of each field's constraint graph, summed over fields. An odd cycle gives the field a nonzero parity class. Because the labels come from values stored on the nodes, that happens exactly when the field takes three or more values around the cycle: the values still glue, so the report calls it parity, never a contradiction. Nested objects and arrays are skipped and listed. Numbers compare numerically, text compares exactly, and a kind mismatch counts as disagreement. This binary view is conservative: it reports that documents disagree, never by how much. `fields=` narrows the compared set.

Edge work is chunked by input size alone and combined in a fixed order, so different `threads` values yield identical reports.

An unusual connection can be a useful bridge, a vocabulary artifact, a document boundary or a bad embedding. Read the source passages. This computation cannot verify a factual claim.

## Layout and display

[ForceLayout](../../src/ui/ForceLayout.cpp) uses Fruchterman-Reingold attraction, repulsion, center gravity and cooling. Exact repulsion is quadratic. A positive C++ `barnes_hut_theta` allows distant quadtree cells to act as a combined mass. Larger angles trade accuracy for speed. The default is 0. [ForceLayoutBH](../../include/apeiron/ui/ForceLayoutBH.hpp) is the viz-spec §2.5 drop-in: it wraps the same engine, its `theta` knob drives that engine's Barnes-Hut path, and the single quadtree implementation is the public `QuadTree` class. `pin()`/`unpin()` freeze dragged nodes (§4.1.5): a pinned body takes zero displacement while its neighbors re-relax around it. [BrailleCanvas](../../include/apeiron/ui/BrailleCanvas.hpp) packs two columns by four rows of dots per character. These coordinates are display state, independent of embedding axes and CQL lens values.
