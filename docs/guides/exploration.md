# Explore a graph in the terminal

[Documentation](../README.md) · [CQL reference](../CQL_USAGE.md) · [Algorithm guide](../design/algorithms.md)

Use the dashboard when the next question depends on the previous result. For a first look, run `./build/bin/aprn tui` on the demo graph. The exercises below use the [field notes](../../USAGE.md) and the variables from that walkthrough.

```sh
"$aprn" tui -f "$arena" --config "$cfg" --embed-cmd "$embed"
```

Check that the program reports 12 loaded nodes. If you see 30, check the path and index. The dashboard can fall back to its demo graph.

![Illustrated dashboard with layout sliders at left, a central map, an inspector and a command input.](../assets/dashboard.svg)

## Navigate the four panes

| Pane | Action | What to watch |
| --- | --- | --- |
| Lens | Adjust iterations and gravity, then use **Re-layout** | Layout changes the picture. Node IDs and vectors stay fixed. |
| Map | Use the arrow keys to change the selected node | The selection follows node order. Screen distance reflects a force layout. |
| Inspector | Read the selected node's label and passage | Compare degree, community, sheaf score and any predicted links. |
| Command | Focus the input, type CQL and press Enter | Keep this dashboard open for multi-step analysis. Use `quit` or `exit` to leave. |

**Keyboard shortcut from startup** — press Tab twice to reach **Re-layout**, then lowercase `l` (ell) to move right into the command input. Tab alone can cycle within the Lens controls. Arrow keys always navigate nodes. With a slider focused, use `h` and `l` to adjust it. Outside the input, `q` exits. The map draws gray ordinary edges, dim blue predicted links and amber Physarum-tagged links. Node color uses the community palette with red emphasis for high disagreement. The map receives a copy of the startup labels and the initial consistency scores. Use fresh CQL results to check later changes. Long replies can be clipped in the narrow history area. Use `aprn cql` for a full standalone report or the C++ example for a sequence.

## 1. Explain a result

```sql
SEARCH "river soil" k=4
SELECT * FROM nodes WHERE connected_to(11)
SELECT * FROM edges WHERE src = 11 OR dst = 11
NEAREST 11 k=4
```

The search starts from a two-term query. Node 11 also contains salt. Its stored vector has three nonzero coordinates, so it can retrieve different passages. Check **both endpoints** when filtering edges. Node 11 can be the larger endpoint in every match.

## 2. Test a predicted link

```sql
STATS
NEAREST 0 k=5
PREDICT threshold=0.2 max=3
SELECT * FROM nodes WHERE has_type(Hallucinated)
SELECT * FROM edges WHERE type = "Hallucinated"
NEAREST 0 k=5
STATS
```

On one run, the predictor suggested 0–11. The notes share a term, salt, and have common neighbors in the graph. An inserted edge can promote an existing search candidate. A change in rank requires a candidate close enough to benefit from the bonus. Compare with a fresh session using `query.graph_rerank_weight = 0.0`. Hold the corpus, graph width and prediction sequence fixed.

## 3. Compare two definitions of a group

Reopen the original arena for a clean comparison. Run these lines in the same command pane.

```sql
COMMUNITY seed=7
SELECT * FROM nodes WHERE community = 0
MAPPER intervals=3 overlap=0.4 eps=0.45 min_pts=2
SELECT * FROM clusters
```

Louvain assigns one label per node. Mapper can put one passage in several groups. In the example run, Louvain found three communities, while Mapper produced four summary nodes and no shared-member links. The illustration below shows how links arise when groups do share members.

![Three overlapping intervals and two shared points connecting three Mapper clusters.](../assets/mapper.svg)

Try `MAPPER lens=density intervals=4 overlap=0.6 eps=0.5 min_pts=2`. The lens changes the ordering, overlap changes shared membership, and a higher `eps` demands stronger links within each interval. Inspect the new result before another Mapper run replaces it.

## 4. Investigate a weak connection

```sql
CONSISTENCY threshold=1.0
HOMOLOGY max_dim=1 sample=12
PATHFIND 0 TO 7 iterations=40 decay=0.05
```

On the sample run, two nodes exceeded the consistency threshold. Inspect their passages and ask whether the vocabulary misses a synonym, merges unrelated senses or captures a genuine shift of topic. Homology describes components and loops across distances. The route describes a walk on the weighted graph. Neither output establishes factual agreement between the documents.

## Background prediction

`aprn tui -f FILE --automata` starts periodic scans using the [automata settings](../reference/configuration.md#analysis-and-display). With `auto_insert=true` the worker writes to the live graph. Its scan lock does not coordinate arbitrary UI reads or other writers. Keep this experimental mode separate from manual mutation, including `PREDICT` and `PATHFIND`. For reproducible analysis, omit `--automata` and submit one bounded prediction at a time.

## Export a view

Use `aprn render FILE -w 200 -h 96 --no-color` for a 100 × 24 character map. This opens a new session with default graph settings. To capture your current C++ session including inserted links, call `apeiron::ui::render_graph` on its existing graph before releasing the session.
