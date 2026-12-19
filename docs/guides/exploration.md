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
| Inspector | Read the selected node's label and passage; `e` opens the editor | Compare degree, community, sheaf score and any predicted links. |
| Command | Focus the input, type CQL and press Enter | Keep this dashboard open for multi-step analysis. `:repl` drops to the plain REPL; `quit`, `exit` or a bare `q` leave. |

**Keyboard shortcut from startup** — press Tab twice to reach **Re-layout**, then lowercase `l` (ell) to move right into the command input. Tab alone can cycle within the Lens controls. Arrow keys always navigate nodes. With a slider focused, use `h` and `l` to adjust it. Outside the input, `q` exits, `e` cycles an inspector editor for the selected node and `p` swaps the left pane between the lens controls and the vector-stats pane, which lists the per-dimension mean and spread of the node vectors. In the editor, `Enter` applies, `Backspace` deletes, `Esc` cancels and `Tab` moves a weight edit to the next edge. The map draws gray ordinary edges, dim blue predicted links and amber Physarum-tagged links. Node color uses the community palette with red emphasis for high disagreement. The map receives a copy of the startup labels and the initial consistency scores. Use fresh CQL results to check later changes. After a command, `:map` hands focus back to the dashboard keys. Long replies can be clipped in the narrow history area. Use `aprn cql` for a full standalone report or the C++ example for a sequence.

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

On the field notes the top three are 2–10 (score 2.0), 2–5 and 5–8, from 22 candidates; the text table names a witness for each (`via 9`). Ocean spray (2) and ice crystals in a cloud (10) are not adjacent but share three neighbors, each with few links outside the pair's neighborhood.

Other scores ask different questions, and `apply=false` compares them without changing the graph:

```sql
PREDICT method=ch3_l2_v1 max=3 apply=false
PREDICT method=ch3_l3_v1 max=3 apply=false
EXPLAIN LINK 2 10 method=ch3_l2_v1
```

`ch3_l2_v1` puts 2–5, 2–10 and 5–8 level at 1.5. `ch3_l3_v1` reads paths of length three and ranks 2–3 first (4.71 over five paths), then 2–10 (4.0). `EXPLAIN LINK` shows why 2–10 has 1.5 under CH3-L2: each of its three common neighbors 0, 1 and 9 has one external neighbor (3, 3 and 8), so each contributes 1/2. Add `exclude_nodes="9"` to see the score without that witness. The score reflects graph structure, not meaning: read both passages before keeping the link. An inserted edge does not change `NEAREST` ranks by default: predicted links earn no rerank bonus. To study the earlier feedback loop, set `query.graph_rerank_predicted_bonus = 1.0`. A candidate then has to be close enough to benefit. Compare with a fresh session using `query.graph_rerank_weight = 0.0`. Hold the corpus, graph width and prediction sequence fixed.

### Keep a reviewed proposal

`PREDICT` changes the session graph, and the change is gone when the session closes. To keep a reviewed result without turning it into a relation of the corpus, record the scan as a proposal set and decide on its members one by one:

```bash
aprn propose notes.aprn --max 5
aprn review notes.aprn pset:…/2 --to in_review
aprn review notes.aprn pset:…/2 --to accepted --expect-rev 1 \
    --reason "both describe water droplets in air"
aprn review notes.aprn pset:…/4 --to in_review
aprn review notes.aprn pset:…/4 --to rejected --reason "shared vocabulary, different processes"
aprn propose notes.aprn --max 5
```

The first set scores the committed field notes with `ch3_l2_v1`. It holds 2–5, 2–10 and 5–8 at 1.5, then 2–3 and 4–6 at 1.0, and every proposal lists its witness paths (2–10 has three: via 0, 1 and 9). Running `propose` again over the same notes prints `already recorded` and writes nothing. After the two decisions, the same request makes a new set: 2–5, 5–8 and 4–6, and two pairs held back, 2–10 as already accepted and 2–3 as already rejected on the same evidence. A held-back pair returns only with a new independent root, naming the earlier decision as `prior`. Each proposal prints `roots=`, the number of distinct source families among its witnesses other than the endpoints' own. 2–10 has three. A copy of note 9 linked to 2 and 10 would add a path and raise the score, but not a root, so it would stay held back.

Acceptance writes no relation, so `NEAREST`, `PATHFIND` and later predictions read the same graph as before. `aprn proposals notes.aprn --overlay` shows that the overlay budget of the 22-edge notes is ⌊0.05 × 22⌋ = 1 and admits 2–10. The decision depends on its witnesses. Delete passage 9 and 2–10 keeps its roots through 0 and 1. Delete 0 and 1 too, and `aprn delete` suspends the acceptance, recorded as actor `system` with the reason. `aprn proposals notes.aprn --show pset:…/2` prints the whole history.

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
PATHFIND 0 TO 7 iterations=400
```

On the sample run, two nodes exceeded the consistency threshold. Inspect their passages and ask whether the vocabulary misses a synonym, merges unrelated senses or captures a genuine shift of topic. Homology describes components and loops across distances. The route describes a walk on the weighted graph. Neither output establishes factual agreement between the documents.

The flow field and the other path questions agree on the field notes: `mode=shortest`, `mode=hops` and `mode=widest` all choose 0 → 2 → 4 → 7, with length 1.367 and bottleneck weight 0.628. The modes still answer different questions, and `mode=alternatives k=3` shows why to ask for more than one route:

```text
1. 0 -> 2 -> 4 -> 7            cost=1.36701  hops=3  overlap=1
2. 0 -> 1 -> 2 -> 4 -> 7       cost=1.36701  hops=4  overlap=0.4
3. 0 -> 1 -> 2 -> 4 -> 5 -> 6 -> 7  cost=1.62543  hops=6  overlap=0.125
```

The second route costs exactly as much as the first because notes 0 and 1 have identical vectors: their link has length 0. Two passages at zero distance are not necessarily the same document. Check their lineage before treating the step as free.

## Edit a node in place

Editing writes through to the arena, so start the dashboard with `--write`:

```sh
"$aprn" tui -f "$arena" --config "$cfg" --embed-cmd "$embed" --write
```

Press `e` on a selected node to cycle the editor through label, edge weight and community; a fourth press closes it. The label replaces the node's tags, the weight sets the visible relation's weight to the positive number you type and leaves any relation under it alone (zero, a negative number or an asymmetric edge pair is refused before anything changes; the log line has op `reweight`), and the community persists with a provenance line and shows up in `SELECT` at once. On a read-only session the editor pins "arena opened read-only; restart tui with a writable session" instead. Reopen the arena without `--write` to repeat the exercises above on clean data.

## Exchange graph files

From the command pane, `:export [path]` writes the session graph — CSV to `<arena>.export.csv` by default, JSON when the path ends in `.json`, and just the selected node plus its neighbors when a node is picked. `:import <path>` reads a file back through CQL `LOAD` and re-lays out the map; it needs the same `--write` session. Both need an arena session, so pass `-f <arena>`.

## Step out to the REPL

`:repl` leaves the dashboard for the plain shell on the same session, with statement history kept in `<arena>.history`. From there `:tui` or `:mode tui` reopens the dashboard in place, `:mode` reports which side you are on, and `quit` or EOF ends the session.

## Background prediction

`aprn tui -f FILE --automata` runs periodic scans using the [automata settings](../reference/configuration.md#analysis-and-display). While the dashboard is up, no worker thread runs: the redraw tick at `[tui].refresh_rate_ms` also fires the runner at `[automata].scan_interval_ms`, so scans and typed commands take turns on one thread. Fresh proposals flash on the map and fade over the next few ticks. By default a scan only proposes. A scan of an unchanged graph abstains: the last result stands, and the wait doubles, up to eight intervals, until the graph changes (spec Part 10). `auto_insert=true` is a compatibility setting, warned at start, under which a scan writes to the live graph. Keep this experimental mode separate from manual mutation, including `PREDICT` and `PATHFIND`. For reproducible analysis, omit `--automata` and submit one bounded prediction at a time.

## Export a view

Use `aprn render FILE -w 200 -h 96 --no-color` for a 100 × 24 character map. This opens a new session with default graph settings. To capture your current C++ session including inserted links, call `apeiron::ui::render_graph` on its existing graph before releasing the session.
