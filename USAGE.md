# Apeiron user manual

[Documentation](docs/README.md) · [CLI flags](docs/reference/cli.md) · [CQL](docs/CQL_USAGE.md) · [Troubleshooting](docs/guides/operations.md#troubleshooting)

This walkthrough starts with a question. **How does a note about sea ice connect to one about a forest floor?** You will build a small searchable file, compare two ways to find neighbors and follow the intermediate passages. Allow a few minutes after the [build](docs/guides/build.md).

## 1. Prepare a workspace

Use a shell in the repository root. Keep it open throughout the walkthrough. Python 3 supplies a simple embedding function using only the standard library.

```sh
aprn=./build/bin/aprn
"$aprn" --version
work=$(mktemp -d)
arena="$work/notes.aprn"
cfg=docs/examples/fieldnotes.toml
embed="python3 docs/examples/terms.py"
printf 'Working directory %s\n' "$work"
```

The [sample corpus](docs/examples/fieldnotes.jsonl) contains 12 short observations. Each JSON line supplies one text field. The [embedder](docs/examples/terms.py) counts **ice, ocean, salt, river, soil, rain, forest, cloud** in that order and normalizes the row to length one. Try the first query by hand.

```sh
printf 'ice ocean salt' | python3 docs/examples/terms.py
```

The first three entries are about 0.577 each, followed by five zeros. Word order has no effect. The example rejects text that contains none of those eight words. This makes it easy to see what this representation misses, including synonyms.

## 2. Create the arena

```sh
"$aprn" ingest docs/examples/fieldnotes.jsonl -o "$arena" --config "$cfg" --embed-cmd "$embed"
"$aprn" info "$arena"
```

`ingest` can create its own arena. Use a fresh path for this run. [fieldnotes.toml](docs/examples/fieldnotes.toml) sets 16 MiB, 4,096 entity slots, an embedding width of 8 and a graph search width of 4.

![Read twelve records, embed each as eight numbers, index the rows and explore the links.](docs/assets/workflow.svg)

Check the counts before continuing.

| Observation | Expected here | Meaning |
| --- | ---: | --- |
| Documents read | 12 | The JSONL reader found every text field. |
| Chunks created | 12 | Every short note fits in a single chunk. |
| Entities stored | 12 | Each chunk received an arena ID. |
| HNSW nodes | 12 | All rows made it into the search index. |
| Embedding dim | 8 | The reader and writer agree on row width. |

`Components: 0` is possible on direct ingestion. Text and vectors live in the blob heap, and an index can exist before any typed column has been registered. A successful exit alone cannot tell you whether every row was indexed.

## 3. Find a passage

```sh
"$aprn" cql -f "$arena" --config "$cfg" --embed-cmd "$embed" 'SEARCH "ice ocean salt" k=3'
```

Look for “Ice on the ocean traps pockets of salt” and “Salt leaves the ice and sinks”. Both produce the same vector as the query. Either may come first. “Ocean spray carries salt” shares two terms.

**Use the same embedding command on both sides.** The arena records the number of dimensions. It cannot reconstruct a model or vocabulary for you. Omitting `--embed-cmd` here silently selects the built-in test provider.

## 4. Go from a node to a route

```sh
"$aprn" cql -f "$arena" --config "$cfg" STATS
"$aprn" cql -f "$arena" --config "$cfg" 'NEAREST 0 k=3'
"$aprn" cql -f "$arena" --config "$cfg" 'SELECT * FROM nodes WHERE connected_to(0)'
"$aprn" cql -f "$arena" --config "$cfg" 'PATHFIND 0 TO 7'
```

`NEAREST` uses a stored vector and can promote graph neighbors. `connected_to` lists existing links. `PATHFIND` grows a flow network between the two nodes and reports the route it settles on. Here is one measured run with 12 nodes and 22 undirected edges.

![Gold path from node 0 through 2 and 11 to 7 on the 22-edge sample graph.](docs/assets/fieldnotes.svg)

| Node | What connects it to the next note |
| --- | --- |
| 0 | Ice on the ocean also appears as melting ice at the start of a river. |
| 2 | Ocean spray carries the salt from the sea ice to the coast. |
| 11 | Salt builds up in dry soil, which shares a term with soil held by roots. |
| 7 | The forest floor is the destination. |

The output reads `[found]`, `Path (3 hops): 0 -> 2 -> 11 -> 7`, a route length of 1.367 and the number of field updates (275 here). The example configuration raises `physarum.iterations` to 400 because two routes of equal length split the flow on this graph and the field settles slowly. Under the default cap of 200 the same query stops with `[not_converged]` and names the iterations it used, so you can raise `iterations=` or `eta=`. A route that does not settle is never returned as if it had. `PATHFIND` reads the graph and never changes it. The route is a hypothesis about the data. Inspect the passages before drawing a conclusion. Search ties and randomized HNSW layers can change the exact graph, and with it the route.

## 5. Keep a conversation with the graph

```sh
"$aprn" tui -f "$arena" --config "$cfg" --embed-cmd "$embed"
```

From the initial Lens focus, press Tab twice to reach **Re-layout**, then press lowercase `l` (ell) to focus the command input. Submit each of these with Enter in the same dashboard.

```sql
COMMUNITY seed=7
SELECT * FROM nodes WHERE community = 0
MAPPER intervals=3 overlap=0.4 eps=0.45 min_pts=2
SELECT * FROM clusters
STATS
PREDICT threshold=0.2 max=3
STATS
```

The first pair computes a partition and reads one group. The second inspects overlapping clusters. Compare the two statistics reports to see whether predicted links were inserted. Type `quit` and press Enter.

```sh
"$aprn" cql -f "$arena" --config "$cfg" STATS
```

The original links return: each `aprn cql` process creates a new executor and loads the stored graph again. Without `--write`, CLI sessions map the file read-only, so predicted links and community labels change only in memory. Pass `--write` to `cql`, `shell` or `tui` to run the DML statements and let `COMMUNITY` and `MAPPER` save their labels; see [writable sessions](docs/CQL_USAGE.md#writable-sessions). A [writable C++ session](docs/reference/cpp.md#save-community-labels) can do the same from code.

## 6. Save a terminal view

```sh
"$aprn" render "$arena" -w 160 -h 80 --no-color > "$work/map.txt"
cat "$work/map.txt"
```

A Braille cell spans 2 × 4 dots, so this requests 80 columns by 20 rows. Use a monospaced font with Braille support. `render` ignores `--config`, but it draws the graph stored at ingestion (built here with `graph_k = 4`), so its map shows the same links as the other commands.

## 7. Open the graph visualizer

```sh
"$aprn" cql -f "$arena" --config "$cfg" 'EXPORT SNAPSHOT INTO "notes.aprn-snap"'
./build/bin/aprn-viz notes.aprn-snap
```

`aprn-viz` is `aprn`'s graphical companion — an SDL3 + Dear ImGui window over the same graph, with nodes colored by community and typed edges styled. Drag pans, the mouse wheel zooms on the cursor, a click selects a node and ESC quits. Run it without a file to see a deterministic 30-node demo graph; the two lines above show this walkthrough's notes instead. The binary needs a build configured with `-DAPEIRON_BUILD_VIZ=ON`. Every flag and the `[viz]` settings are in the [CLI reference](docs/reference/cli.md#aprn-viz).

The 8d window adds three panels and fit shortcuts, arriving with the 8d app wiring: an **Inspector** on the right — the selected node's details, a clickable neighbor table, and CQL actions like "Run Physarum from here"; a **Command Bar** along the bottom that runs CQL statements against the loaded snapshot; and **Lens Controls**, the layout knobs — repulsion, gravity, temperature and iteration sliders, the exact-FR/Barnes-Hut switch, with Re-layout and Reset buttons. `F` fits the whole graph again, `L` reruns the layout, and double-clicking a node frames it plus its two-hop neighborhood; `T` cycles the theme. The [panels section](docs/reference/cli.md#panels-and-fit-shortcuts) has the details.

The 9a wave adds the **Persistence** panel: **Compute from graph** runs persistent homology over the loaded graph on demand, a minimum-persistence slider hides the short-lived intervals, and a diagram/barcode toggle switches between the diagram and barcode views. Clicking a point or a bar highlights that feature's nodes and edges on the canvas — a bright yellow halo ring around each node and a thick yellow edge overlay, distinct from the selection border and the hover halo.

The 9b wave adds the **Mapper** skeleton panel and the `PATHFIND` flow overlay. The Mapper panel draws the snapshot's Reeb skeleton as draggable, color-graded boxes — interval index, member count and center value on each box, size scaled to the member count, plain ImGui rather than ImNodes — where clicking a box highlights its member nodes on the canvas, clicking an edge highlights the members the two clusters share, and a snapshot without a skeleton says so honestly. Running `PATHFIND` (from the command bar or the inspector's action) paints the canvas with the Viridis pressure field (warm = high pressure), conductivity-width rivers, animated flow particles and the bright, thick primary path; the overlay fades over about five seconds.

The 9c wave adds the live view. With `[ipc] enabled = true` in the config, a running engine listens on a Unix-domain socket (a named pipe on Windows). `aprn-viz --connect <path>` attaches to that socket: the visualizer receives a full snapshot once on connect, then only deltas as the graph changes, and either side can disconnect and reconnect cleanly. The connect snapshot also carries the engine's recent event history — a bounded window — so the replay timeline is populated from the moment of attach. If the engine's socket disappears, the visualizer keeps polling and re-attaches on its own once the engine listens again — an offline view comes back live without an app restart. Results of CQL statements that travel over IPC are text-only for now. The `[ipc]` settings are read by the engine only — `aprn tui -f <arena>` is the command that listens, and the visualizer takes the socket path from `--connect` alone:

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | The engine listens only when this is on |
| `socket_path` | `"/tmp/aprn-{pid}.sock"` (`"\\.\pipe\aprn-{pid}"` on Windows) | Socket path; `{pid}` expands to the engine's process id |
| `max_clients` | `4` | Visualizers the engine serves at once |
| `buffer_size_kb` | `1024` | Per-frame payload ceiling, in KiB |
| `heartbeat_interval_ms` | `5000` | Keep-alive cadence, in milliseconds |

The **Inspector** gains one feature from live data at the same time: a selected node that carries an embedding vector renders it as a Viridis heatmap strip — one colored cell per dimension, wrapped to the panel width, with the cell's raw value and the vector's min/max on hover. Nodes without a vector keep an honest "no embedding data" line.

The phase-10 wave adds replay, drill-down, multi-selection and export. The **Replay** transport (left column, under the persistence panel) time-lapses the events a connected engine recorded — play/pause, a speed selector and a scrub slider rebuild the graph as it was at any recorded instant, and the canvas hands back to the live state when the movie ends. During the time-lapse, links the replayed events insert fade in over 0.2 seconds at an opacity scaled by each link's CH score, so a strongly-endorsed proposal arrives bright while a barely-endorsed one appears only faintly. The **Drill-down** panel (under the replay transport) examines one node's sheaf consistency: the score with a CONSISTENT/FLAGGED badge, a live threshold slider, and every incident edge ranked worst-first — clicking a row highlights that edge on the canvas and flies the camera to its far endpoint. Shift+left-drag lassos a multi-selection (shown as the yellow highlight whenever no other panel pick is active), and the right-click menu gains **Drill down consistency**, **Extract subgraph (2-hop)** — the node's neighborhood in its own floating window with an independent camera — and **Run CH on selection** — Cannistraci-Hebb link proposals over the selected region, one click per proposal to fly to its source node. `E` opens the **Export** window — GraphML, GEXF, the native `.aprn-snap` format and PNG, all named after the arena path and written to the working directory — and `F10` saves a screenshot of the frame straight to PNG.

## Where to go next

- [Explore the dashboard](docs/guides/exploration.md) and compare a network before and after prediction.
- [Import vectors or connect a real model](docs/guides/ingestion.md) to use your own documents.
- [Open these same notes from C++, C, Python or Rust](docs/reference/bindings.md).
- Keep the source text and settings alongside any file you want to reproduce. The walkthrough's arena and rendering remain in the directory printed in step 1.
