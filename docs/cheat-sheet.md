# Apeiron cheat sheet

[Documentation](README.md) · [Print the A4 card](assets/reference-card.pdf) · [Open the SVG](assets/reference-card.svg) · [Full CQL syntax](CQL_USAGE.md)

## Start a session

From the repository root after [building](guides/build.md), run this block once.

```sh
aprn=./build/bin/aprn
work=$(mktemp -d)
arena="$work/notes.aprn"
cfg=docs/examples/fieldnotes.toml
embed="python3 docs/examples/terms.py"
"$aprn" ingest docs/examples/fieldnotes.jsonl -o "$arena" --config "$cfg" --embed-cmd "$embed"
"$aprn" info "$arena"
"$aprn" tui -f "$arena" --config "$cfg" --embed-cmd "$embed"
```

## In the command pane

| Task | Enter |
| --- | --- |
| Count links | `STATS` |
| Search passages | `SEARCH "ice ocean salt" k=3` |
| Rank neighbors | `NEAREST 0 k=5` |
| List current neighbors | `SELECT * FROM nodes WHERE connected_to(0)` |
| Find hubs | `SELECT * FROM nodes WHERE hub()` |
| Find strong links | `SELECT * FROM edges WHERE weight >= 0.8` |
| Trace a route | `PATHFIND 0 TO 7 iterations=400 eta=0.2` |
| Shortest route, step by step | `PATHFIND 0 TO 7 mode=shortest` |
| Several routes that differ | `PATHFIND 0 TO 7 mode=alternatives k=3` |
| Add proposals | `PREDICT threshold=0.2 max=3` |
| Score with a CH model, change nothing | `PREDICT method=ch3_l3_v1 max=10 apply=false` |
| Show why a pair scored | `EXPLAIN LINK 0 3 method=ch3_l3_v1` |
| Review them | `SELECT * FROM edges WHERE type = "Hallucinated"` |
| Record proposals for review (shell) | `aprn propose notes.aprn --max 5` |
| Decide on one (shell) | `aprn review notes.aprn pset:…/2 --to in_review`, then `--to accepted --reason TEXT --expect-rev 1` |
| Compute a partition | `COMMUNITY seed=7` |
| Inspect a group | `SELECT * FROM nodes WHERE community = 0` |
| Build overlapping groups | `MAPPER intervals=3 overlap=0.4 eps=0.45 min_pts=2` |
| Inspect Mapper output | `SELECT * FROM clusters` |
| Find loops | `HOMOLOGY max_dim=1 sample=100` |
| Check outliers | `CONSISTENCY threshold=1.0` |
| List commands or leave | `HELP` or `quit` |

From the initial Lens focus, press Tab twice, then lowercase `l` (ell) to enter the command pane. Arrow keys select a node. Press Enter to run a statement. Reopening discards graph changes. `SEARCH` uses text, `NEAREST` uses a graph node and `aprn query` uses binary vectors.

## Back in the shell

```sh
"$aprn" cql -f "$arena" --config "$cfg" 'STATS'
"$aprn" render "$arena" -w 160 -h 80 --no-color > "$work/map.txt"
ctest --test-dir build --output-on-failure
```

Use [CLI options](reference/cli.md) for command flags and [configuration](reference/configuration.md) for TOML. For precomputed vectors, follow the [binary walkthrough](guides/ingestion.md#binary-matrices).
