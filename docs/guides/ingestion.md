# Ingestion and embeddings

[Documentation](../README.md) · [CLI options](../reference/cli.md#ingest) · [Configuration](../reference/configuration.md) · [Storage](../design/storage.md)

Start with a representative sample. Save the original input, its order, the chunking settings, provider and model version. Compare the document, chunk, entity and index counts before promoting an arena.

![Documents become chunks, then vectors and indexed entities.](../assets/workflow.svg)

## Choose an input reader

The [reader](../../src/systems/Ingest.cpp) lowercases the filename extension. Each returned document is chunked independently.

| Input | What becomes a document | Watch for |
| --- | --- | --- |
| `.txt` or an unrecognized extension | Entire nonempty file | Binary data is unsuitable for the fallback reader. |
| `.csv` | Each nonempty `text` field, or the first column if absent | The first line is a header. Quote commas and double embedded quotes. Physical lines delimit rows. |
| `.tsv` | Routed to the same CSV parser | Convert tabs to CSV first. The parser splits on commas. |
| `.jsonl`, `.ndjson` | One record per line: its top-level `text` field (or the mapping's text column). Other top-level scalars become metadata and an `embedding` number array a precomputed vector. | A line that does not parse as a JSON object with that field falls back to the first quoted `"text"` string anywhere on the line, decoded with limited escapes. |
| `.json` | String values under `text`, `content`, `body`, `description`, `title` or `message` at any depth | `text` matches come first. One object can produce several documents. |
| `.md`, `.markdown` | Markdown stripped to text | Inspect extracted text when formatting or code carries meaning. |
| `.html`, `.htm` | Stripped page text | Prepare dynamic page content separately. |
| `.pdf` | Output of `pdftotext -layout` | Install Poppler utilities and check for a text layer. Scans may require separate OCR. |

For precomputed embeddings, line-oriented JSON with one short text per line is the easiest way to control row order. Extra fields become persisted metadata through a [column mapping](#structured-fields-and-schema-discovery); keep a side table for anything the mapping cannot express.

## Structured fields and schema discovery

`aprn analyze FILE -o mapping.toml` samples the first 1,000 rows, infers one type per column and classifies each column as primary key, text, embedding, categorical or metadata. Only a unique column of integers or UUIDs is a key, so a column of unique passages stays the text column. Feeding the emitted mapping back to ingestion carries pre-computed vectors and metadata alongside the text:

```sh
work=$(mktemp -d)
printf '%s\n' \
  '{"id":"d1","body":"ice on the ocean traps salt","embedding":[0.1,0.2,0.3,0.4],"lang":"en"}' \
  '{"id":"d2","body":"salt sinks from melting ice","embedding":[0.2,0.1,0.3,0.4],"lang":"en"}' \
  '{"id":"d3","body":"forest floor holds the soil","embedding":[0.0,0.0,0.1,0.9],"lang":"pt"}' \
  > "$work/docs.jsonl"
./build/bin/aprn analyze "$work/docs.jsonl" -o "$work/mapping.toml"
./build/bin/aprn ingest "$work/docs.jsonl" -o "$work/structured.aprn" \
  --mapping "$work/mapping.toml" --dim 4
```

The mapped embedding column flows through the same contiguous vector block as provider embeddings — HNSW and graph included — and mapped metadata persists as one compact JSON blob per document, readable through the `MetadataRef` component. Dimensions are validated against each other, against the provider, and against an existing output arena before anything is written; a conflict aborts and leaves the arena untouched. See [ingest options](../reference/cli.md#ingest) for the exact contract, the auto conventions without a mapping, and `--dry-run`.

## Tune chunking

The default target is 512 **bytes**, with 64 bytes of overlap. On intermediate chunks the splitter searches backward for whitespace above the 32-byte minimum. Without whitespace, for example in CJK text, it backs up to the nearest grapheme cluster boundary instead. Boundaries follow the Unicode extended grapheme cluster rules (UAX #29, tables from Unicode 14.0, checked against Unicode's own test suite). The Indic conjunct rule of Unicode 15.1 is included: a consonant, virama and consonant in Devanagari, Bengali, Gujarati, Oriya, Telugu or Malayalam stays together. So chunks never split a UTF-8 character, a base letter from its combining or spacing marks, a Hangul syllable written in jamo, an Indic conjunct, an emoji sequence joined with zero-width joiners or a flag. A run of flags may be cut between two flags. A single such cluster longer than the target is kept whole. When the overlap would consume the entire chunk, the next chunk starts where this one ends. Every byte of the input lands in some chunk: the minimum only steers the whitespace search, and no piece is dropped, however short.

Every chunk is an exact byte range of its source stream, which is what the [lineage companion](#trace-passages-to-their-sources) records. The boundary policy is versioned as `aprn/chunk/3` in each run record (3 since the UAX #29 boundaries). For sentence boundaries, pre-split into complete records, set the target larger than the longest record and use zero overlap. Verify with [Python text views](../reference/bindings.md#inspect-the-walkthrough-from-python).

```sh
work=$(mktemp -d)
./build/bin/aprn ingest docs/examples/fieldnotes.jsonl -o "$work/chunks.aprn" \
  --chunk-size 1024 --chunk-overlap 0 --config docs/examples/fieldnotes.toml
./build/bin/aprn info "$work/chunks.aprn"
```

This tests the reader with deterministic stub vectors. A stub checks mechanics. It cannot establish semantic relevance.

## Trace passages to their sources

Every ingest appends one run to a companion file beside the arena, `PATH.lineage.jsonl`. That includes `aprn ingest`, `LOAD`, `INSERT`, session ingest and the C pipeline. A run records:

- the chunker settings, the provider and the normalization policy, `aprn/norm/verbatim/1`. A passage's text is exactly its source bytes; nothing is rewritten.
- the k-NN width, when the run built the graph: `"graph":{"k":K,"self_policy":"window"}`. A merge run rebuilds the graph, keeping the old arcs and giving its new rows k-NN at its own width. The field sits beside the run and is not part of its key. `aprn graph info` reads it as the graph's `requested_k` and lists every run's width in `run_history`; runs recorded before the field existed give null ([cli](../reference/cli.md#graph)).
- each source stream: the file path and format, its SHA-256 and its length. For plain text the stream is the file itself. For CSV and JSONL it is one record's text, for Markdown, HTML and JSON the extracted text, and for PDF the `pdftotext` output. Offsets refer to that stream, never to the compressed file.
- each passage: its entity, the half-open byte range `[begin, end)` in its stream, the SHA-256 of its text, and a passage key. The key digests the stream digest, the range and the text digest under the tag `aprn/passage/1`. It depends on content alone, so it is the same whichever order or batch the sources arrived in.
- the representation profile (spec ING-04): the provider, the declared model (`--emodel`, `IngestConfig::embed_model`, `ArenaSession::Options::embed_model`), the dimension, the scalar format `f32`, the index metric and the normalization (`l2` for the stub, `as-produced` when the provider cannot tell), with a digest of them all as `id`. A declared model also joins the run key. An arena that already holds entities is extended only under a compatible profile, so vectors from two encoders of the same width never share an index. The check runs before anything is written. Runs recorded before profiles existed are compared by provider name.
- for a partial run (`aprn ingest --partial`, or `IngestConfig::partial`): `"partial": true` and a `rejected` count on the run line, then one `{"kind":"rejection"}` line per input row left out, with its source, row key (`line N`), stage and reason. A partial run's key covers the flag and the rejected rows. Without partial mode a rejected row fails the ingest and nothing is written.

```sh
./build/bin/aprn cite "$work/chunks.aprn" 0 3 --check-source
```

`aprn ingest` into an existing arena works on a staged copy: it copies the arena and its `.lineage.jsonl` and `.log` companions to a sibling `<arena>.staging.<pid>`, ingests there, checks that the copy opens with every live row counted and indexed and its edge store verified, and only then renames it over the original. A refused, failed or stopped (Ctrl-C) run removes the copy and leaves the original byte for byte as it was. The copy needs as much free disk space as the arena. The arena is renamed before its companions, so a crash between the renames can leave a ledger missing the last run (a later `--resume` ingests it again) but never one that records an unpublished run. Before any write the pipeline also checks that the run fits: free entity slots (`arena.entity_capacity`), blob space and index nodes (both from `arena.size_mb`). A run that does not fit is refused with nothing written, also through `LOAD` and `INSERT` in a session. An embedding failure or a full blob heap during the run rewinds the run's blobs, so the arena is unchanged then too. The index's upper-layer pool can still run out after the check, because node levels are random: the ingest then prints a warning naming how many passages were indexed. A later failure inside a session (`LOAD` or `INSERT`, as opposed to `aprn ingest`) is rolled back through the arena's [write journal](../design/storage.md#write-journal), and a session killed mid-write is rolled back by the next writable open. To continue a large ingest in parts, ingest into the same arena with `--resume` (spec ING-03): the ledger serves as the checkpoint. A single large run can also checkpoint itself: `--checkpoint-every N` publishes every N sources as a separate run (the later batches in place, under the [write journal](../design/storage.md#write-journal)), so an interruption loses at most one batch and `--resume` picks up after the last published one. A source is skipped when an earlier run with the same chunker settings and a compatible representation profile recorded its revision; the others are ingested as a new run. Only the arena's own ledger counts: the ledger is read once, under the writer lock, and checked against the digest the arena bound (below). A missing, copied, edited or stale ledger certifies nothing, so `--resume` refuses it and writes nothing; `--accept-unknown-lineage` then ingests every source as new (conformance review 6ae6cee, finding 3.1). The revision covers the text, the metadata in canonical form (key order does not matter; a missing key and a `null` one differ) and any vector supplied with it, so a row whose only change is `year` is ingested again. Each recorded occurrence vouches for one input occurrence, so two identical rows need two recorded ones. If the arena's last run used another chunker or profile, resume is refused rather than mixing the two. An input already fully recorded is a receipt: `aprn ingest` names the runs that hold it and writes nothing. Matching is by revision, not by name or position, so a renamed or reordered file is still recognized, and an edited one is ingested again as a new revision.

An arena is extended only under its recorded profile. An arena holding vectors (it records an embedding dimension) whose `.lineage.jsonl` is missing or records no run has an unknown profile, so `aprn ingest` refuses to extend it unless `--accept-unknown-lineage` is given; that run then records its profile for the next. Each recorded run also binds the companion to the arena: the superblock keeps the first 8 bytes of the ledger's SHA-256. A `.lineage.jsonl` that does not match — copied from another arena, edited by hand, or left behind by an older build's ingest — counts as unknown lineage the same way, and `aprn doctor` shows it as not matching. The same check decides the query encoder: when the arena bound a ledger that is now missing or does not match, the encoder of its vectors is unknown, so a text search without a named encoder (`--embed-cmd`, or a callback) is refused with `encoder_unavailable` instead of being ranked by the stub; a named encoder is used as given, and lexical search is unaffected. `aprn info` then shows the profile as unknown with the reason (conformance review 6ae6cee, finding 3.2). Keep the companion with the arena when copying or moving it.

`aprn cite` reports, per entity, `verified` when the arena text still matches the recorded digest. It reports `stale` when it does not, for example after the entity was deleted and its id reused, and `unknown` when no lineage exists. `--check-source` re-reads the source and reports `matches`, `changed` or `missing`: a whole file for plain text, Markdown, HTML and PDF, and the one record a row came from for CSV, JSONL and JSON (see [`cite`](../reference/cli.md#cite)). `--json` prints one object per entity. The exit status is 0 only when every citation is verified.

The companion is optional: without it the arena reads as before, and citations are `unknown`. Copy it with the arena. Arenas ingested before lineage existed have none; re-ingest their sources to obtain citations.

## Connect a text encoder

| Method | Use | Query counterpart |
| --- | --- | --- |
| Default stub | Pipeline tests | Same built-in stub |
| `--embed-cmd COMMAND` | Custom encoders and trained models | Repeat the command on `cql` or `tui` |
| `--embeddings MATRIX` | Existing vectors aligned to extracted chunks | Supply the original encoder for `SEARCH` or use `query` with a compatible matrix |
| `index` | Vectors without text | `query` or `NEAREST` |

Apeiron runs the command via a shell. Use a command you control. Set the dimension to the encoder's actual output width. Matching widths alone cannot make different models comparable.

### One process per chunk

Read a single line from standard input and write exactly `dim` whitespace-separated floats to standard output. Exit successfully. Apeiron replaces embedded line breaks with spaces. Keep diagnostics off stdout. To debug a failed invocation, test the command separately since this path suppresses stderr.

```sh
printf 'forest soil' | python3 docs/examples/terms.py
```

See the [complete example](../../USAGE.md) for how to use that eight-term encoder in both directions.

### Keep a model loaded

The command substring `--server` selects a persistent subprocess. This runnable offline test uses the bundled script's hash mode. It exercises the framing protocol without a trained model.

```sh
work=$(mktemp -d)
encoder="python3 scripts/embed.py --server --force-stub --dim 384"
./build/bin/aprn ingest docs/examples/fieldnotes.jsonl -o "$work/server.aprn" \
  --config docs/examples/fieldnotes.toml --dim 384 --embed-cmd "$encoder"
./build/bin/aprn cql -f "$work/server.aprn" --embed-cmd "$encoder" 'SEARCH "forest soil" k=2'
```

For a trained encoder, make `sentence-transformers` and the desired model available to the Python interpreter. For example, with `all-MiniLM-L6-v2` use `encoder="python3 scripts/embed.py --server --model all-MiniLM-L6-v2 --dim 384"` and repeat the pair of commands using a **new** output file. The model may download on first use. The script can fall back to hashing if import or model loading fails in server mode. Confirm the backend before evaluating quality. `--dim` sets the fallback width and does not project a trained model into a different space.

![The persistent provider receives a byte count and text, then returns a byte count and float32 vector.](../assets/protocol.svg)

Each request is a little-endian unsigned 32-bit length N followed by N bytes. Reply with a little-endian unsigned 32-bit length of `4 × dim` and that many bytes of little-endian float32 data. Flush the output on each reply. Read until EOF. The provider has one restart attempt after a failed exchange. A new CLI invocation starts its own process.

Implementations are available in [scripts/embed.py](../../scripts/embed.py) and the [Python callable adapter](../../bindings/python/apeiron_native/embed_server.py).

## Binary matrices

The matrix used by `index`, `query` and `--embeddings` has **no magic or per-row IDs**. On the supported little-endian path it consists of two unsigned 32-bit integers, `count` and `dim`, followed by row-major float32 data. The expected length is `8 + 4 × count × dim` bytes. Both counts must be positive.

Build an index over three vectors and query it with the first one. The example uses only the Python standard library.

```sh
work=$(mktemp -d)
python3 - "$work" <<'PY'
import pathlib, struct, sys
base = pathlib.Path(sys.argv[1])
rows = [(1., 0.), (0., 1.), (-1., 0.)]
for name, vectors in [("items", rows), ("query", rows[:1])]:
    with (base / (name + ".bin")).open("wb") as f:
        f.write(struct.pack("<II", len(vectors), 2))
        for row in vectors:
            f.write(struct.pack("<2f", *row))
PY
./build/bin/aprn init "$work/vectors.aprn" --config docs/examples/fieldnotes.toml
./build/bin/aprn index "$work/vectors.aprn" "$work/items.bin"
./build/bin/aprn info "$work/vectors.aprn"
./build/bin/aprn query "$work/vectors.aprn" "$work/query.bin" -k 3
```

Check for entity 0 at distance 0, entity 1 at 1 and entity 2 at 2. The CLI uses cosine distance, so opposite unit vectors are two units apart. These are arena **entity IDs**.

### Pair a matrix with text

Reuse the matrix from the previous block. These three lines represent the same three rows in order.

```sh
printf '%s\n' '{"text":"East"}' '{"text":"North"}' '{"text":"West"}' > "$work/directions.jsonl"
./build/bin/aprn ingest "$work/directions.jsonl" --embeddings "$work/items.bin" \
  -o "$work/paired.aprn" --config docs/examples/fieldnotes.toml
./build/bin/aprn query "$work/paired.aprn" "$work/query.bin" -k 3
```

The file provider consumes one row per **chunk** in sequence. It fails if it runs out and can leave extra rows unused. Check the count yourself. Avoid running `index` on top of an ingested file to replace embeddings. Rebuild from the documents plus the new matrix instead.

## Programmable pipelines

Chain the stages over one arena instead of driving each command by hand. [`aprn pipeline STEPS.toml`](../reference/cli.md#pipeline) runs the steps in file order; the same schema drives the Python layer, `apeiron.pipeline.Pipeline.from_toml`. A failing step stops the chain with exit status 1.

```sh
work=$(mktemp -d)
printf '%s\n' '{"text":"ice on the ocean traps salt"}' '{"text":"salt sinks from melting ice"}' > "$work/docs.jsonl"
cat > "$work/steps.toml" <<EOF
arena = "$work/notes.aprn"
graph_k = 6

[[step]]
action = "ingest"
input = "$work/docs.jsonl"
provider = "stub"
dim = 8
chunk_size = 64
emodel = "bge-small"

[[step]]
action = "index"
ef_search = 32

[[step]]
action = "edges"
k = 5

[[step]]
action = "analyze"
queries = ["STATS"]

[[step]]
action = "export"
path = "$work/notes.export.json"
format = "json"
EOF
./build/bin/aprn pipeline "$work/steps.toml"
```

Paths inside the steps file resolve against the working directory of the `aprn` process, which is why the example bakes `$work` in through the unquoted heredoc. See the [command reference](../reference/cli.md#pipeline) for every step key and the semantics notes.

The Python front adds the notebook hook the CLI lacks: grab the zero-copy vector block, project it yourself — UMAP, t-SNE, anything — store the 2-D result through `Pipeline.set_embed2d(coords)` (the registered `Embed2D` component column), and `export` — CLI and Python alike — then emits `x`/`y` columns alongside the node rows:

```python
from apeiron.pipeline import Pipeline

pipe = Pipeline.from_toml("notes.aprn", "steps.toml")
pipe.run()
coords = my_umap.fit_transform(pipe.vectors)   # zero-copy (N, dim) float32 view
pipe.set_embed2d(coords)
pipe.export("layout.json", format="json")
```

Re-ingest is safe everywhere — `aprn ingest`, the pipeline `ingest` step and `Pipeline.ingest()` alike merge into an arena that already holds an HNSW index: this run's chunks are appended, the canonical vector block is repacked, and the texts and graph are rebuilt around the earlier runs, so their vectors, texts and HNSW hits stay findable. The one refusal left is an arena whose earlier `DELETE` calls destroyed an entity below the highest live id, leaving the id range non-contiguous — the same arena a CQL `LOAD` refuses. Every route refuses it before writing anything, so the arena stays as it was; rebuild such an arena before ingesting into it again. Appending in batches gives the same survivors as one batch: ingesting 6 documents and then 6 more leaves the same ids, texts, vectors and exact-match hits as ingesting all 12 at once.
