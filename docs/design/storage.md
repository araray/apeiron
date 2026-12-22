# Arena file format

[Documentation](../README.md) · [Architecture](architecture.md) · [Capacity planning](../guides/operations.md#size-a-new-arena)

An `.aprn` arena is a memory-mapped binary file. Format **1** uses the native layouts in the public C++ headers. The offset descriptions below cover the little-endian build used by the examples. Use fixed-width types and byte offsets when writing a reader. Avoid process addresses and compiler-specific object layouts in persistent columns.

![Six regions from the superblock through the blob heap. The post-metadata allocation is roughly 50, 20 and 30 percent.](../assets/arena.svg)

## Superblock

The first 4,096 bytes contain an [aligned Superblock](../../include/apeiron/core/Superblock.hpp). Offsets in the first column are decimal bytes from the beginning of the file. All fields are unsigned 64-bit integers unless explicitly marked.

| Byte | Field | Meaning |
| ---: | --- | --- |
| 0 | `magic` (u32) | `APRN`, numeric value `0x4E525041` |
| 4 | `version` (u32) | Format version: 1 for a file whose edge store was never saved by this build; 2 when an older build saved symmetric records; 3 after any save by this build, which writes the [image offset and digest](#publication-of-the-edge-store) |
| 8 | `creation_timestamp` | Unix seconds |
| 16 | `entity_capacity` | Number of available slots |
| 24 | `entity_count` | Live entity count |
| 32 | `free_list_head` | Recycling hint, invalid entity sentinel when empty |
| 40, 48 | `bitmask_offset`, `bitmask_size` | Entity liveness |
| 56, 64 | `registry_offset`, `registry_size` | Component descriptors |
| 72, 80 | `dense_arrays_offset`, `dense_arrays_size` | Column storage |
| 88, 96, 104 | `graph_offset`, `graph_size`, `graph_used` | HNSW region and usage |
| 112, 120, 128 | `blob_heap_offset`, `blob_heap_size`, `blob_heap_used` | Append-only storage |
| 136, 140 | `embedding_dim`, `text_offset_count` (both u32) | Vector width and number of text records |
| 144 | `text_offset_table` | Table start relative to blob heap |
| 152 | `vector_base_offset` | Canonical entity-indexed base relative to blob heap |
| 160, 168 | `edge_store_offset`, `edge_store_capacity` | File-absolute [edge store](#edge-store) start and byte budget; zero on a legacy arena |
| 176, 184 | `edge_store_used`, `edge_count` | Edge-store bytes in use and record count |
| 192, 200, 208 | `sb_epoch`, `sb_checksum`, `backup_sb_offset` | [Copy-on-write](#copy-on-write-publication) epoch, checksum and backup page offset |
| 216, 220 | `edge_record_size`, `sb_flags` (both u32) | Edge record width (24 while a store exists, else 0); flags: bit 0 `kSbFlagEdgeStoreCommitted` (see [store states](#store-states)), other bits 0 |
| 224 | `lineage_digest` | First 8 bytes of the SHA-256 of the lineage companion as the last recorded run left it; 0 = never bound (see [ingestion](../guides/ingestion.md#trace-passages-to-their-sources)) |
| 232 | `arena_id` (16 bytes) | The arena's identity: 128 random bits drawn at creation. A file without one reads as unassigned, and the first writable session open assigns one. Copies of the file share it |
| 248, 256 | `edge_store_image`, `edge_store_digest` | Byte offset of the live records within the edge store (0 on older files), and the first 8 bytes of the SHA-256 of the record count and those records (0 on older files: no digest). See [publication of the edge store](#publication-of-the-edge-store) |
| 264–4095 | `reserved` | Remaining 3,832 bytes |

Region offsets are file-absolute. `text_offset_table` and `vector_base_offset` are blob-relative. On older arenas a zero width can trigger lookup in the HNSW header, a zero text count means no table, and vector base zero addresses the start of the blob. The extended fields at bytes 160–247 occupy previously reserved space. A zeroed extension is valid.

[Initialization and validation](../../src/core/Superblock.cpp) check format identity, ordering of regions and several usage bounds. Nonzero edge metadata is checked against the graph region. A nonzero backup offset must meet page-alignment and position checks. The extension fields are active in the current build: new arenas carve an [edge store](#edge-store) and maintain a [copy-on-write superblock](#copy-on-write-publication) with backup, epoch and checksum. A zeroed extension marks a legacy arena; it is migrated on its first writable open that builds a graph. Read-only opens never migrate. Opening also checks that every region lies inside the file, that the bitmask and the registry are large enough for the capacity and the table, and that the entity count does not exceed the capacity. Each registered component entry needs a terminated name, a nonzero element size, an element for every entity, and an array inside the dense region. An arena that fails a check is refused with a message naming the region or entry ([damaged files](#hnsw-storage) are tested in [test_arena_damage](../../tests/test_arena_damage.cpp)).

## Copy-on-write publication

The superblock is published copy-on-write. Each flush writes the data pages first, then a backup copy of the superblock at `backup_sb_offset` with `sb_epoch` bumped and an FNV-1a checksum stored in `sb_checksum`, and only then flips the primary in place. On open, a copy with a valid checksum wins; when both are valid, the higher epoch wins. A torn primary is restored from the backup, so a crash at any point leaves at least one openable superblock. `aprn resize` relocates the backup page to the new file tail through the same protocol.

## Write journal

`LOAD`, `INSERT`, the session route of `aprn ingest` and the relation operations (link, unlink, reweight, delete, source retraction) change the arena in place, so they run under a rollback journal ([WriteJournal](../../include/apeiron/core/WriteJournal.hpp); spec v1.1 ING-01, T16). Before the first write the session flushes the arena, then writes `<arena>.journal` and makes it durable (the file and its directory are synced). The journal holds the bytes a write can rewrite in place: the superblock, the entity bitmask and the component registry, the live slots of every component array, the HNSW header, its used node slots and its used upper-layer pool, the live image of the edge store and the backup superblock page. It also holds the lengths of the four append-only companions (`.lineage.jsonl`, `.log`, `.assertions.jsonl`, `.proposals.jsonl`). Everything else the write touches lies past a counter those bytes restore: blob-heap appends, new index slots, new pool blocks, a new edge-store image. The journal ends with a SHA-256 digest of its contents and an end marker.

The write commits when the arena has been flushed and the journal removed. A failure inside the write (the encoder fails, the entity capacity runs out midway, adopting the run fails) copies the saved bytes back into the mapping, clears component slots the run filled, rebuilds the free-id list and the registry counters, truncates the companions, and removes the journal. The error then says the arena was rolled back. A crash or a kill leaves the journal behind. The next writable open applies it before mapping the file, whatever boundary the write had reached, including after its last flush. A journal without its end marker was never complete, so its write had not started: it is discarded. A complete journal whose digest does not match is refused, and both files stay for a manual restore. Readers never see a write between its journal and its commit (conformance review 6ae6cee, finding 2.2): a read-only mapping shows in-place writes as they happen, so every read-only open takes a shared lock on `<arena>.readers` for as long as its mapping lives, and a journal takes it exclusively from before its first write until its commit or rollback. A reader is refused while a write is in progress, and a write is refused while a reader has the arena open (in another process or the same one); neither waits. A journal left by a writer that died is refused as well, until a writable open rolls it back. Staged writes (`aprn ingest` into an existing arena) publish a whole new file and need no exclusion. Where the sidecar can neither be opened nor created (a read-only directory, where no writer can work either), readers are admitted unlocked. `aprn doctor` reports the journal as `in_progress` or `unfinished`. `aprn ingest` into an existing arena takes the writer lock and applies a pending journal to the arena itself before it inspects, resumes or copies anything: a staged copy of a file with a pending journal carried the unacknowledged rows, and the next recovery then applied the old undo image to the newer published file, erasing an acknowledged ingest (conformance review 6ae6cee, finding 2.1). The ingest prints a note when it rolled a write back; `--dry-run` refuses such an arena instead, since it writes nothing. The journal needs about as much free disk space as the arena's metadata, its index and its edge store. Curation edits (`LINK`, `UNLINK`, `DELETE`, `UPDATE`, tags and notes) are not journalled.

## Region allocation

`init_superblock` starts after the superblock and aligns region starts to 64 bytes. The bitmask uses `ceil(capacity / 8)` bytes rounded up to a 64-byte cache line (`kCacheLineSize`); the on-disk `bitmask_size` field carries this rounded value, so readers must use the field rather than recomputing `ceil(capacity/8)` alone. The registry uses 256 × 64 bytes. The remaining space is split into dense arrays (50%), HNSW (20%) and blobs (remainder), with rounding. Read actual offsets from the header.

An alive bit for entity `e` is at byte `bitmask_offset + floor(e / 8)` with mask `1 << (e % 8)`. [EntityManager](../../src/core/EntityManager.cpp) uses a recycling stack and scans for unset bits. Reopening reconstructs available slots from the bitmask. A live count is not a maximum entity ID.

Each [ComponentMeta](../../include/apeiron/core/ComponentRegistry.hpp) record has a 32-byte terminated name, u32 size and alignment, u64 dense-relative offset and byte size, then u32 flags and reserved space. Flag bit 0 means registered. A column address is

```text
dense_arrays_offset + array_offset + entity_id × element_size
```

Registration reserves all slots. Re-registering the same name with identical size and alignment is idempotent. The registry cannot detect semantic changes that preserve those two numbers. Version custom column names when their meaning changes.

## HNSW storage

The [index layout](../../include/apeiron/core/HNSWIndex.hpp) begins at `graph_offset`.

1. A 256-byte header stores `HNSW` magic, capacities, node count, entry point, layer counts, degree budgets, search settings, dimension, metric, level multiplier and bytes used in the upper pool.
2. Fixed slots begin immediately afterward. Each has 16 bytes of metadata (u64 entity, u32 upper offset, u8 level, u8 neighbor count, padding) followed by `M0` u32 layer-zero neighbor IDs. `M0 = 2 × M`.
3. The upper pool follows the **full slot capacity**. Higher-level nodes store per-level counts rounded up to four bytes followed by up to `M` neighbor IDs per upper level.

A header is laid down only in a graph region that was never written (magic 0). Any other magic that is not `HNSW` is a damaged index and is refused: initializing over it would replace a populated index with an empty one, and a read-only open cannot write at all. On reopen, every header field that becomes a size, count or offset is checked against the region (`HNSWIndex::header_problem`), and the dimension must equal the arena's. Links inside the slots are checked where they are read: a count above `M0` or `M` is clamped, an id that names no node is dropped and an upper block outside the used pool is ignored, so damage degrades a search without leaving the node table. `link_problem()` reads the stored links as they are and still reports each of these. A write repairs the list it extends first.

Creation budgets 80% of the post-header region for slots and leaves the rest for the pool. For `M=16` each slot spans 144 bytes. `graph_used` counts the header, occupied slots and occupied upper bytes. It is not the byte offset of the upper pool. Do not truncate the file at the usage counter.

## Edge store

A nonzero `edge_store_offset` marks an active store, carved at the tail of the graph region with `edge_store_offset = graph_offset + graph_size - edge_store_capacity` and a capacity of `max(1 MiB, 25% of graph_size)` bytes. [EdgeStore](../../include/apeiron/core/EdgeStore.hpp) holds 24-byte records, starting `edge_store_image` bytes into the store: `src` and `dst` (u32 node IDs), `weight` and `conductivity` (float32), `length` (float32), `type` (u8: an `EdgeType` value in bits 0–6, bit 7 marking a symmetric record), and three reserved zero bytes. `aprn ingest` writes the built graph's edges before flushing, and a writable `ArenaSession::persist_edges()` does the same for an existing graph.

On open, a populated store is checked in full and then loaded directly into the heap `Graph`, so weights, conductivities, lengths and type tags round-trip exactly instead of being rebuilt from HNSW neighbors. Legacy arenas with a zeroed extension keep working. A read-only open derives their k-NN graph only when a statement or caller first needs it. The first writable open carves the store at the tail, writes the derived edges once, flushes and reports the migration on standard error. `aprn graph build` performs that commit on request; `aprn graph info` inspects the state without deriving anything. When the graph region has no room below the HNSW data, the arena stays legacy and keeps the rebuild path.

### Publication of the edge store

A save never writes over the records a reader can be shown (conformance review 6ae6cee, finding 2.4). `EdgeStore::save_graph` writes the new image beside the live one: at the start of the store when it fits before the live records, otherwise right after them. It syncs those bytes, and only then sets `edge_store_image`, `edge_store_used`, `edge_count` and `edge_store_digest`, which the next flush publishes with the superblock. A save interrupted anywhere before that leaves the previous image whole, so a reader sees one complete save or the other. When the store has no room for a second image, the save writes in place under a [write journal](#write-journal): the journal of the operation in progress when there is one (it saved the live image), or one the save begins itself. A crash then leaves the journal, and the next writable open rolls the store back.

The digest covers the record count and every live record. Each record of a mix of two saves passes the structural checks below, so only the digest can tell such a mix from either save; a store whose records do not match it is withheld like any store that fails verification. A file without a digest (0, written before it existed) is checked structurally only. Every save stamps `version` 3. Builds before the image offset read the records from the start of the store, and a save by them would keep this build's digest beside records it had changed, so they must refuse the file: they accept only versions 1 and 2. They do at the file layer, but the command-line tools of those builds then carry on: the conformance review saw them print `Unsupported arena version` on standard error and exit 0 with their built-in demonstration graph. Upgrade every consumer before a version 3 file reaches it ([operations](../guides/operations.md#rebuild-and-recovery)). A file whose image does not start at 0 under a lower version is inconsistent.

The relation operations (link, unlink, reweight, delete and source retraction) change the edge store and the assertion history (`.assertions.jsonl`) together, so each runs under one write journal, which covers both: a failure or a crash leaves neither changed.

### How the stored graph is derived

The stored graph keeps its history. A fresh ingest commits the k-NN choices of every row it read, searched over the index as it stood, with the run's `graph_k`. An append (`aprn ingest` into a populated arena, or a session's `ingest_documents`) keeps every committed relation and adds the new rows' choices only, with the run's own `graph_k`, which the run records in the lineage (`run_history` in [`graph info`](../reference/cli.md#graph)). The older rows gain no choices of their own. `LOAD` and `INSERT` add their rows' choices with the session's width. So one batch of twelve rows and six plus six can commit different pairs.

The canonical derivation does not depend on history: a named projection (`aprn graph build PATH --name NAME`) derives every live row's choices from the index as it is, and the two arenas above derive the same pairs from it. Compare graphs across ingest histories through a named projection, not the stored graphs.

### Store states

Every `EdgeStore::save_graph` sets bit 0 of `sb_flags` (`kSbFlagEdgeStoreCommitted`). With the bit set, a zero record count means the relations were committed empty. Files written before the bit existed keep their old meaning: their zero count stays ambiguous. Builds that predate the bit copy the superblock whole, so the bit survives their flushes. `EdgeStore::classify` and `ArenaSession::graph_source()` report the result:

| Store | `classify` | Session graph (`graph_source`) | Writes |
|---|---|---|---|
| No store carved | `Absent` | k-NN derived from HNSW on first use (`derived`) | The first writable open, or `aprn graph build`, migrates and commits it |
| Carved, zero records, bit clear | `Unsaved` | k-NN derived from HNSW on first use (`derived`) | Nothing is saved until an explicit write such as `aprn graph build` |
| Zero records, bit set | `CommittedEmpty` | The declared nodes with zero arcs (`committed-empty`) | Only an explicit operation adds an edge; the ingest merge derives edges for new rows only |
| One or more records, all valid | `Populated` | The stored records (`loaded`) | Declared changes only |
| A record or the digest fails, or the header is inconsistent | `Populated` or `Invalid` | Zero arcs (`withheld`), with the failing record and reason in `graph_source_detail()` and on standard error. Every statement but `HELP` and the field edits (`SET METADATA`, `TAG`, `NOTE`) is refused (`UNAVAILABLE`, exit 4 in dialect 2) instead of answering from zero relations; `aprn info`, `aprn graph info` and `aprn verify` still report | Link, unlink, delete, `INSERT`/`LOAD`, `persist_edges`, the ingest merge and `save_graph` refuse to overwrite the store. Notes, tags and metadata edits still work |

A record is valid when both endpoints are below the live node count, weight, length and conductivity are finite, the type is a known `EdgeType`, the reserved bytes are zero, and a symmetric record has `src < dst`. The header is consistent when the record size is 24, the store lies inside the graph region, and `edge_store_used` equals `edge_count × 24` within the capacity. `save_graph` cannot know the live count during a delete, so it bounds endpoints by `entity_capacity` only; the session and ingest-merge checks use the exact count.

Each record is one logical relation (spec v1.1 GRA-01: "a single logical symmetric relation and two traversal arcs"). When both arcs of a pair carry the same type, weight, length and conductivity, one record with `src < dst` and the symmetric bit set stands for both, and loading adds the two arcs. Any other relation, such as a one-sided link or a pair whose conductivities diverged under a flow solve, is a directed record for one arc. `edge_count` counts records; `aprn ingest` reports the arcs they stand for beside it. A built k-NN graph therefore takes about half the records it took before. A pair can hold several relations, one per type. On load the highest precedence is visible and the rest stay suppressed beside it. Within a pair, records are written in ascending precedence, so a reader built before suppressed relations existed, where the last record wins, still shows the relation this build shows. Older builds read a symmetric record as one directed arc and report half the edges (conformance review 7fea3c6, finding 04), so the encoding is version-gated (spec STO-04). Builds between the symmetric records and the image offset set the superblock `version` to 2 when a save wrote any symmetric record. Every build before the symmetric records accepts only version 1 and refuses a version-2 file outright instead of loading half of it. This build reads versions 1 to 3 and stamps 3 on every save ([publication](#publication-of-the-edge-store)). (Checked against 4c632ec: it refuses a version-2 file at open. Its CLI then falls back to the demo graph, the defect fixed in wave 51, so use a current build to inspect such files.) Files saved between the symmetric records and the gate (`aprn` 7fea3c6 to 0a11ae1) hold them under version 1: `aprn info` notes the count, and `aprn graph build FILE` resaves the store, which stamps version 3. A version-1 file also reads with older builds when its store has no symmetric records.

Curation commands also mutate this store: `EdgeType::Manual` (value 4) records manual links. A writable session keeps the committed relations separately from its working graph; link, unlink and delete apply their change to both and then rewrite the store in place from the committed relations alone, so predicted links and path conductivities never reach the file as a side effect. Notes, tags and metadata edits do not touch the store. Only an explicit `persist_edges()` call saves the whole working graph — deletions leave no tombstone rows behind, they are only recorded in the [provenance log](../guides/operations.md#curation-and-the-provenance-log).

### Projection sidecar

A read-only session that derives its k-NN graph (`Absent` or `Unsaved` above) keeps the result in a disposable sidecar, `<arena>.projection` ([ProjectionCache](../../include/apeiron/core/ProjectionCache.hpp); spec v1.1 "Fast opening without a second source of truth"). The next read-only open loads it instead of searching every row again: on a 57k-row, 512 MiB legacy arena with `graph_k = 10`, a first open derives the graph in about 30 s, and a later open loads it in 0.6 s. Most of that is the SHA-256 of the file. On x86-64 CPUs with the SHA extensions, the hash uses them (about 1 GB/s, chosen at run time). The portable code hashes at about 250 MB/s, and a load takes 2.4 to 3 s. The sidecar is never authoritative. A missing, stale or invalid sidecar is a miss, and the graph is derived exactly as without one. A loaded graph equals the derived one, including each row's neighbour order.

**Key.** The sidecar stores the framed digest (`aprn/projection-key/1`) of:

- the sealed file digest, a SHA-256 of every byte of the arena file. A legacy arena is mutable, so its identity is proven by content and never by size or modification time. Any write makes the sidecar stale;
- the recipe (`hnsw-knn/1`);
- the scope (the live rows in order);
- the representation profile id from the run ledger, or null;
- the ANN parameters as searched (node count, entry point, top layer, dimension, metric, neighbour selection, `ef_search`);
- the neighbour width `graph_k`;
- the tie policy;
- the codec.

**Codec `csr24/2`.** The header is `APRNPRJ1`, the codec version (2), the record size 24, the key digest, `N`, the arc count, flags (bit 0: symmetric, bit 1: ranked) and a reserved word. Then come `u64 offset[N+1]` and the arc records `target:u32, affinity:f32, length:f32, edge_ordinal:u32, rank_out:u32, rank_in:u32`. The ranks are both input ranks of spec GRA-02. `rank_out` is the target's 1-based place among the source row's own k choices, and `rank_in` the source's place among the target's; 0 means not chosen. A derivation always records them, so mutual and one-sided relations stay distinguishable in a union projection. A file of the older codec `csr16/1` (version 1, 16-byte records without ranks) reads as stale and is derived again. A trailing SHA-256 covers everything before it. Reading checks the size, the checksum and the key. It then validates the offsets (`offset[0] = 0`, `offset[N] =` the arc count, monotone), target bounds, strict target order within a row, finite values with non-negative lengths, and the edge ordinals. In a row the ordinals are either all missing (`0xFFFFFFFF`) or a permutation of the row's record ordinals. When the file is marked symmetric, the reader also checks that every arc has an equal reverse arc with the two ranks swapped. An unranked file must hold zero ranks. In a ranked one, every arc was chosen by at least one of its rows, and no row repeats a `rank_out`. For a derived projection the ordinal is the order in which the derivation inserted the arc, which is how a load restores neighbour order. A projection that fails validation is never written. A write goes to a temporary file in the same directory, is synced, and is renamed over the sidecar.

**Named projections.** `aprn graph build ARENA --name NAME` keeps a projection under a name, in `<arena>.projections/` ([cli](../reference/cli.md#graph)). `NAME.csr` uses the codec above, bound to its own key, and `NAME.json` is the descriptor (`aprn.projection/1`: `name`, `recipe`, `kernel`, `self_policy`, `k`, `key`, `arcs`, `symmetric`, `repair` when asked for, `accounting` for exclude builds, and `radius` for the radius recipe; a radius on another recipe, or a radius recipe without one, is refused) written atomically after it. The key is the one above with the recipe extended for `mutual` (`; mutual/1: …`) and `directed` (`; directed/1: …`). New builds count k distinct non-self neighbours (`; self/2: …`: k + 2 requested and refilled under a budget, ordered by length then passage id, zero vectors excluded), and record what the rows met in `accounting`. `union` with the legacy window (`--self window`) is the historical derivation and keeps its text, so it shares a key with the default sidecar of the same width. The descriptor records `kernel`, `self_policy` and any `repair`. Older descriptors without them read as `inverse`, `window` and no repair. The descriptor records how to rebuild the projection; the key records whether the stored arcs still match. A session opened with `projection_name` (`--graph NAME`) reads the descriptor, then treats the projection file exactly as the sidecar: a hit loads it, and a missing, stale or invalid file is derived again with the descriptor's recipe and width. Such a session is read-only and its graph source is `projection`. Like the sidecar, the whole directory is disposable.

**Modes.** `ArenaSession::Options::projection_cache` sets the mode. `Auto` (the default) follows `APRN_PROJECTION_CACHE`: `off`, `read` (load a matching sidecar but never write one), or `on` (unset means on). A writable session never uses the sidecar, because it commits the derived edges to the arena's own store. `introspect_json()` reports `projection_cache` as `{mode, state, detail, key}`:

- `state` is `pending`, `hit`, `missing`, `stale`, `invalid` or `off`;
- `detail` gives the reason for a miss and what was written;
- the object is null when the graph was not derived.

### Assertions behind a relation

The store holds one record per relation (pair, type, direction). The reasons behind a relation live in a companion, `ARENA.assertions.jsonl` (spec GRA-04), an append-only log whose first line binds it to the superblock `arena_id`:

```json
{"kind":"header","format":"aprn/assertions/1","arena":"<32 hex>"}
{"kind":"assert","id":1,"src":3,"src_inc":0,"dst":7,"dst_inc":0,"type":"Manual","symmetric":true,"weight":1,"origin":"recorded","actor":"cli","op":"link","op_id":"","rationale":"","evidence":[],"at":"..."}
{"kind":"revise","id":1,"weight":0.5,"actor":"api","op_id":"","at":"..."}
{"kind":"end","id":1,"state":"withdrawn","reason":"...","actor":"cli","op_id":"","at":"..."}
```

A relation is present while one of its assertions is active, at the maximum active weight. Endpoints are `entity@incarnation`, so an assertion about a deleted row (retired on delete) or an earlier holder of a recycled id never supports the current row. A placeholder with `"origin":"unrecorded"` marks a relation that existed before its first recorded assertion; no origin is invented for it. The store says whether a relation is present, the ledger says why: a link appends its assertion before the store is published, an unlink publishes before it appends the end, and an assertion left active without its relation (a stop between the two) is reported as unmaterialized and does not count. A companion bound to another arena or with a line that does not parse makes relation edits fail with nothing changed. Without the file the arena reads as before and every relation's origin is unrecorded. Viewer snapshots, which keep one edge per relation, carry `"assertions":{"active":N,"collapsed":M}` to report how many assertions the export folded away.

### Proposals and review decisions

Scored proposals and the decisions about them live in a second companion, `ARENA.proposals.jsonl` (spec Part 10: store P for proposals, A for decisions). The store and the assertion ledger never read it. Like the ledger, it is append-only and bound to the `arena_id` by its first line:

```json
{"kind":"header","format":"aprn/proposals/2","arena":"<32 hex>"}
{"kind":"set","id":"pset:<16 hex>","digest":"<64 hex>","method":"ch3_l2_v1","universe":"global","threshold":0,"max":5,"status":"complete","projection":"<64 hex>","generation":12,"candidates":22,"expires":"","actor":"cli","op_id":"","at":"...","proposals":[{"rank":1,"a":[2,0],"b":[5,0],"score":1.5,"paths":2,"internal":2,"witnesses":[[[2,0],[11,0],[5,0]]],"roots":["fam:<16 hex>"],"unknown_witnesses":0,"lineage":"<64 hex>","prior":""}],"held_back":[]}
{"kind":"decision","proposal":"pset:<16 hex>/1","to":"in_review","revision":1,"actor":"cli","op_id":"","rationale":"","evidence":[],"valid_until":"","at":"..."}
```

A set is written once and never changed. `digest` is a framed SHA-256 over the method, universe, threshold, max, status, the evidence digest (`projection`) and every proposal's endpoints, score, counts, witnesses and roots. Actor, time and the superblock `generation` are left out, so the same request over the same evidence is the same set. `projection` digests the committed evidence relations as `(entity@incarnation, entity@incarnation, type)`, `Hallucinated` excluded. A hypothesis is never evidence, and tags, notes and session predictions leave it unchanged. Endpoints and witnesses are `[entity, incarnation]`. `roots` lists the [evidence families](algorithms.md#evidence-families) of the internal witness rows other than the endpoints' own families. `unknown_witnesses` counts internal witness rows with no recorded provenance. `lineage` digests the endpoints and the roots, so the same independent support gives the same lineage however many copies carry it. Format 1, written only by development builds before roots existed, is refused with that explanation.

A proposal's state is the `to` of its last decision. Decisions carry consecutive revisions. On load, a set that does not match its digest, a rank or revision out of order, a decision for an unknown proposal or a header for another arena makes the companion unusable, and every proposal command then fails without writing. Writers take an exclusive `flock` on the file around read, check and append, so two reviewers holding the same revision cannot both append. Expiry is evaluated at read time against `valid_until` or the set's `expires`, then recorded by an explicit `expired` decision. Compaction does not copy the companion (the new arena has new entity ids and new evidence).

## Vector and text addresses

A normal fresh ingestion appends three contiguous blocks. Let `B = blob_heap_offset`, `D = embedding_dim` and `V = vector_base_offset`.

```text
vector(entity) = B + V + entity × D × 4
table          = B + text_offset_table
entry(slot)    = table + slot × 16
text_start     = table - (last.offset + last.length)
text(slot)     = text_start + entry(slot).offset
```

Each text entry is a u64 relative offset, a u32 byte length and four padding bytes. Read the indicated number of bytes. No terminating zero is required. Derive `text_start` only for a nonempty matching table. The [session](../../src/ArenaSession.cpp) derives it from the last entry so a later change of vector base does not move the text.

A table slot follows **HNSW insertion order**. Resolve its entity from index metadata before translating to a graph node. `vector_base_offset` can be shifted backward by `first_entity × row_bytes` when a new run has contiguous IDs and enough prior blob bytes. With recycled, noncontiguous IDs or insufficient space for that shift, the pipeline's slot map may be needed. A single base cannot represent every sparse assignment. An ingest into an occupied arena repacks the vectors and rewrites the text table to cover every run, so the merged arena stays searchable as one corpus; see [ingest](../reference/cli.md#ingest).

## Persisted topology

The 16-byte [TopologyComponent](../../include/apeiron/components/Components.hpp) stores two u32 IDs followed by two float32 values. [Writers](../../src/systems/TopologyPersistence.cpp) check writability, resolve the column and map each node to an entity.

| Field | Writer and reduction |
| --- | --- |
| `cluster_id` | Mapper chooses the smallest Reeb ID for a member of several clusters. Unassigned nodes retain their previous value. |
| `community_id` | Louvain stores the current partition. Session opening reads these labels. |
| `centrality` | Space is present. The documented executor has no writer for it. |
| `persistence` | Dimension-zero merge height for sampled nodes. Infinite values use the largest finite height or zero. |

The CLI's `init` attempts upfront registration. A writable session can register on demand. A read-only session can read an existing column. The full Mapper graph, barcodes and predicted links do not fit in these four fields.

## Format 2: the sealed snapshot (reader and verifier)

Format 2 is the portable sealed snapshot of spec v1.1 Part 05 ("Format 2 · proposed byte contract"). Following the S3 order, the reader and verifier exist before any writer: [FormatV2](../../include/apeiron/core/FormatV2.hpp) verifies a file image, and [`aprn verify`](../reference/cli.md#verify) runs it.

Every integer is unsigned little-endian and is read with bounded decoders, never struct casts. Every offset and length is checked, with overflow-checked arithmetic, before a slice is taken.

The file has three parts, in this order:

1. **Header.** 4,096 bytes:
   - the magic `41 50 52 4e 32 0d 0a 1a`;
   - the major and minor version, the header size and the exact sealed length;
   - the generation ordinal;
   - the manifest and directory SHA-256s;
   - the directory offset, the entry count and stride, and the required and optional feature masks;
   - a header SHA-256 computed with its own bytes zeroed. Bytes 160 to 4,095 are zero.
2. **Directory.** 96-byte entries: type, version, flags (bit 0 marks a required section), section id, offset, stored and raw lengths, row count, stride, alignment and SHA-256.
3. **Sections.** Each starts on a 64-byte boundary.

**What is refused (STO-02).** The verifier refuses:

- the wrong magic, an unknown major version, or a header size other than 4,096;
- a sealed length that differs from the file's size, or a header or directory checksum mismatch;
- nonzero reserved bytes or flag bits;
- an unknown required feature, or a required section of an unknown type;
- a directory that is out of bounds, has an entry stride other than 96, or is not in ascending section-id order;
- a duplicate section id;
- a zero or non-power-of-two alignment, or an unaligned offset;
- stored and raw lengths that differ (2.0 has no codecs);
- a section outside the section area, or overlapping another section or the directory;
- a row count times stride that does not equal the section length;
- any number of manifest or passage sections other than exactly one.

A newer minor version verifies as read-only. An optional section of an unknown type is reported as `skipped`. An optional accelerator or report (ANN index, graph projection, analysis artifact, lexical postings) that fails its checksum is reported as `quarantined`; the file still verifies.

**The manifest.** The spec leaves its schema open. This build reads `aprn.manifest/2.0`: canonical UTF-8 JSON, meaning the compact serialization with sorted keys. Both the header and the entry carry its SHA-256. It names sections by id:

```json
{"format":"aprn/2.0",
 "passages":{"rows":N,"section":ID},
 "profiles":[{"dimension":D,"id":"P","metric":"cosine","row_map":{"section":ID},"vectors":{"rows":V,"section":ID}}],
 "sources":{"rows":M,"schema":"aprn.source/1","section":ID},
 "text":{"section":ID}}
```

`text` and `sources` may be null. Other members, such as build inputs, are kept and not interpreted.

Every reference must name a section of the right type, with matching row counts. A vector section's stride is 4 × dimension, and a row map has 8-byte entries, one per passage. Every text, source, vector and row-map section must be referenced, and no section can serve two roles.

**Levels.** Lazy verification checks the header, the directory, every entry's bounds and the manifest with its references. Full verification also hashes every section and checks every record:

- **Passage rows.** Rows are ordered by passage digest; equal digests are allowed, for two revisions of one sentence. Only flag bit 0 (absent text) may be set. Absent text has offset `UINT64_MAX` and length 0. Present text lies inside the text section, counted from the section start, and is valid UTF-8. Source ordinals are in range or `UINT64_MAX`.
- **Source records.** One canonical JSON object per LF-terminated line, as many lines as the directory says.
- **Vectors.** Finite values only.
- **Row maps.** Each entry is in range or `UINT64_MAX`, and every vector row resolves to exactly one passage.

The result lists the sections whose bytes were checked. A lazy run checks only the manifest.

### Writing format 2

The sealing writer (`core::v2::encode` and `write_sealed`) lays out only what the reader accepts, and proves it: it verifies its own image in full before returning or publishing it. A writer fault is therefore a refused write, never a file the reader rejects. The layout is:

- passages ordered by digest, then revision, then input order, so distinct revisions of one sentence stay distinct rows;
- the row maps follow that order;
- section ids 1 (manifest), 2 (passages), 3 (text), 4 (sources), then two per profile (vectors, row map), with text and sources present only when used;
- the manifest in canonical form, with caller members merged in (a reserved name is refused).

The same snapshot always gives the same bytes. Publishing writes a temporary file beside the target, flushes it and links it into place ([AtomicFile](../../include/apeiron/core/AtomicFile.hpp)): the file appears whole or not at all, and an existing file is never replaced.

`aprn export ARENA --format v2 -o FILE` exports a format 1 arena this way ([ExportV2](../../include/apeiron/systems/ExportV2.hpp)), following the spec's compatibility rule: "open read-only, expose identity confidence, export v2 to another path". Each live row becomes one passage, and its identity confidence is recorded:

- **`lineage`.** A row whose lineage verifies keeps the ledger's passage key and source revision.
- **`text`.** Any other row is keyed by its text alone: `passage_key(T, 0, length, T)`, where T is its text digest, which is also its revision.

Every passage has an `aprn.evidence/1` record. It holds the source entity, the identity confidence and the lineage status. When the ledger has them, it also holds the source stream (label, format, digest, bytes, revision, record key) with the byte range, chunk and run. It holds the row's metadata when the row has any.

The single profile takes the source's dimension and metric, and the recorded representation profile's id when there is one. Format 2 has no section yet for relations, tags, notes, assertions or proposal sets. Each is counted under the manifest's `omitted` member and in the command's report, never dropped silently. The source arena is not changed. So the sealed file is not a full backup of a curated arena: `aprn migrate --strict` refuses such a source rather than writing a file without its curation, and the migration report lists what the format carries, omits and refuses under strict (the [migrate command](../reference/cli.md#migrate)).

#### Source truth

This is the S3 step "compare recovered rows against source truth". `--check-source` (`ExportV2Options::check_source`) re-derives each row's recorded source stream with the ingest's readers: a plain file is its own stream, Markdown, HTML and PDF are re-extracted, and CSV, JSONL and JSON rows are re-read. Each file is read once. The stream whose digest is the recorded one is sliced at the recorded byte range, and the row's evidence gets one outcome:

| Outcome | Meaning |
| --- | --- |
| `matches` | The slice is the row's text |
| `differs` | The stream is found, but the slice is not the row's text |
| `changed` | The source no longer yields the recorded stream, or the range is outside it |
| `missing` | The source file is gone |
| `unchecked` | In-memory input, or no reader here (a PDF without `pdftotext`) |

`--recover` exports a `differs` row with the source's slice, under its lineage identity, only when the slice's digest is the ledger's recorded text digest. In that case the ledger and the source agree against the arena. The evidence keeps `arena_text_sha256` and `recovered: true`, and nothing else is ever substituted. The manifest's `build.source_check` member counts the outcomes and recoveries.

### Reading format 2

`core::v2::Snapshot::open(path, level)` opens a sealed file on its own, with no sidecar or companion. A file that does not verify at the requested level is refused. It gives access to:

- the canonical manifest;
- passage rows in digest order (digest, revision, text or absent, evidence ordinal);
- evidence records;
- profiles (id, dimension, metric, role, normalization, model);
- each row's vector through the profile's row map;
- `exact_top_k`, a brute-force search by the profile's metric that skips rows without a vector and breaks ties by row.

`exact_distance` computes in doubles, so a comparison between two readers agrees bit for bit.

### Migration

[`aprn migrate`](../reference/cli.md#migrate) (`systems::migrate_v2`) is the spec's "migration without guessing". A dry run inspects the arena and builds the image in memory:

- rows, index coverage and text associations;
- recorded lineage intervals checked against their text;
- model evidence, with `legacy_unknown` kept for raw-vector inspection;
- the unavailable fields.

A written migration reopens the new file alone, verifies it in full, and compares it with the old arena by stable key: one row per live entity, raw text digest, vector bytes, and exact top-k of sampled rows. Any difference removes the new file; the old one is never touched. The tests forge valid images (changed text, swapped vectors, a dropped or duplicated row, a foreign entity) between writing and checking, so the comparison, not the verifier, has to catch them.

## Local collections

A collection directory is the second physical form of spec Part 05 ([Collection](../../include/apeiron/core/Collection.hpp), STO-03, local Linux publication).

**Layout:**

| Path | Contents |
| --- | --- |
| `objects/<sha256>` | Immutable content-addressed bytes |
| `generations/<sha256>` | Immutable canonical manifests (`aprn.generation/1`), named by their digest |
| `CURRENT` | The visible generation: `aprn.current/1`, with generation id, predecessor, ordinal and operation id, plus a checksum over the rest |
| `CURRENT.prev` | The descriptor that `CURRENT` replaced: the recovery point |
| `refs/<name>` | Named branches |
| `leases/` | Reader pins |
| `staging/` | Private files before publication |
| `collection.lock` | The single writer's lock |

A generation is one sealed format 2 image cut into objects: its header, its directory and each section. Generations that share a section share its object, so a revision that only changes evidence writes three objects (header, directory, evidence). Assembling a generation gives the sealed file back byte for byte, and it reads through the same `Snapshot` interface as a file.

**Publication** follows STO-03's steps:

1. Take the writer lock, recheck the expected parent, and refuse when free space is short.
2. Write each object under a unique name, synchronize it, and publish it under its digest. An object already present is digest-checked, and rewritten if it fails.
3. Write and read back the manifest.
4. Keep the old descriptor as `CURRENT.prev`.
5. Write a synchronized temporary `CURRENT`, rename it over `CURRENT`, and synchronize the directory.

Only then is the publication `committed`. A failed final sync returns `commit_unknown`, which `resolve(operation)` settles against the verified visible root. A repeated operation id with the same content (the image with its generation field zeroed) is `no_change`; with different content it is a conflict. The image's generation field is rewritten to the collection's ordinal and its header resealed.

**Failure boundaries** are tested at each point (`FaultPoint`):

| Boundary | Behaviour on reopen |
| --- | --- |
| After the objects, after the manifest, or after the temporary `CURRENT` | The previous generation stays selected; the leftovers are unreferenced and `gc` removes them. |
| After the rename, before the directory sync | `commit_unknown`; `resolve` finds the operation and a retry is `no_change`. |
| Invalid `CURRENT` | Nothing is guessed from file names: `current()` fails, the recovery point stays readable, and publication and collection refuse to run. |
| Invalid or missing object | The error names the generation, the piece, the object digest and its path. Republishing the content repairs a damaged object. |

A forged manifest is caught by its name (manifests are content-addressed), by the ordinal its header holds, and in a full check by the recorded file digest.

**Garbage collection** is offline and exclusive. It keeps:

- the newest `retain` generations of the chain;
- the recovery point;
- every branch;
- every generation whose lease file a live reader holds locked. A `Lease` takes a shared advisory lock. A lease nobody holds is stale and is removed; wall-clock age never counts.

Objects referenced only by removed generations go with them.

## Compatibility checks

When changing the format, review [layout tests](../../tests/test_superblock.cpp), [session reopen tests](../../tests/test_arena_session.cpp), [topology tests](../../tests/test_topology_persistence.cpp) and the [Python offset reader](../../bindings/python/apeiron_native/ctypes_api/_layout.py) together. Test fresh files and a preserved prior-version fixture. Verify read-only reopen, exact vector bytes, snippets and ID translation before changing the format version or offsets.
