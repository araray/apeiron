# Contracts

| File | What it defines |
|---|---|
| [result.schema.json](result.schema.json) | The CQL 2 result envelope, `aprn.result/2.0`, revision 2 |
| [fixtures/](fixtures/) | One result per variant, each valid under the schema |
| [golden/](golden/) | The cross-language golden run: requests, expected replies and normalization |

## One label, two revisions

Design edition 1.1 shipped an illustrative schema with five worked examples
(hits, path, proposals, homology, error). It declares the same label,
`aprn.result/2.0`, as the schema here. The schema here supersedes it. Its
`x-aprn-revision` is 2, and the draft is revision 1. A session reports the
revision it produces as `result_schema_revision` in `aprn_v2_capabilities`.
A client that validates results should check both the label and the revision.

Revision 2 keeps every revision 1 variant and envelope field, and adds the
variants of the other CQL 2 reports. Within the five shared variants it
adds these fields:

| Variant | Field | Required | Meaning |
|---|---|---|---|
| `path` | `direction` | no | `out`, `in` or `both`: which relations the route followed |
| `proposals` | `projection`, `universe`, `target`, `work` | yes | The evidence projection read, the candidate universe (`global`, `local`, `rerank`), the prediction target and the work account |
| `proposal` (each row) | `paths`, `internal` | yes | Counts: the witness paths and their internal passages |
| `homology` | `report`, `seed_sensitivity` | yes | The distance, sampling and caps the run used, and the seed sensitivity of a sampled run (or null) |

So a revision 1 `hits` or `error` record is valid under revision 2, and so is
a revision 1 `path` record. A revision 1 `proposals` or `homology` record
lacks required fields. A revision 2 record carrying any added field fails
revision 1, whose variants forbid additional properties. Revision 1 is not
maintained: a consumer built on it should move to revision 2, or reject
results whose revision it does not know.
