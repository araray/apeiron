# Golden requests

`fieldnotes.cql` is the request set every client runs through the typed-result C ABI
([`aprn_v2_*`](../../docs/reference/c.md#typed-results-abi-2)): the C++ test
(`tests/test_golden.cpp`), Python through ctypes and through nanobind
(`bindings/python/tests/test_golden.py`) and Rust (`bindings/rust/tests/golden.rs`).
`fieldnotes.expected` is what each of them must produce.

**The arena.** `aprn ingest docs/examples/fieldnotes.jsonl -o ARENA --config
docs/examples/fieldnotes.toml --embed-cmd "python3 docs/examples/terms.py"`, run from the
repository root.

**The session.** `aprn_v2_open` with `APRN_V2_FLAG_EXPERIMENTS` and `options_json`
`{"output_dir": DIR, "embed_cmd": "python3 docs/examples/terms.py", "operation_prefix": "g"}`,
from the repository root, `DIR` an empty directory. Each non-comment line of the request
file is one `aprn_v2_execute` call, in order; a failing request does not stop the next.

**The expected file.** One line per request: the status the call returned, a space, and
the envelope after normalization. Normalization works on the envelope's bytes, the same
way in every language:

1. The value of every `"operation_id":"…"` and every `"at":"…"` becomes `-`.
2. A `corpus:`, `snapshot:`, `replay:` or `receipt:` followed by 64 lowercase hex digits
   becomes `corpus:#N`, `snapshot:#N`, `replay:#N` or `receipt:#N`, where N counts distinct
   digests in order of first appearance across the whole run (one numbering for the four
   prefixes). These digests name the arena instance, which differs between two ingestions
   of the same corpus; a packet's `replay` and a rerank `receipt` cover their corpus.
3. `at head ` followed by a run of 8 or more hex digits (the explain trail shows a prefix
   of the head) becomes `at head #N` when a numbered digest starts with that run.
4. In a `saved` or `restored` result, the values of `"path"` and `"digest"` become `-`
   (the directory differs, and a saved record holds its creation time).

Everything else is compared byte for byte: results, ranks, scores, keys, statuses and
error codes. The expected file holds on any x86-64 host whichever distance kernels it
selects: the scalar, AVX2 and AVX-512 kernels sum in one canonical order and agree bit for
bit (see [the build guide](../../docs/guides/build.md)). An ARM64 build keeps NEON's own
fused order, and its scores may differ in the last bits. Regenerate after an intended change with `APRN_GOLDEN_WRITE=1
./build/apeiron_tests --gtest_filter='Golden.*'`, which also rewrites
[the variant fixtures](../fixtures/).
