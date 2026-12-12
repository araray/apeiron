// bindings/rust/src/cql.rs
// ============================================================================
// Apeiron — CQL execution over aprn_cql_execute
// ============================================================================

use std::ffi::{CStr, CString};
use std::ptr::{null_mut};

use crate::error::{Error, Result};
use crate::ffi;
use crate::graph::Graph;
use crate::hnsw::Hnsw;

/// Executes a CQL query (mirrors `aprn_cql_execute`, apeiron_c.h:307-309)
/// and returns the formatted result string.
///
/// `graph` may be `None` for `HELP`/`STATS` (the C side wires a trivial
/// empty graph). Passing an [`Hnsw`] enables the vector-aware statements:
/// `NEAREST` resolves through the index, `HOMOLOGY` reads node vectors,
/// and `SEARCH` reports its "no embedding provider" error since the C ABI
/// has no text-embedding callback yet. CQL parse errors and runtime
/// errors come back *inside* the returned string ("Error: ..."), not as
/// [`Error::LastApi`]; the latter is reserved for calls that return NULL.
///
/// The returned string is copied and the C-side allocation is freed with
/// `aprn_free_string` on both the success and the error path.
pub fn execute(
    query: &str,
    graph: Option<&Graph>,
    hnsw: Option<&Hnsw>,
) -> Result<String> {
    let c_query = CString::new(query)?;
    let graph_ptr = graph.map(Graph::as_ptr).unwrap_or(null_mut());
    let hnsw_ptr = hnsw.map(Hnsw::as_ptr).unwrap_or(null_mut());

    let out = unsafe { ffi::aprn_cql_execute(c_query.as_ptr(), graph_ptr, hnsw_ptr) };

    // Capture any error message before any further aprn_* call: the
    // last-error pointer is only valid until the next call on this thread.
    let result = if out.is_null() {
        Err(Error::last_api())
    } else {
        Ok(unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned())
    };
    // Free on both paths (freeing NULL is a no-op on the C side).
    unsafe { ffi::aprn_free_string(out) };
    result
}
