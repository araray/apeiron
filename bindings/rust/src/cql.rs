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
    run(query, graph, hnsw, None)
}

/// What a statement may change (spec v1.1 INT-02 / T17); the bit values
/// are `APRN_EFFECT_*` in apeiron_c.h.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Effects(pub u32);

impl Effects {
    /// Inspection only.
    pub const NONE: Effects = Effects(0x00);
    /// Changes the in-memory working graph (`PREDICT`).
    pub const SESSION_GRAPH: Effects = Effects(0x01);
    /// Replaces derived labels (`COMMUNITY`, `MAPPER`, `HOMOLOGY`).
    pub const LABELS: Effects = Effects(0x02);
    /// Curation / DML on the arena.
    pub const ARENA_WRITE: Effects = Effects(0x04);
    /// Creates or overwrites a file (`EXPORT ... INTO`).
    pub const FILE_EXPORT: Effects = Effects(0x08);
    /// Everything (what [`execute`] permits).
    pub const ALL: Effects = Effects(0x0F);
}

impl std::ops::BitOr for Effects {
    type Output = Effects;
    fn bitor(self, rhs: Effects) -> Effects {
        Effects(self.0 | rhs.0)
    }
}

/// [`execute`] limited to `permitted` effects: a statement that may have
/// any other effect is refused before it runs, with an "Error: ..." reply
/// naming the missing effects (mirrors `aprn_cql_execute_effects`).
pub fn execute_with_effects(
    query: &str,
    graph: Option<&Graph>,
    hnsw: Option<&Hnsw>,
    permitted: Effects,
) -> Result<String> {
    run(query, graph, hnsw, Some(permitted))
}

fn run(
    query: &str,
    graph: Option<&Graph>,
    hnsw: Option<&Hnsw>,
    permitted: Option<Effects>,
) -> Result<String> {
    let c_query = CString::new(query)?;
    let graph_ptr = graph.map(Graph::as_ptr).unwrap_or(null_mut());
    let hnsw_ptr = hnsw.map(Hnsw::as_ptr).unwrap_or(null_mut());

    let out = match permitted {
        None => unsafe { ffi::aprn_cql_execute(c_query.as_ptr(), graph_ptr, hnsw_ptr) },
        Some(mask) => unsafe {
            ffi::aprn_cql_execute_effects(c_query.as_ptr(), graph_ptr, hnsw_ptr, mask.0)
        },
    };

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
