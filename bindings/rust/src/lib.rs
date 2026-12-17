// bindings/rust/src/lib.rs
// ============================================================================
// Apeiron — safe Rust bindings over the Apeiron C API (libapeiron.so)
// ============================================================================
//
// Zero-dependency, hand-written FFI: src/ffi.rs mirrors
// include/apeiron/bindings/apeiron_c.h declaration-for-declaration, and
// the modules here wrap each opaque handle in an owning RAII type.
//
// The C engine is built by CMake as libapeiron.so; build.rs locates it via
// $APRN_LIB or <crate>/../../build/libapeiron.so and emits the linker
// search path plus an rpath so tests and examples run without
// LD_LIBRARY_PATH. See README.md for the full build/test recipe.

#![deny(missing_docs)]

//! Safe, hand-written Rust bindings for the [Apeiron](README.md) engine's
//! C API (`libapeiron.so`).
//!
//! # Quick tour
//!
//! ```no_run
//! use apeiron::prelude::*;
//! # fn main() -> Result<()> {
//! let arena = Arena::create("/tmp/demo.aprn".as_ref(), 8, 1024)?;
//!
//! // Ingest text: entities + vectors + HNSW index land in the arena.
//! let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5)?;
//! let stats = pipeline.ingest_file("/tmp/input.txt".as_ref())?;
//! drop(pipeline);
//!
//! // Attach to the index the pipeline built and search it.
//! let hnsw = Hnsw::create(&arena, 16, 0, 0, 0)?;
//! let query = arena.get_vector(0, 16).expect("entity 0 has a vector");
//! for hit in hnsw.search(&query, 3)? {
//!     println!("entity {} at distance {:.4}", hit.entity_id, hit.distance);
//! }
//!
//! // CQL: STATS/HELP need no handles; NEAREST uses graph + index.
//! let graph = Graph::create(arena.entity_count() as u32)?;
//! println!("{}", cql::execute("NEAREST 0 k=3", Some(&graph), Some(&hnsw))?);
//! # Ok(())
//! # }
//! ```
//!
//! # Ownership and threading
//!
//! Each wrapper type owns exactly one C handle, freed by its `Drop` impl
//! exactly once, and none of them are `Send` or `Sync` — see the
//! type-level docs for why (raw pointers, single-writer arena, thread-local
//! error channel).
//!
//! # Errors
//!
//! Every fallible entry point returns [`Result`]; C-side failures surface
//! as [`Error::LastApi`] with the text copied from `aprn_last_error()`;
//! wrapper-side rejections (interior NUL bytes, non-UTF-8 paths, wrong
//! vector length, out-of-range graph nodes) use the other [`Error`]
//! variants.

/// RAII wrapper around the C API's arena handle: open/create, flush,
/// entity/vector/blob accessors.
pub mod arena;
/// CQL execution: [`cql::execute`] frees the engine's result string on
/// all paths.
pub mod cql;
/// CQL dialect 2 ([`cql2::Cql2Session`]): branches, named results and
/// `aprn.result/2.0` envelopes across calls.
pub mod cql2;
/// The typed-result C ABI ([`abi2::Abi2Session`], `aprn_v2_*`): one
/// statement per call, its status and `aprn.result/2.0` envelope.
pub mod abi2;
/// Error type ([`error::Error`]) and [`error::Result`] alias.
pub mod error;
/// Raw, hand-written FFI declarations mirroring
/// `include/apeiron/bindings/apeiron_c.h` (no bindgen).
pub mod ffi;
/// RAII wrapper around the C API's graph handle: nodes, undirected edges,
/// degrees.
pub mod graph;
/// RAII wrapper around the C API's HNSW index handle: insert, search,
/// node count.
pub mod hnsw;
/// RAII wrapper around the C API's ingestion pipeline handle: stub,
/// external and file-backed embedding providers plus [`pipeline::Pipeline::ingest_file`].
pub mod pipeline;
/// RAII wrapper around the C API's session handle: the native resolver
/// shared with the CLI and Python ([`session::Session`]).
pub mod session;

use std::ffi::CStr;

/// Returns the Apeiron engine version (mirrors `aprn_version`,
/// apeiron_c.h:45), e.g. `"0.9.0"`.
pub fn version() -> String {
    let p = unsafe { ffi::aprn_version() };
    if p.is_null() {
        // The C side serves a static string; NULL is not expected.
        String::from("unknown")
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// The commonly-used items in one place:
///
/// ```
/// use apeiron::prelude::*;
/// assert!(version().contains('.'));
/// ```
pub mod prelude {
    pub use crate::arena::Arena;
    pub use crate::cql;
    pub use crate::cql2::{Cql2Session, Run};
    pub use crate::error::{Error, Result};
    pub use crate::graph::Graph;
    pub use crate::hnsw::{Hnsw, SearchResult};
    pub use crate::pipeline::{IngestStats, Pipeline};
    pub use crate::session::Session;
    pub use crate::version;
}
