// bindings/rust/src/hnsw.rs
// ============================================================================
// Apeiron — RAII wrapper around aprn_hnsw_t
// ============================================================================

use std::ptr::{null_mut};

use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::ffi;

/// One nearest-neighbour hit, copied out of `aprn_search_result_t`
/// (apeiron_c.h:166-169: `uint64_t entity_id; float distance;`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    /// Arena entity id of the hit (real ids, not internal node ids).
    pub entity_id: u64,
    /// Distance between the query vector and this entity's vector.
    pub distance: f32,
}

/// An HNSW nearest-neighbour index attached to an [`Arena`].
///
/// `aprn_hnsw_create` *attaches* to the index persisted in the arena when
/// one exists (e.g. built by the ingestion pipeline); in that case
/// [`Hnsw::node_count`] reflects the persisted nodes, which must not be
/// inserted again.
///
/// The borrow of the arena pins its lifetime: the C API requires the arena
/// to outlive the index, and the borrow checker enforces that here.
///
/// **Threading**: like all Apeiron handle wrappers this is neither
/// [`Send`] nor [`Sync`] (raw pointer + single-writer arena + thread-local
/// error channel).
#[derive(Debug)]
pub struct Hnsw<'a> {
    ptr: *mut ffi::aprn_hnsw_t,
    dim: u32,
    arena: &'a Arena,
}

impl<'a> Hnsw<'a> {
    /// Creates a fresh index, or attaches to the persisted one (mirrors
    /// `aprn_hnsw_create`, apeiron_c.h:155-159). `M`, `ef_construction`
    /// and `ef_search` of 0 select the C++ defaults (16/200/50).
    ///
    /// `dim` is the query-time vector dimension the wrapper will enforce. When
    /// the arena already carries an embedding dimension (it was ingested),
    /// a conflicting `dim` is rejected: the persisted index would keep its
    /// own dimension and search would read out of bounds. There is no C
    /// accessor for an index's persisted dimension, so when attaching,
    /// pass the pipeline's dimension (usually [`Arena::embedding_dim`]).
    pub fn create(
        arena: &'a Arena,
        dim: u32,
        m: u16,
        ef_construction: u16,
        ef_search: u16,
    ) -> Result<Hnsw<'a>> {
        let arena_dim = arena.embedding_dim();
        if arena_dim != 0 && arena_dim != dim {
            return Err(Error::DimensionMismatch {
                expected: arena_dim as usize,
                provided: dim as usize,
            });
        }
        let ptr = unsafe { ffi::aprn_hnsw_create(arena.as_ptr(), dim, m, ef_construction, ef_search) };
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Hnsw { ptr, dim, arena })
        }
    }

    /// The arena this index was created from.
    pub fn arena(&self) -> &'a Arena {
        self.arena
    }

    /// The dimension recorded at creation; [`Hnsw::search`] requires query
    /// vectors of exactly this length.
    pub fn dim(&self) -> u32 {
        self.dim
    }

    /// Inserts an entity (mirrors `aprn_hnsw_insert`, apeiron_c.h:163),
    /// returning the internal node id.
    ///
    /// Fails with [`Error::LastApi`] when the C side returns `u32::MAX` —
    /// typically because the entity has no vector in the arena (the C side
    /// does not set `aprn_last_error` on this path, so the message is a
    /// placeholder). Entities already in a persisted index must not be
    /// inserted again.
    pub fn insert(&mut self, entity_id: u64) -> Result<u32> {
        let node = unsafe { ffi::aprn_hnsw_insert(self.ptr, entity_id) };
        if node == u32::MAX {
            Err(Error::last_api())
        } else {
            Ok(node)
        }
    }

    /// Searches for the `k` nearest neighbours of `query`
    /// (mirrors `aprn_hnsw_search`, apeiron_c.h:178-181). Results are
    /// ordered by non-decreasing distance; fewer than `k` may come back when
    /// the index holds fewer nodes.
    ///
    /// `query.len()` must equal [`Hnsw::dim`]; anything else is rejected
    /// as [`Error::DimensionMismatch`] because the C side would read
    /// `dim` floats regardless of the slice length.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        if query.len() != self.dim as usize {
            return Err(Error::DimensionMismatch {
                expected: self.dim as usize,
                provided: query.len(),
            });
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut raw: Vec<ffi::aprn_search_result_t> = Vec::with_capacity(k);
        let found = unsafe {
            ffi::aprn_hnsw_search(
                self.ptr,
                query.as_ptr(),
                k,
                raw.spare_capacity_mut().as_mut_ptr().cast(),
            )
        };
        // Defensive clamp: the C contract promises n <= k.
        let found = (found as usize).min(k);
        unsafe { raw.set_len(found) };
        Ok(raw
            .into_iter()
            .map(|r| SearchResult { entity_id: r.entity_id, distance: r.distance })
            .collect())
    }

    /// Number of nodes in the index
    /// (mirrors `aprn_hnsw_node_count`, apeiron_c.h:184).
    pub fn node_count(&self) -> u32 {
        unsafe { ffi::aprn_hnsw_node_count(self.ptr) }
    }

    /// Raw handle for `cql::execute`. Not part of the public API.
    pub(crate) fn as_ptr(&self) -> *mut ffi::aprn_hnsw_t {
        self.ptr
    }
}

impl Drop for Hnsw<'_> {
    fn drop(&mut self) {
        unsafe { ffi::aprn_hnsw_destroy(self.ptr) };
        self.ptr = null_mut();
    }
}
