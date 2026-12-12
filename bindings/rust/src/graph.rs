// bindings/rust/src/graph.rs
// ============================================================================
// Apeiron — RAII wrapper around aprn_graph_t
// ============================================================================

use std::ptr::null_mut;

use crate::error::{Error, Result};
use crate::ffi;

/// A semantic graph (node/edge store used by CQL execution).
///
/// **Threading**: like all Apeiron handle wrappers this is neither
/// [`Send`] nor [`Sync`] (raw pointer + thread-local error channel).
#[derive(Debug)]
pub struct Graph {
    ptr: *mut ffi::aprn_graph_t,
    num_nodes: u32,
}

impl Graph {
    /// Creates a graph with `num_nodes` nodes and no edges (mirrors
    /// `aprn_graph_create`, apeiron_c.h:194).
    pub fn create(num_nodes: u32) -> Result<Graph> {
        let ptr = unsafe { ffi::aprn_graph_create(num_nodes) };
        // NOTE: aprn_graph_create is the one C entry point with no error
        // handling at all — a C++ exception would escape the ABI. In
        // practice it only fails on allocation failure.
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Graph { ptr, num_nodes })
        }
    }

    /// Adds an **undirected** edge between `source` and `target` (mirrors
    /// `aprn_graph_add_edge`, apeiron_c.h:197-201); the C++ side stores
    /// both directions, so both endpoint degrees grow.
    ///
    /// Node ids must be `< num_nodes`: the C++ implementation throws
    /// `std::out_of_range` on out-of-range ids and the C wrapper does not
    /// catch it, so this wrapper rejects them first with
    /// [`Error::NodeOutOfRange`] rather than let the exception cross the
    /// C ABI.
    pub fn add_edge(
        &mut self,
        source: u32,
        target: u32,
        weight: f32,
        length: f32,
    ) -> Result<()> {
        if source >= self.num_nodes {
            return Err(Error::NodeOutOfRange { node: source, num_nodes: self.num_nodes });
        }
        if target >= self.num_nodes {
            return Err(Error::NodeOutOfRange { node: target, num_nodes: self.num_nodes });
        }
        unsafe { ffi::aprn_graph_add_edge(self.ptr, source, target, weight, length) };
        Ok(())
    }

    /// Degree (number of stored half-edges) of `node`
    /// (mirrors `aprn_graph_degree`, apeiron_c.h:204). Out-of-range ids
    /// have degree 0 per the C++ implementation.
    pub fn degree(&self, node: u32) -> u32 {
        unsafe { ffi::aprn_graph_degree(self.ptr, node) }
    }

    /// Number of nodes (mirrors `aprn_graph_num_nodes`, apeiron_c.h:207).
    pub fn num_nodes(&self) -> u32 {
        unsafe { ffi::aprn_graph_num_nodes(self.ptr) }
    }

    /// Total number of directed half-edges
    /// (mirrors `aprn_graph_num_edges`, apeiron_c.h:210). An undirected
    /// [`Graph::add_edge`] adds two.
    pub fn num_edges(&self) -> usize {
        unsafe { ffi::aprn_graph_num_edges(self.ptr) }
    }

    /// Raw handle for `cql::execute`. Not part of the public API.
    pub(crate) fn as_ptr(&self) -> *mut ffi::aprn_graph_t {
        self.ptr
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { ffi::aprn_graph_destroy(self.ptr) };
        self.ptr = null_mut();
    }
}
