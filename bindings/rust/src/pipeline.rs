// bindings/rust/src/pipeline.rs
// ============================================================================
// Apeiron — RAII wrapper around aprn_pipeline_t
// ============================================================================

use std::ffi::CString;
use std::ptr::null_mut;

use crate::arena::{path_to_cstring, Arena};
use crate::error::{Error, Result};
use crate::ffi;

/// Counts returned by [`Pipeline::ingest_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestStats {
    /// Number of text chunks created.
    pub chunks: u32,
    /// Number of HNSW nodes inserted (one per chunk unless the index ran
    /// out of room).
    pub hnsw_nodes: u32,
}

/// An ingestion pipeline bound to an [`Arena`].
///
/// The borrow of the arena pins its lifetime: the C API requires the arena
/// to outlive the pipeline, and the borrow checker enforces that here.
///
/// **Threading**: like all Apeiron handle wrappers this is neither
/// [`Send`] nor [`Sync`] (raw pointer + single-writer arena + thread-local
/// error channel).
#[derive(Debug)]
pub struct Pipeline<'a> {
    ptr: *mut ffi::aprn_pipeline_t,
    arena: &'a Arena,
}

impl<'a> Pipeline<'a> {
    /// Pipeline with the deterministic stub embedding provider
    /// (mirrors `aprn_pipeline_create_stub`, apeiron_c.h:226-229):
    /// each chunk gets a unit-norm pseudo-random vector derived from its
    /// text. `chunk_size` is the target chunk size in characters and
    /// `graph_k` the k for the kNN graph the pipeline builds.
    pub fn create_stub(
        arena: &'a Arena,
        embed_dim: u32,
        chunk_size: u32,
        graph_k: u32,
    ) -> Result<Pipeline<'a>> {
        let ptr = unsafe {
            ffi::aprn_pipeline_create_stub(arena.as_ptr(), embed_dim, chunk_size, graph_k)
        };
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Pipeline { ptr, arena })
        }
    }

    /// Pipeline with an external embedding command
    /// (mirrors `aprn_pipeline_create_external`, apeiron_c.h:239-242).
    /// For each chunk the engine runs roughly `command < chunk-file` and
    /// parses `embed_dim` ASCII floats from its stdout — e.g.
    /// `"echo 0.1 0.2 ..."` (one value per dimension) is a valid
    /// command. A command containing `--server` switches to the
    /// engine's persistent stdin→stdout protocol instead.
    pub fn create_external(
        arena: &'a Arena,
        command: &str,
        embed_dim: u32,
        chunk_size: u32,
        graph_k: u32,
    ) -> Result<Pipeline<'a>> {
        let c_command = CString::new(command)?;
        let ptr = unsafe {
            ffi::aprn_pipeline_create_external(
                arena.as_ptr(),
                c_command.as_ptr(),
                embed_dim,
                chunk_size,
                graph_k,
            )
        };
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Pipeline { ptr, arena })
        }
    }

    /// Pipeline with pre-computed embeddings from a binary file
    /// (mirrors `aprn_pipeline_create_file`, apeiron_c.h:260-264).
    /// File format: little-endian `u32 count`, `u32 dim`, then
    /// `count * dim` row-major floats, served sequentially per chunk.
    /// `embed_dim` of 0 accepts whatever the file declares; a non-zero
    /// value disagreeing with the file header is an error.
    pub fn create_file(
        arena: &'a Arena,
        embeddings_path: &std::path::Path,
        embed_dim: u32,
        chunk_size: u32,
        graph_k: u32,
    ) -> Result<Pipeline<'a>> {
        let c_path = path_to_cstring(embeddings_path)?;
        let ptr = unsafe {
            ffi::aprn_pipeline_create_file(
                arena.as_ptr(),
                c_path.as_ptr(),
                embed_dim,
                chunk_size,
                graph_k,
            )
        };
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Pipeline { ptr, arena })
        }
    }

    /// Ingests a text file (mirrors `aprn_pipeline_ingest_file`,
    /// apeiron_c.h:273-276), creating entities, vectors and HNSW nodes.
    pub fn ingest_file(&mut self, path: &std::path::Path) -> Result<IngestStats> {
        let c_path = path_to_cstring(path)?;
        let mut chunks: u32 = 0;
        let mut nodes: u32 = 0;
        let rc = unsafe {
            ffi::aprn_pipeline_ingest_file(
                self.ptr,
                c_path.as_ptr(),
                &mut chunks,
                &mut nodes,
            )
        };
        if rc != 0 {
            Err(Error::last_api())
        } else {
            Ok(IngestStats { chunks, hnsw_nodes: nodes })
        }
    }

    /// The arena this pipeline writes into.
    pub fn arena(&self) -> &'a Arena {
        self.arena
    }
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        unsafe { ffi::aprn_pipeline_destroy(self.ptr) };
        self.ptr = null_mut();
    }
}
