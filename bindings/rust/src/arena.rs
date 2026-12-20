// bindings/rust/src/arena.rs
// ============================================================================
// Apeiron — RAII wrapper around aprn_arena_t
// ============================================================================

use std::ffi::{c_int, CString};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::slice;

use crate::error::{Error, Result};
use crate::ffi;

/// A memory-mapped HyperArena, owned by this handle.
///
/// Dropping the value calls `aprn_arena_destroy` exactly once (the field is
/// private and the type is neither `Clone` nor constructible any other way).
///
/// **Threading**: the type is intentionally neither [`Send`] nor [`Sync`].
/// It holds a raw pointer into the C engine, Apeiron arenas are
/// single-writer, and the C API does no internal locking while its error
/// channel (`aprn_last_error`) is thread-local, so handles are meant to be
/// used from the thread that created them.
#[derive(Debug)]
pub struct Arena {
    ptr: *mut ffi::aprn_arena_t,
}

// Raw pointer field => !Send / !Sync automatically; no opt-in impls on purpose.

impl Arena {
    /// Creates the arena file if it does not exist yet, and opens it if it
    /// does (the C API's `create` flag is create-*if-missing*, not
    /// exclusive-create).
    ///
    /// `size_mb` is the file size in MiB, `entity_cap` the entity capacity
    /// (both ignored when opening an existing file).
    pub fn create(path: &Path, size_mb: usize, entity_cap: u64) -> Result<Arena> {
        Arena::open(path, size_mb, entity_cap, true, false)
    }

    /// Opens an existing arena file in read-only mode.
    ///
    /// The engine maps an existing arena at its own size and ignores
    /// `size_mb`; the wrapper still passes the file's length rounded up to
    /// MiB, which is harmless. Capacity is passed as 0 (ignored). A file
    /// that is not an arena is refused and left as it is.
    pub fn open_read_only(path: &Path) -> Result<Arena> {
        let len = std::fs::metadata(path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.to_string_lossy())))?
            .len();
        let mib = 1024 * 1024;
        let size_mb = usize::try_from(len)
            .map(|l| (l + mib - 1) / mib)
            .unwrap_or(1)
            .max(1);
        Arena::open(path, size_mb, 0, false, true)
    }

    /// Full mirror of `aprn_arena_open` (apeiron_c.h:83-87): create or open
    /// an arena file with explicit flags. `create` creates the file when
    /// missing; `read_only` opens without write access.
    pub fn open(
        path: &Path,
        size_mb: usize,
        entity_cap: u64,
        create: bool,
        read_only: bool,
    ) -> Result<Arena> {
        let c_path = path_to_cstring(path)?;
        let ptr = unsafe {
            ffi::aprn_arena_open(
                c_path.as_ptr(),
                size_mb,
                entity_cap,
                c_int::from(create),
                c_int::from(read_only),
            )
        };
        if ptr.is_null() {
            Err(Error::last_api())
        } else {
            Ok(Arena { ptr })
        }
    }

    /// Flushes dirty pages to disk (`aprn_arena_flush`, apeiron_c.h:90).
    pub fn flush(&self) {
        unsafe { ffi::aprn_arena_flush(self.ptr) }
    }

    /// Number of live entities (`aprn_arena_entity_count`, apeiron_c.h:96).
    pub fn entity_count(&self) -> u64 {
        unsafe { ffi::aprn_arena_entity_count(self.ptr) }
    }

    /// Entity capacity (`aprn_arena_entity_capacity`, apeiron_c.h:99).
    pub fn capacity(&self) -> u64 {
        unsafe { ffi::aprn_arena_entity_capacity(self.ptr) }
    }

    /// Embedding dimension persisted in the superblock
    /// (`aprn_arena_embedding_dim`, apeiron_c.h:102). Zero until an
    /// ingestion pipeline stores one.
    pub fn embedding_dim(&self) -> u32 {
        unsafe { ffi::aprn_arena_embedding_dim(self.ptr) }
    }

    /// Copies out the `dim`-float embedding of `entity_id`
    /// (`aprn_get_vector`, apeiron_c.h:133-136).
    ///
    /// Returns `None` when the vector is not available or the C side
    /// refuses the arguments: an id at or past the entity capacity, an
    /// offset that would wrap, a `dim` outside 1 to 2^20 or other than the
    /// arena's recorded [`Arena::embedding_dim`], or bytes past the used
    /// heap. Within those bounds the C side cannot tell a live entity from
    /// a free slot whose vector bytes were written: use ids from ingestion.
    pub fn get_vector(&self, entity_id: u64, dim: u32) -> Option<Vec<f32>> {
        if dim == 0 {
            return None;
        }
        let mut out: *const f32 = null();
        let ok = unsafe { ffi::aprn_get_vector(self.ptr, entity_id, dim, &mut out) };
        if ok == 0 {
            return None;
        }
        // The pointer targets mmap'd memory owned by this arena, so copy now.
        // Arenas written before vector blocks were aligned can place a
        // vector at any byte offset, and a slice of f32 over a misaligned
        // pointer is undefined behaviour: read the bytes and rebuild each f32.
        let bytes = unsafe { slice::from_raw_parts(out as *const u8, dim as usize * 4) };
        Some(bytes.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Copies out up to `len` bytes of the blob heap starting at `offset`
    /// (`aprn_blob_read`, apeiron_c.h:116-119).
    ///
    /// Returns `None` when no bytes are available. Note: despite the header
    /// saying the return "may be < length if near end", the engine
    /// implementation is all-or-nothing — any `offset + len` beyond the
    /// used heap yields no bytes at all, so `None` covers both "out of
    /// bounds" and "error" (the C API cannot distinguish them).
    pub fn blob_read(&self, offset: u64, len: u32) -> Option<Vec<u8>> {
        let mut out: *const core::ffi::c_void = null();
        let n = unsafe { ffi::aprn_blob_read(self.ptr, offset, len, &mut out) };
        if n == 0 {
            return None;
        }
        Some(unsafe { slice::from_raw_parts(out as *const u8, n) }.to_vec())
    }

    /// Raw handle, for the sibling wrappers (Hnsw, Pipeline) to pass to their
    /// C constructors. Not part of the public API.
    pub(crate) fn as_ptr(&self) -> *mut ffi::aprn_arena_t {
        self.ptr
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // Exactly-once: self.ptr is private, only constructed non-null by
        // Arena::open, and Drop cannot run twice for one value.
        unsafe { ffi::aprn_arena_destroy(self.ptr) };
        self.ptr = null_mut();
    }
}

/// Converts a path for the C API, which takes null-terminated UTF-8.
pub(crate) fn path_to_cstring(path: &Path) -> Result<CString> {
    let s = path.to_str().ok_or_else(|| {
        Error::NonUtf8(path.to_string_lossy().into_owned())
    })?;
    Ok(CString::new(s)?)
}
