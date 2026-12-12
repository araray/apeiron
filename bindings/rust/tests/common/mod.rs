// tests/common/mod.rs
// ============================================================================
// Shared helpers for the bindings' integration tests (not a test target
// itself; each tests/*.rs does `mod common;`). Not every test binary uses
// every helper, hence the dead_code allowance.
// ============================================================================

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A unique temporary directory removed on drop (a no-dependency stand-in
/// for the `tempfile` crate). Best-effort cleanup: a panic mid-test may
/// leave the directory behind in the system temp dir.
pub struct TempDir(PathBuf);

impl TempDir {
    /// Creates the directory under the system temp dir.
    pub fn new(tag: &str) -> TempDir {
        let nanos: u64 = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("apeiron-rust-{}-{}-{}", tag, std::process::id(), nanos.wrapping_add(n)));
        std::fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("creating {}: {e}", path.display()));
        TempDir(path)
    }

    /// The directory path.
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Path of a fresh arena file inside the directory.
    pub fn arena_path(&self) -> PathBuf {
        self.path().join("test.aprn")
    }

    /// Writes a text file and returns its path.
    pub fn write(&self, name: &str, contents: &str) -> PathBuf {
        self.write_bytes(name, contents.as_bytes())
    }

    /// Writes a binary file and returns its path.
    pub fn write_bytes(&self, name: &str, contents: &[u8]) -> PathBuf {
        let path = self.path().join(name);
        std::fs::write(&path, contents)
            .unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic prose-like filler (word-separated, so the chunker's
/// word-boundary logic behaves like real text). Mirrors the generator in
/// tests/test_c_api.cpp so the bindings exercise the same fixtures.
pub fn make_prose_text(approx_chars: usize) -> String {
    const WORDS: [&str; 15] = [
        "arena", "vector", "graph", "entity", "cluster", "node", "edge",
        "search", "embed", "index", "chunk", "blob", "query", "hnsw",
        "community",
    ];
    let mut text = String::new();
    let mut seed: u32 = 1234567;
    while text.len() < approx_chars {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        text += WORDS[((seed >> 16) % 15) as usize];
        text.push(' ');
    }
    text
}

/// Ingests `make_prose_text(4000)` into a fresh arena via the stub pipeline
/// and returns the arena plus the ingestion stats. This is the fixture
/// the C++ C API tests use (>= 6 chunks, embedding dim 16).
pub fn ingest_fixture() -> (apeiron::arena::Arena, apeiron::pipeline::IngestStats) {
    let tmp = TempDir::new("fixture");
    let arena = apeiron::arena::Arena::create(&tmp.arena_path(), 8, 1024)
        .expect("creating fixture arena");
    let txt = tmp.write("input.txt", &make_prose_text(4000));
    let mut pipeline =
        apeiron::pipeline::Pipeline::create_stub(&arena, 16, 256, 5).expect("stub pipeline");
    let stats = pipeline.ingest_file(&txt).expect("ingesting fixture");
    // End the pipeline's borrow of the arena before handing the arena out.
    drop(pipeline);
    // Leak the TempDir on purpose: the arena file must outlive this helper
    // (the arena reads it lazily through mmap). It lands in the system
    // temp dir; test-process lifetimes make that harmless.
    std::mem::forget(tmp);
    (arena, stats)}
