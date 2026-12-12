// tests/arena_lifecycle.rs
// ============================================================================
// Arena lifecycle, metadata, blob access, persistence.
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::TempDir;

#[test]
fn version_has_semver_shape() {
    let v = version();
    assert!(!v.is_empty(), "version string should not be empty");
    assert!(v.contains('.'), "expected major.minor.patch, got {v:?}");
}

#[test]
fn fresh_arena_metadata() {
    let tmp = TempDir::new("arena-meta");
    let path = tmp.arena_path();

    let arena = Arena::create(&path, 8, 1024).expect("create arena");
    assert_eq!(arena.entity_count(), 0);
    assert_eq!(arena.capacity(), 1024);
    assert_eq!(arena.embedding_dim(), 0); // no ingestion yet
    arena.flush();
    drop(arena);

    // Metadata persists across a read-only reopen.
    let ro = Arena::open_read_only(&path).expect("reopen read-only");
    assert_eq!(ro.capacity(), 1024);
    assert_eq!(ro.embedding_dim(), 0);
    assert_eq!(ro.entity_count(), 0);
}

#[test]
fn create_opens_an_existing_file() {
    // The C `create` flag means create-*if-missing*: creating over an
    // existing file just opens it (verified against the header docs).
    let tmp = TempDir::new("arena-exists");
    let path = tmp.arena_path();
    let a = Arena::create(&path, 8, 1024).expect("first create");
    assert_eq!(a.capacity(), 1024);
    drop(a);

    let b = Arena::create(&path, 8, 2048).expect("create over existing opens it");
    assert_eq!(b.capacity(), 1024, "capacity comes from the file, not the args");
}

#[test]
fn open_missing_without_create_is_error() {
    let tmp = TempDir::new("arena-missing");
    let path = tmp.path().join("missing.aprn");
    let err = Arena::open(&path, 8, 1024, false, false).unwrap_err();
    assert!(
        matches!(err, Error::LastApi(ref m) if !m.is_empty()),
        "expected LastApi with a message, got {err:?}"
    );
}

#[test]
fn fresh_arena_has_no_vectors_or_blobs() {
    let tmp = TempDir::new("arena-empty");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");

    assert_eq!(arena.get_vector(0, 16), None);
    assert_eq!(arena.get_vector(0, 0), None); // dim 0 is rejected up front
    assert_eq!(arena.blob_read(0, 16), None);
    // Out-of-bounds read: no bytes, not a truncated slice (see arena.rs docs).
    assert_eq!(arena.blob_read(1 << 40, 16), None);
}

#[test]
fn create_drop_cycles_do_not_crash() {
    // Exercises the Drop -> aprn_arena_destroy path repeatedly: a double
    // destroy or a stale handle would blow up here.
    let tmp = TempDir::new("arena-cycles");
    for i in 0..8u32 {
        let path = tmp.path().join(format!("cycle-{i}.aprn"));
        let arena = Arena::create(&path, 4, 256).expect("create arena");
        drop(arena);
    }
}
