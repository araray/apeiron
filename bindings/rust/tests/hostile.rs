// tests/hostile.rs
// ============================================================================
// Hostile arguments through the safe wrappers (spec T17, waves 194-197):
// each call returns `None` or an `Err` that names the reason, and leaves the
// arena or file as it was. None of them may crash, hang or answer wrongly.
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::{ingest_fixture, TempDir};

#[test]
fn vector_reads_refuse_ids_and_dimensions_that_miss_the_vector() {
    let (arena, _stats) = ingest_fixture();
    let dim = arena.embedding_dim();
    assert_eq!(dim, 16);
    assert_eq!(arena.get_vector(0, dim).map(|v| v.len()), Some(16));
    // base + id * dim * 4 wrapped to vector 0 for 2^58 and 2^59.
    for id in [1u64 << 58, 1 << 59, arena.capacity(), u64::MAX] {
        assert_eq!(arena.get_vector(id, dim), None, "id {id}");
    }
    // Another dimension read across vector boundaries.
    for d in [8u32, 17, (1 << 20) + 1, u32::MAX] {
        assert_eq!(arena.get_vector(0, d), None, "dim {d}");
    }
}

#[test]
fn blob_reads_whose_end_would_wrap_are_empty() {
    let (arena, _stats) = ingest_fixture();
    assert!(arena.blob_read(0, 4).is_some());
    for offset in [u64::MAX, u64::MAX - 3, 1 << 63] {
        assert_eq!(arena.blob_read(offset, 16), None, "offset {offset}");
    }
}

#[test]
fn hnsw_inserts_name_why_they_fail() {
    let (arena, _stats) = ingest_fixture();
    let mut hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("attach");
    let nodes = hnsw.node_count();
    let cap = arena.capacity();
    for id in [cap, u64::MAX] {
        let err = hnsw.insert(id).unwrap_err();
        assert_eq!(
            err,
            Error::LastApi(format!("entity {id} is past the arena's capacity of {cap}")),
        );
    }
    // A free slot below the capacity has no vector (it used to say "full").
    let err = hnsw.insert(cap - 1).unwrap_err();
    assert_eq!(err, Error::LastApi(format!("entity {} has no vector", cap - 1)));
    assert_eq!(hnsw.node_count(), nodes);
    assert!(matches!(Hnsw::create(&arena, 8, 0, 0, 0), Err(Error::DimensionMismatch { .. })));
}

#[test]
fn graphs_refuse_sizes_past_the_ceiling_and_edges_past_the_nodes() {
    match Graph::create((1 << 28) + 1) {
        Err(Error::LastApi(msg)) => assert!(msg.contains("at most"), "{msg}"),
        other => panic!("a graph past 2^28 nodes was made: {:?}", other.map(|g| g.num_nodes())),
    }
    let mut g = Graph::create(4).expect("small graph");
    assert!(matches!(g.add_edge(0, 9, 1.0, 1.0), Err(Error::NodeOutOfRange { node: 9, num_nodes: 4 })));
    assert!(matches!(g.add_edge(u32::MAX, 0, 1.0, 1.0), Err(Error::NodeOutOfRange { .. })));
    assert_eq!(g.degree(0), 0);
}

#[test]
fn a_file_that_is_not_an_arena_is_refused_and_kept() {
    let tmp = TempDir::new("foreign");
    let notes = tmp.write("notes.txt", "my notes");
    // create = true formatted it before wave 196.
    let err = Arena::create(&notes, 8, 1024).map(|_| ()).unwrap_err();
    assert!(matches!(&err, Error::LastApi(m) if m.contains("not an Apeiron arena")), "{err:?}");
    assert!(Arena::open_read_only(&notes).is_err());
    assert_eq!(std::fs::read_to_string(&notes).unwrap(), "my notes");
    // Capacity 0 makes no file.
    let fresh = tmp.path().join("c0.aprn");
    assert!(Arena::create(&fresh, 8, 0).is_err());
    assert!(!fresh.exists());
}

#[test]
fn reopening_an_arena_keeps_its_size() {
    let tmp = TempDir::new("size");
    let path = tmp.arena_path();
    {
        let arena = Arena::create(&path, 8, 1024).expect("create");
        arena.flush();
    }
    let size = std::fs::metadata(&path).unwrap().len();
    for mb in [1usize, 64] {
        let arena = Arena::open(&path, mb, 0, true, false).expect("reopen");
        assert_eq!(arena.capacity(), 1024);
    }
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
}
