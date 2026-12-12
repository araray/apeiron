// tests/hnsw_search.rs
// ============================================================================
// HNSW index: insert failure path, attach-after-ingest, search semantics.
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::ingest_fixture;

#[test]
fn insert_without_vectors_fails() {
    // A fresh arena has no vectors, and aprn_hnsw_insert needs the
    // entity's vector to exist. Through the pure C API this is the only
    // reachable insert outcome on a never-ingested arena (the pipeline
    // pre-populates the persisted index on any ingest).
    let tmp = common::TempDir::new("hnsw-novec");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");
    let mut hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("fresh index");
    assert_eq!(hnsw.node_count(), 0);

    let err = hnsw.insert(0).unwrap_err();
    // The C side returns UINT32_MAX without setting aprn_last_error on
    // this path, so the message is a placeholder.
    assert!(matches!(err, Error::LastApi(_)), "got {err:?}");
}

#[test]
fn create_rejects_conflicting_dim_on_ingested_arena() {
    // Attaching to the persisted index with a different `dim` would make
    // the C side read out of bounds at search time; the wrapper refuses.
    let (arena, _stats) = ingest_fixture();
    assert_eq!(arena.embedding_dim(), 16);
    let err = Hnsw::create(&arena, 8, 0, 0, 0).unwrap_err();
    assert!(
        matches!(err, Error::DimensionMismatch { expected: 16, provided: 8 }),
        "got {err:?}"
    );
}

#[test]
fn attach_and_search_after_ingest() {
    let (arena, stats) = ingest_fixture();
    assert!(stats.chunks >= 6);

    // Attaches to the index the pipeline built; its nodes already exist.
    let hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("attach index");
    assert_eq!(hnsw.node_count() as u64, arena.entity_count());
    assert_eq!(hnsw.dim(), 16);

    // Search with entity 0's own vector: the self-match is nearest.
    let query = arena.get_vector(0, 16).expect("entity 0 vector");
    let hits = hnsw.search(&query, 5).expect("search");
    assert_eq!(hits.len(), 5);
    assert!(
        hits[0].distance < 1e-3,
        "self-match should be near-zero, got {:?}",
        hits[0]
    );
    assert!(
        hits.iter().any(|h| h.entity_id == 0 && h.distance < 1e-3),
        "entity 0 should appear with near-zero distance: {hits:?}"
    );
    // Results are ordered by non-decreasing distance.
    for pair in hits.windows(2) {
        assert!(pair[0].distance <= pair[1].distance, "unsorted: {hits:?}");
    }

    // Asking for more neighbours than the index holds returns them all.
    let all = hnsw.search(&query, 1000).expect("search");
    assert_eq!(all.len(), hnsw.node_count() as usize);

    // k = 0 returns nothing without calling into the engine.
    assert_eq!(hnsw.search(&query, 0).expect("search"), Vec::new());

    // Wrong-length queries are rejected before any FFI call.
    let short = vec![0.0f32; 4];
    let err = hnsw.search(&short, 5).unwrap_err();
    assert!(
        matches!(err, Error::DimensionMismatch { expected: 16, provided: 4 }),
        "got {err:?}"
    );
}

#[test]
fn search_hits_carry_real_entity_ids() {
    let (arena, _stats) = ingest_fixture();
    let hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("attach index");

    // Every hit must reference a live entity that actually has a vector.
    let n = arena.entity_count();
    for hit in hnsw
        .search(&arena.get_vector(0, 16).expect("vector"), 1000)
        .expect("search")
    {
        assert!(hit.entity_id < n, "hit {hit:?} outside live entity range");
        assert!(
            arena.get_vector(hit.entity_id, 16).is_some(),
            "hit {hit:?} has no vector"
        );
    }
}
