// tests/pipeline_ingest.rs
// ============================================================================
// Ingestion pipelines: stub, file-backed and external embedders, persistence.
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::{make_prose_text, TempDir};

#[test]
fn stub_pipeline_ingests_and_persists() {
    let tmp = TempDir::new("pipe-stub");
    let path = tmp.arena_path();
    let arena = Arena::create(&path, 8, 1024).expect("create arena");

    let mut pipeline =
        Pipeline::create_stub(&arena, 16, 256, 5).expect("stub pipeline");
    let txt = tmp.write("input.txt", &make_prose_text(4000));
    let stats = pipeline.ingest_file(&txt).expect("ingest");

    assert!(stats.chunks >= 6, "expected >= 6 chunks, got {stats:?}");
    assert_eq!(stats.hnsw_nodes, stats.chunks, "one HNSW node per chunk");
    assert_eq!(arena.entity_count(), stats.chunks as u64);
    assert_eq!(arena.embedding_dim(), 16, "persisted by the pipeline");

    // The stub embedder produces unit-norm vectors.
    let v = arena.get_vector(0, 16).expect("entity 0 vector");
    assert_eq!(v.len(), 16);
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-3,
        "stub vectors are unit-norm, got norm {norm}"
    );

    drop(pipeline);
    arena.flush();
    let count = arena.entity_count();
    drop(arena);

    // Everything above persisted: reopen read-only and read it back.
    let ro = Arena::open_read_only(&path).expect("reopen read-only");
    assert_eq!(ro.entity_count(), count);
    assert_eq!(ro.embedding_dim(), 16);
    assert_eq!(ro.get_vector(0, 16).expect("vector after reopen"), v);
}

#[test]
fn stub_pipeline_ingest_missing_file_is_error() {
    let tmp = TempDir::new("pipe-miss");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");
    let mut pipeline =
        Pipeline::create_stub(&arena, 16, 256, 5).expect("stub pipeline");

    let missing = tmp.path().join("does-not-exist.txt");
    let err = pipeline.ingest_file(&missing).unwrap_err();
    assert!(
        matches!(err, Error::LastApi(ref m) if !m.is_empty()),
        "expected LastApi with a message, got {err:?}"
    );
}

#[test]
fn file_embeddings_pipeline_ingests() {
    let tmp = TempDir::new("pipe-file");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");

    // Documented format: u32 count, u32 dim, count*dim LE floats.
    let count: u32 = 64;
    let dim: u32 = 8;
    let mut bin: Vec<u8> = Vec::new();
    bin.extend_from_slice(&count.to_le_bytes());
    bin.extend_from_slice(&dim.to_le_bytes());
    for j in 0..(count * dim) {
        let value = ((j % 17) as i32 - 8) as f32 * 0.125;
        bin.extend_from_slice(&value.to_le_bytes());
    }
    let vecs = tmp.write_bytes("vecs.bin", &bin);
    let txt = tmp.write("input.txt", &make_prose_text(4000));

    // A non-zero embed_dim disagreeing with the file header is rejected.
    let err = Pipeline::create_file(&arena, &vecs, 16, 256, 5).unwrap_err();
    assert!(
        matches!(err, Error::LastApi(ref m) if m.contains("mismatch")),
        "expected a dim-mismatch message, got {err:?}"
    );

    // embed_dim 0 accepts the file's declaration (8).
    let mut pipeline =
        Pipeline::create_file(&arena, &vecs, 0, 256, 5).expect("file pipeline");
    let stats = pipeline.ingest_file(&txt).expect("ingest");
    assert!(stats.chunks > 0);
    assert_eq!(stats.hnsw_nodes, stats.chunks);
    assert_eq!(arena.embedding_dim(), 8);
}

#[test]
fn external_embedder_pipeline_ingests() {
    let tmp = TempDir::new("pipe-ext");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");

    // Oneshot protocol: the engine runs `command < chunk-file` and parses
    // embed_dim ASCII floats from stdout. Echoing 16 constants qualifies.
    let command = "echo 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5";
    let mut pipeline =
        Pipeline::create_external(&arena, command, 16, 256, 5).expect("external pipeline");
    let txt = tmp.write("input.txt", &make_prose_text(4000));

    let stats = pipeline.ingest_file(&txt).expect("ingest");
    assert!(stats.chunks > 0);
    assert_eq!(stats.hnsw_nodes, stats.chunks);
    assert_eq!(arena.embedding_dim(), 16);
}

#[test]
fn external_pipeline_rejects_empty_command() {
    let tmp = TempDir::new("pipe-extempty");
    let arena = Arena::create(&tmp.arena_path(), 8, 1024).expect("create arena");
    let err = Pipeline::create_external(&arena, "", 16, 256, 5).unwrap_err();
    assert!(
        matches!(err, Error::LastApi(ref m) if !m.is_empty()),
        "expected LastApi for empty command, got {err:?}"
    );
}

#[test]
fn pipeline_and_arena_drop_order_is_safe() {
    // The pipeline borrows the arena, so an explicit `drop(arena)` while
    // the pipeline is alive is a compile error, and at scope end locals drop
    // in reverse declaration order — the arena is necessarily declared
    // first (the pipeline constructor needs it), so it is destroyed
    // last. This exercises exactly that common pattern.
    let tmp = TempDir::new("pipe-borrow");
    let arena = Arena::create(&tmp.arena_path(), 4, 256).expect("create arena");
    let pipeline = Pipeline::create_stub(&arena, 16, 256, 5).expect("stub pipeline");
    drop(pipeline);
}
