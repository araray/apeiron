// bindings/rust/examples/ingest_and_query.rs
// ============================================================================
// End-to-end: ingest a text file into an arena, attach to the HNSW index
// the pipeline built, search by vector, and run vector-aware CQL.
//
// Run (after building libapeiron.so; see README.md):
//   cargo run --example ingest_and_query
// ============================================================================

use apeiron::prelude::*;

/// Small deterministic corpus (prose-like, so the chunker behaves like real
/// text).
fn sample_text(approx_chars: usize) -> String {
    let words = [
        "the", "arena", "stores", "vector", "embeddings", "for",
        "semantic", "search", "and", "graph", "discovery", "across",
        "chunks", "of", "text",
    ];
    let mut text = String::new();
    let mut i = 0usize;
    while text.len() < approx_chars {
        text += words[i % words.len()];
        text.push(' ');
        i += 1;
    }
    text
}

fn main() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("apeiron-rust-eg2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("creating example temp dir");
    let arena_path = dir.join("demo.aprn");
    let text_path = dir.join("input.txt");
    std::fs::write(&text_path, sample_text(4000)).expect("writing example input");

    // 1. Ingest: entities, vectors and a persisted HNSW index land in the
    //    arena; the pipeline borrows it, so drop the pipeline before
    //    handing the arena around further.
    let arena = Arena::create(&arena_path, 8, 1024)?;
    let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5)?;
    let stats = pipeline.ingest_file(&text_path)?;
    drop(pipeline);
    println!(
        "ingested: chunks={} hnsw_nodes={} entities={}",
        stats.chunks,
        stats.hnsw_nodes,
        arena.entity_count()
    );

    // 2. Attach to the index the pipeline built and search by vector.
    let hnsw = Hnsw::create(&arena, 16, 0, 0, 0)?;
    println!("hnsw: nodes={} dim={}", hnsw.node_count(), hnsw.dim());

    let query = arena
        .get_vector(0, 16)
        .expect("entity 0 must have a vector after ingestion");
    println!("\nnearest neighbours of entity 0:");
    for hit in hnsw.search(&query, 3)? {
        println!("  entity {:>3} at distance {:.4}", hit.entity_id, hit.distance);
    }

    // 3. Vector-aware CQL: NEAREST goes through the HNSW index.
    let graph = Graph::create(arena.entity_count() as u32)?;
    println!("\n--- NEAREST 0 k=3 ---");
    println!("{}", cql::execute("NEAREST 0 k=3", Some(&graph), Some(&hnsw))?);

    println!("\n--- STATS ---");
    println!("{}", cql::execute("STATS", Some(&graph), Some(&hnsw))?);

    arena.flush();
    println!("arena written to {}", arena_path.display());
    Ok(())
}
