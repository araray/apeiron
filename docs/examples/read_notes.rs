// Use as src/main.rs with the local apeiron crate as a path dependency.
use apeiron::prelude::*;
use std::path::Path;

fn main() -> Result<()> {
    let file = std::env::args().nth(1).expect("pass the field notes path");
    let arena = Arena::open_read_only(Path::new(&file))?;
    let dim = arena.embedding_dim();
    assert_eq!((arena.entity_count(), dim), (12, 8));
    let index = Hnsw::create(&arena, dim, 0, 0, 0)?;
    let query = arena.get_vector(0, dim).expect("entity 0 needs a vector");
    for hit in index.search(&query, 3)? {
        println!("entity={} distance={:.5}", hit.entity_id, hit.distance);
    }
    let graph = Graph::create(arena.entity_count() as u32)?;
    println!("{}", cql::execute("NEAREST 0 k=3", Some(&graph), Some(&index))?);
    Ok(())
}
