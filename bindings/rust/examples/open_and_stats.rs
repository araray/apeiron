// bindings/rust/examples/open_and_stats.rs
// ============================================================================
// Open an arena, print its metadata and run CQL HELP/STATS through the
// bindings.
//
// Run (after building libapeiron.so; see README.md):
//   cargo run --example open_and_stats
// ============================================================================

use apeiron::prelude::*;

fn main() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("apeiron-rust-eg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("creating example temp dir");
    let path = dir.join("demo.aprn");

    println!("Apeiron engine version: {}", version());

    let arena = Arena::create(&path, 8, 1024)?;
    println!(
        "fresh arena: entity_count={} capacity={} embedding_dim={}",
        arena.entity_count(),
        arena.capacity(),
        arena.embedding_dim()
    );

    // HELP and STATS work without any graph/index handles.
    println!("\n--- HELP ---\n{}", cql::execute("HELP", None, None)?);

    // CQL parse errors come back inside the result string:
    println!(
        "\n--- bogus query ---\n{}",
        cql::execute("BOGUS", None, None)?
    );

    arena.flush();
    println!("\narena written to {}", path.display());
    println!("inspect it with: aprn info {}", path.display());
    Ok(())
}
