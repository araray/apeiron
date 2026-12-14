// tests/cql_stats.rs
// ============================================================================
// CQL execution: HELP/STATS without handles, stats over a graph, parse errors,
// and the vector-aware end-to-end wiring (NEAREST/SEARCH through HNSW).
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::ingest_fixture;

#[test]
fn help_works_without_handles() {
    let out = cql::execute("HELP", None, None).expect("HELP");
    assert!(!out.is_empty(), "HELP output should not be empty");
    assert!(out.contains("SELECT"), "HELP should mention SELECT:\n{out}");
}

#[test]
fn stats_returns_nonempty_string() {
    let mut graph = Graph::create(10).expect("create graph");
    graph.add_edge(0, 1, 1.0, 0.5).expect("add edge");

    let out = cql::execute("STATS", Some(&graph), None).expect("STATS");
    assert!(!out.is_empty(), "STATS output should not be empty");
    assert!(out.contains("Nodes:"), "STATS should report node count:\n{out}");
    assert!(
        out.lines().any(|l| l.contains("Nodes:") && l.contains("10")),
        "STATS should mention the 10 nodes:\n{out}"
    );
}

#[test]
fn parse_errors_come_back_as_strings() {
    // The executor formats parse errors into the result string rather
    // than failing the call, so this is Ok(...) with an Error: prefix.
    let out = cql::execute("BOGUS", None, None).expect("expected Ok");
    assert!(
        out.contains("Error: parse error"),
        "expected a formatted parse error, got:\n{out}"
    );
}

#[test]
fn search_reports_missing_embedding_provider() {
    // The C ABI has no text→vector embedding callback yet, so SEARCH
    // degrades gracefully per the header docs.
    let (arena, _stats) = ingest_fixture();
    let n = arena.entity_count() as u32;
    let graph = Graph::create(n).expect("create graph");
    let hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("attach index");

    let out = cql::execute("SEARCH \"cluster collapse\" k=3", Some(&graph), Some(&hnsw))
        .expect("SEARCH");
    assert!(out.contains("Error:"), "expected an error report:\n{out}");
    assert!(
        out.to_lowercase().contains("embedding"),
        "expected the embedding-provider message:\n{out}"
    );
}

#[test]
fn end_to_end_nearest_uses_hnsw() {
    let (arena, stats) = ingest_fixture();
    assert!(stats.chunks >= 6, "fixture needs room for k=5 neighbours");
    let n = arena.entity_count() as u32;

    // The graph has no edges, so the unwired fallback would report
    // "0 neighbor(s)"; a wired HNSW must produce real neighbours.
    let graph = Graph::create(n).expect("create graph");
    let hnsw = Hnsw::create(&arena, 16, 0, 0, 0).expect("attach index");

    let stats_out = cql::execute("STATS", Some(&graph), Some(&hnsw)).expect("STATS");
    assert!(stats_out.contains("Nodes:"));

    let nearest =
        cql::execute("NEAREST 0 k=5", Some(&graph), Some(&hnsw)).expect("NEAREST");
    assert!(
        nearest.starts_with("5 nearest of 0"),
        "unexpected NEAREST output:\n{nearest}"
    );
    assert!(
        !nearest.contains("neighbor(s)"),
        "wired NEAREST should not fall back to edge neighbours:\n{nearest}"
    );
}

#[test]
fn effects_mask_refuses_before_running() {
    // Spec v1.1 INT-02 / T17: inspection only refuses PREDICT (it would
    // change the working graph) and leaves the graph as it was.
    let mut graph = Graph::create(4).expect("create graph");
    graph.add_edge(0, 1, 1.0, 0.5).expect("add edge");
    graph.add_edge(1, 2, 1.0, 0.5).expect("add edge");

    let refused = cql::execute_with_effects(
        "PREDICT threshold=0 max=5", Some(&graph), None, cql::Effects::NONE)
        .expect("expected Ok");
    assert!(refused.starts_with("Error"), "expected a refusal:\n{refused}");
    assert!(refused.contains("session_graph"), "names the effect:\n{refused}");

    let read = cql::execute_with_effects("STATS", Some(&graph), None, cql::Effects::NONE)
        .expect("STATS");
    assert!(read.contains("Nodes:"), "a read still runs:\n{read}");

    let granted = cql::execute_with_effects(
        "PREDICT threshold=0 max=5", Some(&graph), None,
        cql::Effects::SESSION_GRAPH | cql::Effects::LABELS)
        .expect("PREDICT");
    assert!(!granted.starts_with("Error"), "granted runs:\n{granted}");
}
