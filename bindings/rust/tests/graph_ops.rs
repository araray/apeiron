// tests/graph_ops.rs
// ============================================================================
// Graph: nodes, undirected edges, degrees, bounds checking.
// ============================================================================

mod common;

use apeiron::prelude::*;

#[test]
fn empty_graph_reports_zeroes() {
    let g = Graph::create(5).expect("create graph");
    assert_eq!(g.num_nodes(), 5);
    assert_eq!(g.num_edges(), 0);
    assert_eq!(g.degree(0), 0);
    assert_eq!(g.degree(4), 0);
}

#[test]
fn add_edge_updates_degrees_and_counts() {
    let mut g = Graph::create(5).expect("create graph");

    // Undirected: one call stores both directions.
    g.add_edge(0, 1, 1.0, 0.5).expect("add edge");
    assert_eq!(g.degree(0), 1);
    assert_eq!(g.degree(1), 1);
    assert_eq!(g.num_edges(), 2);

    g.add_edge(1, 2, 0.75, 0.9).expect("add edge");
    assert_eq!(g.degree(1), 2);
    assert_eq!(g.degree(2), 1);
    assert_eq!(g.num_edges(), 4);
    assert_eq!(g.degree(3), 0, "untouched node");

    // Out-of-range degree reads are defined by the C++ side: degree 0.
    assert_eq!(g.degree(999), 0);
}

#[test]
fn add_edge_rejects_out_of_range_nodes() {
    let mut g = Graph::create(3).expect("create graph");

    let err = g.add_edge(3, 0, 1.0, 1.0).unwrap_err();
    assert_eq!(err, Error::NodeOutOfRange { node: 3, num_nodes: 3 });

    let err = g.add_edge(0, 3, 1.0, 1.0).unwrap_err();
    assert_eq!(err, Error::NodeOutOfRange { node: 3, num_nodes: 3 });

    // Nothing was stored by the rejected calls.
    assert_eq!(g.num_edges(), 0);

    // Self-loops count once (the C++ side avoids double-counting them).
    g.add_edge(2, 2, 1.0, 1.0).expect("self loop");
    assert_eq!(g.degree(2), 1);
    assert_eq!(g.num_edges(), 1);
}

#[test]
fn drop_destroys_handle() {
    // A double destroy or stale use would crash here.
    for _ in 0..8 {
        let g = Graph::create(16).expect("create graph");
        drop(g);
    }
}
