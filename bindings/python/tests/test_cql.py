"""CQL execution through the C API executor."""

from __future__ import annotations

import pytest

import apeiron_native as ap


def test_help_without_graph():
    out = ap.cql("HELP")
    assert "Categorical Query Language" in out


def test_stats_with_graph():
    with ap.Graph(6) as graph:
        graph.add_edge(0, 1, 0.9, 0.5)
        graph.add_edge(1, 2, 0.8, 0.4)
        assert graph.num_edges == 4  # add_edge stores both directions
        out = ap.cql("STATS", graph=graph)
        assert "Graph Statistics:" in out
        assert "Nodes:" in out
        # STATS reports the undirected edge count (num_edges / 2)
        edges_line = next(l for l in out.splitlines() if "Edges:" in l)
        assert "2" in edges_line


def test_select_edges(ingested):
    arena, chunks = ingested
    with ap.Graph(arena.entity_count) as graph:
        graph.add_edge(0, 1, 0.75, 0.25)
        out = ap.cql("SELECT * FROM edges", graph=graph)
        assert "1 edge(s) matched" in out
        assert "original" in out.lower()


def test_nearest_with_hnsw(ingested):
    """NEAREST resolves through the HNSW index when a handle is passed."""
    arena, chunks = ingested
    with ap.Graph(arena.entity_count) as graph, \
         ap.Hnsw(arena, arena.embedding_dim) as idx:
        out = ap.cql("NEAREST 0 k=2", graph=graph, hnsw=idx)
        first = out.splitlines()[0]
        assert "0" in first  # the queried node id echoes back


def test_search_without_embedding_callback_is_graceful(ingested):
    """SEARCH needs a text->vector callback the C ABI does not expose
    yet; the executor reports it in the result text instead of crashing
    (nanobind upgrade path — see package docstring)."""
    arena, _ = ingested
    with ap.Graph(arena.entity_count) as graph, \
         ap.Hnsw(arena, arena.embedding_dim) as idx:
        out = ap.cql("SEARCH 'fox'", graph=graph, hnsw=idx)
        assert "No embedding provider" in out


def test_invalid_query_reports_parse_error():
    """Parse errors come back as formatted result text ("Error: ..."),
    not as NULL — the C API's error channel for CQL."""
    out = ap.cql("THIS IS NOT CQL")
    assert out.startswith("Error: parse error")
