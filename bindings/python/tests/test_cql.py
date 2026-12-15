"""CQL through the nanobind Executor: run() returns a QueryResult
with structured Python rows (dicts per row kind), not formatted text."""

from __future__ import annotations

import numpy as np
import pytest

import apeiron_native as ap

EDGE_KEYS = {"source", "target", "weight", "conductivity", "type", "key", "suppressed", "assertions"}
NODE_KEYS = {"node_id", "degree", "community", "ch_score",
            "text_snippet", "ref"}


def _embed(text):
    """Deterministic byte-hash embedding: stable, dim 8, no network."""
    b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    v = np.zeros(8, dtype="<f4")
    n = min(len(b), 8)
    v[:n] = (b[:n] / 255.0) * 2 - 1
    return v


def test_stats_reports_graph_statistics():
    graph = ap.Graph()
    graph.ensure_nodes(6)
    graph.add_edge(0, 1, 0.9, 0.5)
    graph.add_edge(1, 2, 0.8, 0.4)
    ex = ap.Executor(graph)
    r = ex.run("STATS")
    assert r.success
    assert r.rows is None  # STATS is a text report, no row payload
    assert "Graph Statistics:" in r.message
    assert "Nodes:" in r.message
    # STATS reports the undirected edge count (num_edges / 2)
    edges_line = next(l for l in r.message.splitlines() if "Edges:" in l)
    assert "2" in edges_line


def test_select_edges_returns_row_dicts():
    """add_edge stores two symmetric half-edges (num_edges counts both);
    SELECT emits one row per undirected pair, as a dict per edge."""
    graph = ap.Graph()
    graph.ensure_nodes(3)
    assert graph.add_edge(0, 1, 0.9, 0.5)
    assert graph.add_edge(1, 2, 0.8, 0.4)
    assert graph.num_edges == 4

    r = ap.Executor(graph).run("SELECT * FROM edges")
    assert r.success
    assert "2 edge(s) matched" in r.message
    assert isinstance(r.rows, list) and len(r.rows) == 2
    pairs = {frozenset((e["source"], e["target"])) for e in r.rows}
    assert pairs == {frozenset((0, 1)), frozenset((1, 2))}
    for e in r.rows:
        assert set(e) == EDGE_KEYS
        assert e["type"].lower() == "original"
    assert {round(e["weight"], 2) for e in r.rows} == {0.9, 0.8}


def test_nearest_uses_hnsw_and_arena(ingested_path):
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)
    graph = ap.Graph()
    graph.ensure_nodes(chunks)
    ex = ap.Executor(graph, hnsw=idx, arena=arena)
    r = ex.run("NEAREST 0 k=2")
    assert r.success
    assert isinstance(r.rows, list) and len(r.rows) == 2
    assert all(set(row) == NODE_KEYS for row in r.rows)
    # the queried node id echoes in the formatted report
    assert "0" in r.format()


def test_search_without_embed_is_graceful(ingested_path):
    """SEARCH needs a text->vector provider; without one the result is a
    structured failure, not a crash (the nanobind upgrade path for the
    CQL SEARCH statement)."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)
    graph = ap.Graph()
    graph.ensure_nodes(chunks)
    r = ap.Executor(graph, hnsw=idx, arena=arena).run("SEARCH 'fox'")
    assert r.success is False
    assert "No embedding provider" in r.message
    assert "No embedding provider" in r.format()


def test_search_with_python_embed_callback(ingested_path):
    """The Python embedding callback drives CQL SEARCH end to end."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)
    graph = ap.Graph()
    graph.ensure_nodes(chunks)
    ex = ap.Executor(graph, hnsw=idx, arena=arena,
                    embed=_embed, embed_dim=8)
    r = ex.run("SEARCH 'fox'")
    assert r.success
    assert isinstance(r.rows, list) and len(r.rows) > 0
    assert all(set(row) == NODE_KEYS for row in r.rows)
    assert "SEARCH" in r.message and "fox" in r.message


def test_search_with_bad_embed_callback_raises(ingested_path):
    """A wrong-length callback value is a caller error: ValueError with
    the callback contract in the message, raised out of run()."""
    path, chunks = ingested_path
    arena = ap.HyperArena(path)
    idx = ap.HNSWIndex(arena)
    graph = ap.Graph()
    graph.ensure_nodes(chunks)
    ex = ap.Executor(graph, hnsw=idx, arena=arena,
                    embed=lambda text: [0.1, 0.2], embed_dim=8)
    with pytest.raises(ValueError, match="embedding callback"):
        ex.run("SEARCH 'fox'")


def test_parse_error_is_a_failed_result():
    r = ap.Executor(ap.Graph()).run("THIS IS NOT CQL")
    assert r.success is False
    assert "parse error" in r.message


def test_format_json_is_nonempty_text():
    r = ap.Executor(ap.Graph()).run("STATS")
    assert isinstance(r.format_json(), str) and r.format_json()


def test_homology_and_pathfind_report_status():
    """Spec v1.1 TDA-01 / PHY: both kernels say what they computed."""
    graph = ap.Graph()
    graph.ensure_nodes(4)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):  # a square, no diagonals
        graph.add_edge(a, b, 1.0, 1.0)
    ex = ap.Executor(graph)

    h = ex.run("HOMOLOGY")
    assert h.success, h.message
    row = h.rows if isinstance(h.rows, dict) else h.rows[0]
    assert row["status"] == "complete"
    assert row["input_space"] == "graph edges (flag complex)"
    assert row["edges"] == 4          # only real edges enter
    assert row["betti_1"] == 1        # the open square keeps its loop

    p = ex.run("PATHFIND 0 TO 2")
    assert p.success, p.message
    prow = p.rows if isinstance(p.rows, dict) else p.rows[0]
    assert prow["status"] == "found"
    assert prow["hops"] == 2

    bad = ex.run("PATHFIND 0 TO 2 decay=0.1")
    assert not bad.success
    assert "eta=" in bad.message


def test_pathfind_modes_report_steps_costs_and_alternatives():
    """Spec v1.1 Part 11: the mode names the objective; flow stays the default."""
    graph = ap.Graph()
    graph.ensure_nodes(4)
    for a, b, w, l in [(0, 1, 1.0, 1.0), (1, 3, 1.0, 1.0), (0, 2, 0.5, 1.5), (2, 3, 0.5, 1.5)]:
        graph.add_edge(a, b, w, l)
    ex = ap.Executor(graph)

    s = ex.run("PATHFIND 0 TO 3 mode=shortest")
    assert s.success, s.message
    row = s.rows if isinstance(s.rows, dict) else s.rows[0]
    assert row["mode"] == "shortest" and row["cost_model"] == "length"
    assert row["path"] == [0, 1, 3] and row["cost"] == 2.0 and row["bottleneck"] == 1.0
    assert [st["target"] for st in row["steps"]] == [1, 3]
    assert len(row["steps"][0]["key"]) == 16

    w = ex.run("PATHFIND 0 TO 3 mode=widest")
    wrow = w.rows if isinstance(w.rows, dict) else w.rows[0]
    assert wrow["path"] == [0, 1, 3] and wrow["cost_model"] == "capacity"

    a = ex.run("PATHFIND 0 TO 3 mode=alternatives k=5")
    arow = a.rows if isinstance(a.rows, dict) else a.rows[0]
    assert arow["exact"] is True
    assert [r["cost"] for r in arow["routes"]] == [2.0, 3.0]
    assert arow["routes"][1]["overlap"] == 0.0

    same = ex.run("PATHFIND 2 TO 2 mode=shortest")
    srow = same.rows if isinstance(same.rows, dict) else same.rows[0]
    assert srow["status"] == "identical" and srow["path"] == [2] and srow["bottleneck"] is None

    assert not ex.run("PATHFIND 0 TO 3 mode=shortest iterations=5").success
    flow = ex.run("PATHFIND 0 TO 3")
    frow = flow.rows if isinstance(flow.rows, dict) else flow.rows[0]
    assert frow["mode"] == "flow" and len(frow["steps"]) == frow["hops"]

def test_predict_reports_exact_topk_and_refuses_unknown_options():
    """Spec v1.1 LNK-02 / T17: legacy_cn_v1, exact top-k, zero means zero."""
    graph = ap.Graph()
    graph.ensure_nodes(6)
    for i in range(6):
        graph.add_edge(i, (i + 1) % 6, 1.0, 1.0)
    ex = ap.Executor(graph)

    zero = ex.run("PREDICT max=0 threshold=0")
    assert zero.success, zero.message
    z = zero.rows if isinstance(zero.rows, dict) else zero.rows[0]
    assert z["candidates_evaluated"] == 0 and z["links_inserted"] == 0
    assert graph.num_edges == 12

    r = ex.run("PREDICT threshold=0 max=1")
    assert r.success, r.message
    row = r.rows if isinstance(r.rows, dict) else r.rows[0]
    assert row["algorithm"] == "legacy_cn_v1"
    assert row["status"] == "complete"
    assert len(row["proposals"]) == 1
    assert row["candidates_above_threshold"] > 1

    bad = ex.run("PREDICT thresh=0.2")
    assert not bad.success
    assert "unknown PREDICT argument" in bad.message


def test_link_model_family_witnesses_and_explanation():
    """Spec v1.1 Part 09 worked control: 0-1-2-3 with a leaf on 1."""
    graph = ap.Graph()
    graph.ensure_nodes(5)
    for a, b in [(0, 1), (1, 2), (2, 3), (1, 4)]:
        graph.add_edge(a, b, 1.0, 1.0)
    ex = ap.Executor(graph)

    r = ex.run("PREDICT method=ch3_l3_v1 apply=false")
    assert r.success, r.message
    row = r.rows if isinstance(r.rows, dict) else r.rows[0]
    assert row["algorithm"] == "ch3_l3_v1" and row["universe"] == "global"
    top = row["proposals"][0]
    assert (top["source"], top["target"]) == (0, 3)
    assert abs(top["score"] - 2 ** -0.5) < 1e-12
    assert top["paths"] == 1 and top["internal"] == 2
    assert top["witnesses"] == [[0, 1, 2, 3]]
    assert graph.num_edges == 8  # apply=false changed nothing

    e = ex.run('EXPLAIN LINK 0 3 method=ch3_l3_v1 exclude_nodes="4"')
    assert e.success, e.message
    x = e.rows if isinstance(e.rows, dict) else e.rows[0]
    assert x["score"] == 1.0 and abs(x["baseline_score"] - 2 ** -0.5) < 1e-12
    assert x["paths"] == [[0, 1, 2, 3]]
    one = [i for i in x["internal"] if i["node"] == 1][0]
    assert one["d_external"] == 0 and one["external"] == []
    assert x["excluded_nodes"] == [4]
