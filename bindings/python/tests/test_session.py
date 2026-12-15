"""ArenaSession — the facade tying arena, HNSW index, k-NN graph and
CQL executor to one arena file, with layout-aware zero-copy views."""

from __future__ import annotations

import numpy as np
import pytest

import apeiron_native as ap
from conftest import PROSE

NODE_KEYS = {"node_id", "degree", "community", "ch_score",
            "text_snippet", "ref"}


def _embed(text):
    """Deterministic byte-hash embedding: stable, dim 8, no network."""
    b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    v = np.zeros(8, dtype="<f4")
    n = min(len(b), 8)
    v[:n] = (b[:n] / 255.0) * 2 - 1
    return v


def test_open_reports_arena_geometry(ingested_path):
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path)
    assert session.embed_dim == 8
    assert session.vec_bytes == 32
    assert session.node_count == chunks
    assert session.vector_layout == "entity-indexed"
    assert session.vector_base_offset == session.arena().vector_base_offset
    assert session.vector_rows() == list(range(chunks))
    assert session.live_entities() == list(range(chunks))
    del session


def test_default_open_is_read_only_and_never_repairs(ingested_path):
    """Spec STO-01: inspection never repairs. A plain open is read-only:
    a legacy arena's graph is derived in memory, nothing is committed and
    the file's bytes are unchanged. Writing asks for read_only=False."""
    path, _ = ingested_path
    with open(path, "rb") as fh:
        before = fh.read()
    session = ap.ArenaSession.open(path)
    info = session.introspect()
    assert info["read_only"] is True
    assert info["graph_source"] == "derived"
    assert session.persist_edges() is False
    session.close()
    with open(path, "rb") as fh:
        assert fh.read() == before

    writer = ap.ArenaSession.open(path, read_only=False)
    assert writer.introspect()["read_only"] is False
    writer.close()


def test_facets_expose_the_full_stack(ingested_path):
    """arena() / hnsw() / graph() / executor() hand out usable
    handles bound to the one session context."""
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path)
    assert session.arena().entity_count == chunks
    assert session.graph().num_nodes == chunks

    query = np.asarray(session.vector_view(0)).tolist()
    results = session.hnsw().search(query, 2)
    assert results[0][0] == 0 and results[0][1] < 0.01

    r = session.executor().run("STATS")
    assert r.success and "Graph Statistics:" in r.message
    del session


def test_search_through_python_embed_callback(ingested_path):
    """open(embed=...) wires a Python callable as the text->vector
    provider for every CQL SEARCH on the session."""
    path, _chunks = ingested_path
    session = ap.ArenaSession.open(path, embed=_embed)
    r = session.run("SEARCH 'fox'")
    assert r.success
    assert isinstance(r.rows, list) and len(r.rows) > 0
    assert all(set(row) == NODE_KEYS for row in r.rows)
    assert all(row["text_snippet"] for row in r.rows)  # snippets wired
    del session


def test_search_wrong_length_callback_raises(ingested_path):
    path, _chunks = ingested_path
    session = ap.ArenaSession.open(path, embed=lambda t: [0.1, 0.2])
    with pytest.raises(ValueError, match="embedding callback"):
        session.run("SEARCH 'fox'")


def test_node_entity_text_mapping(ingested_path):
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path)
    assert session.get_text(0) in PROSE
    assert session.node_of(session.entity_of(0)) == 0
    assert session.node_of(chunks + 100) is None  # no such graph node
    del session


def test_edge_persistence_and_forget_entity(ingested_path):
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path, read_only=False)
    assert session.persist_edges() is True
    # forget_entity() is the post-destroy re-index hook: while the
    # entity is still alive it must refuse and change nothing.
    assert session.forget_entity(0) is False
    assert session.node_count == chunks
    del session


def test_slot_indexed_session(slot_path):
    """The recycled-ids arena (layout B): the window holds the last
    ingest's entities in id order — the two recycled holes first — and
    views are window-relative, so entity 0 (outside the window) has no
    vector even though it is alive."""
    path, chunks = slot_path
    session = ap.ArenaSession.open(path)
    assert session.vector_layout == "slot-indexed"
    rows = session.vector_rows()
    assert len(rows) == chunks
    assert rows[:2] == [1, 2]              # recycled holes pop first
    assert rows[2:] == list(range(6, 6 + chunks - 2))
    assert session.node_count == chunks + 4  # 4 pre-ingest survivors
    assert len(session.live_entities()) == chunks + 4

    with pytest.raises(RuntimeError, match="slot-indexed"):
        session.vector_view(0)               # outside the window
    blk = session.vector_block()
    assert blk.shape == (chunks, 8)
    assert np.array_equal(np.asarray(blk)[0],
                          np.asarray(session.vector_view(rows[0])))

    # the full CQL surface still works over the slot-indexed arena
    assert session.run("NEAREST 1 k=2").success
    assert session.run("SEARCH 'binds'").success
    r = session.run("SELECT * FROM nodes")
    assert r.success and len(r.rows) == session.node_count

    # node 0 is the entity that predates the ingest: alive, but no text
    assert session.get_text(0) == ""
    assert session.get_text(1) in PROSE
    del session


def test_pinned_executor_reads_one_generation(ingested_path):
    """Spec ARC-01 / T05: results carry the generation they read; a
    pinned executor keeps answering from its copy while the session
    changes, and refuses every effect."""
    path, chunks = ingested_path
    session = ap.ArenaSession.open(path, read_only=False)
    g0 = session.identity()["generation"]
    assert g0 > 0 and session.identity()["live_rows"] == chunks
    assert session.run("STATS").generation == g0

    pinned = session.pinned_executor()
    before = pinned.run("SELECT * FROM edges").format()
    predicted = session.run("PREDICT threshold=0 max=3")
    assert predicted.success and predicted.generation == g0
    assert session.identity()["generation"] > g0

    after = pinned.run("SELECT * FROM edges")
    assert after.format() == before and after.generation == g0
    # Spec ID-04: results name their arena; the pin names the same one.
    arena = session.run("STATS").arena
    assert len(arena) == 32 and int(arena, 16) != 0
    assert after.arena == arena
    refused = pinned.run("COMMUNITY")
    assert not refused.success and "not permitted" in refused.message
    del pinned
    del session


def test_results_carry_a_typed_status_and_error(ingested_path):
    """Spec S1-13 / T17 / CQL-02: clients branch on status and error,
    never on message text. Byte ranges point at the offending option."""
    path, _chunks = ingested_path
    session = ap.ArenaSession.open(path)
    ok = session.run("STATS")
    assert ok.status == "ok" and ok.error is None

    query = "NEAREST 0 k=3 kk=4"
    bad = session.run(query)
    assert not bad.success and bad.status == "invalid_input"
    err = bad.error
    assert err["code"] == -1 and err["stage"] == "parse"
    assert query.encode()[err["begin"]:err["end"]] == b"kk=4"
    assert err["line"] == 1 and err["column"] == err["begin"] + 1
    assert err["expected"] == "k" and err["hint"] == "did you mean k?"

    refused = session.pinned_executor().run("COMMUNITY")
    assert refused.status == "unavailable"
    assert refused.error["stage"] == "authorize"
    del session
