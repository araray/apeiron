"""T21 (spec v1.1 API-03, INT-02): every client resolves an arena through
the same native session, so graph source, generation, counts and results
agree across the CLI, nanobind, ctypes (the C ABI) and the agent backend
— on a derived (legacy) arena, a loaded store, a curated arena with a
hole, and a store that fails verification (withheld). Absent callbacks
are visible before a statement needs them, and a closed owner refuses
work while its pinned views keep answering.

Rust and C run the same C session in their own suites
(bindings/rust/tests/session_identity.rs, tests/test_session_resolver.cpp).
"""

from __future__ import annotations

import json
import struct
import subprocess

import pytest

import apeiron_native as ap
from apeiron.agent._backend import ArenaBackend

# Everything a client derives from the file; "backend" and "capabilities"
# name the client and its wiring, so they legitimately differ.
SHARED = ("dialect", "read_only", "graph_source", "graph_source_detail",
          "generation", "nodes", "edges", "edge_types", "embedder")

# Superblock tail: edge_store_offset is the first u64 at byte 160; a
# record is <IIfffB3x> (src, dst, weight, conductivity, length, type).
_EDGE_STORE_OFFSET_AT = 160
# The live records start edge_store_image bytes into the store (byte 248).
_EDGE_STORE_IMAGE_AT = 248


def _save_store(path):
    """Commit a legacy arena's derived graph as its edge store."""
    session = ap.ArenaSession.open(path, read_only=False)
    assert session.introspect()["graph_source"] == "derived"
    assert session.persist_edges()
    session.arena().flush()               # seal the superblock, as the CLI does
    session.close()


def _cli(aprn_cli, path, *args):
    out = subprocess.run([str(aprn_cli), "cql", "-f", path, *args],
                         capture_output=True, text=True, timeout=60)
    return out


def _variant(kind, path, aprn_cli):
    if kind == "derived":
        return
    _save_store(path)
    if kind == "loaded":
        return
    if kind == "curated":
        out = _cli(aprn_cli, path, "--write", "DELETE 2")
        assert out.returncode == 0, out.stderr + out.stdout
        return
    if kind == "withheld":
        with open(path, "r+b") as fh:
            fh.seek(_EDGE_STORE_OFFSET_AT)
            (store,) = struct.unpack("<Q", fh.read(8))
            assert store
            fh.seek(_EDGE_STORE_IMAGE_AT)   # the live image's offset in it
            (image,) = struct.unpack("<Q", fh.read(8))
            fh.seek(store + image + 4)      # record 0's dst ...
            fh.write(struct.pack("<I", 900))  # ... beyond the live count
        return
    raise AssertionError(kind)


def _views(path, aprn_cli, refused=False):
    """(introspection, STATS json, edge rows json) per client. A withheld
    graph refuses both statements, so the CLI exits non-zero then."""
    views = {}

    out = _cli(aprn_cli, path, "--introspect", "--json", "STATS")
    assert (out.returncode != 0) == refused, out.stderr
    lines = out.stdout.strip().splitlines()
    edges = _cli(aprn_cli, path, "--json", "SELECT * FROM edges")
    assert (edges.returncode != 0) == refused, edges.stderr
    views["cli"] = (json.loads(lines[0]), json.loads(lines[1]),
                    json.loads(edges.stdout))

    session = ap.ArenaSession.open(path, read_only=True)
    views["nanobind"] = (session.introspect(),
                         json.loads(session.run("STATS").format_json()),
                         json.loads(session.run("SELECT * FROM edges").format_json()))
    session.close()

    with ap.Session(path, effects=()) as c:
        views["ctypes"] = (c.introspect(), c.query("STATS"),
                           c.query("SELECT * FROM edges"))

    with ArenaBackend(path) as backend:
        views["agent"] = (backend.introspect(),
                          json.loads(backend._session.cql("STATS", json=True)),
                          json.loads(backend._session.cql("SELECT * FROM edges",
                                                          json=True)))
    return views


@pytest.mark.parametrize("kind", ["derived", "loaded", "curated", "withheld"])
def test_every_client_resolves_the_same_session(ingested_path, aprn_cli, kind):
    if aprn_cli is None:
        pytest.skip("aprn CLI not built")
    path, chunks = ingested_path
    _variant(kind, path, aprn_cli)
    views = _views(path, aprn_cli, refused=kind == "withheld")

    reference = views["cli"]
    assert reference[0]["backend"] == "cli"
    assert reference[0]["graph_source"] == {
        "derived": "derived", "loaded": "loaded", "curated": "loaded",
        "withheld": "withheld"}[kind]
    if kind == "withheld":
        assert reference[0]["edges"] == 0     # never replayed
        # ... and nothing is answered from it (review 6ae6cee, 2.4).
        assert not reference[1]["success"]
        assert "withheld" in reference[1]["message"]
        assert not reference[2]["success"] and reference[2]["rows"] == []
    else:
        assert reference[0]["edges"] > 0
    expected_nodes = chunks - 1 if kind == "curated" else chunks
    assert reference[0]["nodes"] == expected_nodes

    for client, (info, stats, edges) in views.items():
        assert info["backend"] == {"cli": "cli", "nanobind": "nanobind",
                                   "ctypes": "c", "agent": "c"}[client]
        for key in SHARED:
            assert info[key] == reference[0][key], (client, key)
        assert stats == reference[1], client
        assert stats["generation"] == info["generation"], client
        assert edges["rows"] == reference[2]["rows"], client


def test_agent_schema_follows_the_native_resolver(ingested_path):
    path, chunks = ingested_path
    _save_store(path)
    with ArenaBackend(path) as backend:
        info = backend.introspect()
        schema = backend.schema()
        assert schema.node_count == info["nodes"] == chunks
        assert schema.edge_count == 2 * info["edges"]
        assert schema.edge_types_present == tuple(info["edge_types"])


def test_absent_callbacks_are_visible_before_use():
    graph = ap.Graph(4)
    graph.add_edge(0, 1)
    ex = ap.Executor(graph)
    assert ex.capabilities() == ["graph"]
    r = ex.run("SEARCH 'anything'")
    assert not r.success and "No HNSW index available" in r.message
    assert r.generation == 0              # no session, no generation
    assert r.arena == ""                  # ... and no arena identity


def test_session_capabilities_name_their_callbacks(ingested_path):
    path, _ = ingested_path
    session = ap.ArenaSession.open(path, read_only=True)
    caps = session.introspect()["capabilities"]
    for name in ("graph", "vectors", "text", "embed", "nearest",
                 "entity_ids", "labels", "generation"):
        assert name in caps
    assert "delete" not in caps           # no curation hooks on this session
    session.close()


def test_a_closed_owner_refuses_work_and_pins_survive(ingested_path):
    path, _ = ingested_path
    session = ap.ArenaSession.open(path, read_only=True)
    pinned = session.pinned_executor()
    before = pinned.run("SELECT * FROM nodes").format()
    session.close()
    assert session.closed
    with pytest.raises(RuntimeError, match="session is closed"):
        session.run("STATS")
    with pytest.raises(RuntimeError, match="session is closed"):
        session.introspect()
    assert pinned.run("SELECT * FROM nodes").format() == before

    c = ap.Session(path)
    c.close()
    c.close()                               # idempotent
    with pytest.raises(ap.ApeironError, match="closed"):
        c.cql("STATS")

    backend = ArenaBackend(path)
    backend.close()
    with pytest.raises(ap.ApeironError, match="closed"):
        backend.cql("STATS")


def test_typed_status_through_ctypes(ingested_path):
    """Spec v1.1 API-02 / CQL-02: the typed C call returns the status code
    with the reply, which is present for refused statements too."""
    path, _count = ingested_path
    with ap.Session(path, effects=()) as c:
        status, name, reply = c.cql_status("STATS")
        assert (status, name) == (0, "ok")
        assert "Nodes:" in reply
        status, name, reply = c.cql_status("STATS trailing", json=True)
        assert (status, name) == (-1, "invalid_input")
        assert json.loads(reply)["error"]["stage"] == "parse"
        status, name, reply = c.cql_status("SEARCH \"água\" k=5000000", json=True)
        assert (status, name) == (-4, "limit")
        err = json.loads(reply)["error"]
        assert err["stage"] == "limits" and err["code"] == -4
