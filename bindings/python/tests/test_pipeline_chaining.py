"""T2-18 programmable pipelines: step chaining (ingest → index →
edges → analyze → export), declarative/TOML runs, Embed2D coordinates
and the export payload — the apeiron.pipeline layer over both binding
stacks. Provider-level ingest semantics stay covered by the legacy
test_pipeline.py; these tests cover the chain around them."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import apeiron_native as ap
from apeiron.pipeline import Pipeline, PipelineError, SNIPPET_MAX_LEN

#: One 48-char chunk per line at chunk_size=64 (min_chunk_len=32):
#: every line is a single chunk, so a fresh arena holds exactly this
#: many entities.
N_DOCS = 32


@pytest.fixture()
def docs_jsonl(tmp_path):
    path = tmp_path / "docs.jsonl"
    lines = [json.dumps({"text": f"note {i}: ".ljust(48, ".")})
            for i in range(N_DOCS)]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture()
def chained(tmp_path, docs_jsonl):
    """A fully-executed ingest → index → edges chain over a fresh arena
    (the session stays cached on the Pipeline for inspection)."""
    return (Pipeline(tmp_path / "chain.aprn")
           .ingest(str(docs_jsonl), provider="stub", dim=8, chunk_size=64)
           .index(ef_search=64)
           .edges(k=6))


def test_chain_step_results(chained):
    ingest_r, index_r, edges_r = chained.results
    assert ingest_r == {"chunks": N_DOCS, "hnsw_nodes": N_DOCS,
                         "provider": "stub"}
    # the ctypes ingest already indexed every chunk: the index step is
    # the idempotent completeness pass
    assert index_r["hnsw_nodes"] == N_DOCS
    assert index_r["inserted"] == 0
    assert 0 < edges_r["edges_added"] <= N_DOCS * 6
    # undirected edges are stored as symmetric half-edge pairs
    assert edges_r["edge_count"] == 2 * edges_r["edges_added"]


def test_analyze_reports_query_outcomes(chained):
    chained.analyze("STATS")
    outcome = chained.results[-1]["queries"][0]
    assert outcome["query"] == "STATS"
    assert outcome["success"] is True
    assert "Nodes" in outcome["message"]


def test_export_json_roundtrip_with_coords(tmp_path, chained):
    coords = np.array([[i * 0.25 - 8.0, (N_DOCS - 1 - i) * 0.25]
                        for i in range(N_DOCS)], dtype="<f4")
    chained.set_embed2d(coords)  # registers the column, bulk block write

    # exact float32 round trip through the persisted column
    read_back = chained.embed2d()
    assert len(read_back) == N_DOCS
    for eid, (x, y) in read_back.items():
        assert x == eid * 0.25 - 8.0
        assert y == (N_DOCS - 1 - eid) * 0.25

    out = tmp_path / "layout.json"
    chained.export(str(out), format="json")
    assert chained.results[-1] == {
        "path": str(out), "nodes": N_DOCS,
        "edges": 2 * chained.results[2]["edges_added"]}
    data = json.loads(out.read_text())
    assert data["nodes"]["columns"] == ["node_id", "entity", "degree",
                                        "x", "y", "text"]
    rows = data["nodes"]["rows"]
    assert len(rows) == N_DOCS
    for row in rows:
        assert row["x"] == row["entity"] * 0.25 - 8.0
        assert row["y"] == (N_DOCS - 1 - row["entity"]) * 0.25
        assert len(row["text"]) <= SNIPPET_MAX_LEN
    assert data["edges"]["columns"] == ["source", "target", "weight",
                                       "conductivity", "length", "type"]
    assert len(data["edges"]["rows"]) > 0


def test_export_to_stdout_payload(chained):
    chained.export("-", format="json")
    result = chained.results[-1]
    assert result["path"] is None
    data = json.loads(result["payload"])
    # no Embed2D column was ever registered: no x/y columns
    assert data["nodes"]["columns"] == ["node_id", "entity", "degree",
                                       "text"]
    assert len(data["nodes"]["rows"]) == N_DOCS


def test_export_csv_two_blocks(tmp_path, chained):
    out = tmp_path / "layout.csv"
    chained.export(str(out), format="csv")
    lines = out.read_text().splitlines()
    assert lines[0] == "node_id,entity,degree,text"
    split = lines.index("source,target,weight,conductivity,length,type")
    # header + N_DOCS node rows + blank line, then the edge block
    assert split == N_DOCS + 2
    assert len(lines) > split + 1


def test_embed2d_mapping_form_and_views(tmp_path, docs_jsonl):
    pipe = Pipeline(tmp_path / "map.aprn").ingest(
        str(docs_jsonl), provider="stub", dim=8, chunk_size=64)
    pipe.set_embed2d({5: (1.5, -2.25), 7: (0.0, 9.5)})

    read_back = pipe.embed2d()
    # dense column: every live entity reads back, unwritten ones as zeros
    assert len(read_back) == N_DOCS
    assert read_back[5] == (1.5, -2.25)
    assert read_back[7] == (0.0, 9.5)
    assert read_back[0] == (0.0, 0.0)

    arena = pipe.session.arena()
    view = arena.embed2d_view(7)
    assert view.shape == (2,) and view.dtype == np.float32
    assert view.flags.writeable
    assert tuple(view) == (0.0, 9.5)

    block = pipe.embed2d_block(N_DOCS)
    assert block.shape == (N_DOCS, 2)
    assert np.array_equal(block[5], np.array([1.5, -2.25], "<f4"))
    pipe.close()


def test_from_steps_replay_on_fresh_arena(tmp_path, docs_jsonl):
    pipe = Pipeline.from_steps(tmp_path / "steps.aprn", [
        ("ingest", {"input": str(docs_jsonl), "provider": "stub",
                    "dim": 8, "chunk_size": 64}),
        ("index", {"ef_search": 64}),
        ("edges", {"k": 6}),
        ("export", {"path": str(tmp_path / "out.json"), "format": "json"}),
    ])
    assert [s.action for s in pipe.steps] == ["ingest", "index", "edges",
                                            "export"]
    assert pipe.results == []  # declarative: nothing ran yet
    pipe.run()
    assert len(pipe.results) == 4
    assert pipe.results[0]["chunks"] == N_DOCS
    assert json.loads((tmp_path / "out.json").read_text())["nodes"]["rows"]


def test_from_toml_mirrors_cli_runner(tmp_path, docs_jsonl):
    toml = tmp_path / "steps.toml"
    toml.write_text(f"""
arena = "{tmp_path}/toml.aprn"
create = true
graph_k = 10

[[step]]
action = "ingest"
input = "{docs_jsonl}"
provider = "stub"
dim = 8
chunk_size = 64
emodel = "bge-small-en"

[[step]]
action = "index"
ef_search = 64

[[step]]
action = "edges"
k = 6

[[step]]
action = "export"
path = "-"
format = "json"
""")
    pipe = Pipeline.from_toml(str(tmp_path / "toml.aprn"), str(toml))
    assert pipe.graph_k == 10
    pipe.run()
    assert len(pipe.results) == 4
    assert pipe.results[3]["nodes"] == N_DOCS

    # emodel lands in the provenance log beside the arena, engine-shaped
    log = (tmp_path / "toml.aprn.log").read_text().strip().splitlines()
    assert len(log) == 1
    record = json.loads(log[0])
    assert record["op"] == "emodel"
    assert record["entity"] == 0
    assert record["args"] == {"model": "bge-small-en", "dim": 8,
                             "provider": "stub"}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                       record["timestamp"])


def test_unknown_action_rejected(tmp_path):
    with pytest.raises(PipelineError, match="nonsense"):
        Pipeline.from_steps(tmp_path / "x.aprn", [("nonsense", {})])


def test_toml_without_steps_rejected(tmp_path):
    empty = tmp_path / "empty.toml"
    empty.write_text('arena = "x.aprn"\n')
    with pytest.raises(PipelineError, match=r"\[\[step\]\] entries"):
        Pipeline.from_toml(tmp_path / "x.aprn", str(empty))


def test_bad_cql_wrapped_as_pipeline_error(chained):
    with pytest.raises(PipelineError, match="CQL failed"):
        chained.analyze("THIS IS NOT CQL")


def test_missing_arena_with_create_false(tmp_path, docs_jsonl):
    pipe = Pipeline(tmp_path / "missing.aprn", create=False)
    with pytest.raises(PipelineError, match="does not exist"):
        pipe.ingest(str(docs_jsonl), provider="stub", dim=8)


def test_unknown_export_format(chained):
    with pytest.raises(PipelineError, match="parquet"):
        chained.export("out.parquet", format="parquet")


def test_reingest_into_populated_arena_merges(tmp_path, chained):
    """Re-ingest merges: a second ingest over the arena the chain just
    built succeeds — the engine appends this run's chunks, repacks the
    canonical vector block and rebuilds texts and graph around run 1 —
    and run-1 vectors stay findable through HNSW after the write."""
    v0 = np.asarray(chained.session.get_vector(0)).copy()
    v_last = np.asarray(chained.session.get_vector(N_DOCS - 1)).copy()
    chained.close()  # one mapping at a time: release before the ctypes write

    # run 2 ingests different text, so run-1 and run-2 vectors differ
    # and a nearest-neighbour hit is unambiguous
    more = tmp_path / "more.jsonl"
    lines = [json.dumps({"text": f"second {i}: ".ljust(48, ".")})
             for i in range(N_DOCS)]
    more.write_text("\n".join(lines) + "\n")
    pipe = Pipeline(chained.path).ingest(
        str(more), provider="stub", dim=8, chunk_size=64)
    assert pipe.results[0] == {"chunks": N_DOCS, "hnsw_nodes": N_DOCS,
                              "provider": "stub"}  # run-scoped counts

    # the merged arena holds both runs' entities, all indexed
    session = ap.ArenaSession.open(chained.path)
    assert session.node_count == 2 * N_DOCS
    assert session.hnsw().node_count == 2 * N_DOCS
    assert len(session.live_entities()) == 2 * N_DOCS

    # run-1 vectors resolve through the repacked canonical base, and
    # run-1 text survived the text-region rebuild
    assert np.array_equal(np.asarray(session.get_vector(0)), v0)
    assert np.array_equal(np.asarray(session.get_vector(N_DOCS - 1)),
                          v_last)
    assert "note 0" in session.get_text(0)

    # run-1 entity 0 is its own nearest neighbour at distance ~0
    hits = session.hnsw().search(v0.tolist(), k=1, ef=64)
    assert hits[0][0] == 0
    assert hits[0][1] == pytest.approx(0.0, abs=1e-6)


def test_ingest_into_empty_precreated_arena(tmp_path, docs_jsonl):
    """An arena with no entities/HNSW nodes is safe to ingest into — the
    guard must not block the legitimate pre-created-arena flow."""
    path = str(tmp_path / "pre.aprn")
    arena = ap.Arena(path, size_mb=8, entity_capacity=4096)
    arena.close()
    pipe = Pipeline(path).ingest(
        str(docs_jsonl), provider="stub", dim=8, chunk_size=64)
    assert pipe.results[0]["chunks"] == N_DOCS
