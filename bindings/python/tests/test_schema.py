"""SchemaDiscoverer — file format, text-column and primary-key
inference feeding the ingest mapping TOML."""

from __future__ import annotations

import json

import pytest

import apeiron_native as ap


def _write_jsonl(path, n):
    with path.open("w") as fh:
        for i in range(n):
            fh.write(json.dumps(
                {"id": i, "body": f"row {i} text",
                 "cat": str(i % 3)}) + "\n")
    return path


def test_jsonl_key_text_and_kinds(tmp_path):
    p = _write_jsonl(tmp_path / "d.jsonl", 20)
    m = ap.SchemaDiscoverer().analyze(str(p))
    assert m.format == "jsonl"
    assert m.rows_sampled == 20
    assert m.primary_key == "id"        # 100%-unique int column
    assert m.text_column == "body"       # best long-text column
    kinds = {c.name: c.kind for c in m.columns}
    assert kinds == {"id": "int", "body": "string", "cat": "string"}

    stats = {c.name: c for c in m.columns}
    assert stats["id"].all_unique and stats["id"].distinct == 20
    assert stats["id"].null_count == 0 and stats["id"].rows_seen == 20
    assert stats["cat"].distinct == 3 and not stats["cat"].all_unique
    body = stats["body"]
    assert body.mean_len > 0 and body.max_len >= body.mean_len


def test_categorical_ratio_decides_the_bucket(tmp_path):
    """A 3-value column flips buckets across the 0.05 distinct/rows
    threshold: 3/20 = 0.15 → plain metadata, 3/100 = 0.03 →
    categorical."""
    m = ap.SchemaDiscoverer().analyze(str(_write_jsonl(
        tmp_path / "small.jsonl", 20)))
    assert m.categorical_columns == []
    assert m.metadata_columns == ["cat"]

    m = ap.SchemaDiscoverer().analyze(str(_write_jsonl(
        tmp_path / "big.jsonl", 100)))
    assert m.categorical_columns == ["cat"]
    assert m.metadata_columns == []


def test_float_array_column_becomes_embedding(tmp_path):
    p = tmp_path / "vec.jsonl"
    with p.open("w") as fh:
        for i in range(10):
            fh.write(json.dumps(
                {"id": i, "body": f"row {i}", "score": [0.1, 0.2]})
            + "\n")
    m = ap.SchemaDiscoverer().analyze(str(p))
    assert m.embedding_column == "score"
    col = {c.name: c for c in m.columns}["score"]
    assert col.kind == "float[]"
    assert col.array_len == 2 and col.array_len_consistent is True


def test_csv_analysis(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("name,age,city\n"
                 "alice,34,sp\nbob,29,rj\ncarla,41,sp\n"
                 "dan,29,sp\nedgar,55,mg\n")
    m = ap.SchemaDiscoverer().analyze(str(p))
    assert m.format == "csv"
    assert m.rows_sampled == 5
    # name is all-unique but not an integer or a UUID: no key (spec, ID
    # columns); age repeats (29), so it is no key either.
    assert m.primary_key == ""
    kinds = {c.name: c.kind for c in m.columns}
    assert kinds == {"name": "string", "age": "int", "city": "string"}


def test_emit_toml_round_trips_the_mapping(tmp_path):
    p = _write_jsonl(tmp_path / "d.jsonl", 20)
    m = ap.SchemaDiscoverer().analyze(str(p))
    toml = m.emit_toml()
    assert "[source]" in toml and "[mapping]" in toml
    assert 'format = "jsonl"' in toml
    assert 'text_column = "body"' in toml
    assert 'primary_key = "id"' in toml


def test_max_rows_caps_sampling(tmp_path):
    p = _write_jsonl(tmp_path / "d.jsonl", 50)
    assert ap.SchemaDiscoverer(max_rows=5).analyze(str(p)).rows_sampled == 5
    assert ap.SchemaDiscoverer().analyze(str(p)).rows_sampled == 50


def test_missing_file_raises_runtime_error(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot open"):
        ap.SchemaDiscoverer().analyze(str(tmp_path / "nope.csv"))
