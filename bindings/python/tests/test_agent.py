"""Offline tests for apeiron.agent (T2-14 / T2-10).

Everything here is deterministic: a scripted translator stands in for the
LLM and the ``APRN_AGENT_CQL`` canned switch drives the CLI tests.
No provider is configured, no network is touched and no real model
call ever happens — the no-provider case is asserted to fail honestly
instead.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# bindings/python/ — same defensive insertion conftest.py does, so this
# file also runs standalone (`python3 -m pytest tests/test_agent.py`).
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

SNAPSHOT_ROOT = PKG_DIR.parents[1]

from apeiron_native import ctypes_api as ap  # noqa: E402 — after sys.path setup
from apeiron.agent import (  # noqa: E402
    ApeironAgent,
    AgentAnswer,
    ArenaBackend,
    NoLlmConfigured,
    SchemaContext,
)
from apeiron.agent import _agent, _prompt  # noqa: E402 — internals

# Six short records; chunk_size 64 gives exactly one chunk each.
METADATA_DOCS = [
    {"text": "Glacier ice cores record ancient climate.",
     "topic": "climate", "day": 1},
    {"text": "Sea levels rise over every decade slowly.",
     "topic": "climate", "day": 2},
    {"text": "Automata link distant concepts by similarity.",
     "topic": "graphs", "day": 3},
    {"text": "Physarum tubes carry conductivity on paths.",
     "topic": "graphs", "day": 4},
    {"text": "Braille canvases render graphs in terminals.",
     "topic": "render", "day": 5},
    {"text": "Sheaves glue local sections consistently.",
     "topic": "render", "day": 6},
]
CHUNKS = len(METADATA_DOCS)


def _find_lib() -> str:
    """Path of the built libapeiron.so, located like conftest's aprn_cli."""
    for parent in PKG_DIR.parents:
        for build_dir in sorted(parent.glob("build*")):
            lib = build_dir / "libapeiron.so"
            if lib.is_file():
                return str(lib)
    pytest.skip("libapeiron.so not built")


@pytest.fixture()
def arena_with_metadata(tmp_path):
    """A stub-ingested arena whose JSONL input carried metadata fields.

    Structured input is what makes ingest register MetadataRef in
    the component registry (plain text registers nothing), which the
    schema-context test needs. Returns the arena path (str).
    """
    jsonl = tmp_path / "docs.jsonl"
    jsonl.write_text("\n".join(json.dumps(d) for d in METADATA_DOCS) + "\n")
    path = str(tmp_path / "meta.aprn")
    arena = ap.Arena(path, size_mb=8, entity_capacity=4096)
    with ap.Pipeline.stub(arena, embed_dim=8, chunk_size=64) as pipe:
        pipe.ingest_file(str(jsonl))
    arena.flush()
    arena.close()
    return path


class FakeTranslator:
    """Scripted async translator: replies dispatch on the TASK markers,
    every prompt is recorded. Translate prompts pop the scripted CQL
    replies in order; Answer prompts return ``answer``."""

    def __init__(self, cql_replies, answer="there are 6 nodes."):
        self.cql_replies = list(cql_replies)
        self.answer = answer
        self.prompts = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "TASK: Answer" in prompt:
            return self.answer
        assert "TASK: Translate" in prompt, prompt
        assert self.cql_replies, "no scripted CQL reply left"
        return self.cql_replies.pop(0)


class NoSynthesisTranslator:
    """Answers every Translate prompt with one canned CQL and blows up
    on synthesis, exercising the deterministic fallback."""

    def __init__(self, cql):
        self.cql = cql
        self.prompts = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "TASK: Answer" in prompt:
            raise RuntimeError("synthesis unavailable")
        return self.cql


# ---------------------------------------------------------------------------
# Schema context (T2-14)
# ---------------------------------------------------------------------------

def test_schema_context_describes_the_arena(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        schema = backend.schema()
        assert isinstance(schema, SchemaContext)
        assert schema.entity_count == CHUNKS
        assert schema.embedding_dim == 8
        assert schema.node_count == CHUNKS
        assert schema.edge_count > 0            # k-NN graph was saved
        assert schema.hnsw_nodes == CHUNKS
        assert schema.has_text
        assert schema.edge_types_present == ("HNSW",)
        # Structured ingest registers MetadataRef; the plain Python
        # pipeline path registers nothing else (TopologyComponent only
        # appears via `aprn init` / a C++ session open).
        names = [c.name for c in schema.components]
        assert "MetadataRef" in names
        # Blob text is reachable per entity.
        assert "Glacier" in backend.text(0)
        assert backend.text(99999) is None


def test_schema_render_carries_vocabularies(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        rendered = backend.schema().render()
        assert "Arena facts:" in rendered
        assert f"Entities: {CHUNKS} live" in rendered
        assert "MetadataRef" in rendered
        assert "HNSW" in rendered
        # The full edge-type vocabulary, including the curation type.
        assert "Manual" in rendered
        # Field / predicate / statement vocabularies.
        assert "connected_to(N)" in rendered
        assert "has_type(Name)" in rendered
        assert "conductivity" in rendered
        assert "NEAREST" in rendered
        assert "PATHFIND" in rendered
        # Capability notes stay honest about this binding.
        assert "No embedding provider available" in rendered
        assert "metadata[...] predicates are unavailable" in rendered


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def test_translation_prompt_carries_schema_grammar_examples(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        fake = FakeTranslator(["STATS"])
        agent = ApeironAgent(backend, translator=fake)
        answer = asyncio.run(agent.ask("how many nodes are there?"))
        assert answer.success
        prompt = fake.prompts[0]
        assert "TASK: Translate" in prompt
        assert "Arena facts:" in prompt                      # schema
        assert "statement     = select" in prompt           # EBNF verbatim
        assert 'SELECT * FROM edges WHERE type = "Manual"' in prompt
        assert "how many nodes are there?" in prompt
        # The system message keeps the role brief; the EBNF grammar
        # travels with each user prompt instead.
        assert "statement     = select" not in _prompt.SYSTEM_MESSAGE


# ---------------------------------------------------------------------------
# The validator loop (T2-10)
# ---------------------------------------------------------------------------

def test_validator_loop_feeds_executor_error_back(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        fake = FakeTranslator(
            ["THIS IS NOT CQL", "SELECT COUNT(*) FROM nodes"])
        agent = ApeironAgent(backend, translator=fake)
        answer = asyncio.run(agent.ask("how many nodes are there?"))
        assert answer.success
        assert isinstance(answer, AgentAnswer)
        assert answer.attempts == 2
        assert answer.cql == "SELECT COUNT(*) FROM nodes"
        assert str(CHUNKS) in answer.answer
        # translate, retry, synthesis — the retry carries the executor's
        # EXACT error text plus the rejected statement.
        assert len(fake.prompts) == 3
        retry = fake.prompts[1]
        assert "parse error at offset" in retry
        assert "THIS IS NOT CQL" in retry
        assert "EXACTLY this error" in retry


def test_loop_cap_fails_honestly(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        fake = FakeTranslator(["NOT CQL", "STILL NOT CQL"])
        agent = ApeironAgent(backend, translator=fake, max_rounds=2)
        answer = asyncio.run(agent.ask("anything at all"))
        assert not answer.success
        assert answer.attempts == 2
        assert "parse error" in answer.answer
        assert answer.answer.startswith("the query failed after 2")
        # No synthesis call is spent on a failed query.
        assert len(fake.prompts) == 2


# ---------------------------------------------------------------------------
# Effects (spec v1.1 INT-02 / S0-07): agent turns default to inspection
# ---------------------------------------------------------------------------

def _edge_count(backend):
    return backend.cql("SELECT COUNT(*) FROM edges")


def test_agent_turns_default_to_inspection(arena_with_metadata, tmp_path):
    export = tmp_path / "leak.csv"
    with ArenaBackend(arena_with_metadata) as backend:
        before = _edge_count(backend)
        fake = FakeTranslator([
            "PREDICT threshold=0 max=5",                       # session_graph
            f'EXPORT SELECT * FROM nodes INTO "{export}"',     # file_export
            "SELECT COUNT(*) FROM nodes",                       # a read
        ])
        agent = ApeironAgent(backend, translator=fake, max_rounds=3)
        answer = asyncio.run(agent.ask("how many nodes are there?"))
        # Exactly one read ran; both refusals were fed back as errors.
        assert answer.success
        assert answer.attempts == 3
        assert answer.cql == "SELECT COUNT(*) FROM nodes"
        assert "not permitted" in fake.prompts[1]
        assert "session_graph" in fake.prompts[1]
        assert "file_export" in fake.prompts[2]
        # No durable or incidental effect.
        assert not export.exists()
        assert _edge_count(backend) == before


def test_backend_grants_only_named_effects(arena_with_metadata, tmp_path):
    export = tmp_path / "granted.csv"
    with ArenaBackend(arena_with_metadata,
                      effects=["file_export"]) as backend:
        assert backend.effects == frozenset({"file_export"})
        reply = backend.cql(f'EXPORT SELECT * FROM nodes INTO "{export}"')
        assert not reply.startswith("Error"), reply
        assert export.exists()
        # Granting export does not grant graph changes.
        refused = backend.cql("PREDICT threshold=0 max=5")
        assert refused.startswith("Error"), refused
        assert "session_graph" in refused


def test_backend_rejects_unknown_effect_names(arena_with_metadata):
    with pytest.raises(ValueError, match="unknown effect"):
        ArenaBackend(arena_with_metadata, effects=["everything"])
    with pytest.raises(TypeError):
        ArenaBackend(arena_with_metadata, effects="file_export")


def test_ctypes_cql_without_effects_keeps_full_permission(arena_with_metadata):
    # The historical call is unchanged: effects=None permits everything.
    arena = ap.Arena(arena_with_metadata, read_only=True, create=False)
    try:
        graph = ap.Graph(4)
        try:
            assert not ap.cql("PREDICT threshold=0 max=1", graph=graph).startswith("Error")
            refused = ap.cql("PREDICT threshold=0 max=1", graph=graph, effects=())
            assert refused.startswith("Error") and "not permitted" in refused
        finally:
            graph.close()
    finally:
        arena.close()


# ---------------------------------------------------------------------------
# Synthesis (blob text for nodes)
# ---------------------------------------------------------------------------

def test_synthesis_receives_result_and_node_text(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        fake = FakeTranslator(
            ['SELECT * FROM nodes WHERE text CONTAINS "glacier"'],
            answer="node 0 talks about glacier ice cores.")
        agent = ApeironAgent(backend, translator=fake)
        answer = asyncio.run(agent.ask("which nodes mention glaciers?"))
        assert answer.success
        assert answer.answer == "node 0 talks about glacier ice cores."
        synth = fake.prompts[1]
        assert "TASK: Answer" in synth
        assert "1 node(s) matched" in synth          # result text
        assert "node 0: Glacier ice cores" in synth   # blob text


def test_synthesis_fallback_carries_result_and_node_text(arena_with_metadata):
    with ArenaBackend(arena_with_metadata) as backend:
        fake = NoSynthesisTranslator(
            'SELECT * FROM nodes WHERE text CONTAINS "glacier"')
        agent = ApeironAgent(backend, translator=fake)
        answer = asyncio.run(agent.ask("which nodes mention glaciers?"))
        assert answer.success
        assert "The query returned" in answer.answer
        assert "1 node(s) matched" in answer.answer
        assert "node 0: Glacier ice cores" in answer.answer


# ---------------------------------------------------------------------------
# CQL extraction from raw model replies
# ---------------------------------------------------------------------------

def test_extract_cql_strips_fences_and_prose():
    extract = _agent.extract_cql
    assert extract("SELECT COUNT(*) FROM nodes") == \
        "SELECT COUNT(*) FROM nodes"
    assert extract("```cql\nSELECT 1 FROM nodes\n```") == \
        "SELECT 1 FROM nodes"
    assert extract("```cql\n```") == ""
    assert extract("Here is the query:\nSELECT * FROM nodes;") == \
        "SELECT * FROM nodes"
    assert extract("  STATS  ") == "STATS"
    assert extract("") == ""


# ---------------------------------------------------------------------------
# CLI contract (the line `aprn ask` spawns)
# ---------------------------------------------------------------------------

def _agent_env(extra=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG_DIR)
    env["APRN_LIB"] = _find_lib()
    if extra:
        env.update(extra)
    return env


def test_cli_contract_canned(arena_with_metadata, tmp_path):
    env = _agent_env({"APRN_AGENT_CQL": "SELECT COUNT(*) FROM nodes"})
    out = subprocess.run(
        [sys.executable, "-m", "apeiron.agent", "ask",
         "--arena", arena_with_metadata, "how many nodes are there?"],
        capture_output=True, text=True, env=env, cwd=str(tmp_path),
        timeout=120)
    assert out.returncode == 0, out.stderr
    assert "The query returned" in out.stdout
    assert str(CHUNKS) in out.stdout

    out = subprocess.run(
        [sys.executable, "-m", "apeiron.agent", "ask",
         "--arena", arena_with_metadata, "how many nodes are there?",
         "--show-cql"],
        capture_output=True, text=True, env=env, cwd=str(tmp_path),
        timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("CQL: SELECT COUNT(*) FROM nodes")


def test_cli_no_provider_degrades_honestly(arena_with_metadata, tmp_path):
    # Scrubbed environment: no vendor keys, no config directories, an
    # empty llmcore TOML. llmcore itself is allowed to print its
    # provider-scan chatter to stderr — the exit code plus the
    # agent's message decide the verdict.
    empty_cfg = tmp_path / "llmcore-empty.toml"
    empty_cfg.write_text("")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / ".config"),
        "PYTHONPATH": str(PKG_DIR),
        "APRN_LIB": _find_lib(),
    }
    out = subprocess.run(
        [sys.executable, "-m", "apeiron.agent", "ask",
         "--arena", arena_with_metadata, "--llm-config", str(empty_cfg),
         "how many nodes are there?"],
        capture_output=True, text=True, env=env, cwd=str(tmp_path),
        timeout=120)
    assert out.returncode != 0
    assert "no LLM provider is configured" in out.stderr


# ---------------------------------------------------------------------------
# The real C++ CLI end-to-end (skipped when the binary is not built)
# ---------------------------------------------------------------------------

def test_aprn_cli_ask_end_to_end(aprn_cli, tmp_path):
    if aprn_cli is None:
        pytest.skip("aprn binary not built")
    arena = str(tmp_path / "fieldnotes.aprn")
    ingest = subprocess.run(
        [str(aprn_cli), "ingest", "docs/examples/fieldnotes.jsonl",
         "-o", arena, "--dim", "8", "--chunk-size", "128"],
        capture_output=True, text=True, cwd=str(SNAPSHOT_ROOT), timeout=300)
    assert ingest.returncode == 0, ingest.stderr
    # Deliberately no PYTHONPATH in env: the C++ side prepends the
    # repo's bindings/python itself — that auto-discovery is part of
    # what this test proves.
    env = dict(os.environ)
    env["APRN_AGENT_CQL"] = "SELECT COUNT(*) FROM nodes"
    out = subprocess.run(
        [str(aprn_cli), "ask", arena, "how many nodes are there?"],
        capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "COUNT(*)" in out.stdout


def test_aprn_shell_routes_only_ask_lines_to_agent(aprn_cli, tmp_path):
    if aprn_cli is None:
        pytest.skip("aprn binary not built")
    arena = str(tmp_path / "fieldnotes.aprn")
    ingest = subprocess.run(
        [str(aprn_cli), "ingest", "docs/examples/fieldnotes.jsonl",
         "-o", arena, "--dim", "8", "--chunk-size", "128"],
        capture_output=True, text=True, cwd=str(SNAPSHOT_ROOT), timeout=300)
    assert ingest.returncode == 0, ingest.stderr
    env = dict(os.environ)
    env["APRN_AGENT_CQL"] = "SELECT COUNT(*) FROM nodes"
    # CQL-03: a line that does not parse stays a parse error ...
    out = subprocess.run(
        [str(aprn_cli), "shell", "-f", arena],
        input="what lives in this graph?\n:quit\n",
        capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "parse error at offset" in out.stdout
    assert ":ask what lives in this graph?" in out.stdout
    assert "(aprn ask: answered above)" not in out.stdout
    # ... and :ask is the route to the agent.
    out = subprocess.run(
        [str(aprn_cli), "shell", "-f", arena],
        input=":ask what lives in this graph?\n:quit\n",
        capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "parse error" not in out.stdout
    assert "(aprn ask: answered above)" in out.stdout
    assert "COUNT(*)" in out.stdout
