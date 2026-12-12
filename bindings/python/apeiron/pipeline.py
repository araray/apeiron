"""apeiron.pipeline — programmable data pipelines over one arena (T2-18).

Chain the ingest → index → edges → analyze → export stages as re-runnable
steps over a single arena file, on top of the two binding layers:

  - **ingest** wraps the legacy provider pipeline (``apeiron_native.Pipeline``:
    stub / file / external providers, exactly the tested ctypes surface);
  - **index / edges / analyze / export** run over a nanobind
    ``ArenaSession`` — bulk HNSW insertion, CQL-driven edge building
    through the Executor, arbitrary CQL queries, JSON/CSV export with
    the stored 2-D coordinates.

Two equivalent ways to program a run — both re-runnable via :meth:`Pipeline.run`:

Method chain (steps execute as they are appended)::

    from apeiron.pipeline import Pipeline
    pipe = Pipeline("notes.aprn")
    pipe.ingest("docs.txt", provider="stub", dim=8, chunk_size=64)
    pipe.index(ef_search=64)
    pipe.edges(k=6)
    pipe.analyze("STATS")
    pipe.export("notes.export.json", format="json")

Declarative step list / TOML (mirrors ``aprn pipeline <steps.toml>``)::

    pipe = Pipeline.from_toml("notes.aprn", "steps.toml")
    pipe.run()

The UMAP story: grab the zero-copy vector block, project it in your notebook,
store the 2-D result as ``Embed2DComponent`` values, export and re-open
in the TUI::

    vectors = pipe.session.vector_block()        # zero-copy (N, dim) ndarray
    coords = my_umap.fit_transform(vectors)     # your notebook code
    pipe.set_embed2d(coords)                    # Embed2DComponent writes
    pipe.export("layout.json", format="json")

The arena is opened lazily and one mapping at a time: the ingest step
runs the ctypes pipeline over a private ``apeiron_native.Arena`` and
drops any cached session first, so no two writers ever race on one file.
One engine limitation carries over: an ingest step refuses arenas that
already hold an HNSW index (``PipelineError``) — a second plain
ingest would clobber the arena's canonical vector base for entities
from earlier runs (the restoring merge only runs for CQL ``LOAD``),
so each run targets a fresh arena file.
"""

from __future__ import annotations

import csv
import json
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import apeiron_native as ap

#: CQL snippet length for exported text, mirroring the engine's
#: ``apeiron::kDefaultSnippetMaxLen``.
SNIPPET_MAX_LEN = 120

#: Registered component name of the persisted 2-D coordinate column.
EMBED2D_COMPONENT = "Embed2D"


class PipelineError(ap.ApeironError):
    """A pipeline step failed (wraps the underlying cause)."""


@dataclass(frozen=True)
class Step:
    """One recorded pipeline step: an action name plus its parameters."""

    action: str
    params: dict = field(default_factory=dict)


def _now_iso8601() -> str:
    """UTC timestamp in the provenance log's exact format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _snippet(text: str) -> str:
    return text[:SNIPPET_MAX_LEN]


class Pipeline:
    """A programmable step chain over one arena file.

    Parameters mirror the TOML runner (``aprn pipeline``):

      ``path``      arena file; created on first ingest when ``create``
      ``create``     create the arena when missing (default True)
      ``graph_k``    default k for graph-building steps (default 10)

    Steps are recorded in :attr:`steps` and their outcomes in
    :attr:`results`; :meth:`run` replays the whole program.
    """

    _ACTIONS = ("ingest", "index", "edges", "info", "analyze", "export")

    def __init__(self, path, *, create: bool = True, graph_k: int = 10,
                 read_only: bool = False):
        self.path = str(path)
        self.create = bool(create)
        self.graph_k = int(graph_k)
        self.read_only = bool(read_only)
        self.steps: list[Step] = []
        self.results: list[dict] = []
        self._session = None

    # -- declarative constructors --------------------------------------------

    @classmethod
    def from_steps(cls, path, steps, **kw):
        """Build a Pipeline from ``[(action, params), ...]`` without
        running anything yet (call :meth:`run`)."""
        pipe = cls(path, **kw)
        for spec in steps:
            action, params = spec if isinstance(spec, tuple) else (spec, {})
            pipe._add_step(action, dict(params))
        return pipe

    @classmethod
    def from_toml(cls, path, toml_path, **kw):
        """Build a Pipeline from the ``aprn pipeline`` step TOML schema::

            arena = "notes.aprn"
            create = true

            [[step]]
            action = "ingest"
            input = "docs.txt"

            [[step]]
            action = "edges"
            k = 6
        """
        with open(toml_path, "rb") as fh:
            data = tomllib.load(fh)
        pipe = cls(
            data.get("arena", "output.aprn"),
            create=bool(data.get("create", True)),
            graph_k=int(data.get("graph_k", 10)), **kw)
        for table in data.get("step", ()):
            if not isinstance(table, Mapping):
                raise PipelineError(
                    f"step entry must be a table, got {type(table).__name__}")
            action = table.get("action")
            params = {k: v for k, v in table.items() if k != "action"}
            pipe._add_step(action, params)
        if not pipe.steps:
            raise PipelineError(f"no [[step]] entries in {toml_path}")
        return pipe

    # -- step bookkeeping ----------------------------------------------------

    def _add_step(self, action, params):
        if action not in self._ACTIONS:
            raise PipelineError(
                f"unknown pipeline action {action!r} "
                f"(expected one of {', '.join(self._ACTIONS)})")
        step = Step(action, dict(params))
        self.steps.append(step)
        return step

    def run(self):
        """(Re-)execute every recorded step, refreshing :attr:`results`."""
        self.results = []
        for step in list(self.steps):
            self.results.append(self._execute(step))
        return self

    def _execute(self, step: Step) -> dict:
        try:
            return getattr(self, f"_step_{step.action}")(step.params)
        except PipelineError:
            raise
        except Exception as exc:  # wrap engine errors with step context
            raise PipelineError(
                f"step {step.action!r} failed: {exc}") from exc

    # -- session management ----------------------------------------------------

    @property
    def session(self):
        """The open nanobind ``ArenaSession`` (opened lazily, cached).

        Writable by default — index/edges steps persist HNSW nodes and
        the edge store. Pass ``read_only=True`` for pure inspection
        pipelines (analyze/export over an already-built arena).
        """
        if self._session is None:
            if not os.path.exists(self.path):
                raise PipelineError(f"arena does not exist: {self.path}")
            self._session = ap.ArenaSession.open(
                self.path, read_only=self.read_only, graph_k=self.graph_k)
        return self._session

    def close(self):
        """Release the cached session (the arena file stays on disk)."""
        if self._session is not None:
            self._session = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _invalidate_session(self):
        # The ingest step rewrites the arena through the ctypes layer;
        # a cached nanobind session would hold a stale mapping.
        self.close()

    def _guard_reingest(self):
        """Refuse re-ingest into an arena that already holds an HNSW index.

        Plain ingest re-publishes the arena's canonical vector base for
        THIS run's entities, so vectors of entities from earlier runs
        would resolve to garbage through the canonical base. The merge
        that restores it, ``ArenaSession::adopt_ingest``, is LOAD-only
        today, so a second plain ingest is refused.
        ``ArenaSession.open`` fails exactly when the arena has no
        entities or no HNSW nodes (the safe cases), so a successful
        read-only open means the unsafe precondition holds.
        """
        try:
            session = ap.ArenaSession.open(self.path, read_only=True)
        except RuntimeError:
            return  # empty / index-less arena: safe to ingest
        del session
        raise PipelineError(
            f"re-ingest into {self.path} refused: plain ingest would "
            f"clobber the arena's canonical vector base for entities "
            f"from earlier runs (the adopt_ingest merge is LOAD-only "
            f"today). Ingest into a fresh arena or use CQL LOAD.")

    # -- method-chain surface (append + execute, returns self) -----------

    def ingest(self, source, **params):
        """Ingest ``source`` through the legacy provider pipeline.

        Params: ``provider`` ("stub"|"file"|"external"), ``dim``,
        ``chunk_size``, ``graph_k``, ``embeddings`` (file provider),
        ``command`` (external provider), ``emodel`` (model name recorded
        in the provenance log).

        Ingesting into an arena that already holds an HNSW index is
        refused with :class:`PipelineError` (a second plain ingest
        would clobber the canonical vector base for entities from
        earlier runs — see ``_guard_reingest``).
        """
        self._add_step("ingest", {"input": str(source), **params})
        self.results.append(self._execute(self.steps[-1]))
        return self

    def index(self, **params):
        """Complete the HNSW index: bulk-insert every live entity that
        has a vector but no node yet. Params: ``ef_search``."""
        self._add_step("index", dict(params))
        self.results.append(self._execute(self.steps[-1]))
        return self

    def edges(self, k: int = 10, **params):
        """Rebuild the k-NN graph through the CQL executor (one
        ``NEAREST`` statement per node) and persist the edge store."""
        self._add_step("edges", {"k": int(k), **params})
        self.results.append(self._execute(self.steps[-1]))
        return self

    def analyze(self, *queries, **params):
        """Run CQL statements against the open session."""
        self._add_step("analyze", {"queries": list(queries), **params})
        self.results.append(self._execute(self.steps[-1]))
        return self

    def export(self, path="-", *, format="json", **params):
        """Export entities + edges + stored 2-D coordinates."""
        self._add_step("export",
                       {"path": str(path), "format": format, **params})
        self.results.append(self._execute(self.steps[-1]))
        return self

    # -- step implementations ----------------------------------------------

    def _step_ingest(self, p):
        source = p.get("input")
        if not source:
            raise PipelineError("ingest step needs input=")
        provider = p.get("provider", "stub")
        dim = int(p.get("dim", 128))
        chunk_size = int(p.get("chunk_size", 512))
        graph_k = int(p.get("graph_k", self.graph_k))
        emodel = p.get("emodel") or None

        if not os.path.exists(self.path):
            if not self.create:
                raise PipelineError(
                    f"arena does not exist: {self.path}")
            arena = ap.Arena(self.path)
            arena.close()
        else:
            self._guard_reingest()

        self._invalidate_session()
        arena = ap.Arena(self.path)
        pipe = None
        try:
            if provider == "stub":
                pipe = ap.Pipeline.stub(
                    arena, embed_dim=dim, chunk_size=chunk_size,
                    graph_k=graph_k)
            elif provider == "file":
                embeddings = p.get("embeddings")
                if not embeddings:
                    raise PipelineError(
                        "provider 'file' needs embeddings=")
                pipe = ap.Pipeline.file(
                    arena, embeddings, embed_dim=dim,
                    chunk_size=chunk_size, graph_k=graph_k)
            elif provider == "external":
                command = p.get("command")
                if not command:
                    raise PipelineError(
                        "provider 'external' needs command=")
                pipe = ap.Pipeline.external(
                    arena, command, embed_dim=dim,
                    chunk_size=chunk_size, graph_k=graph_k)
            else:
                raise PipelineError(f"unknown provider {provider!r}")
            chunks, nodes = pipe.ingest_file(source)
            arena.flush()
        finally:
            if pipe is not None:
                pipe.close()
            arena.close()

        if emodel:
            self._record_emodel(emodel, dim, provider)
        return {"chunks": chunks, "hnsw_nodes": nodes, "provider": provider}

    def _record_emodel(self, model, dim, provider):
        """Append an ``emodel`` provenance line beside the arena, in the
        exact JSONL shape of ``systems::append_provenance_line`` (entity 0
        marks an arena-level record)."""
        args = json.dumps(
            {"model": str(model), "dim": int(dim), "provider": provider},
            separators=(",", ":"))
        line = ('{"op":"emodel","entity":0,"args":' + args +
                ',"timestamp":"' + _now_iso8601() + '"}')
        log = Path(self.path + ".log")
        with log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _step_index(self, p):
        session = self.session
        hnsw = session.hnsw()
        ef_search = p.get("ef_search")
        if ef_search:
            hnsw.set_ef_search(int(ef_search))
        indexed = {hnsw.node_entity(i) for i in range(hnsw.node_count)}
        inserted = 0
        for eid in session.live_entities():
            if eid in indexed:
                continue
            try:
                session.get_vector(eid)
            except RuntimeError:
                continue  # no vector in the current block
            if hnsw.insert(eid) is not None:
                inserted += 1
        return {"hnsw_nodes": hnsw.node_count, "inserted": inserted}

    def _step_edges(self, p):
        session = self.session
        k = int(p.get("k", 10))
        graph = session.graph()
        graph.clear_edges()
        added = 0
        for node in range(graph.num_nodes):
            result = session.run(f"NEAREST {node} k={k}")
            if not result.success:
                raise PipelineError(
                    f"NEAREST {node} failed: {result.message}")
            for row in result.rows:
                target = row["node_id"]
                if target == node:
                    continue
                dist = float(row["ch_score"])
                if graph.add_edge(node, target,
                                   1.0 / (1.0 + dist), dist, "hnsw"):
                    added += 1
        if not session.persist_edges():
            raise PipelineError(
                "edge persistence failed (edge store unavailable)")
        session.arena().flush()
        return {"edges_added": added, "edge_count": graph.num_edges}

    def _step_info(self, p):
        """Session-level INFO: entity/HNSW/graph counts for the arena."""
        session = self.session
        return {"entities": len(session.live_entities()),
                "hnsw_nodes": session.hnsw().node_count,
                "graph_nodes": session.graph().num_nodes,
                "embed_dim": session.embed_dim}

    def _step_analyze(self, p):
        queries = list(p.get("queries") or [])
        if not queries and p.get("query"):
            queries = [p["query"]]
        if not queries:
            raise PipelineError(
                "analyze step needs query= or queries=[...]")
        session = self.session
        outcomes = []
        for query in queries:
            result = session.run(str(query))
            outcomes.append({"query": str(query),
                              "success": result.success,
                              "message": result.message})
            if not result.success:
                raise PipelineError(
                    f"CQL failed: {query!r}: {result.message}")
        return {"queries": outcomes}

    def _step_export(self, p):
        dest = str(p.get("path", "-"))
        fmt = str(p.get("format", "json")).lower()
        session = self.session
        arena = session.arena()
        graph = session.graph()

        coords = {}
        for eid in session.live_entities():
            xy = arena.embed2d(eid)
            if xy is not None:
                coords[eid] = xy

        nodes = []
        for node in range(graph.num_nodes):
            eid = session.entity_of(node)
            row = {"node_id": node, "entity": eid,
                   "degree": graph.degree(node)}
            if eid in coords:
                row["x"], row["y"] = coords[eid]
            row["text"] = _snippet(session.get_text(node))
            nodes.append(row)
        edges = list(graph.edges())

        with_coords = any("x" in row for row in nodes)
        columns = ["node_id", "entity", "degree"]
        if with_coords:
            columns += ["x", "y"]
        columns.append("text")

        if fmt == "json":
            payload = json.dumps(
                {"nodes": {"columns": columns, "rows": nodes},
                 "edges": {"columns": ["source", "target", "weight",
                                        "conductivity", "length", "type"],
                           "rows": edges}})
        elif fmt == "csv":
            out = []
            out.append(",".join(columns))
            for row in nodes:
                out.append(",".join(
                    _csv_field(row[c]) for c in columns))
            out.append("")
            out.append("source,target,weight,conductivity,length,type")
            for e in edges:
                out.append(",".join(
                    _csv_field(e[c]) for c in
                    ("source", "target", "weight", "conductivity",
                     "length", "type")))
            payload = "\n".join(out) + "\n"
        else:
            raise PipelineError(f"unknown export format {fmt!r}")

        if dest == "-":
            return {"path": None, "nodes": len(nodes),
                    "edges": len(edges), "payload": payload}
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text(payload, encoding="utf-8")
        return {"path": dest, "nodes": len(nodes), "edges": len(edges)}

    # -- 2-D coordinate helpers (the UMAP story) ---------------------------

    @property
    def vectors(self):
        """Zero-copy ``(N, dim)`` float32 view of the vector block."""
        return self.session.vector_block()

    def set_embed2d(self, coords):
        """Store 2-D coordinates as ``Embed2DComponent`` values.

        ``coords`` is either a mapping ``{entity_id: (x, y)}`` (any id
        set) or an ``(N, 2)`` array-like assigned to the entity-id-indexed
        zero-copy block (ids 0..N-1). Registers the column on demand.
        """
        arena = self.session.arena()
        if isinstance(coords, Mapping):
            for eid, (x, y) in coords.items():
                arena.set_embed2d(int(eid), float(x), float(y))
        else:
            arr = np.asarray(coords, dtype="<f4")
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
                raise ValueError(
                    "coords must be a {eid: (x, y)} mapping or an "
                    "(N, 2) array with N > 0")
            # One scalar write registers the column; the rest go through
            # the zero-copy block (the sanctioned mutation route).
            arena.set_embed2d(0, float(arr[0, 0]), float(arr[0, 1]))
            arena.embed2d_block(arr.shape[0])[:] = arr
        arena.flush()

    def embed2d(self):
        """Read back ``{entity_id: (x, y)}`` for every live entity.

        Entities are omitted when the arena has no ``Embed2D`` column;
        values read back are exact float32 round trips of what was
        written.
        """
        arena = self.session.arena()
        out = {}
        for eid in self.session.live_entities():
            xy = arena.embed2d(eid)
            if xy is not None:
                out[eid] = xy
        return out

    def embed2d_block(self, count: int = 0):
        """Zero-copy writable ``(count, 2)`` view of the Embed2D array.

        ``count=0`` covers the whole entity-capacity array. Raises when
        the column is not registered yet (write via :meth:`set_embed2d`
        first). Mutate with NumPy and :meth:`flush`-equivalent
        ``arena.flush()`` to persist.
        """
        return self.session.arena().embed2d_block(int(count))


def _csv_field(value) -> str:
    """RFC 4180 field: quote on commas/quotes/newlines, doubling quotes."""
    text = str(value)
    if any(c in text for c in (",", '"', "\n", "\r")):
        return '"' + text.replace('"', '""') + '"'
    return text


__all__ = ["Pipeline", "PipelineError", "Step",
           "SNIPPET_MAX_LEN", "EMBED2D_COMPONENT"]
