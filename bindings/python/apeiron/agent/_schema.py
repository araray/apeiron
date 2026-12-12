"""Schema context: what the LLM needs to know about one arena."""

from __future__ import annotations

from dataclasses import dataclass

# core::EdgeType names in persisted numeric order (Graph.hpp) — the same
# codes aprn_graph_add_edge_full accepts on the wire.
EDGE_TYPE_VOCABULARY = (
    "Original",
    "HNSW",
    "Hallucinated",
    "Physarum",
    "Manual",
)

# Executor-resolvable vocabularies for this binding (see docs/CQL_USAGE.md
# and the capability wiring in src/bindings/apeiron_c.cpp).
NODE_FIELDS = ("id", "node_id", "degree", "community", "cluster_id")
NODE_PREDICATES = (
    "connected_to(N)",
    "has_type(Name)",
    "isolated()",
    "hub()",
    'text CONTAINS "substring"',
)
EDGE_FIELDS = (
    "source",
    "src",
    "target",
    "dst",
    "weight",
    "conductivity",
    "length",
    "type",
)
NODE_AGGREGATE_FIELDS = NODE_FIELDS
EDGE_AGGREGATE_FIELDS = EDGE_FIELDS
AGGREGATES = ("COUNT", "AVG", "SUM", "MIN", "MAX")
STATEMENT_KEYWORDS = (
    "SELECT",
    "FROM",
    "WHERE",
    "GROUP BY",
    "LIMIT",
    "OFFSET",
    "NEAREST",
    "SEARCH",
    "PREDICT",
    "PATHFIND",
    "MAPPER",
    "HOMOLOGY",
    "CONSISTENCY",
    "COMMUNITY",
    "DESCRIBE",
    "STATS",
    "HELP",
    "AND",
    "OR",
    "NOT",
    "CONTAINS",
)


@dataclass(frozen=True)
class ComponentInfo:
    """One registered component column of the arena's ECS registry."""

    name: str
    element_size: int
    elements: int


@dataclass(frozen=True)
class SchemaContext:
    """Facts about one arena, rendered into the translation prompt."""

    entity_count: int
    entity_capacity: int
    embedding_dim: int
    components: tuple
    node_count: int
    edge_count: int
    edge_types_present: tuple
    hnsw_nodes: int
    has_text: bool

    def render(self) -> str:
        """The prompt block describing this arena."""
        components = ", ".join(
            f"{c.name} ({c.elements} slots of {c.element_size} bytes)"
            for c in self.components
        ) or "none registered"
        present = ", ".join(self.edge_types_present) or "none"
        vocabulary = ", ".join(EDGE_TYPE_VOCABULARY)
        node_fields = ", ".join(NODE_FIELDS)
        node_predicates = ", ".join(NODE_PREDICATES)
        edge_fields = ", ".join(EDGE_FIELDS)
        node_aggregates = ", ".join(NODE_AGGREGATE_FIELDS)
        edge_aggregates = ", ".join(EDGE_AGGREGATE_FIELDS)
        aggregates = ", ".join(AGGREGATES)
        keywords = ", ".join(STATEMENT_KEYWORDS)
        text_line = ("available (persisted text chunks)"
                     if self.has_text else
                     "not available (no ingest run stored text)")
        return f"""Arena facts:
- Entities: {self.entity_count} live of {self.entity_capacity} capacity
- Embedding dimension: {self.embedding_dim}
- Registered components: {components}
- Serving graph: {self.node_count} node(s), {self.edge_count} directed
  adjacency entries (one undirected link appears as two)
- Edge types present in this arena: {present}
- HNSW index: {self.hnsw_nodes} node(s)
- Node text: {text_line}

Field vocabulary:
- Node WHERE fields: {node_fields}
- Node predicates: {node_predicates}
- Edge WHERE fields: {edge_fields}
- Edge type values (match by quoted name): {vocabulary}
- Aggregate functions: {aggregates} over node fields ({node_aggregates})
  or edge fields ({edge_aggregates})
- Statement keywords: {keywords}

Runtime notes:
- Submit EXACTLY ONE statement per reply; the executor runs one
  statement per call and carries no state between calls.
- SEARCH is unavailable through this binding (no embedding provider):
  it reports "No embedding provider available". Use NEAREST with an
  explicit node id instead.
- metadata[...] predicates are unavailable through this binding.
- Keywords are case-insensitive; quote string values; node ids are
  0-based positions among the live entities."""


def edge_type_name(code: int) -> str:
    """Persisted edge-type code → vocabulary name."""
    if 0 <= code < len(EDGE_TYPE_VOCABULARY):
        return EDGE_TYPE_VOCABULARY[code]
    return f"type{code}"
