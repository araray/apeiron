"""apeiron.agent — natural-language queries over an Apeiron arena.

Public surface
--------------
======================  ==================================================
``ApeironAgent``        async ``ask(question) -> AgentAnswer``: translate
                        the question to CQL through an LLM, execute it
                        through the backend, feed executor errors back to
                        the model (validator loop), synthesise a plain
                        answer
``AgentAnswer``         frozen result: answer text, the CQL, attempts,
                        raw executor output, success flag
``AgentError``          the agent could not produce an answer
``NoLlmConfigured``     no usable llmcore provider on this machine
``ArenaBackend``         read-only arena adapter (schema facts, serving
                        graph, HNSW attach, text, CQL execution)
``SchemaContext``        what the LLM is told about one arena;
                        ``render()`` produces the prompt block
``ComponentInfo``        one registered component column
======================  ==================================================

The backend is the swappable seam: it talks to ``apeiron_native``
(and through it to the ctypes C ABI), so a future nanobind-backed
implementation can slot in behind the same small surface
(``schema()` / ``cql()`` / ``text()`` / ``close()``).
"""

from ._agent import (
    AgentAnswer,
    AgentError,
    ApeironAgent,
    NoLlmConfigured,
)
from ._backend import ArenaBackend
from ._schema import ComponentInfo, SchemaContext

__all__ = [
    "AgentAnswer",
    "AgentError",
    "ApeironAgent",
    "ArenaBackend",
    "ComponentInfo",
    "NoLlmConfigured",
    "SchemaContext",
]
