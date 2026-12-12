"""ApeironAgent: question → CQL → executor → answer, with a validator loop.

The loop is the one from the spec's NL workflow: build schema context,
prompt the model for CQL, execute, and when the executor rejects the
statement feed its EXACT error text back to the model for a fixed
number of rounds before failing honestly.  A working statement is
followed by one synthesis call; when synthesis itself fails the agent
degrades to a deterministic answer that carries the result text.

llmcore is imported in exactly one place — inside
``_ensure_translator()`` — never at module import time, so importing
``apeiron.agent`` (and running its offline tests) needs no LLM at all.
Pass any async ``translator(prompt) -> str`` callable instead to drive
the agent with something else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Awaitable, Callable

from ._prompt import SYSTEM_MESSAGE, retry_prompt, synthesis_prompt, \
    translation_prompt

#: An async prompt→reply callable. The built-in one wraps llmcore;
#: tests inject fakes with the same shape.
Translator = Callable[[str], Awaitable[str]]

_ERROR_PREFIX = "Error: "

# Statement-opening keywords, lowercased (CQL grammar, docs/CQL_USAGE.md).
_STATEMENT_STARTS = (
    "select", "nearest", "search", "predict", "pathfind", "mapper",
    "homology", "consistency", "community", "describe", "stats",
    "help",
)


class AgentError(Exception):
    """The agent could not produce an answer."""


class NoLlmConfigured(AgentError):
    """No usable llmcore provider is available on this machine."""


@dataclass(frozen=True)
class AgentAnswer:
    """One completed ask() turn."""

    answer: str
    cql: str
    attempts: int
    result_text: str
    success: bool


def extract_cql(reply: str) -> str:
    """Pull one CQL statement out of a raw model reply.

    Handles fenced replies (```cql ... ```), leading prose lines and
    trailing semicolons; the first line that opens with a statement
    keyword wins, so "Here is the query:" preambles are skipped.
    """
    text = (reply or "").strip()
    if "```" in text:
        text = "\n".join(
            line for line in text.splitlines()
            if not line.strip().startswith("```")).strip()
    for line in text.splitlines():
        candidate = line.strip()
        while candidate.endswith(";"):
            candidate = candidate[:-1].rstrip()
        if candidate.lower().startswith(_STATEMENT_STARTS):
            return candidate
    return text.split(";")[0].strip()


def _fallback_answer(result_text: str, node_texts=None) -> str:
    """Deterministic answer when the model cannot be reached for
    synthesis: carry the executor's result text (and the blob text of
    any listed nodes) verbatim."""
    answer = "The query returned:\n" + result_text.rstrip()
    if node_texts:
        answer += ("\n\nText of the listed nodes:\n"
                   + "\n".join(f"- {t}" for t in node_texts))
    return answer


# Executor node-table rows (QueryResult::format, Executor.cpp):
# two leading spaces, then the setw(8) id, degree and community
# columns — three integers.  Aggregate rows ("  6") and prose lines
# ("1 node(s) matched") do not match.
_NODE_ROW = re.compile(r"^  (\d+)\s+\d+\s+\d+")


def _node_texts(result_text: str, backend, limit: int = 10) -> list:
    """Blob text for the nodes a node-table result mentions.

    This is the spec's synthesis input: node SELECT/NEAREST results
    list ids without text (only SEARCH rows carry snippets), so the
    agent fetches the blob text itself through the backend.
    """
    ids = []
    for line in result_text.splitlines():
        match = _NODE_ROW.match(line)
        if match:
            nid = int(match.group(1))
            if nid not in ids:
                ids.append(nid)
        if len(ids) >= limit:
            break
    out = []
    for nid in ids:
        text = backend.text(nid)
        if text:
            out.append(f"node {nid}: {text}")
    return out


class ApeironAgent:
    """Natural-language agent over one arena backend."""

    def __init__(self, backend, translator: Translator | None = None, *,
                 max_rounds: int = 3, llm_config_path=None):
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self._backend = backend
        self._translator = translator
        self._max_rounds = int(max_rounds)
        self._llm_config_path = llm_config_path
        self._own_llm = None
        self._schema_text = backend.schema().render()

    # -- configuration ------------------------------------------------------

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    @property
    def schema_text(self) -> str:
        """The rendered schema block every prompt carries."""
        return self._schema_text

    # -- the loop -------------------------------------------------------------

    async def ask(self, question: str) -> AgentAnswer:
        """Translate ``question`` to CQL, execute, and answer.

        Executor errors are fed back to the model for up to
        ``max_rounds`` attempts; when every round fails the answer
        carries the last executor error and ``success`` is False.
        """
        translator = await self._ensure_translator()
        question = " ".join((question or "").split())
        reply = await translator(
            translation_prompt(self._schema_text, question))
        cql = extract_cql(reply)
        result = self._backend.cql(cql)
        attempts = 1
        while result.startswith(_ERROR_PREFIX) and attempts < self._max_rounds:
            error = result[len(_ERROR_PREFIX):].strip()
            reply = await translator(
                retry_prompt(self._schema_text, question, cql, error))
            cql = extract_cql(reply)
            result = self._backend.cql(cql)
            attempts += 1

        if result.startswith(_ERROR_PREFIX):
            error = result[len(_ERROR_PREFIX):].strip()
            return AgentAnswer(
                answer=(f"the query failed after {attempts} attempt(s); "
                        f"the executor reported: {error}"),
                cql=cql,
                attempts=attempts,
                result_text=result,
                success=False)

        node_texts = _node_texts(result, self._backend)
        answer = await self._synthesise(translator, question, result,
                                        node_texts)
        return AgentAnswer(answer=answer, cql=cql, attempts=attempts,
                          result_text=result, success=True)

    async def aclose(self):
        """Close the underlying llmcore session when we own it."""
        if self._own_llm is not None:
            llm, self._own_llm = self._own_llm, None
            self._translator = None
            try:
                await llm.close()
            except Exception:
                pass    # closing a broken session must not mask anything

    # -- internals ----------------------------------------------------------

    async def _ensure_translator(self) -> Translator:
        if self._translator is None:
            self._translator, self._own_llm = \
                await _make_llmcore_translator(self._llm_config_path)
        return self._translator

    async def _synthesise(self, translator: Translator, question: str,
                          result: str, node_texts=None) -> str:
        try:
            reply = await translator(
                synthesis_prompt(question, result, node_texts))
            return reply.strip() or _fallback_answer(result, node_texts)
        except Exception:
            # Synthesis is best-effort: a deterministic answer that
            # carries the result text is the honest degradation.
            return _fallback_answer(result, node_texts)


async def _make_llmcore_translator(config_file_path=None):
    """Build the default translator from llmcore (imported lazily).

    Raises :class:`NoLlmConfigured` when llmcore is missing or has
    no usable provider — the CLI turns that into an honest exit-1
    message.
    """
    try:
        from llmcore import LLMCore
        from llmcore.exceptions import ConfigError, InitializationError
    except ImportError as exc:
        raise NoLlmConfigured(
            "no LLM provider is configured: llmcore is not installed "
            "(pip install llmcore, or pip install apeiron[llmcore]) "
            "and give it a working provider — see "
            "bindings/python/apeiron/README.md") from exc
    try:
        llm = await LLMCore.create(config_file_path=config_file_path)
    except (InitializationError, ConfigError) as exc:
        raise NoLlmConfigured(
            f"no LLM provider is configured ({exc}); give llmcore a "
            "working provider — see bindings/python/apeiron/README.md"
        ) from exc

    async def translate(prompt: str) -> str:
        # Only system_message and save_session are passed: llmcore
        # rejects unsupported kwargs before making any request.
        return await llm.chat(prompt, system_message=SYSTEM_MESSAGE,
                              save_session=False)

    return translate, llm
