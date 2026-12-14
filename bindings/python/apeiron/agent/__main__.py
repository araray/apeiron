"""Command line entry point: ``python3 -m apeiron.agent``.

The stable contract the C++ CLI (``aprn ask``, src/main.cpp) spawns::

    python3 -m apeiron.agent ask --arena <path> "<question>"

Exit codes: 0 the question was answered; 1 honest failure (no LLM
provider configured, or the executor kept rejecting the generated
CQL); 2 usage error (argparse).

Env ``APRN_AGENT_CQL``: when set to a CQL statement, the LLM is
bypassed entirely — the statement is executed as-is and the answer
degrades to the deterministic result text.  This is the offline smoke
and test switch; the validator loop still runs (an invalid canned
statement still consumes its rounds and fails honestly).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from apeiron_native.ctypes_api import EFFECTS

from . import AgentError, ApeironAgent, ArenaBackend, NoLlmConfigured

_CANNED_ENV = "APRN_AGENT_CQL"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m apeiron.agent",
        description="Ask natural-language questions about an Apeiron "
                    "arena: the question is translated to CQL, executed "
                    "and answered in plain language.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser(
        "ask", help="ask one natural-language question")
    ask.add_argument("--arena", required=True, metavar="PATH",
                     help="arena file to query")
    ask.add_argument("question", nargs="+", metavar="WORD",
                     help="the question (words are joined with spaces)")
    ask.add_argument("--show-cql", action="store_true",
                     help="print the generated CQL before the answer")
    ask.add_argument("--max-rounds", type=int, default=3, metavar="N",
                     help="translation attempts before giving up "
                          "(default: 3)")
    ask.add_argument("--allow-effect", action="append", default=[],
                     metavar="NAME", dest="effects",
                     choices=sorted(EFFECTS),
                     help="permit statements with this effect (repeatable): "
                          + ", ".join(sorted(EFFECTS))
                          + ". Default: inspection only")
    ask.add_argument("--llm-config", default=None, metavar="PATH",
                    help="llmcore configuration file (default: "
                         "llmcore's own lookup)")
    return parser


def _canned_translator(cql: str):
    """Scripted translator for APRN_AGENT_CQL mode: hand out the canned
    statement for translation prompts; synthesis has no canned answer,
    so it raises and the agent falls back to the deterministic one."""
    async def translate(prompt: str) -> str:
        if "TASK: Translate" in prompt:
            return cql
        raise RuntimeError(
            f"{_CANNED_ENV} canned mode has no synthesis")
    return translate


async def run_ask(args) -> int:
    question = " ".join(args.question).strip()
    backend = ArenaBackend(args.arena, effects=args.effects)
    agent = None
    try:
        canned = os.environ.get(_CANNED_ENV, "").strip()
        if canned:
            agent = ApeironAgent(
                backend, translator=_canned_translator(canned),
                max_rounds=args.max_rounds)
        else:
            agent = ApeironAgent(
                backend, max_rounds=args.max_rounds,
                llm_config_path=args.llm_config)
        answer = await agent.ask(question)
    except NoLlmConfigured as exc:
        print(f"apeiron.agent: {exc}", file=sys.stderr)
        return 1
    except AgentError as exc:
        print(f"apeiron.agent: {exc}", file=sys.stderr)
        return 1
    finally:
        if agent is not None:
            await agent.aclose()
        backend.close()

    if not answer.success:
        print(f"apeiron.agent: {answer.answer}", file=sys.stderr)
        return 1
    if args.show_cql:
        print(f"CQL: {answer.cql}")
    print(answer.answer)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(run_ask(args))


if __name__ == "__main__":
    sys.exit(main())
