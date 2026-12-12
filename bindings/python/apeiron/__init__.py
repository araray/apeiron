"""apeiron — the higher-level Python stack on top of apeiron_native.

This package hosts the Python layers that sit above ``apeiron_native``
(the pure-ctypes binding of the engine's C API).  Today that is
``apeiron.agent`` — the natural-language query agent (T2-10/T2-14)
that turns a question into CQL through an LLM, runs it against an
arena and answers in plain language::

    python3 -m apeiron.agent ask --arena my.aprn "how many nodes?"

— and ``apeiron.pipeline`` (T2-18), the programmable data pipeline
that chains ingest → index → edges → analyze → export steps against
one arena::

    from apeiron.pipeline import Pipeline
    Pipeline.from_toml("steps.toml").run()

Importing ``apeiron`` stays cheap and side-effect free: the agent and
pipeline submodules are loaded on first attribute access (and directly
by ``python3 -m apeiron.agent``).
"""

import importlib
import sys

__all__ = ["agent", "pipeline"]


def __getattr__(name):
    # Lazy dunder, mirroring apeiron_native's: `import apeiron` never
    # touches the agent (or llmcore) until something asks for it.
    if name in ("agent", "pipeline"):
        module = sys.modules.get(f"apeiron.{name}")
        if module is None:
            module = importlib.import_module(f"apeiron.{name}")
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
