"""apeiron — the higher-level Python stack on top of apeiron_native.

This package hosts the Python layers that sit above ``apeiron_native``
(the pure-ctypes binding of the engine's C API).  Today that is
``apeiron.agent`` — the natural-language query agent (T2-10/T2-14)
that turns a question into CQL through an LLM, runs it against an
arena and answers in plain language::

    python3 -m apeiron.agent ask --arena my.aprn "how many nodes?"

Importing ``apeiron`` stays cheap and side-effect free: the agent
submodule is loaded on first attribute access (and directly by
``python3 -m apeiron.agent``).
"""

import importlib
import sys

__all__ = ["agent"]


def __getattr__(name):
    # Lazy dunder, mirroring apeiron_native's: `import apeiron` never
    # touches the agent (or llmcore) until something asks for it.
    if name == "agent":
        module = sys.modules.get("apeiron.agent")
        if module is None:
            module = importlib.import_module("apeiron.agent")
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
