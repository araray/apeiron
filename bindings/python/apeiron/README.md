# apeiron.agent — natural-language questions

[Documentation](../../../docs/README.md) · [`aprn ask`](../../../docs/reference/cli.md#ask) · [CQL grammar](../../../docs/CQL_USAGE.md)

The package answers plain-language questions about an arena: it builds a schema context from the arena file, asks a translation model for one CQL statement, executes the statement through the same C ABI as `apeiron_native`, feeds executor errors back to the model when the statement is rejected, and synthesises a plain answer from the result and the stored text of the listed nodes. It imports without an LLM: llmcore is reached only when a question is actually asked, so the offline test suite needs no provider.

## Requirements

Python 3 with NumPy, `apeiron_native` importable and the built `libapeiron.so` loadable — the same environment the existing bindings use (`PYTHONPATH=bindings/python` from the repository root, `APRN_LIB` when several builds coexist) — plus either a working llmcore provider for real questions or the `APRN_AGENT_CQL` switch below for canned offline runs.

## Command line

The stable contract the `aprn ask` CLI command spawns. Question words are joined with spaces.

```text
python3 -m apeiron.agent ask --arena PATH QUESTION... [--show-cql]
                            [--max-rounds N] [--llm-config FILE]
```

`--show-cql` prints the accepted CQL before the answer. `--max-rounds` (default 3) caps translation attempts: each time the executor rejects a statement, its exact error text is fed back to the model for one retry, and after the last round the agent reports the failure honestly instead of guessing. `--llm-config` points llmcore at a configuration file; by default llmcore's own lookup applies. Exit status: 0 the question was answered; 1 no provider is configured or the executor kept rejecting every attempt; 2 usage error.

### Canned questions without an LLM

```sh
APRN_AGENT_CQL='SELECT COUNT(*) FROM nodes' \
PYTHONPATH=bindings/python APRN_LIB=build/libapeiron.so \
python3 -m apeiron.agent ask --arena notes.aprn "how many nodes are there"
```

With `APRN_AGENT_CQL` set, the model is bypassed: the canned statement runs as-is and the answer degrades to the deterministic result text. The validator loop still applies — an invalid canned statement consumes its rounds and fails honestly. This is the switch the offline tests and smoke runs use.

## Python API

```python
import asyncio
from apeiron.agent import ApeironAgent, ArenaBackend

async def main():
    backend = ArenaBackend("notes.aprn")
    agent = ApeironAgent(backend)          # llmcore translator, max_rounds=3
    answer = await agent.ask("what is connected to the glacier node?")
    print(answer.answer)                    # plain-language answer
    print(answer.cql, answer.attempts, answer.success)
    await agent.aclose()
    backend.close()

asyncio.run(main())
```

Agent turns default to inspection. A statement that would change the working graph (`PREDICT`), replace labels (`COMMUNITY`, `MAPPER`, `HOMOLOGY`), write the arena or create a file (`EXPORT … INTO`) is refused before it runs. The refusal goes back to the model like any other executor error. Grant effects explicitly with `ArenaBackend(path, effects=["file_export"])` or `--allow-effect file_export` (repeatable). The names are `session_graph`, `labels`, `arena_write` and `file_export`. A read-only arena can still export a file, so the arena's read-only flag does not decide this. `aprn ask` grants nothing.

`ArenaBackend` opens the arena read-only through a native session (`apeiron_native.Session`, the C `aprn_session_*` calls). That session is the same resolver `aprn cql -f` uses, so the agent sees the verified edge store, a withheld store as zero edges, and the k-NN rebuild for a legacy arena. It exposes `schema()`, `cql(statement)`, `text(entity_id)`, `introspect()` (graph source, generation, counts, capabilities) and `close()`. `knn_rebuild_cap` is accepted and ignored. `ApeironAgent` accepts any async `translator(prompt) -> str` callable in place of llmcore — this is how the tests drive the loop with fakes — plus `max_rounds` and `llm_config_path`.

## Configuring a model

Without a provider the agent fails honestly: `apeiron.agent: no LLM provider is configured (...)` on stderr and exit status 1. Give llmcore a working provider through its own configuration or pass `--llm-config FILE`. When llmcore is not installed at all, `pip install apeiron[llmcore]` adds the optional dependency declared in `pyproject.toml`.

## Offline tests

```sh
PYTHONPATH=bindings/python APRN_LIB=build/libapeiron.so \
python3 -m pytest bindings/python/tests/test_agent.py -q
```

The tests inject fake translators and canned CQL; no network or provider is contacted. `ctest` runs the same file as `agent_python_tests` under the `APEIRON_BUILD_AGENT` build gate.
