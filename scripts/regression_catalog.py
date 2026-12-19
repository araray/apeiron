#!/usr/bin/env python3
"""Print docs/reference/regressions.md from tests/regression_catalog.json.

Spec Part 20, "Permanent regression catalog". The catalog maps every fixture
T01-T22 to the tests that exercise each clause of its assertion, or states
the gap. RegressionCatalog.* checks that every named test exists and that
this page matches the catalog.

    python3 scripts/regression_catalog.py          # rewrite the page
    python3 scripts/regression_catalog.py --check  # exit 1 if it is stale
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "tests" / "regression_catalog.json"
PAGE = ROOT / "docs" / "reference" / "regressions.md"


def cite(ref: str) -> str:
    return f"`{ref}`"


def render(cat: dict) -> str:
    fixtures = cat["fixtures"]
    clauses = [c for f in fixtures for c in f["clauses"]]
    gaps = [(f, c) for f in fixtures for c in f["clauses"] if c.get("gap")]
    limits = [c for f in fixtures for c in f["clauses"] if c.get("limit")]
    out = [
        "# Regression catalog",
        "",
        "Spec Part 20 names 22 permanent regression fixtures, T01 to T22. "
        "This page maps each clause of each fixture's assertion to the tests that exercise it. "
        "Where no test does, it states the gap.",
        "",
        "The source is `tests/regression_catalog.json`; this page is printed from it by "
        "`scripts/regression_catalog.py`. "
        "The `RegressionCatalog.*` tests fail when a named test no longer exists, "
        "when a clause has neither tests nor a stated gap, or when this page is stale.",
        "",
        "Names are cited as follows:",
        "",
        "- `Suite.Name` is a GoogleTest test in `tests/`;",
        "- `py:file::name` is a Python test in `bindings/python/tests/`;",
        "- `rust:file::name` is a Rust test in `bindings/rust/tests/`;",
        "- `ctest:name` is a ctest registered in `CMakeLists.txt`.",
        "",
        f"There are {len(clauses)} clauses. {len(clauses) - len(gaps)} are covered, "
        f"{len(limits)} of them with a stated limit; "
        f"{len(gaps)} {'is an open gap' if len(gaps) == 1 else 'are open gaps'}. "
        "A gap may still cite the nearest tests.",
        "",
    ]
    if gaps:
        out += ["## Open gaps", ""]
        for f, c in gaps:
            out.append(f"- **{f['id']}**, {c['clause']}: {c['gap']}")
        out.append("")
    for f in fixtures:
        out += [f"## {f['id']}", "", f"{f['assertion']}", "", "Contracts: " + ", ".join(f["contracts"]) + ".", ""]
        for c in f["clauses"]:
            out.append(f"- **{c['clause']}**")
            for t in c["tests"]:
                out.append(f"  - {cite(t)}")
            if c.get("limit"):
                out.append(f"  - Limit: {c['limit']}")
            if c.get("gap"):
                out.append(f"  - Gap: {c['gap']}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    text = render(json.loads(CATALOG.read_text(encoding="utf-8")))
    if "--check" in sys.argv[1:]:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
            print(f"{PAGE} is stale: run python3 scripts/regression_catalog.py", file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
