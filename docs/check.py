"""Check the manual's local links, SVGs and references. Optionally run the tutorial."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


def check_references():
    pages = list(DOCS.rglob("*.md"))
    pages.extend(ROOT / name for name in (
        "README.md", "USAGE.md", "benchmarks/README.md",
        "bindings/python/README.md", "bindings/rust/README.md",
    ))
    errors = []
    links = 0
    referenced = set()
    for page in pages:
        source = page.read_text(encoding="utf-8")
        if source.count("```") % 2:
            errors.append(f"Unclosed code fence in {page}")
        prose = re.sub(r"```.*?```", "", source, flags=re.S)
        for href in re.findall(r"\]\(([^)\s]+)\)", prose):
            if "://" in href or href.startswith("mailto:"):
                continue
            location, _, anchor = href.partition("#")
            target = (page.parent / location).resolve() if location else page
            links += 1
            referenced.add(target)
            if not target.exists():
                errors.append(f"{page.name} links to missing {href}")
            elif anchor and target.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                if anchor not in slugs:
                    errors.append(f"{page.name} links to unknown heading {href}")

    figures = list((DOCS / "assets").glob("*.svg"))
    for figure in figures:
        svg = ET.parse(figure).getroot()
        if figure not in referenced:
            errors.append(f"Unused figure {figure.name}")
        for tag in ("title", "desc"):
            if not svg.findtext("{http://www.w3.org/2000/svg}" + tag):
                errors.append(f"Missing {tag} in {figure.name}")

    api = (DOCS / "reference/c.md").read_text(encoding="utf-8")
    functions = set()
    for name in ("apeiron_c.h", "apeiron_v2.h"):
        header = (ROOT / "include/apeiron/bindings" / name).read_text(encoding="utf-8")
        header = re.sub(r"/\*.*?\*/", "", re.sub(r"//.*", "", header), flags=re.S)
        functions |= set(re.findall(r"\b(aprn_\w+)\s*\(", header))
    for function in sorted(functions):
        if f"`{function}(" not in api:
            errors.append(f"Missing C reference entry for {function}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(pages)} pages, {links} local links, {len(figures)} SVGs "
          f"and {len(functions)} C functions.")


def check_example(binary):
    # Keep the one-shot embedder's temporary files private to this run.
    with tempfile.TemporaryDirectory(prefix="apeiron-docs-") as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith("APRN_")}
        env["TMPDIR"] = directory
        arena = Path(directory) / "notes.aprn"
        cfg = ["--config", "docs/examples/fieldnotes.toml"]
        encoder = ["--embed-cmd", "python3 docs/examples/terms.py"]

        def run(*args):
            return subprocess.check_output(
                [binary, *args], cwd=ROOT, env=env, encoding="utf-8", timeout=60)

        def require(pattern, output):
            if not re.search(pattern, output):
                raise SystemExit(f"Expected {pattern!r} in\n{output}")

        run("ingest", "docs/examples/fieldnotes.jsonl", "-o", arena, *cfg, *encoder)
        info = run("info", arena)
        require(r"Entity count:\s+12\b", info)
        require(r"Embedding dim:\s+8\b", info)
        require(r"nodes:\s+12\s*/", info)
        before = arena.read_bytes()
        require(r"Nodes:\s+12\b", run("cql", "-f", arena, *cfg, "STATS"))
        hits = run("cql", "-f", arena, *cfg, *encoder, 'SEARCH "ice ocean salt" k=3')
        for phrase in ("Ice on the ocean", "Salt leaves the ice"):
            require(phrase, hits)
        require(r"3 nearest of 0", run("cql", "-f", arena, *cfg, "NEAREST 0 k=3"))
        if before != arena.read_bytes():
            raise SystemExit("The read-only tutorial queries changed the arena")
    print("Field notes ingestion, index, graph, text search and read-only reopen passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aprn", type=Path, help="path to the built CLI for the example")
    args = parser.parse_args()
    check_references()
    if args.aprn:
        check_example(args.aprn.resolve())
