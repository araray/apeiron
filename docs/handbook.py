"""Build the offline handbook from the repository Markdown and SVG files."""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path
import re

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = {
    "Start here": {
        "Apeiron": "README.md",
        "Build and test": "docs/guides/build.md",
        "First investigation": "USAGE.md",
        "Cheat sheet": "docs/cheat-sheet.md",
    },
    "Field guides": {
        "Ingestion and vectors": "docs/guides/ingestion.md",
        "Terminal dashboard": "docs/guides/exploration.md",
        "Operations": "docs/guides/operations.md",
    },
    "Reference": {
        "Command line": "docs/reference/cli.md",
        "Configuration": "docs/reference/configuration.md",
        "CQL": "docs/CQL_USAGE.md",
        "C++": "docs/reference/cpp.md",
        "C ABI": "docs/reference/c.md",
        "Python and Rust": "docs/reference/bindings.md",
        "Regression catalog": "docs/reference/regressions.md",
    },
    "Engine design": {
        "Architecture": "docs/design/architecture.md",
        "Arena format": "docs/design/storage.md",
        "Algorithms": "docs/design/algorithms.md",
        "Benchmarks": "benchmarks/README.md",
        "Measurements": "benchmarks/BENCHMARKS.md",
    },
    "Appendix": {
        "Python package": "bindings/python/README.md",
        "Rust crate": "bindings/rust/README.md",
        "Maintaining the docs": "docs/guides/maintenance.md",
    },
}


def data_url(path):
    mime = "application/pdf" if path.suffix == ".pdf" else "image/svg+xml"
    return f"data:{mime};base64," + b64encode(path.read_bytes()).decode("ascii")


def chapter(source, pages):
    """Scope headings to the page and resolve links before HTML rendering."""
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(source.read_text(encoding="utf-8"))
    prefix = pages[source]
    sections = []
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[i + 1].content.replace("`", "")
            slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            anchor = f"{prefix}-{slug}"
            token.attrSet("id", anchor)
            if token.tag == "h2":
                sections.append(f'<a href="#{anchor}">{escape(title)}</a>')
        elif token.type == "inline":
            for part in token.children or []:
                if part.type == "image":
                    part.attrSet("src", data_url(source.parent / part.attrGet("src")))
                if part.type != "link_open":
                    continue
                link, _, fragment = part.attrGet("href").partition("#")
                target = (source.parent / link).resolve() if link else source
                if target in pages:
                    dest = "#" + pages[target] + ("-" + fragment if fragment else "")
                elif target.suffix in (".svg", ".pdf"):
                    dest = data_url(target)
                    part.attrSet("download", target.name)
                else:
                    # Preserve source references for readers without a checkout.
                    part.tag = "span"
                    part.attrs = {"class": "source", "title": str(target.relative_to(ROOT))}
                    continue
                part.attrSet("href", dest)
            current = None
            for part in token.children or []:
                if part.type == "link_open":
                    current = part
                elif part.type == "link_close" and current is not None and current.tag == "span":
                    part.tag = "span"
                    part.markup = ""
    body = md.renderer.render(tokens, md.options, {})
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    if sections:
        body = body.replace("</h1>", '</h1><div class="outline">' + "".join(sections) + "</div>", 1)
    return body


def build():
    sources = [ROOT / path for group in CHAPTERS.values() for path in group.values()]
    pages = {path: f"ch{i:02}" for i, path in enumerate(sources, 1)}
    pages[ROOT / "docs/README.md"] = "contents"
    examples = sorted((ROOT / "docs/examples").glob("*.*"))
    pages.update({p: "example-" + p.stem + p.suffix[1:] for p in examples})
    nav, body = [], []
    for group, entries in CHAPTERS.items():
        nav.append(f"<h2>{group}</h2>")
        for title, path in entries.items():
            source = ROOT / path
            key = pages[source]
            nav.append(f'<a href="#{key}"><b>{key[2:]}</b>{title}</a>')
            body.append(f'<article id="{key}"><small>{group} / {key[2:]}</small>'
                        + chapter(source, pages) + '<a href="#contents">Back to contents ↑</a></article>')
    nav.append('<a href="#examples"><b>22</b>Example files</a>')
    body.append('<article id="examples"><small>Appendix / 22</small><h1>Example files</h1>')
    for file in examples:
        body.append(f'<h2 id="{pages[file]}">{file.name}</h2><pre>'
                    + escape(file.read_text(encoding="utf-8")) + "</pre>")
    css = Path(__file__).with_name("handbook.css").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Apeiron · Engine handbook</title><style>{css}</style></head>
<body><nav aria-label="Chapters" id="contents"><strong>Apeiron</strong>
<small>ENGINE HANDBOOK</small>{''.join(nav)}</nav>
<main>{''.join(body)}</article></main></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "out/apeiron.html")
    output = parser.parse_args().output
    if output.suffix.lower() != ".html":
        parser.error("Choose an .html filename")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(build(), encoding="utf-8")
    print(output)
