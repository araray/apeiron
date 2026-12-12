# Maintain the documentation

[Documentation](../README.md) · [Build and test](build.md)

Run the documentation checks from the repository root. The first command uses the Python standard library. The second also exercises the compiled CLI in a temporary directory.

```sh
python3 docs/check.py
python3 docs/check.py --aprn ./build/bin/aprn
```

The script checks inline local links, simple heading anchors, balanced fences, SVG descriptions, references to figures and function coverage against the public C header. It exercises the 12-note example, checks the dimension and index count, looks for both tied passages and verifies that reading the arena leaves its bytes unchanged. It does not test the order of tied hits.

## Offline handbook

With Python 3.10+ and `markdown-it-py` installed, assemble the manuals into one HTML file. This optional build reads the Markdown sources, embeds the diagrams and example files, and shows repository paths in tooltips on source references. Output goes to the ignored `out` directory by default.

```sh
python3 docs/handbook.py
```

Open `out/apeiron.html` in a browser. Use the chapter list or browser Find to search across the whole manual. The file can be copied to a computer without the repository or a network connection. Pass a different output filename as the first argument to keep separate editions.

## When a feature changes

| Change | Review together |
| --- | --- |
| Command options, parser or defaults | [CLI](../reference/cli.md), [configuration](../reference/configuration.md), [CQL](../CQL_USAGE.md), [cheat sheet](../cheat-sheet.md), [reference card](../assets/reference-card.svg) and `--help` |
| Persistence or ID mapping | [Architecture](../design/architecture.md), [format](../design/storage.md), [operations](operations.md), [C++](../reference/cpp.md) and [binding views](../reference/bindings.md) |
| Graph scoring or topology | [Algorithms](../design/algorithms.md), [exploration](exploration.md), [example graph](../assets/fieldnotes.svg) and [measurements](../../benchmarks/BENCHMARKS.md) |
| ABI or callable surface | [C header](../../include/apeiron/bindings/apeiron_c.h), [C contracts](../reference/c.md), [Python declarations](../../bindings/python/apeiron_native/ctypes_api/_ctypes.py) and [Rust mirror](../../bindings/rust/src/ffi.rs) |

Rebuild and rerun the walkthrough from an empty output directory. Compile the [C++](../examples/session.cpp) and [C](../examples/search.c) examples, run [Python](../examples/read_notes.py) and [Rust](../examples/read_notes.rs) against the same arena, then exercise the dashboard sequence in one session. Keep dated measurements tied to their build. A reserved field becomes a documented capability once a writer and reader actually use it.

## Update the figures

The editable originals are self-contained SVGs in [assets](../assets/). Each has a viewBox, a title and a description. The cover and numbered figures use a dark background with cream type, teal links and amber emphasis. The A4 card uses dark text on a light page. Keep essential information available in Markdown.

The figures were exported with VectorCraft. With `vectorcraft-cli` on your path, preview a change without overwriting the SVG.

```sh
preview=$(mktemp -d)
vectorcraft-cli --safe-mode run --in docs/assets/fieldnotes.svg \
  --export "$preview/fieldnotes.png" --width 896
```

Inspect label fit at the embedded width. Keep text and shapes editable. For the field notes figure, compare the full edge list from `SELECT * FROM edges` with the numbered endpoints. Check the highlighted path against the same arena and configuration. Use a fresh run's observed results if the index implementation changes.

Regenerate the printable card with VectorCraft and Ghostscript, then inspect it at actual size. Replace the published PDF only when the page and the [Markdown sheet](../cheat-sheet.md) agree.

```sh
preview=$(mktemp -d)
vectorcraft-cli --safe-mode convert docs/assets/reference-card.svg "$preview/card.pdf"
gs -q -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -sPAPERSIZE=a4 -dFIXEDMEDIA \
  -dPDFFitPage -sOutputFile="$preview/reference-card.pdf" "$preview/card.pdf"
pdfinfo "$preview/reference-card.pdf"
```
