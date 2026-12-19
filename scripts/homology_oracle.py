#!/usr/bin/env python3
"""Reference barcodes from Ripser.py and GUDHI for the homology oracle test.

Spec Part 12: "Compare interval multisets against Ripser.py on complete
Euclidean fixtures and GUDHI on matched finite complexes. Match within
1e-6 + 1e-5 x |reference| after agreeing on precision and zero-bar
filtering."

Each fixture is a point set made from a fixed seed, stored exactly. Its
distances are computed in float64 by a fixed sequence of operations and
rounded to float32, here and in the engine's test, so both read the same
distances. Ripser.py computes the full Vietoris-Rips
barcode from that matrix; GUDHI computes the barcode of the Rips complex
truncated at the fixture's radius (the matched finite complex), or of the
full complex. The engine's side is tests/test_homology_oracle.cpp.

    homology_oracle.py            write tests/data/homology_oracle.json
    homology_oracle.py --check    recompute and compare with the stored file

Needs numpy, ripser and gudhi (a venv with Python <= 3.13 has wheels).
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "data" / "homology_oracle.json"


def circle(n, r, cx, cy, rng, noise):
    t = np.sort(rng.uniform(0, 2 * math.pi, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1) + rng.normal(0, noise, (n, 2))


def fixtures():
    rng = np.random.default_rng(20261219)
    line = np.stack([np.arange(120, dtype=np.float64), np.zeros(120)], 1)
    return [
        ("circle24", circle(24, 1.0, 0, 0, rng, 0.03), None),
        ("two_circles", np.concatenate([circle(16, 1.0, 0, 0, rng, 0.02), circle(16, 0.6, 3.5, 0, rng, 0.02)]), None),
        ("cloud3d_40", rng.uniform(-1, 1, (40, 3)), None),
        ("line120", line, None),
        ("line120_reversed", line[::-1].copy(), None),
        ("circle24_bounded", circle(24, 1.0, 0, 0, rng, 0.03), 0.4),
        ("cloud3d_40_bounded", rng.uniform(-1, 1, (40, 3)), 0.55),
    ]


def matrix(points):
    # Differences, squares and a left-to-right sum in float64, the square
    # root, then float32: the engine's test computes the same operations.
    n, dim = points.shape
    d = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            acc = 0.0
            for k in range(dim):
                t = float(points[i, k]) - float(points[j, k])
                acc += t * t
            d[i, j] = d[j, i] = np.float32(math.sqrt(acc))
    return d


def bars(pairs, dim):
    out = []
    for b, d in pairs:
        if not math.isinf(d) and np.float32(d) <= np.float32(b):
            continue  # zero length: filtered on both sides
        death = None if math.isinf(d) else float(np.float32(d))
        out.append({"dim": dim, "birth": float(np.float32(b)), "death": death})
    return out


def ripser_bars(dist):
    import ripser

    dg = ripser.ripser(dist, maxdim=1, distance_matrix=True)["dgms"]
    return bars(dg[0], 0) + bars(dg[1], 1)


def gudhi_bars(dist, radius):
    import gudhi

    rc = gudhi.RipsComplex(distance_matrix=dist.astype(np.float64).tolist(),
                           max_edge_length=math.inf if radius is None else radius)
    st = rc.create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2, min_persistence=-1)
    out = []
    for dim in (0, 1):
        out += bars(st.persistence_intervals_in_dimension(dim), dim)
    return out


def build():
    import gudhi
    from importlib.metadata import version

    doc = {
        "about": "Reference barcodes for tests/test_homology_oracle.cpp, written by scripts/homology_oracle.py",
        "tolerance": "1e-6 + 1e-5 * |reference|; bars of zero length are filtered on both sides",
        "oracles": {"ripser": version("ripser"), "gudhi": gudhi.__version__, "numpy": np.__version__},
        "fixtures": [],
    }
    for name, points, radius in fixtures():
        dist = matrix(points)
        fx = {"name": name, "radius": radius, "points": [[float(c) for c in p] for p in points]}
        if radius is None:
            fx["ripser"] = ripser_bars(dist)
        fx["gudhi"] = gudhi_bars(dist, radius)
        doc["fixtures"].append(fx)
    return doc


def dump(doc):
    # One fixture per line keeps the file reviewable; floats round-trip.
    head = {k: v for k, v in doc.items() if k != "fixtures"}
    lines = [json.dumps(head)[:-1] + ', "fixtures": [']
    lines += [json.dumps(f, separators=(",", ":")) + ("," if i + 1 < len(doc["fixtures"]) else "")
              for i, f in enumerate(doc["fixtures"])]
    lines.append("]}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="recompute and compare with the stored file")
    args = ap.parse_args()
    try:
        doc = build()
    except ImportError as e:
        print(f"homology_oracle: needs numpy, ripser and gudhi ({e})", file=sys.stderr)
        return 2
    text = dump(doc)
    if args.check:
        stored = OUT.read_text()
        if json.loads(stored)["fixtures"] != json.loads(text)["fixtures"]:
            print(f"homology_oracle: {OUT.relative_to(ROOT)} differs from the oracles' barcodes", file=sys.stderr)
            return 1
        print(f"homology_oracle: {len(doc['fixtures'])} fixtures match the oracles")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(doc['fixtures'])} fixtures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
