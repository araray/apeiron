"""Golden requests through the typed-result C ABI from Python (API-01/02).

contracts/golden/README.md defines the arena, the session, the normalization
and the expected file. The ctypes adapter and the nanobind adapter run the
same requests and must give the same statuses and normalized envelopes as
the C++ test and the Rust test, which compare against the same file.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import apeiron_native as ap
from apeiron_native import abi2

REPO = Path(__file__).resolve().parents[3]
GOLDEN = REPO / "contracts" / "golden"
ENCODER = "python3 docs/examples/terms.py"

_DIGEST = re.compile(r"(corpus:|snapshot:|replay:|receipt:)([0-9a-f]{64})(?![0-9a-f])")
_HEAD = re.compile(r"at head ([0-9a-f]{8,})")


def _blank(s: str, key: str) -> str:
    return re.sub(r'"%s":"(?:[^"\\]|\\.)*"' % key, '"%s":"-"' % key, s)


def normalized(lines):
    """The normalization of contracts/golden/README.md, over a whole run."""
    table: list[str] = []

    def number(m):
        d = m.group(2)
        if d not in table:
            table.append(d)
        return f"{m.group(1)}#{table.index(d) + 1}"

    def head(m):
        for i, d in enumerate(table):
            if d.startswith(m.group(1)):
                return f"at head #{i + 1}"
        return m.group(0)

    out = []
    for s in lines:
        s = _blank(_blank(s, "operation_id"), "at")
        s = _DIGEST.sub(number, s)
        s = _HEAD.sub(head, s)
        if '"kind":"saved"' in s or '"kind":"restored"' in s:
            s = _blank(_blank(s, "path"), "digest")
        out.append(s)
    return out


def requests():
    return [line for line in (GOLDEN / "fieldnotes.cql").read_text().splitlines()
            if line and not line.startswith("#")]


def expected():
    return (GOLDEN / "fieldnotes.expected").read_text().splitlines()


@pytest.fixture(scope="module")
def aprn_cli():
    for parent in Path(__file__).resolve().parents:
        for build_dir in sorted(parent.glob("build*")):
            cli = build_dir / "bin" / "aprn"
            if cli.is_file():
                return cli
    pytest.skip("the aprn CLI is not built")


@pytest.fixture(scope="module")
def notes(tmp_path_factory, aprn_cli):
    if shutil.which("python3") is None:
        pytest.skip("python3 is needed for the term encoder")
    out = tmp_path_factory.mktemp("golden") / "notes.aprn"
    run = subprocess.run(
        [str(aprn_cli), "ingest", "docs/examples/fieldnotes.jsonl", "-o", str(out),
         "--config", "docs/examples/fieldnotes.toml", "--embed-cmd", ENCODER],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr + run.stdout
    return out


def _backends():
    out = ["ctypes"]
    if ap.NANOBIND_AVAILABLE:
        out.append("nanobind")
    return out


def test_normalization_matches_the_specification():
    a, b = "a" * 64, "b" * 64
    got = normalized([
        '{"operation_id":"g.1","context":{"corpus":"corpus:%s","snapshot":"snapshot:%s",'
        '"at":"2026-12-17T00:00:00Z"},"result":{"trail":["view: branch base at head %s, 3 rows"]}}' % (a, b, "b" * 16),
        '{"operation_id":"g.2","result":{"kind":"saved","path":"/tmp/x/r.json","digest":"sha256:%s",'
        '"head":"snapshot:%s"}}' % (a, b),
        '{"result":{"kind":"path","path":"keep","digest":"keep","x":"snapshot:%sf"}}' % a,
        '{"result":{"kind":"packet","replay":"replay:%s","x":"corpus:%s"}}' % ("c" * 64, a),
        '{"result":{"kind":"reranked","receipt":{"id":"receipt:%s"}}}' % ("d" * 64),
    ])
    assert got[0] == ('{"operation_id":"-","context":{"corpus":"corpus:#1","snapshot":"snapshot:#2","at":"-"},'
                      '"result":{"trail":["view: branch base at head #2, 3 rows"]}}')
    assert got[1] == '{"operation_id":"-","result":{"kind":"saved","path":"-","digest":"-","head":"snapshot:#2"}}'
    assert got[2] == '{"result":{"kind":"path","path":"keep","digest":"keep","x":"snapshot:%sf"}}' % a
    assert got[3] == '{"result":{"kind":"packet","replay":"replay:#3","x":"corpus:#1"}}'
    assert got[4] == '{"result":{"kind":"reranked","receipt":{"id":"receipt:#4"}}}'


@pytest.mark.parametrize("backend", _backends())
def test_the_golden_requests_give_the_expected_records(backend, notes, tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)       # the encoder command is relative to the repo
    saves = tmp_path / "saves"
    saves.mkdir()
    options = {"output_dir": str(saves), "embed_cmd": ENCODER, "operation_prefix": "g"}
    with abi2.open_session(notes, backend=backend, experiments=True, options=options) as q:
        replies = [q.execute(r) for r in requests()]
        caps = q.capabilities()
    got = [f"{r.status} {line}" for r, line in zip(replies, normalized([r.result.envelope for r in replies]))]
    want = expected()
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want), 1):
        assert g == w, f"request {i} ({requests()[i - 1]})"
    assert caps["schema"] == "aprn.capabilities/1" and caps["abi"]["major"] == abi2.ABI_MAJOR
    assert {r.result.kind for r in replies} <= set(caps["variants"])
    # The label aprn.result/2.0 is shared with the design draft (revision 1): the
    # expected file is revision 2, the schema in contracts/ (contracts/README.md).
    schema = json.loads((REPO / "contracts" / "result.schema.json").read_text())
    assert caps["result_schema"] == "aprn.result/2.0"
    assert caps["result_schema_revision"] == schema["x-aprn-revision"] == 2


def test_a_failed_open_raises_with_its_envelope(notes):
    for backend in _backends():
        with pytest.raises(abi2.Abi2OpenError) as e:
            abi2.open_session(notes, backend=backend, options={"colour": "red"})
        assert e.value.status == -1
        assert '"stage":"open"' in e.value.envelope and "unknown member" in str(e.value)
        with pytest.raises(abi2.Abi2OpenError) as e:
            abi2.open_session(str(notes) + ".missing", backend=backend)
        assert e.value.status == -3
    assert abi2.abi_major() == 2


def test_inspect_mode_and_cancel_through_ctypes(notes):
    with abi2.Abi2Session(notes) as q:
        refused = q.execute("FORK b FROM base")
        assert refused.status == -2 and refused.result.kind == "error"
        assert "FORK" not in q.capabilities()["statements"]
        token = abi2.CancelToken()
        token.request()
        stopped = q.execute("STATS", cancel=token)
        assert stopped.status == -5 and stopped.result.data["code"] == "INTERRUPTED"
        assert q.execute("STATS").status == 0
