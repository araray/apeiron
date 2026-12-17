"""T10 (spec v1.1 CQL-01/02, API-01/02): CQL dialect 2 from Python.

The same field-notes script through ``aprn run --dialect 2`` and through
:class:`apeiron_native.cql2.Cql2Session` yields the same records, apart
from the operation ids and the evaluation time. Results are frozen and
outlive their session; branches and named results persist across calls;
errors are typed and carry byte ranges; a mismatched ABI major is refused;
a cancelled call stops only its own submission.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

import apeiron_native as ap
from apeiron_native import cql2 as c2

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "docs" / "examples"
ENCODER = "python3 docs/examples/terms.py"   # the profile the arena records

SCRIPT = (
    "USE base;\nSTATS;\nSEARCH \"ice ocean salt\" k=3 mode=dense AS matches;\n"
    "PATHFIND 0 TO 7 mode=shortest AS original;\nPREDICT method=ch3_l2_v1 max=10 AS bridges;\n"
    "FORK rain FROM base;\nUSE rain;\nAPPLY bridges max=1;\nEXPLAIN PATHFIND 0 TO 7 mode=shortest;\n"
    "COMPARE rain WITH base measures=\"edges,paths,source_coverage\" reference=original;\n"
    "UNDO;\nCOMPARE rain WITH base measures=\"edges\";\nUSE base;\nDISCARD rain;\n"
)


@pytest.fixture(scope="module")
def notes(tmp_path_factory, aprn_cli_module):
    """The field-notes arena, ingested by the CLI with the term encoder."""
    if shutil.which("python3") is None:
        pytest.skip("python3 is needed for the term encoder")
    out = tmp_path_factory.mktemp("cql2") / "notes.aprn"
    run = subprocess.run(
        [str(aprn_cli_module), "ingest", str(EXAMPLES / "fieldnotes.jsonl"), "-o", str(out),
         "--config", str(EXAMPLES / "fieldnotes.toml"), "--embed-cmd", ENCODER],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr + run.stdout
    return out


@pytest.fixture(scope="module")
def aprn_cli_module():
    for parent in Path(__file__).resolve().parents:
        for build_dir in sorted(parent.glob("build*")):
            cli = build_dir / "bin" / "aprn"
            if cli.is_file():
                return cli
    pytest.skip("the aprn CLI is not built")


@pytest.fixture()
def session(notes, monkeypatch):
    monkeypatch.chdir(REPO)       # the encoder command is relative to the repo
    with c2.Cql2Session(notes, operation_prefix="py", embed_cmd=ENCODER) as q:
        yield q


def _normalized(lines):
    out = []
    for line in lines:
        obj = json.loads(line)
        obj.pop("operation_id")
        if obj["context"]:
            obj["context"].pop("at")
        out.append(obj)
    return out


def test_python_and_the_cli_produce_the_same_records(session, notes, aprn_cli_module, tmp_path):
    script = tmp_path / "fieldnotes.cql"
    script.write_text(SCRIPT)
    cli = subprocess.run(
        [str(aprn_cli_module), "run", "-f", str(notes), "--dialect", "2", "--embed-cmd", ENCODER,
         "--script", str(script)],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert cli.returncode == 0, cli.stderr
    run = session.run(SCRIPT, script=True)
    assert run.exit_code == 0 and run.complete and len(run) == 14
    assert _normalized(r.envelope for r in run) == _normalized(cli.stdout.splitlines())
    assert [r.operation_id for r in run][:2] == ["py.1", "py.2"]
    hits = run.results[2]
    assert hits.kind == "hits" and len(hits.data["rows"]) == 3
    assert run.results[7].data["applied"][0].startswith("pset:")


def test_results_are_frozen_and_outlive_the_session(notes, monkeypatch):
    monkeypatch.chdir(REPO)
    with c2.Cql2Session(notes) as q:
        run = q.run("PATHFIND 0 TO 7 AS route")
        named = q.result("route")
    assert q._handle is None
    path = run.results[0]
    assert path.status == "OK" and path.schema == c2.RESULT_SCHEMA
    assert path.data["hops"] == len(path.data["nodes"]) - 1
    assert isinstance(path.data["nodes"], tuple)
    assert named.envelope == path.envelope
    assert path.context.snapshot.startswith("snapshot:")
    with pytest.raises(dataclasses.FrozenInstanceError):
        path.status = "ERROR"
    with pytest.raises(TypeError):
        path.data["hops"] = 0
    with pytest.raises(ap.ApeironError):
        q.run("STATS")


def test_branches_and_names_persist_across_calls(session):
    session.execute("PREDICT max=5 AS p; FORK b FROM base; USE b", script=True)
    session.execute("APPLY p max=1")
    env = session.environment()
    assert env["active"] == "b" and set(env["branches"]) == {"b", "base"}
    assert dict(env["results"]) == {"p": "proposals"}
    stats = session.execute("STATS").results[0]
    assert stats.data["overlay"] == 1
    with pytest.raises(c2.Cql2ConflictError) as info:
        session.execute("PREDICT max=5 AS p")
    assert info.value.code == "NAME_IN_USE" and info.value.exit_code == 6
    assert session.result("p") is not None and session.result("nope") is None


def test_errors_are_typed_with_byte_ranges(session):
    with pytest.raises(c2.Cql2InputError) as info:
        session.execute("PREDICT max=-1")
    e = info.value
    assert (e.code, e.stage, e.begin, e.end, e.exit_code) == ("RANGE", "validate", 12, 14, 2)
    assert isinstance(e, ap.ApeironError)
    assert e.run.results[0].context is None          # a check error ran nothing
    # Bytes, not characters: "é" is two bytes.
    run = session.run('SEARCH "été" k=-1')
    err = run.results[0].error
    assert (err.code, err.begin, err.end) == ("RANGE", 17, 19)
    with pytest.raises(c2.Cql2InputError) as unbound:   # a filter the host did not bind
        session.execute("SEARCH \"x\" filter=recent mode=lexical")
    assert unbound.value.code == "UNDEFINED_NAME"
    # A runtime error stops the script; the statements before it stay done.
    run = session.run("FORK a FROM base; USE a; UNDO; FORK z FROM base", script=True)
    assert run.exit_code == 6 and len(run) == 3 and not run.complete
    assert run.error.error.code == "NOTHING_TO_UNDO" and run.error.context is not None
    assert set(session.environment()["branches"]) == {"a", "base"}


def test_search_without_an_encoder_is_unavailable(notes):
    with c2.Cql2Session(notes) as q:
        with pytest.raises(c2.Cql2CapabilityError) as info:
            q.execute('SEARCH "ice" k=3')
    assert info.value.code == "UNAVAILABLE" and info.value.exit_code == 4


def test_a_shared_session_may_close_first(notes):
    s = ap.Session(str(notes))
    q = c2.Cql2Session(s)
    s.close()
    assert q.execute("STATS").results[0].kind == "stats"
    q.close()


def test_a_mismatched_abi_major_is_refused(notes):
    assert c2.abi_version()[0] == c2.ABI_MAJOR
    with pytest.raises(ap.ApeironError, match="ABI major"):
        c2.Cql2Session(notes, abi_major=c2.ABI_MAJOR + 1)


_LONG = "HOMOLOGY max_dim=0;" * 10000   # about a second


def test_cancelling_an_awaited_run_stops_it_and_later_runs_work(notes):
    async def main():
        with c2.Cql2Session(notes) as q:
            task = asyncio.ensure_future(q.arun(_LONG, script=True))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return (await q.arun("STATS")).exit_code
    assert asyncio.run(main()) == 0


def test_close_cancels_a_running_submission_and_waits(notes):
    q = c2.Cql2Session(notes)
    box = {}
    worker = threading.Thread(target=lambda: box.setdefault("run", q.run(_LONG, script=True)))
    worker.start()
    while not q._lock.locked() and worker.is_alive():
        pass
    q.close()                       # cancels, then waits for the run to return
    worker.join(timeout=60)
    run = box["run"]
    assert run.exit_code == 130
    assert run.results[-1].error.code == "INTERRUPTED"
    assert len(run) < 10000


def test_partial_results_are_typed_and_accepted_on_request(notes):
    with c2.Cql2Session(notes, limits={"max_rows": 3}) as q:
        with pytest.raises(c2.Cql2PartialError) as info:
            q.execute("COMMUNITY")
        assert info.value.exit_code == 5 and info.value.code == "PARTIAL"
        cut = info.value.run.results[0]
        assert cut.status == "PARTIAL" and len(cut.data["memberships"]) == 3
        assert cut.warnings[0].startswith("ROWS_CUT: 3 of")
        run = q.execute("COMMUNITY", allow_partial=True)
        assert run.partial and run.complete and run.exit_code == 5
        with pytest.raises(c2.Cql2LimitError):
            q.execute("SELECT * FROM nodes LIMIT 4")
        q.set_limit("max_rows", 0)
        assert q.execute("COMMUNITY").exit_code == 0
        with pytest.raises(ap.ApeironError, match="unknown limit"):
            q.set_limit("max_widgets", 1)


def test_lexical_and_hybrid_search_and_an_unaccepted_degradation(notes, aprn_cli_module, monkeypatch):
    monkeypatch.chdir(REPO)
    with c2.Cql2Session(notes, operation_prefix="py", embed_cmd=ENCODER) as q:
        run = q.execute('SEARCH "ice ocean" k=3 mode=lexical; SEARCH "ice ocean" k=3 mode=hybrid', script=True)
        lex, hyb = run.results
        assert lex.data["rows"][0]["score_kind"] == "bm25" and lex.data["rows"][0]["distance"] is None
        assert hyb.status == "OK" and hyb.data["rows"][0]["score_kind"] == "rrf"
        assert not run.degraded
    # Without an encoder, hybrid falls back to the lexical channel: DEGRADED.
    with c2.Cql2Session(notes, operation_prefix="py") as q:
        run = q.run('SEARCH "ice ocean" k=3 mode=hybrid')
        assert run.degraded and run.exit_code == 8
        assert run.results[0].status == "DEGRADED"
        with pytest.raises(c2.Cql2DegradedError) as e:
            q.execute('SEARCH "ice ocean" k=3 mode=hybrid')
        assert e.value.exit_code == 8 and e.value.run.degraded
        assert q.execute('SEARCH "ice ocean" k=3 mode=hybrid', allow_degraded=True).degraded
    # The CLI exits 8 the same way, and 0 with --allow-degraded.
    for extra, code in (([], 8), (["--allow-degraded"], 0)):
        cli = subprocess.run(
            [str(aprn_cli_module), "cql", "-f", str(notes), "--dialect", "2", *extra,
             'SEARCH "ice ocean" k=3 mode=hybrid'],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        assert cli.returncode == code, cli.stderr


def test_a_bound_restriction_map_serves_coordinates_consistency(notes):
    with c2.Cql2Session(notes) as q:
        q.bind_map("pair", [0, 1])
        q.bind_map("half", [0, 1], weights=[1, 0])
        first, second = q.execute(
            "CONSISTENCY mode=coordinates maps=pair; CONSISTENCY mode=coordinates maps=half", script=True).results
        assert dict(first.data["coordinates"]) == {"map": "pair", "source": (0, 1), "target": (0, 1), "weights": (1, 1)}
        assert first.data["active_rows"] == 2 * second.data["active_rows"]
        assert first.data["h1_dimension"] == 2 * second.data["h1_dimension"]
        with pytest.raises(c2.Cql2Error) as e:
            q.execute("CONSISTENCY mode=coordinates maps=absent")
        assert e.value.code == "UNDEFINED_NAME"
        with pytest.raises(ValueError):
            q.bind_map("bad", [0, 1], target=[0])


def test_a_terminal_and_a_notebook_reopen_the_same_experiment(notes, aprn_cli_module, tmp_path, monkeypatch):
    """S3: a saved experiment reopens from the terminal and from Python with
    the same head and the same source witnesses."""
    monkeypatch.chdir(REPO)
    save = ("PREDICT method=ch3_l2_v1 max=10 AS bridges;\nFORK rain FROM base;\nUSE rain;\n"
            "APPLY bridges max=1;\nEXCLUDE PASSAGE \"3\";\nSAVE rain AS \"rain.json\";\n")
    script = tmp_path / "save.cql"
    script.write_text(save)
    cli = subprocess.run(
        [str(aprn_cli_module), "run", "-f", str(notes), "--dialect", "2", "--embed-cmd", ENCODER,
         "--output-dir", str(tmp_path), "--script", str(script)],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert cli.returncode == 0, cli.stderr + cli.stdout
    saved = json.loads(cli.stdout.splitlines()[-1])["result"]
    reopen = tmp_path / "reopen.cql"
    reopen.write_text("RESTORE again FROM \"rain.json\";\n")
    terminal = subprocess.run(
        [str(aprn_cli_module), "run", "-f", str(notes), "--dialect", "2", "--embed-cmd", ENCODER,
         "--output-dir", str(tmp_path), "--script", str(reopen)],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert terminal.returncode == 0, terminal.stderr + terminal.stdout
    from_terminal = json.loads(terminal.stdout.splitlines()[-1])["result"]
    with c2.Cql2Session(notes, output_dir=tmp_path, embed_cmd=ENCODER) as q:
        restored = q.execute("RESTORE again FROM \"rain.json\"").results[0]
        assert restored.kind == "restored"
        notebook = restored.data
        q.execute("USE again")
        assert q.run("PATHFIND 0 TO 7").results[0].context.snapshot == notebook["head"]
    assert notebook["digest"] == saved["digest"] == from_terminal["digest"]
    assert notebook["head"] == from_terminal["head"]
    assert notebook["operations"] == 2
    def flat(ws):
        return [(w["entity"], w["passage"], tuple(w["roles"])) for w in ws]
    assert flat(notebook["witnesses"]) == flat(from_terminal["witnesses"])
    roles = [r for w in notebook["witnesses"] for r in w["roles"]]
    assert "masked" in roles and "linked" in roles
    assert all(w["passage"] for w in notebook["witnesses"])
