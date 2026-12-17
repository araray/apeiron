"""Spec v1.1 Part 10: proposal sets and review decisions from Python."""

from __future__ import annotations

import pytest

import apeiron_native as ap


def test_propose_review_and_check(ingested_path):
    path, _ = ingested_path
    session = ap.ArenaSession.open(path, read_only=False)
    edges = session.run("SELECT * FROM edges")
    first = session.propose(max=5)
    assert first["set"].startswith("pset:") and first["existed"] is False
    assert first["status"] == "complete"
    assert 0 < len(first["proposals"]) <= 5
    again = session.propose(max=5)
    assert again["set"] == first["set"] and again["existed"] is True
    # Proposing changes no relation.
    assert len(session.run("SELECT * FROM edges").rows) == len(edges.rows)

    p = first["proposals"][0]
    assert p["state"] == "proposed" and p["revision"] == 0
    assert p["witnesses"] and len(p["witnesses"][0]) >= 3
    # One stub-ingested document is one evidence family: its chunks are no
    # independent support for one another.
    assert p["roots"] == [] and p["independent_roots"] == 0
    assert p["eligible"] is False and "no independent root" in p["ineligible_reason"]

    with pytest.raises(RuntimeError, match="cannot go from proposed to accepted"):
        session.review(p["id"], "accepted", reason="skip")
    r = session.review(p["id"], "in_review", expect_rev=0, op_id="py-1")
    assert r["state"] == "in_review" and r["revision"] == 1
    with pytest.raises(RuntimeError, match="stale revision"):
        session.review(p["id"], "accepted", reason="x", expect_rev=0)
    # Grants (ID-03) belong to an acceptance; assert needs the reviewer's evidence.
    with pytest.raises(ValueError, match="grants take"):
        session.review(p["id"], "accepted", reason="x", grants=["fly"])
    with pytest.raises(RuntimeError, match="entails"):
        session.review(p["id"], "accepted", reason="x", grants=["assert"])
    r = session.review(p["id"], "accepted", reason="useful bridge", expect_rev=1,
                       evidence=["notebook p.3"], grants=["rank", "assert"])
    assert r["grants"] == "rank,assert"

    accepted = session.proposals(state="accepted")
    assert [x["id"] for x in accepted] == [p["id"]]
    assert accepted[0]["history"][1]["evidence"] == ["notebook p.3"]
    assert accepted[0]["grants"] == "rank,assert"
    assert accepted[0]["history"][1]["grants"] == "rank,assert"
    assert session.check_proposals() == []
    with pytest.raises(ValueError):
        session.proposals(state="maybe")
    session.close()
