#!/usr/bin/env python3
"""Check aprn.result/2.0 records against contracts/result.schema.json.

Usage: check_result.py [--schema FILE] FILE...

Each FILE holds one JSON record or JSON Lines (one record per line). Every
record is validated against the schema, then against the semantic rules the
schema cannot state (spec v1.1 Part 16, API-01): the rules of the design
kit's verification/check_contracts.py for the five worked variants, and the
same kind of rules for the other variants. Exit 0 when every record passes,
1 on the first failure, 77 when the jsonschema module is unavailable.
"""
import json
import math
import sys
from pathlib import Path

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ImportError:  # pragma: no cover - exercised only without jsonschema
    print("SKIP: python module jsonschema is not installed", file=sys.stderr)
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[1]


def finite(x):
    """Every number in a record is finite (JSON has no NaN or infinity)."""
    if isinstance(x, float):
        assert math.isfinite(x), "nonfinite number"
    elif isinstance(x, dict):
        for v in x.values():
            finite(v)
    elif isinstance(x, list):
        for v in x:
            finite(v)


def route_ok(r):
    assert r["hops"] == len(r["edges"]) == max(0, len(r["nodes"]) - 1)
    assert len(r["nodes"]) >= 1
    if len(r["nodes"]) == 1:
        assert r["cost"] == 0


def semantics(record):
    r = record["result"]
    kind = r["kind"]
    if kind == "explain":
        assert r["trail"], "an explanation has a trail"
        # PRD-01: a result that is not OK, or that names rows without a
        # verified source passage, says so among its limitations.
        lim = r["limitations"]
        assert (record["status"] == "OK") != any(l.startswith("the result is ") for l in lim)
        if r["result"] is not None:
            def field(obj, path):
                for part in path.split("."):
                    if obj is None:
                        return True
                    if part.endswith("[]"):
                        items = obj[part[:-2]]
                        assert isinstance(items, list)
                        if not items:
                            return True
                        obj = items[0]
                    else:
                        if part not in obj:
                            return False
                        obj = obj[part]
                return True
            for q in r["quantities"]:
                assert field(r["result"], q["field"]), q["field"]
            assert ('"row:' in json.dumps(r["result"])) == any("no verified source passage" in l for l in lim)
        if "chunk" in r:
            # EXP-02: a chunk of a result over its budget, never the result itself.
            ch = r["chunk"]
            assert r["result"] is None
            assert 0 <= ch["index"] < ch["count"] and ch["begin"] < ch["end"] <= ch["bytes"]
            assert len(ch["text"].encode("utf-8")) == ch["end"] - ch["begin"]
            assert ch["end"] - ch["begin"] <= ch["budget"]
            assert ch["bytes"] > ch["budget"]
            assert (ch["next"] is None) == (ch["index"] == ch["count"] - 1)
            assert (ch["index"] == 0) == (ch["begin"] == 0)
            assert (ch["end"] == ch["bytes"]) == (ch["next"] is None)
            assert any(w.startswith("CHUNKED:") for w in record["warnings"])
        else:
            inner = dict(record)
            inner["result"] = r["result"]
            semantics(inner)
    elif kind == "hits":
        assert r["candidate_count"] >= len(r["rows"])
        assert len(set(row["passage_id"] for row in r["rows"])) == len(r["rows"])
        for rank, row in enumerate(r["rows"], 1):
            assert rank == row["rank"]
            assert (row["metric"] is None) == (row["distance"] is None)
            assert all(c["begin"] < c["end"] for c in row["citations"])
    elif kind == "proposals":
        for row in r["rows"]:
            assert row["src"] != row["dst"]
            assert row["probability"] is None or row["calibration"] is not None
            assert row["witnesses"] == sorted(set(row["witnesses"]))
            assert row["eligible"] or row["reasons"], "an ineligible proposal says why"
        assert r["evaluated"] >= 0
    elif kind == "path":
        assert r["hops"] == len(r["edges"]) == max(0, len(r["nodes"]) - 1)
        if not r["nodes"]:
            assert r["cost"] is None and "NO_PATH" in record["warnings"]
        else:
            assert r["cost"] is not None
            if len(r["nodes"]) == 1:
                assert r["cost"] == 0
    elif kind == "routes":
        for route in r["routes"]:
            route_ok(route)
        if not r["routes"]:
            assert "NO_PATH" in record["warnings"]
        assert r["exact"] or record["status"] == "PARTIAL"
    elif kind == "homology":
        for bar in r["intervals"]:
            if bar["end_kind"] == "finite":
                assert bar["death"] is not None and bar["death"] >= bar["birth"]
            else:
                assert bar["death"] is None
            if not r["cutoff_complete"]:
                assert bar["end_kind"] != "essential"
        assert r["cutoff_complete"] or record["status"] == "PARTIAL"
        rep = r["report"]
        assert rep["sampled"] <= rep["eligible"]
        assert rep["edges"] <= rep["caps"]["edges"]
        assert (rep["distance"] in ("chord", "angle")) == (r["space"] == "unit_vectors")
        assert (rep["normalization"] == "unit length") == (r["space"] == "unit_vectors")
        assert rep["excluded_zero_vectors"] == 0 or r["space"] == "unit_vectors"
        assert (rep["landmark_coverage"] is None) or rep["frame"] == "landmarks"
        sens = r["seed_sensitivity"]
        if sens is not None:
            assert rep["frame"] in ("landmarks", "seeded", "stratified")
            dims = len(sens["max_bottleneck"])
            for e in sens["seeds"]:
                assert len(e["bars"]) == len(e["bottleneck"]) == dims
                assert (e["landmark_coverage"] is None) or rep["frame"] == "landmarks"
            for d in range(dims):
                col = [e["bottleneck"][d] for e in sens["seeds"]]
                want = None if None in col else max(col)
                assert sens["max_bottleneck"][d] == want
        if rep["distance"] == "angle":
            import math
            assert all(b["death"] is None or b["death"] <= math.pi + 1e-6 for b in r["intervals"])
    elif kind == "substitution":
        left = [x["passage_id"] for x in r["left"]["rows"]]
        right = [x["passage_id"] for x in r["right"]["rows"]]
        assert [x["rank"] for x in r["left"]["rows"]] == list(range(1, len(left) + 1))
        assert [x["rank"] for x in r["right"]["rows"]] == list(range(1, len(right) + 1))
        assert r["entered"] == [p for p in right if p not in left]
        assert r["dropped"] == [p for p in left if p not in right]
        assert r["kept"] == len(left) - len(r["dropped"]) == len(right) - len(r["entered"])
        assert all(m["from"] == left.index(m["passage_id"]) + 1 and m["to"] == right.index(m["passage_id"]) + 1
                   and m["from"] != m["to"] for m in r["moved"])
        assert not set(r["dependencies"]["removed"]) & set(r["dependencies"]["added"])
    elif kind == "fragility":
        assert r["tested"] == len(r["removals"])
        assert r["destroyed"] == sum(1 for m in r["removals"] if m["destroyed"])
        assert all(m["destroyed"] == (m["failure"] is not None) for m in r["removals"])
        assert all(m["route"] is not None or m["failure"] == "no_route" for m in r["removals"])
        assert [m["family"] for m in r["removals"]] == r["families"][: r["tested"]]
        assert r["capped"] == (r["tested"] < len(r["families"]))
        if r["status"] == "computed":
            assert r["baseline"] is not None and r["families"] and r["tested"] > 0
            assert abs(r["fragility"] - r["destroyed"] / r["tested"]) < 1e-12
        else:
            assert r["fragility"] is None and not r["removals"] and r["minimum"] is None
        assert (r["status"] == "no_route") == (r["baseline"] is None)
        if r["ceiling"] is not None and r["status"] == "computed":
            assert r["baseline"]["cost"] <= r["ceiling"]
        if r["minimum"] is not None:
            assert len(r["minimum"]["families"]) <= r["max_set"]
            assert r["refuted_below"] <= len(r["minimum"]["families"])
            if r["destroyed"]:
                assert len(r["minimum"]["families"]) == 1
    elif kind == "communities":
        assert r["total"] >= len(r["memberships"])
        assert len(set(m["passage_id"] for m in r["memberships"])) == len(r["memberships"])
        assert all(m["community"] < max(r["count"], 1) for m in r["memberships"])
        assert r["total"] == len(r["memberships"]) or record["status"] == "PARTIAL"
        if r["total"] == len(r["memberships"]):
            assert r["count"] == len(set(m["community"] for m in r["memberships"]))
        # m = 0: undefined modularity and gain, singletons, said so.
        assert (r["modularity"] is None) == (r["end"] == "no_relations") == (r["achieved_gain"] is None)
        if r["modularity"] is None:
            assert any(w.startswith("NO_RELATIONS") for w in record["warnings"])
            assert r["count"] == r["total"]
        assert r["disconnected"] <= r["count"]
        assert (r["disconnected"] > 0) == any(w.startswith("DISCONNECTED_COMMUNITIES") for w in record["warnings"])
    elif kind == "mapper":
        ids = [c["id"] for c in r["clusters"]]
        assert ids == list(range(len(ids)))
        for a, b in r["links"]:
            assert a != b and a < len(ids) and b < len(ids)
        listed = sum(len(c["members"]) for c in r["clusters"])
        assert listed <= r["members_total"]
        assert listed == r["members_total"] or record["status"] == "PARTIAL"
        assert not (set(r["noise"]) & set(r["unassigned"]))

        def summary_ok(sm):
            assert sm["assigned"] + sm["unassigned"] == sm["points"], 'sm["assigned"] + sm["unassigned"] == sm["points"]' + " " + str(sm)
            assert sm["noise_only"] <= sm["unassigned"], 'sm["noise_only"] <= sm["unassigned"]' + " " + str(sm)
            assert sm["multi_member"] <= sm["assigned"], 'sm["multi_member"] <= sm["assigned"]' + " " + str(sm)
            assert sm["empty_cells"] <= sm["cells"], 'sm["empty_cells"] <= sm["cells"]' + " " + str(sm)
            assert sm["isolated_clusters"] <= sm["components"] <= sm["clusters"], 'sm["isolated_clusters"] <= sm["components"] <= sm["clusters"]' + " " + str(sm)
            assert (sm["assigned"] == 0) == (sm["max_memberships"] == 0), '(sm["assigned"] == 0) == (sm["max_memberships"] == 0)' + " " + str(sm)
            if sm["points"]:
                assert abs(sm["assigned_fraction"] - sm["assigned"] / sm["points"]) < 1e-12, 'abs(sm["assigned_fraction"] - sm["assigned"] / sm["points"]) < 1e-12' + " " + str(sm)
            if sm["assigned"]:
                assert 1 <= sm["mean_memberships"] <= sm["max_memberships"], '1 <= sm["mean_memberships"] <= sm["max_memberships"]' + " " + str(sm)

        sm = r["summary"]
        summary_ok(sm)
        # A constant lens collapses the cover to one cell.
        assert 1 <= sm["cells"] <= r["intervals"] or sm["points"] == 0, 'cells within intervals ' + str(sm)
        assert sm["clusters"] <= len(r["clusters"]), 'sm["clusters"] <= len(r["clusters"])' + " " + str(sm)
        # Noise-only points are listed as noise; the others in no cluster as unassigned.
        assert sm["unassigned"] == len(r["unassigned"]) + sm["noise_only"], 'sm["unassigned"] == len(r["unassigned"]) + sm["noise_only"]' + " " + str(sm)
        for row in r.get("sweep", []):
            summary_ok(row["summary"])
            if row["base"]:
                assert row["lens"] == r["lens"] and row["co_membership_with_base"] == 1
                assert row["summary"] == sm, 'row["summary"] == sm' + " " + str(sm)
    elif kind == "consistency":
        q = r["residual"]
        assert q["mean"] <= q["max"] + 1e-6 and q["median"] <= q["max"] + 1e-6
        comp = r["components"]
        assert comp["without_inconsistency"] is None or comp["without_inconsistency"] <= comp["total"]
        assert (comp["without_inconsistency"] is None) != (comp["of_consistent_relations"] is None)
        assert r["inconsistent_relations"] <= r["relations"]
        assert (r["coordinates"] is not None) == (r["mode"] == "coordinates")
        if r["coordinates"] is not None:
            c = r["coordinates"]
            assert len(c["source"]) == len(c["target"]) == len(c["weights"]) > 0
    elif kind == "stats":
        if r["degree"] is not None:
            assert r["degree"]["min"] <= r["degree"]["mean"] <= r["degree"]["max"]
        if r["by_type"] is not None and r["relations"] is not None:
            assert sum(r["by_type"].values()) == r["relations"]
    elif kind == "table":
        assert len(r["rows"]) <= r["limit"]
        assert len(r["rows"]) <= r["total"]
        for row in r["rows"]:
            assert len(row) == len(r["columns"])
    elif kind == "branch":
        if r["action"] in ("use", "fork"):
            assert r["active"] == r["branch"] or r["action"] == "fork"
    elif kind == "comparison":
        # PRD-02: the changed inputs come before the deltas, and with none
        # (same baseline, same operations) there is no delta.
        keys = list(r.keys())
        assert keys.index("changes") < keys.index("measures")
        for c in r["changes"]:
            if c["input"] == "baseline":
                assert {"head", "generation", "profile"} <= c.keys() and "op" not in c
            else:
                assert {"op", "digest", "target"} <= c.keys() and "head" not in c
        sides = [c["side"] for c in r["changes"]]
        assert sides == sorted(sides, key=lambda s: s != "left")
        assert any(c["input"] == "baseline" for c in r["changes"]) == (not r["same_baseline"])
        if not r["changes"] and r["edges"] is not None:
            assert not r["edges"]["added"] and not r["edges"]["removed"]
        for m in r["measures"]:
            assert m in ("edges", "paths", "source_coverage", "ranks", "communities", "topology")
        assert (r["edges"] is not None) == ("edges" in r["measures"])
        assert (r["paths"] is not None) == ("paths" in r["measures"])
        assert (r["source_coverage"] is not None) == ("source_coverage" in r["measures"])
        assert (r["ranks"] is not None) == ("ranks" in r["measures"])
        assert (r["communities"] is not None) == ("communities" in r["measures"])
        assert (r["topology"] is not None) == ("topology" in r["measures"])
        if r["topology"] is not None:
            t = r["topology"]
            assert t["rows"] <= t["shared"] <= min(t["left_eligible"], t["right_eligible"])
            dims = [d["dimension"] for d in t["dimensions"]]
            assert dims == list(range(len(dims)))
            for d in t["dimensions"]:
                assert d["left_unbounded"] <= d["left_bars"] and d["right_unbounded"] <= d["right_bars"]
                assert (d["bottleneck"] is None) == (d["left_unbounded"] != d["right_unbounded"])
            assert t["changed"] == any(d["bottleneck"] is None or d["bottleneck"] > 0 for d in t["dimensions"])
        if r["communities"] is not None:
            c = r["communities"]
            assert c["moved"] <= c["shared"] <= min(c["left"]["covered"], c["right"]["covered"])
            for side in (c["left"], c["right"]):
                assert side["disconnected"] <= side["count"] <= side["covered"]
            assert len(c["matches"]) <= c["total"]
            assert len(c["matches"]) == c["total"] or record["status"] == "PARTIAL"
            for m in c["matches"]:
                assert m["left"] is not None or m["right"] is not None
                assert m["overlap"] <= min(m["left_size"], m["right_size"])
                assert (m["left"] is None) == (m["left_size"] == 0)
                assert (m["right"] is None) == (m["right_size"] == 0)
            if len(c["matches"]) == c["total"]:
                paired = sum(m["overlap"] for m in c["matches"])
                assert c["shared"] - paired == c["moved"]
                assert sum(m["left_size"] for m in c["matches"]) == c["left"]["covered"]
                assert sum(m["right_size"] for m in c["matches"]) == c["right"]["covered"]
                assert sum(1 for m in c["matches"] if m["left"]) == c["left"]["count"]
            assert (c["adjusted_rand"] is None) == (c["shared"] < 2)
        if r["ranks"] is not None:
            k = r["ranks"]
            rows = k["rows"]
            assert len({row["passage_id"] for row in rows}) == len(rows)
            for row in rows:
                assert row["left_rank"] is not None or row["right_rank"] is not None
                assert (row["left_rank"] is None) == (row["left_score"] is None)
                assert (row["right_rank"] is None) == (row["right_score"] is None)
            for side in ("left_rank", "right_rank"):
                ranks = sorted(row[side] for row in rows if row[side] is not None)
                assert ranks == list(range(1, len(ranks) + 1))
            assert k["both"] == sum(1 for row in rows if row["left_rank"] and row["right_rank"])
            assert k["left_only"] == sum(1 for row in rows if row["right_rank"] is None)
            assert k["right_only"] == sum(1 for row in rows if row["left_rank"] is None)
            assert k["moved"] <= k["both"]
            if k["left_status"] != "OK" or k["right_status"] != "OK":
                assert r["conditional"]
        if r["paths"] is not None:
            for side in (r["paths"]["left"], r["paths"]["right"]):
                assert side["hops"] == max(0, len(side["nodes"]) - 1)
                assert (side["cost"] is None) == (not side["nodes"])
        assert r["conditional"] == (r["conditional_reason"] is not None)
    elif kind == "routes":
        ev, routes = r["evidence"], r["routes"]
        assert len(ev) == len(routes)
        roles = r["roles"]
        assert (roles["shortest"] is None) == (not routes)
        assert (roles["independent"] is None) == (len(routes) < 2)
        for name in ("independent", "avoiding_inferred"):
            assert roles[name] is None or roles[name] < len(routes)
        if roles["avoiding_inferred"] is not None:
            assert ev[roles["avoiding_inferred"]]["inferred"] == 0
            assert all(e["inferred"] > 0 for e in ev[:roles["avoiding_inferred"]])
        else:
            assert all(e["inferred"] > 0 for e in ev)
        for e in ev:
            assert e["families"] == sorted(set(e["families"]))
            assert e["shared_with_shortest"] == len(set(e["families"]) & set(ev[0]["families"]))
        shared = set(ev[0]["families"]) if ev else set()
        for e in ev[1:]:
            shared &= set(e["families"])
        assert r["shared_families"] == sorted(shared)
        if ev:
            assert ev[0]["edge_overlap"] == 1 or not routes[0]["edges"]
    elif kind == "link":
        # LNK-03: the record recomputes its score, and an exclusion is
        # read against the baseline it reports.
        assert r["src"] != r["dst"]
        assert not (r["adjacent"] and r["eligible"])
        assert r["eligible"] == (not r["adjacent"] and r["score"] > 0 and r["score"] >= r["threshold"])
        ex = r["excluded"]
        excluding = bool(ex["passages"] or ex["relations"])
        assert (r["baseline"] is not None) == excluding == (r["decision_changed"] is not None)
        if excluding:
            assert r["decision_changed"] == (r["baseline"]["eligible"] != r["eligible"])
        assert r["src"] not in ex["passages"] and r["dst"] not in ex["passages"]
        internal = {i["passage_id"] for i in r["internal"]}
        assert not internal & set(ex["passages"])
        for i in r["internal"]:
            assert i["d_internal"] + i["d_external"] <= i["degree"]
            assert len(i["external"]) == i["d_external"]
        for path in r["paths"]:
            # A path runs from src to dst through internal passages.
            p = path["passages"]
            assert p[0] == r["src"] and p[-1] == r["dst"]
            assert set(p[1:-1]) <= internal
        if r["method"] == "ch3_l3_v1":
            assert all(len(x["passages"]) == 4 for x in r["paths"])
            terms = [x["contribution"] for x in r["paths"]]
        else:
            terms = [i.get("contribution", 0) for i in r["internal"]]
        if r["method"] != "legacy_cn_v1" and record["status"] != "PARTIAL":
            assert abs(sum(terms) - r["score"]) <= 1e-9 * max(1.0, r["score"])
    elif kind == "saved":
        assert r["bytes"] > 0
    elif kind == "restored":
        entities = [w["entity"] for w in r["witnesses"]]
        assert entities == sorted(set(entities))
        for w in r["witnesses"]:
            assert w["roles"] == sorted(set(w["roles"]))
    elif kind == "packet":
        ids = {i["passage_id"] for i in r["items"]}
        for c in r["costs"] or []:
            cap = r["budget"]["evidence"]
            assert c["segment_tokens"] <= c["used"] <= cap or (c["items"] == 0 and c["used"] == 0)
            assert c["primary_fits"] == (c["primary_tokens"] <= cap)
            assert (c["status"] == "PARTIAL") == (c["larger_budget"] is not None)
            assert not set(c["entered"]) & ids and set(c["dropped"]) <= ids
            assert c["items"] == len(ids) + len(c["entered"]) - len(c["dropped"])
            if c["tokenizer"] == r["tokenizer"]["name"]:
                assert not c["entered"] and not c["dropped"] and c["segment_tokens"] == r["budget"]["used"]
        turn = r["turn"]
        if turn is not None:
            ids = [i["passage_id"] for i in r["items"]]
            assert ids[: len(turn["kept"])] == turn["kept"], "kept blocks lead"
            assert set(turn["added"]) | set(turn["changed"]) == set(ids[len(turn["kept"]):])
            assert not set(turn["removed"]) & set(ids)
            assert turn["reusable_tokens"] <= turn["prefix_tokens"] or not turn["kept"]
            if not turn["same_tokenizer"]:
                assert turn["reusable_tokens"] == 0
        b = r["budget"]
        assert b["evidence"] == b["total"] - b["reserve"]
        assert b["used"] + b["remaining"] == b["evidence"]
        items = r["items"]
        tokens = sum(i["tokens"] for i in items)
        assert b["used"] <= tokens, "the segment counts more than its blocks"
        if r["tokenizer"]["name"] == "bytes":
            assert b["used"] == len(r["segment"].encode("utf-8")) == tokens
        assert r["tokenizer"]["upper_bound"] == (r["tokenizer"]["name"] == "bytes")
        assert r["tokenizer"]["recheck"] != r["tokenizer"]["upper_bound"]
        assert bool(r["segment"]) == bool(items)
        at = 0
        for i in items:
            at = r["segment"].find(i["passage_id"], at)
            assert at >= 0, "an item missing from the segment, or out of order"
            assert all(0 <= f < len(r["facets"]) for f in i["facets"])
            assert i["facets"] == sorted(set(i["facets"]))
        keys = [i["passage_id"] for i in items]
        omitted = [o["passage_id"] for o in r["omissions"]]
        assert len(set(keys)) == len(keys) and len(set(omitted)) == len(omitted)
        assert not set(keys) & set(omitted)
        assert r["candidate_count"] == len(keys) + len(omitted)
        assert r["stale"] == [i["passage_id"] for i in items if i["stale"]]
        covered = {f for i in items for f in i["facets"]}
        missing = [m["facet"] for m in r["missing"]]
        assert missing == sorted(set(missing)) and all(0 <= f < len(r["facets"]) for f in missing)
        assert not covered & set(missing)
        c = r["counter"]
        assert c["requested"] == (r["against"] is not None)
        assert not c["represented"] or c["requested"]
        assert (c["reason"] is not None) == (c["requested"] and not c["represented"])
        assert sum(i["role"] == "counter" for i in items) <= (1 if c["represented"] else 0)
        assert r["larger_budget"] is None or r["larger_budget"] > b["evidence"]
        over = any(m["reason"] == "over_budget" for m in r["missing"])
        assert not over or r["larger_budget"] is not None
    elif kind == "reranked":
        rc = r["receipt"]
        assert len(set(rc["candidates"])) == len(rc["candidates"])
        assert r["candidate_count"] == len(rc["candidates"])
        assert rc["resolved"] + len(rc["missing"]) + len(rc["stale"]) == len(rc["candidates"])
        assert set(rc["missing"]) | set(rc["stale"]) <= set(rc["candidates"])
        assert r["bypass"] == bool(rc["missing"] or rc["stale"]) == (r["reason"] is not None)
        rows = r["rows"]
        assert [x["rank"] for x in rows] == list(range(1, len(rows) + 1))
        keys = [x["passage_id"] for x in rows]
        assert len(set(keys)) == len(keys)
        seen_expansion = False
        for x in rows:
            assert (x["origin"] == "upstream") == (x["upstream_rank"] is not None)
            assert x["channel_ranks"]["upstream"] == x["upstream_rank"]
            assert (x["score"] is None) == (x["score_kind"] == "upstream")
            if x["origin"] == "upstream":
                assert not seen_expansion, "an upstream row after the expansion"
                assert rc["candidates"][x["upstream_rank"] - 1] == x["passage_id"]
                assert not x["witnesses"]
            else:
                seen_expansion = True
                assert x["passage_id"] not in rc["candidates"] and x["witnesses"]
        if r["bypass"]:
            assert keys == rc["candidates"][: len(keys)], "a bypass returns the upstream order unchanged"
            assert all(x["score"] is None and x["origin"] == "upstream" for x in rows)
    elif kind == "error":
        assert (r["begin"] is None) == (r["end"] is None)
        assert r["begin"] is None or r["begin"] <= r["end"]
    finite(record)
    json.dumps(record, allow_nan=False)


def records(path):
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return [json.loads(stripped)]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def main(argv):
    schema_path = ROOT / "contracts" / "result.schema.json"
    files = []
    it = iter(argv)
    for a in it:
        if a == "--schema":
            schema_path = Path(next(it))
        else:
            files.append(a)
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    count = 0
    for f in files:
        try:
            recs = records(f)
        except json.JSONDecodeError as e:
            print(f"FAIL {f}: not JSON or JSON Lines: {e}", file=sys.stderr)
            return 1
        for i, rec in enumerate(recs):
            errors = sorted(validator.iter_errors(rec), key=lambda e: list(e.path))
            if errors:
                e = errors[0]
                print(f"FAIL {f}:{i + 1}: schema: {e.message} at {list(e.path)}", file=sys.stderr)
                return 1
            try:
                semantics(rec)
            except AssertionError as e:
                print(f"FAIL {f}:{i + 1}: semantics: {e or 'assertion'} in {rec['result']['kind']}",
                      file=sys.stderr)
                return 1
            count += 1
    print(f"PASS: {count} record(s)")
    return 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python without -O so assertions run")
    sys.exit(main(sys.argv[1:]))
