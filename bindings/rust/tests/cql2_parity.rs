// tests/cql2_parity.rs
// ============================================================================
// T10 (spec v1.1 CQL-01/02, API-01/02): CQL dialect 2 from Rust. The same
// script through `aprn run --dialect 2` and through Cql2Session yields the
// same records apart from operation ids and evaluation time; branches and
// named results persist across calls; the arena session may be dropped
// first; another ABI major is refused; a cancel stops the running script.
// ============================================================================

mod common;

use std::path::PathBuf;
use std::process::Command;

use apeiron::cql2::{abi_version, Cql2Session, ABI_MAJOR};
use apeiron::prelude::*;
use common::{make_prose_text, TempDir};

const SCRIPT: &str = "STATS; PATHFIND 0 TO 3 AS r; PREDICT max=10 AS p; FORK b FROM base; USE b; \
                      APPLY p max=1; EXPLAIN PATHFIND 0 TO 3; COMPARE b WITH base measures=\"edges,paths\" \
                      reference=r; HOMOLOGY sample=4; COMMUNITY; SELECT * FROM nodes LIMIT 3; UNDO";

fn arena(tmp: &TempDir) -> PathBuf {
    let path = tmp.arena_path();
    let arena = Arena::create(&path, 8, 1024).expect("arena");
    let txt = tmp.write("input.txt", &make_prose_text(6000));
    let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5).expect("pipeline");
    pipeline.ingest_file(&txt).expect("ingest");
    drop(pipeline);
    arena.flush();
    path
}

/// Drop `"operation_id":"…"` and `"at":"…"`, the two fields that name the call.
fn normalized(record: &str) -> String {
    let mut s = record.to_owned();
    for key in ["\"operation_id\":\"", "\"at\":\""] {
        if let Some(i) = s.find(key) {
            let start = i + key.len();
            let end = start + s[start..].find('"').expect("closing quote");
            s.replace_range(start..end, "-");
        }
    }
    s
}

fn aprn() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/bin/aprn");
    p.is_file().then_some(p)
}

#[test]
fn rust_and_the_cli_produce_the_same_records() {
    let tmp = TempDir::new("cql2");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    let q = Cql2Session::open(&session, None, Some("rs")).expect("cql2");
    let run = q.run(SCRIPT, true).expect("run");
    assert_eq!(run.exit_code, 0, "{:?}", run.records.last());
    assert!(run.complete());
    assert_eq!(run.records.len(), 12);
    assert!(run.records[0].starts_with("{\"schema\":\"aprn.result/2.0\",\"operation_id\":\"rs.1\""));

    let Some(cli) = aprn() else { return };
    let script = tmp.write("s.cql", SCRIPT);
    let out = Command::new(cli)
        .args(["run", "-f"]).arg(&path).args(["--dialect", "2", "--script"]).arg(&script)
        .output().expect("aprn run");
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let cli_records: Vec<String> = String::from_utf8_lossy(&out.stdout).lines().map(normalized).collect();
    let ours: Vec<String> = run.records.iter().map(|r| normalized(r)).collect();
    assert_eq!(ours, cli_records);
}

#[test]
fn state_persists_and_outlives_the_arena_session() {
    let tmp = TempDir::new("cql2-life");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    let q = Cql2Session::open(&session, None, None).expect("cql2");
    drop(session);
    let run = q.run("PATHFIND 0 TO 3 AS r; FORK b FROM base; USE b", true).expect("run");
    assert_eq!(run.exit_code, 0);
    let env = q.environment().expect("environment");
    assert_eq!(env, r#"{"active":"b","branches":["b","base"],"results":{"r":"path"}}"#);
    let named = q.result("r").expect("result").expect("named");
    assert_eq!(named, run.records[0]);
    assert_eq!(q.result("nope").expect("result"), None);
    let again = q.run("PATHFIND 0 TO 4 AS r", false).expect("run");
    assert_eq!(again.exit_code, 6);
    assert!(again.records[0].contains("\"code\":\"NAME_IN_USE\""));
    assert!(!again.complete());
}

#[test]
fn another_abi_major_is_refused() {
    assert_eq!(abi_version().0, ABI_MAJOR);
    let tmp = TempDir::new("cql2-abi");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    match Cql2Session::open_abi(&session, ABI_MAJOR + 1, None, None) {
        Err(Error::LastApi(m)) => assert!(m.contains("ABI major"), "{m}"),
        Err(e) => panic!("unexpected error {e:?}"),
        Ok(_) => panic!("another major was accepted"),
    }
}

#[test]
fn a_cancel_stops_the_running_script_only() {
    let tmp = TempDir::new("cql2-cancel");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    let q = Cql2Session::open(&session, None, None).expect("cql2");
    let script = "HOMOLOGY max_dim=0;".repeat(10000);
    let done = std::sync::atomic::AtomicBool::new(false);
    let run = std::thread::scope(|s| {
        let runner = s.spawn(|| {
            let r = q.run(&script, true).expect("run");
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            r
        });
        while !done.load(std::sync::atomic::Ordering::SeqCst) {
            q.cancel();
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        runner.join().expect("join")
    });
    assert_eq!(run.exit_code, 130);
    assert!(run.records.last().expect("records").contains("\"code\":\"INTERRUPTED\""));
    assert!(run.records.len() < 10000);
    assert_eq!(q.run("STATS", false).expect("run").exit_code, 0);
}

#[test]
fn a_partial_result_exits_five() {
    let tmp = TempDir::new("cql2-partial");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    let q = Cql2Session::open(&session, None, None).expect("cql2");
    q.set_limit("max_rows", 2).expect("limit");
    let run = q.run("COMMUNITY", false).expect("run");
    assert_eq!(run.exit_code, 5);
    assert!(run.complete());
    assert!(run.records[0].contains("\"status\":\"PARTIAL\""));
    assert!(q.set_limit("max_widgets", 1).is_err());
}

#[test]
fn a_bound_map_serves_coordinates_consistency() {
    let tmp = TempDir::new("cql2-map");
    let path = arena(&tmp);
    let session = Session::open(&path, true, 0).expect("session");
    let q = Cql2Session::open(&session, None, None).expect("cql2");
    q.bind_map("pair", &[0, 1], None, Some(&[1.0, 0.5])).expect("bind");
    let run = q.run("CONSISTENCY mode=coordinates maps=pair", false).expect("run");
    assert_eq!(run.exit_code, 0, "{:?}", run.records);
    assert!(run.records[0].contains("\"coordinates\":{\"map\":\"pair\",\"source\":[0,1],\"target\":[0,1],\"weights\":[1,0.5]}"));
    assert!(q.bind_map("short", &[0, 1], Some(&[0]), None).is_err());
    assert!(q.bind_map("empty", &[], None, None).is_err());
}
