// tests/session_identity.rs
// ============================================================================
// Sessions (spec v1.1 API-03 / T21): the Rust client opens the same native
// resolver as the CLI and Python, reports graph_source / generation through
// introspection, stamps results with the generation, and keeps inspection
// sessions from changing anything.
// ============================================================================

mod common;

use apeiron::prelude::*;
use common::{make_prose_text, TempDir};

/// The value of a top-level JSON key (numbers and strings, no nesting).
fn json_field<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle).unwrap_or_else(|| panic!("{key} missing in {json}")) + needle.len();
    let rest = &json[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end].trim_matches('"')
}

#[test]
fn session_reports_identity_and_stamps_results() {
    let tmp = TempDir::new("session");
    let path = tmp.arena_path();
    {
        let arena = Arena::create(&path, 8, 1024).expect("arena");
        let txt = tmp.write("input.txt", &make_prose_text(4000));
        let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5).expect("pipeline");
        pipeline.ingest_file(&txt).expect("ingest");
        drop(pipeline);
        arena.flush();
    }

    let session = Session::open(&path, true, 0).expect("session");
    let info = session.introspect().expect("introspect");
    assert_eq!(json_field(&info, "backend"), "c");
    assert_eq!(json_field(&info, "dialect"), "cql-v1");
    assert_eq!(json_field(&info, "read_only"), "true");
    let generation = json_field(&info, "generation").to_owned();
    assert_ne!(generation, "0");
    assert!(!json_field(&info, "graph_source").is_empty());

    let stats = session.cql_json("STATS", cql::Effects::NONE).expect("STATS");
    assert_eq!(json_field(&stats, "success"), "true");
    assert_eq!(json_field(&stats, "generation"), generation);

    // Inspection only: PREDICT is refused before it runs; nothing changes.
    let refused = session.cql("PREDICT", cql::Effects::NONE).expect("PREDICT");
    assert!(refused.starts_with("Error: "), "{refused}");
    let again = session.introspect().expect("introspect");
    assert_eq!(json_field(&again, "generation"), generation);
}

#[test]
fn typed_status_reports_ok_invalid_and_limit() {
    let tmp = TempDir::new("status");
    let path = tmp.arena_path();
    {
        let arena = Arena::create(&path, 8, 1024).expect("arena");
        let txt = tmp.write("input.txt", &make_prose_text(4000));
        let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5).expect("pipeline");
        pipeline.ingest_file(&txt).expect("ingest");
        drop(pipeline);
        arena.flush();
    }
    let session = Session::open(&path, true, 0).expect("session");
    let (status, name, reply) = session.cql_status("STATS", cql::Effects::NONE, false).expect("stats");
    assert_eq!((status, name.as_str()), (0, "ok"));
    assert!(reply.contains("Nodes:"), "{reply}");
    let (status, name, reply) = session.cql_status("STATS trailing", cql::Effects::NONE, true).unwrap();
    assert_eq!((status, name.as_str()), (-1, "invalid_input"));
    assert!(reply.contains("\"stage\":\"parse\""), "{reply}");
    let (status, name, _) = session.cql_status("NEAREST 0 k=5000000", cql::Effects::NONE, false).unwrap();
    assert_eq!((status, name.as_str()), (-4, "limit"));
}

#[test]
fn opening_a_missing_arena_is_an_error() {
    let tmp = TempDir::new("missing");
    let err = Session::open(tmp.path().join("absent.aprn"), true, 0)
        .err()
        .expect("expected an error");
    assert!(err.to_string().contains("cannot open a session"), "{err}");
}

/// A top-level JSON value as text: a scalar, or an object or array taken
/// whole by counting brackets (the introspection holds no brackets in strings).
fn json_value<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle).unwrap_or_else(|| panic!("{key} missing in {json}")) + needle.len();
    let rest = &json[start..];
    match rest.as_bytes().first() {
        Some(b'{') | Some(b'[') => {
            let mut depth = 0i32;
            for (i, c) in rest.char_indices() {
                match c {
                    '{' | '[' => depth += 1,
                    '}' | ']' => {
                        depth -= 1;
                        if depth == 0 {
                            return &rest[..=i];
                        }
                    }
                    _ => {}
                }
            }
            rest
        }
        _ => {
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            &rest[..end]
        }
    }
}

fn aprn() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/bin/aprn");
    p.is_file().then_some(p)
}

/// T21 (review 6ae6cee §6): Rust resolves the same session as the CLI, field
/// by field, for a derived graph and for the committed store that replaces it.
#[test]
fn rust_and_the_cli_resolve_the_same_graph_source_field_by_field() {
    const SHARED: [&str; 9] = ["dialect", "read_only", "graph_source", "graph_source_detail", "generation",
                               "nodes", "edges", "edge_types", "embedder"];
    let tmp = TempDir::new("session-cli");
    let path = tmp.arena_path();
    {
        let arena = Arena::create(&path, 8, 1024).expect("arena");
        let txt = tmp.write("input.txt", &make_prose_text(4000));
        let mut pipeline = Pipeline::create_stub(&arena, 16, 256, 5).expect("pipeline");
        pipeline.ingest_file(&txt).expect("ingest");
        drop(pipeline);
        arena.flush();
    }
    let Some(cli) = aprn() else { return };
    let mut sources = Vec::new();
    for step in 0..2 {
        if step == 1 {
            let built = std::process::Command::new(&cli).args(["graph", "build"]).arg(&path)
                .output().expect("aprn graph build");
            assert_eq!(built.status.code(), Some(0), "{}", String::from_utf8_lossy(&built.stderr));
        }
        let out = std::process::Command::new(&cli).args(["cql", "-f"]).arg(&path)
            .args(["--introspect", "--json", "STATS"]).output().expect("aprn cql");
        assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let mut lines = stdout.lines();
        let cli_info = lines.next().expect("introspection").to_owned();
        let cli_stats = lines.next().expect("stats").to_owned();
        assert_eq!(json_value(&cli_info, "backend"), "\"cli\"");

        let session = Session::open(&path, true, 0).expect("session");
        let info = session.introspect().expect("introspect");
        for key in SHARED {
            assert_eq!(json_value(&info, key), json_value(&cli_info, key), "step {step}, {key}");
        }
        let stats = session.cql_json("STATS", cql::Effects::NONE).expect("STATS");
        assert_eq!(json_value(&stats, "generation"), json_value(&cli_stats, "generation"));
        sources.push(json_value(&info, "graph_source").to_owned());
    }
    assert_eq!(sources[1], "\"loaded\"");
}
