// tests/golden.rs
// ============================================================================
// Golden requests through the typed-result C ABI from Rust (API-01/02).
// contracts/golden/README.md defines the arena, the session, the
// normalization and the expected file; C++ and Python (ctypes, nanobind)
// compare against the same file.
// ============================================================================

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use apeiron::abi2::{self, Abi2Session, CancelToken};
use apeiron::ffi;
use common::TempDir;

const ENCODER: &str = "python3 docs/examples/terms.py";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

fn aprn() -> Option<PathBuf> {
    let p = repo().join("build/bin/aprn");
    p.is_file().then_some(p)
}

fn is_hex(c: u8) -> bool {
    c.is_ascii_digit() || (b'a'..=b'f').contains(&c)
}

/// Replace the string value of every `"key":"…"` with `with`.
fn blank(s: &str, key: &str, with: &str) -> String {
    let pat = format!("\"{key}\":\"");
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(&pat) {
        out.push_str(&rest[..i + pat.len()]);
        let b = rest[i + pat.len()..].as_bytes();
        let mut e = 0;
        while e < b.len() && !(b[e] == b'"' && (e == 0 || b[e - 1] != b'\\')) {
            e += 1;
        }
        out.push_str(with);
        rest = &rest[i + pat.len() + e..];
    }
    out.push_str(rest);
    out
}

/// The normalization of contracts/golden/README.md, over a whole run.
fn normalized(lines: &[String]) -> Vec<String> {
    let mut table: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for line in lines {
        let s = blank(&blank(line, "operation_id", "-"), "at", "-");
        // One left-to-right scan, so numbering follows first appearance.
        let b = s.as_bytes();
        let mut n = String::with_capacity(s.len());
        let mut i = 0;
        while i < b.len() {
            let prefix = ["corpus:", "snapshot:", "replay:", "receipt:"].iter().find(|p| s[i..].starts_with(**p));
            if let Some(p) = prefix {
                let d = i + p.len();
                let hex = d + 64 <= b.len()
                    && b[d..d + 64].iter().all(|c| is_hex(*c))
                    && (d + 64 == b.len() || !is_hex(b[d + 64]));
                if hex {
                    let digest = &s[d..d + 64];
                    let k = match table.iter().position(|t| t == digest) {
                        Some(k) => k,
                        None => {
                            table.push(digest.to_owned());
                            table.len() - 1
                        }
                    };
                    n.push_str(p);
                    n.push_str(&format!("#{}", k + 1));
                    i = d + 64;
                    continue;
                }
            }
            let ch = s[i..].chars().next().expect("char");
            n.push(ch);
            i += ch.len_utf8();
        }
        // `at head ` + 14 hex digits of a numbered digest.
        let head = "at head ";
        let mut m = String::with_capacity(n.len());
        let mut rest = n.as_str();
        while let Some(i) = rest.find(head) {
            m.push_str(&rest[..i + head.len()]);
            rest = &rest[i + head.len()..];
            let run = rest.as_bytes().iter().take_while(|c| is_hex(**c)).count();
            if run >= 8 {
                if let Some(k) = table.iter().position(|t| t.starts_with(&rest[..run])) {
                    m.push_str(&format!("#{}", k + 1));
                    rest = &rest[run..];
                }
            }
        }
        m.push_str(rest);
        let m = if m.contains("\"kind\":\"saved\"") || m.contains("\"kind\":\"restored\"") {
            blank(&blank(&m, "path", "-"), "digest", "-")
        } else {
            m
        };
        out.push(m);
    }
    out
}

fn requests(root: &Path) -> Vec<String> {
    std::fs::read_to_string(root.join("contracts/golden/fieldnotes.cql"))
        .expect("requests")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

fn json_quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[test]
fn the_options_struct_has_the_published_layout() {
    let o = ffi::aprn_v2_options {
        struct_size: 0,
        abi_major: 0,
        max_scratch_bytes: 0,
        max_workers: 0,
        flags: 0,
        options_json: ffi::aprn_v2_bytes { data: std::ptr::null(), size: 0 },
    };
    let base = &o as *const _ as usize;
    let at = |p: usize| p - base;
    assert_eq!(at(&o.struct_size as *const _ as usize), 0);
    assert_eq!(at(&o.abi_major as *const _ as usize), 4);
    assert_eq!(at(&o.max_scratch_bytes as *const _ as usize), 8);
    assert_eq!(at(&o.max_workers as *const _ as usize), 16);
    assert_eq!(at(&o.flags as *const _ as usize), 20);
    assert_eq!(at(&o.options_json as *const _ as usize), 24);
    if std::mem::size_of::<usize>() == 8 {
        assert_eq!(std::mem::size_of::<ffi::aprn_v2_options>(), 40);
    }
    assert_eq!(abi2::abi_major(), abi2::ABI_MAJOR);
}

#[test]
fn normalization_matches_the_specification() {
    let a = "a".repeat(64);
    let b = "b".repeat(64);
    let got = normalized(&[
        format!("{{\"operation_id\":\"g.1\",\"context\":{{\"corpus\":\"corpus:{a}\",\"snapshot\":\"snapshot:{b}\",\"at\":\"2026-12-17T00:00:00Z\"}},\"result\":{{\"trail\":[\"view: branch base at head {}, 3 rows\"]}}}}", "b".repeat(16)),
        format!("{{\"operation_id\":\"g.2\",\"result\":{{\"kind\":\"saved\",\"path\":\"/tmp/x/r.json\",\"digest\":\"sha256:{a}\",\"head\":\"snapshot:{b}\"}}}}"),
        format!("{{\"result\":{{\"kind\":\"path\",\"path\":\"keep\",\"digest\":\"keep\",\"x\":\"snapshot:{a}f\"}}}}"),
        format!("{{\"result\":{{\"kind\":\"packet\",\"replay\":\"replay:{}\",\"x\":\"corpus:{a}\"}}}}", "c".repeat(64)),
        format!("{{\"result\":{{\"kind\":\"reranked\",\"receipt\":{{\"id\":\"receipt:{}\"}}}}}}", "d".repeat(64)),
    ]);
    assert_eq!(got[0], "{\"operation_id\":\"-\",\"context\":{\"corpus\":\"corpus:#1\",\"snapshot\":\"snapshot:#2\",\"at\":\"-\"},\"result\":{\"trail\":[\"view: branch base at head #2, 3 rows\"]}}");
    assert_eq!(got[1], "{\"operation_id\":\"-\",\"result\":{\"kind\":\"saved\",\"path\":\"-\",\"digest\":\"-\",\"head\":\"snapshot:#2\"}}");
    assert_eq!(got[2], format!("{{\"result\":{{\"kind\":\"path\",\"path\":\"keep\",\"digest\":\"keep\",\"x\":\"snapshot:{a}f\"}}}}"));
    assert_eq!(got[3], "{\"result\":{\"kind\":\"packet\",\"replay\":\"replay:#3\",\"x\":\"corpus:#1\"}}");
    assert_eq!(got[4], "{\"result\":{\"kind\":\"reranked\",\"receipt\":{\"id\":\"receipt:#4\"}}}");
}

#[test]
fn the_golden_requests_give_the_expected_records() {
    let Some(cli) = aprn() else { return };
    let root = repo();
    // The encoder command is relative to the repository root, for the
    // ingestion and for the session's SEARCH alike.
    std::env::set_current_dir(&root).expect("cd repo");
    let tmp = TempDir::new("golden");
    let arena = tmp.arena_path();
    let ingest = Command::new(cli)
        .args(["ingest", "docs/examples/fieldnotes.jsonl", "-o"]).arg(&arena)
        .args(["--config", "docs/examples/fieldnotes.toml", "--embed-cmd", ENCODER])
        .output().expect("aprn ingest");
    assert_eq!(ingest.status.code(), Some(0), "{}", String::from_utf8_lossy(&ingest.stderr));
    let saves = tmp.path().join("saves");
    std::fs::create_dir_all(&saves).expect("saves");
    let options = format!("{{\"output_dir\":{},\"embed_cmd\":{},\"operation_prefix\":\"g\"}}",
                          json_quote(&saves.to_string_lossy()), json_quote(ENCODER));
    let mut q = Abi2Session::open(&arena, true, &options).expect("open");
    let replies: Vec<_> = requests(&root).iter().map(|r| q.execute(r)).collect();
    let envelopes: Vec<String> = replies.iter().map(|r| r.envelope.clone()).collect();
    let got: Vec<String> = normalized(&envelopes).into_iter().zip(&replies)
        .map(|(line, r)| format!("{} {}", r.status, line)).collect();
    let want: Vec<String> = std::fs::read_to_string(root.join("contracts/golden/fieldnotes.expected"))
        .expect("expected").lines().map(str::to_owned).collect();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "request {}", i + 1);
    }
    let caps = q.capabilities();
    assert_eq!(caps.status, 0);
    assert!(caps.envelope.contains("\"schema\":\"aprn.capabilities/1\""));
    // The label is shared with the design draft (revision 1); these records are revision 2.
    assert!(caps.envelope.contains("\"result_schema\":\"aprn.result/2.0\",\"result_schema_revision\":2"));
    let schema = std::fs::read_to_string(root.join("contracts/result.schema.json")).expect("schema");
    assert!(schema.contains("\"x-aprn-revision\": 2"));

    // Open errors, inspect mode and cancellation.
    let err = Abi2Session::open(&arena, false, "{\"colour\":\"red\"}").err().expect("refused");
    assert_eq!(err.status, -1);
    assert!(err.envelope.expect("envelope").contains("\"stage\":\"open\""));
    let mut inspect = Abi2Session::open(&arena, false, "").expect("open");
    assert_eq!(inspect.execute("FORK b FROM base").status, -2);
    let token = CancelToken::new();
    token.request();
    let stopped = inspect.execute_with("STATS", Some(&token));
    assert_eq!(stopped.status, -5);
    assert!(stopped.envelope.contains("\"code\":\"INTERRUPTED\""));
    assert_eq!(inspect.execute("STATS").status, 0);
}
