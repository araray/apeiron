// bindings/rust/src/cql2.rs
// ============================================================================
// Apeiron — CQL dialect 2 over aprn_cql2_* (spec v1.1 Part 15, API-01/02)
// ============================================================================
//
// A Cql2Session runs dialect 2 statements and scripts with the same engine
// as `aprn cql --dialect 2`, keeping branches and named results across
// calls. Each statement yields one `aprn.result/2.0` envelope, returned as
// JSON text (this crate has no JSON dependency); `Run::exit_code` is the
// spec UX-01 class of the submission.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ffi;
use crate::session::{take_string, Session};

/// The C ABI major this crate was written against.
pub const ABI_MAJOR: u32 = 1;

/// The library's C ABI version `(major, minor)`.
pub fn abi_version() -> (u32, u32) {
    let v = unsafe { ffi::aprn_abi_version() };
    (v >> 16, v & 0xFFFF)
}

/// The records of one submission.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    /// 0, or the UX-01 class: 2 input, 3 file, 4 capability, 5 limit or an
    /// unaccepted PARTIAL, 6 state conflict, 7 numerical, 130 interrupted.
    pub exit_code: i32,
    /// One `aprn.result/2.0` envelope per statement that ran, or the one
    /// error of a submission that failed its check.
    pub records: Vec<String>,
}

impl Run {
    /// Every statement ran and none failed.
    pub fn complete(&self) -> bool {
        !self.records.iter().any(|r| r.contains("\"status\":\"ERROR\""))
    }
}

/// A dialect 2 session. Closed on drop; it shares its arena session, which
/// may be dropped first.
pub struct Cql2Session {
    handle: *mut ffi::aprn_cql2_t,
}

// The C handle serializes calls and allows `cancel` from any thread.
unsafe impl Send for Cql2Session {}
unsafe impl Sync for Cql2Session {}

impl Cql2Session {
    /// Open over `session`. `output_dir` grants SAVE a directory;
    /// `operation_prefix` fixes the operation ids (`<prefix>.<n>`).
    pub fn open(session: &Session, output_dir: Option<&Path>,
                operation_prefix: Option<&str>) -> Result<Cql2Session> {
        Self::open_abi(session, ABI_MAJOR, output_dir, operation_prefix)
    }

    /// As [`Cql2Session::open`], stating the ABI major explicitly (another
    /// major is refused).
    pub fn open_abi(session: &Session, abi_major: u32, output_dir: Option<&Path>,
                    operation_prefix: Option<&str>) -> Result<Cql2Session> {
        let dir = output_dir.map(|d| CString::new(d.to_string_lossy().as_bytes())).transpose()?;
        let prefix = operation_prefix.map(CString::new).transpose()?;
        let mut out: *mut ffi::aprn_cql2_t = std::ptr::null_mut();
        let status = unsafe {
            ffi::aprn_cql2_open(session.raw(), abi_major,
                                dir.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
                                prefix.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                                &mut out)
        };
        if status != 0 || out.is_null() {
            return Err(Error::last_api());
        }
        Ok(Cql2Session { handle: out })
    }

    /// Check `text` whole, then run it until the first error. A failed
    /// statement is a record, not an `Err`; `Err` is an invalid call.
    pub fn run(&self, text: &str, script: bool) -> Result<Run> {
        let mut out: *mut c_char = std::ptr::null_mut();
        let code = unsafe {
            ffi::aprn_cql2_run(self.handle, text.as_ptr().cast(), text.len(),
                               i32::from(script), &mut out)
        };
        if out.is_null() {
            return Err(Error::last_api());
        }
        let body = take_string(out)?;
        Ok(Run { exit_code: code, records: body.lines().map(str::to_owned).collect() })
    }

    /// Set a `[query]` limit by name for later submissions: `max_rows`,
    /// `max_results`, `max_statement_bytes`, `max_tokens`, `max_ast_depth`,
    /// `max_statements`, `homology_max_edges`, `homology_max_triangles` or
    /// `deadline_ms`; 0 is none.
    pub fn set_limit(&self, name: &str, value: u64) -> Result<()> {
        let c_name = CString::new(name)?;
        let status = unsafe { ffi::aprn_cql2_set_limit(self.handle, c_name.as_ptr(), value) };
        if status != 0 {
            return Err(Error::last_api());
        }
        Ok(())
    }

    /// Bind a restriction map for `CONSISTENCY mode=coordinates maps=NAME`:
    /// the stalk coordinates compared at each relation's source endpoint,
    /// those at its target (`None`: the same) and their weights (`None`:
    /// all 1; 0 drops a comparison). An empty source is refused by the C
    /// side; a target or weights of another length is a DimensionMismatch.
    pub fn bind_map(&self, name: &str, source: &[u32], target: Option<&[u32]>,
                    weights: Option<&[f32]>) -> Result<()> {
        let c_name = CString::new(name)?;
        let n = source.len();
        // The C side reads `n` entries from each array: a shorter one would
        // be read out of bounds.
        for len in [target.map(<[u32]>::len), weights.map(<[f32]>::len)].into_iter().flatten() {
            if len != n {
                return Err(Error::DimensionMismatch { expected: n, provided: len });
            }
        }
        let status = unsafe {
            ffi::aprn_cql2_bind_map(self.handle, c_name.as_ptr(), source.as_ptr(), n,
                                    target.map_or(std::ptr::null(), |t| t.as_ptr()),
                                    weights.map_or(std::ptr::null(), |w| w.as_ptr()))
        };
        if status != 0 {
            return Err(Error::last_api());
        }
        Ok(())
    }

    /// Stop the running submission (from another thread).
    pub fn cancel(&self) {
        unsafe { ffi::aprn_cql2_cancel(self.handle) };
    }

    /// A named result's envelope.
    pub fn result(&self, name: &str) -> Result<Option<String>> {
        let c_name = CString::new(name)?;
        let p = unsafe { ffi::aprn_cql2_result(self.handle, c_name.as_ptr()) };
        if p.is_null() {
            return Ok(None);
        }
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        unsafe { ffi::aprn_free_string(p) };
        Ok(Some(s))
    }

    /// `{"active","branches":[...],"results":{name:kind}}`.
    pub fn environment(&self) -> Result<String> {
        take_string(unsafe { ffi::aprn_cql2_environment(self.handle) })
    }
}

impl Drop for Cql2Session {
    fn drop(&mut self) {
        unsafe { ffi::aprn_cql2_close(self.handle) };
    }
}
