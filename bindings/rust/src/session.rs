// bindings/rust/src/session.rs
// ============================================================================
// Apeiron — arena sessions over aprn_session_* (spec v1.1 API-03 / T21)
// ============================================================================
//
// A Session is the same native resolver `aprn cql -f`, the nanobind
// ArenaSession and the Python agent use: live rows, the verified edge
// store (withheld when it fails verification), the legacy k-NN rebuild,
// text and vectors. Equal files therefore report equal `graph_source`
// and `generation` across every client; `introspect()` returns that
// object as JSON text (backend "c").

use std::ffi::{CStr, CString};
use std::path::Path;

use crate::cql::Effects;
use crate::error::{Error, Result};
use crate::ffi;

/// An open arena session. Closed on drop.
pub struct Session {
    handle: *mut ffi::aprn_session_t,
}

impl Session {
    /// Open a session. `read_only` maps the file read-only; `graph_k` is
    /// the k for a legacy arena's k-NN rebuild (0 = default).
    pub fn open<P: AsRef<Path>>(path: P, read_only: bool, graph_k: u32) -> Result<Session> {
        let c_path = CString::new(path.as_ref().to_string_lossy().as_bytes())?;
        let handle = unsafe {
            ffi::aprn_session_open(c_path.as_ptr(), i32::from(read_only), graph_k)
        };
        if handle.is_null() {
            return Err(Error::last_api());
        }
        Ok(Session { handle })
    }

    /// One CQL statement limited to `permitted` effects: the text reply,
    /// starting with "Error: " when the statement failed or was refused.
    pub fn cql(&self, query: &str, permitted: Effects) -> Result<String> {
        self.run(query, permitted, false)
    }

    /// One CQL statement as the `--json` object text (with "generation").
    pub fn cql_json(&self, query: &str, permitted: Effects) -> Result<String> {
        self.run(query, permitted, true)
    }

    /// The session's introspection object as JSON text.
    pub fn introspect(&self) -> Result<String> {
        take_string(unsafe { ffi::aprn_session_introspect(self.handle) })
    }

    fn run(&self, query: &str, permitted: Effects, json: bool) -> Result<String> {
        let c_query = CString::new(query)?;
        take_string(unsafe {
            ffi::aprn_session_cql(self.handle, c_query.as_ptr(), permitted.0, i32::from(json))
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { ffi::aprn_session_close(self.handle) };
    }
}

/// Copy and free a string the C side allocated; NULL is the last error.
fn take_string(out: *mut std::ffi::c_char) -> Result<String> {
    let result = if out.is_null() {
        Err(Error::last_api())
    } else {
        Ok(unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned())
    };
    unsafe { ffi::aprn_free_string(out) };
    result
}
