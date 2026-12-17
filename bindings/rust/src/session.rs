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

    /// Open a session with an encoder for SEARCH: `embed_cmd` is the shell
    /// command `aprn --embed-cmd` takes; `embed_model` the declared model
    /// (empty for none).
    pub fn open_with_encoder<P: AsRef<Path>>(path: P, read_only: bool, graph_k: u32,
                                             embed_cmd: &str, embed_model: &str)
                                             -> Result<Session> {
        let c_path = CString::new(path.as_ref().to_string_lossy().as_bytes())?;
        let c_cmd = CString::new(embed_cmd)?;
        let c_model = CString::new(embed_model)?;
        let handle = unsafe {
            ffi::aprn_session_open_ex(c_path.as_ptr(), i32::from(read_only), graph_k,
                                      c_cmd.as_ptr(), c_model.as_ptr())
        };
        if handle.is_null() {
            return Err(Error::last_api());
        }
        Ok(Session { handle })
    }

    pub(crate) fn raw(&self) -> *mut ffi::aprn_session_t {
        self.handle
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

    /// One statement through the typed ABI (spec v1.1 API-02): the status
    /// code, its name and the reply (present for failed statements too).
    /// The query is passed by length, so it needs no terminator.
    pub fn cql_status(&self, query: &str, permitted: Effects, json: bool)
                      -> Result<(i32, String, String)> {
        let mut out: *mut std::ffi::c_char = std::ptr::null_mut();
        let status = unsafe {
            ffi::aprn_session_cql_status(self.handle, query.as_ptr().cast(), query.len(),
                                         permitted.0, i32::from(json), &mut out)
        };
        let name = unsafe { CStr::from_ptr(ffi::aprn_status_name(status)) }
            .to_string_lossy()
            .into_owned();
        let reply = take_string(out)?;
        Ok((status, name, reply))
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
pub(crate) fn take_string(out: *mut std::ffi::c_char) -> Result<String> {
    let result = if out.is_null() {
        Err(Error::last_api())
    } else {
        Ok(unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned())
    };
    unsafe { ffi::aprn_free_string(out) };
    result
}
