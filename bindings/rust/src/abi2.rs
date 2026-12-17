// bindings/rust/src/abi2.rs
// ============================================================================
// The typed-result C ABI (apeiron_v2.h, API-01/API-02) from Rust.
//
// A session opens an arena read-only and runs CQL dialect 2, one statement
// per `execute`. Each call returns a `Reply`: the status the C call
// returned (0 OK, 1 DEGRADED, 2 PARTIAL, a negative error class) and the
// statement's `aprn.result/2.0` envelope. A domain error is a reply; only a
// failed open is an `Err`, carrying the ERROR envelope.
// ============================================================================

use std::path::Path;
use std::ptr;

use crate::ffi;

/// The ABI major these bindings were written against (APRN_V2_ABI_MAJOR).
pub const ABI_MAJOR: u32 = 2;
/// `aprn_v2_options.flags` bit 0: transient experiments (branches).
pub const FLAG_EXPERIMENTS: u32 = 0x1;

/// The library's typed-result ABI major.
pub fn abi_major() -> u32 {
    unsafe { ffi::aprn_v2_abi_major() }
}

/// One call's outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// 0 OK, 1 DEGRADED, 2 PARTIAL, or -1 invalid, -2 unavailable, -3 I/O,
    /// -4 limit, -5 canceled, -6 stale, -7 numerical, -8 internal, -9 version.
    pub status: i32,
    /// The `aprn.result/2.0` envelope.
    pub envelope: String,
}

/// A failed open: its status and the ERROR envelope (stage `open`), when
/// one could be allocated.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenError {
    /// The negative status `aprn_v2_open` returned.
    pub status: i32,
    /// The ERROR envelope (stage `open`), or `None` after an allocation failure.
    pub envelope: Option<String>,
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "aprn_v2_open failed with status {}", self.status)?;
        if let Some(e) = &self.envelope {
            write!(f, ": {e}")?;
        }
        Ok(())
    }
}

impl std::error::Error for OpenError {}

fn bytes(s: &[u8]) -> ffi::aprn_v2_bytes {
    ffi::aprn_v2_bytes { data: if s.is_empty() { ptr::null() } else { s.as_ptr() }, size: s.len() }
}

/// The result's JSON; the result is released.
fn take(r: *mut ffi::aprn_v2_result) -> Option<String> {
    if r.is_null() {
        return None;
    }
    let mut b = ffi::aprn_v2_bytes { data: ptr::null(), size: 0 };
    let ok = unsafe { ffi::aprn_v2_result_json(r, &mut b) } == 0;
    let out = ok.then(|| {
        let slice = if b.size == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(b.data, b.size) } };
        String::from_utf8_lossy(slice).into_owned()
    });
    unsafe { ffi::aprn_v2_result_release(r) };
    out
}

/// A cancel token: `request` from any thread.
pub struct CancelToken {
    handle: *mut ffi::aprn_v2_cancel,
}

unsafe impl Send for CancelToken {}
unsafe impl Sync for CancelToken {}

impl CancelToken {
    /// A new token (aborts when the library is out of memory).
    pub fn new() -> Self {
        let handle = unsafe { ffi::aprn_v2_cancel_new() };
        assert!(!handle.is_null(), "aprn_v2_cancel_new: out of memory");
        CancelToken { handle }
    }

    /// Cancel the execute that was given this token (any thread).
    pub fn request(&self) {
        unsafe { ffi::aprn_v2_cancel_request(self.handle) }
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CancelToken {
    fn drop(&mut self) {
        unsafe { ffi::aprn_v2_cancel_release(self.handle) }
    }
}

/// A typed-result ABI session.
pub struct Abi2Session {
    handle: *mut ffi::aprn_v2_session,
}

unsafe impl Send for Abi2Session {}

impl Abi2Session {
    /// Open `path`. `experiments` enables branches; `options_json` is the
    /// options object (`""` for none), see apeiron_v2.h.
    pub fn open(path: &Path, experiments: bool, options_json: &str) -> Result<Self, OpenError> {
        let p = path.to_string_lossy();
        let o = ffi::aprn_v2_options {
            struct_size: std::mem::size_of::<ffi::aprn_v2_options>() as u32,
            abi_major: ABI_MAJOR,
            max_scratch_bytes: 0,
            max_workers: 0,
            flags: if experiments { FLAG_EXPERIMENTS } else { 0 },
            options_json: bytes(options_json.as_bytes()),
        };
        let mut out = ptr::null_mut();
        let mut err = ptr::null_mut();
        let status = unsafe { ffi::aprn_v2_open(bytes(p.as_bytes()), &o, &mut out, &mut err) };
        let envelope = take(err);
        if status != 0 {
            return Err(OpenError { status, envelope });
        }
        Ok(Abi2Session { handle: out })
    }

    /// Run one statement.
    pub fn execute(&mut self, statement: &str) -> Reply {
        self.execute_with(statement, None)
    }

    /// Run one statement under a cancel token.
    pub fn execute_with(&mut self, statement: &str, token: Option<&CancelToken>) -> Reply {
        let mut out = ptr::null_mut();
        let t = token.map_or(ptr::null(), |t| t.handle as *const _);
        let status = unsafe { ffi::aprn_v2_execute(self.handle, bytes(statement.as_bytes()), t, &mut out) };
        Reply { status, envelope: take(out).unwrap_or_default() }
    }

    /// The `aprn.capabilities/1` object.
    pub fn capabilities(&mut self) -> Reply {
        let mut out = ptr::null_mut();
        let status = unsafe { ffi::aprn_v2_capabilities(self.handle, &mut out) };
        Reply { status, envelope: take(out).unwrap_or_default() }
    }
}

impl Drop for Abi2Session {
    fn drop(&mut self) {
        unsafe { ffi::aprn_v2_close(self.handle) }
    }
}
