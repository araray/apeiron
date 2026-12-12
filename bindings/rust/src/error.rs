// bindings/rust/src/error.rs
// ============================================================================
// Apeiron — error type for the safe wrappers (hand-rolled, no thiserror)
// ============================================================================

use std::error::Error as StdError;
use std::ffi::CStr;
use std::fmt;

use crate::ffi;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors surfaced by the safe Apeiron wrappers.
///
/// The dominant case is [`Error::LastApi`]: a `aprn_*` call signalled
/// failure and the message is copied out of the thread-local
/// `aprn_last_error()` buffer. The remaining variants are raised by the
/// wrappers themselves, before or after an FFI call, when calling through
/// would be invalid, ambiguous, or undefined behavior.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// An `aprn_*` call failed; the message was copied from
    /// `aprn_last_error()`. When the C side fails without setting the
    /// buffer (e.g. `aprn_hnsw_insert` returning `u32::MAX`), the
    /// message is a "no details" placeholder.
    LastApi(String),
    /// A string argument (path, command, query) contained an interior NUL
    /// byte, so it cannot be passed as a C string.
    NulString(std::ffi::NulError),
    /// A path argument was not valid UTF-8; the C API takes UTF-8 strings.
    NonUtf8(String),
    /// A filesystem operation done by the wrapper (e.g. statting an arena
    /// file to derive its size) failed.
    Io(String),
    /// A vector length disagrees with the number of floats the C side will
    /// actually read. Passing such a vector to `aprn_hnsw_search`
    /// (or attaching to a persisted index with a mismatched `dim`) would
    /// read out of bounds, so the wrapper rejects it first.
    DimensionMismatch {
        /// Number of floats the C side expects.
        expected: usize,
        /// Number of floats actually supplied.
        provided: usize,
    },
    /// A graph node index is outside the graph's node range. The C++
    /// implementation throws `std::out_of_range` across the C ABI in this
    /// case, so the wrapper rejects it first.
    NodeOutOfRange {
        /// The offending node id (the first out-of-range endpoint).
        node: u32,
        /// Number of nodes in the graph.
        num_nodes: u32,
    },
}

impl Error {
    /// Builds the [`Error::LastApi`] case from the current
    /// `aprn_last_error()` contents. The message is copied immediately —
    /// the C-side pointer is only valid until the next `aprn_*` call on
    /// this thread.
    pub(crate) fn last_api() -> Error {
        Error::LastApi(last_error_message())
    }
}

/// Copies the thread-local last-error message, falling back to a placeholder
/// when the C side failed without setting one (it returns NULL when the
/// buffer is empty).
pub(crate) fn last_error_message() -> String {
    unsafe {
        let p = ffi::aprn_last_error();
        if p.is_null() {
            String::from("C API call failed without setting aprn_last_error()")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::LastApi(msg) => write!(f, "Apeiron C API error: {msg}"),
            Error::NulString(e) => {
                write!(f, "string argument contained an interior NUL byte: {e}")
            }
            Error::NonUtf8(p) => write!(f, "path argument is not valid UTF-8: {p}"),
            Error::Io(msg) => write!(f, "filesystem error: {msg}"),
            Error::DimensionMismatch { expected, provided } => write!(
                f,
                "dimension mismatch: the C side reads {expected} floats, got {provided}"
            ),
            Error::NodeOutOfRange { node, num_nodes } => write!(
                f,
                "node {node} out of range (graph has {num_nodes} nodes)"
            ),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Error::NulString(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::ffi::NulError> for Error {
    fn from(e: std::ffi::NulError) -> Self {
        Error::NulString(e)
    }
}
