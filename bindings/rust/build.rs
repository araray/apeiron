// bindings/rust/build.rs
// ============================================================================
// Apeiron Rust bindings — link configuration for libapeiron.so
// ============================================================================
//
// The C++ engine builds `libapeiron.so` (see the recipe in README.md). Cargo
// needs to know where it lives at *link* time; at *run* time the embedded
// rpath (or LD_LIBRARY_PATH) resolves it.
//
// Resolution order for the library path:
//   1. $APRN_LIB if set and the file exists (may be a path to the .so).
//   2. <crate>/../../build/libapeiron.so  (the in-tree CMake build).
//
// If neither exists the build fails with instructions that name $APRN_LIB
// when it is set, else the default lookup — rather than deferring to a
// cryptic linker error. Rerun triggers:
//   - APRN_LIB changes.
//   - the resolved .so is rebuilt (mtime change).

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let default_lib = manifest_dir.join("../../build/libapeiron.so");
    let explicit_lib = env::var_os("APRN_LIB").map(PathBuf::from);

    let lib: Option<&Path> = explicit_lib
        .as_ref()
        .filter(|p| p.is_file())
        .map(PathBuf::as_path)
        .or_else(|| default_lib.is_file().then_some(default_lib.as_path()));

    let lib = match lib {
        Some(lib) => lib,
        None => {
            let mut msg = String::from(
                "apeiron: could not locate libapeiron.so — the Rust bindings link \
                 against the Apeiron C API.\n",
            );
            if let Some(p) = &explicit_lib {
                msg.push_str(&format!("  APRN_LIB is set to {}, but that file does not exist.\n", p.display()));
            }
            msg.push_str(&format!(
                "  Default lookup: {} {}\n",
                default_lib.display(),
                if default_lib.is_file() { "(exists)" } else { "(missing)" }
            ));
            msg.push_str(
                "Fix one of these ways:\n  \
                 1. Build the C++ engine first (see bindings/rust/README.md), then rerun cargo.\n  \
                 2. Point APRN_LIB at an existing libapeiron.so and rerun cargo, e.g.\n     \
                 APRN_LIB=/path/to/libapeiron.so cargo test\n",
            );
            panic!("{}", msg);
        }
    };

    let dir = lib.parent().expect("libapeiron.so path has a parent directory");

    // Link-time lookup directory (rustc -L).
    println!("cargo:rustc-link-search=native={}", dir.display());
    // Run-time lookup directory: embedded as DT_RUNPATH, so test/example
    // binaries find the .so without LD_LIBRARY_PATH. LD_LIBRARY_PATH still
    // takes precedence over RUNPATH and can override it.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());

    println!("cargo:rerun-if-env-changed=APRN_LIB");
    println!("cargo:rerun-if-changed={}", lib.display());
}
