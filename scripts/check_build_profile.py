#!/usr/bin/env python3
"""Check that a build tree is the profile it was configured as.

Spec Part 20, T22 "Minimal and optional builds" and OPS-02 ("A disabled
feature is different from an unsupported one"). For one build directory:

- `aprn doctor --json` reports, under "build", the TUI, visualizer and
  plugin options exactly as the tree's CMakeCache.txt sets them;
- the optional artifacts exist exactly when their option is on
  (bin/aprn-viz, the example plugins, aprn_bench);
- a disabled TUI is refused by name: `aprn tui` exits 1 saying this build
  has no TUI support, not that the command is unknown.

Registered as the ctest `build_profile`, so each configured tree checks
itself: the default build, a minimal one (-DAPEIRON_BUILD_TUI=OFF
-DAPEIRON_BUILD_PLUGINS=OFF) and the visualizer build.

    check_build_profile.py BUILD_DIR
"""

import json
import pathlib
import subprocess
import sys


def cache(build):
    out = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("APEIRON_BUILD_") and ":BOOL=" in line:
            name, value = line.split(":BOOL=", 1)
            out[name[len("APEIRON_BUILD_"):].lower()] = value.strip().upper() in ("ON", "1", "TRUE", "YES")
    return out


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    build = pathlib.Path(sys.argv[1]).resolve()
    opts = cache(build)
    aprn = build / "bin" / "aprn"
    failures = []

    def expect(ok, what):
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            failures.append(what)

    doctor = subprocess.run([str(aprn), "doctor", "--json"], capture_output=True, text=True, timeout=120)
    report = json.loads(doctor.stdout)["build"]
    for key in ("tui", "viz", "plugins"):
        expect(report[key] == opts.get(key, False),
               f"doctor reports {key}={str(report[key]).lower()}, configured {str(opts.get(key, False)).lower()}")

    artifacts = {
        "viz": build / "bin" / "aprn-viz",
        "bench": build / "bin" / "aprn_bench",
        "plugins": build / "plugins" / "liblink_predictor.so",
    }
    for key, path in artifacts.items():
        on = opts.get(key, False)
        expect(path.exists() == on, f"{path.relative_to(build)} {'exists' if path.exists() else 'is absent'} "
                                    f"with {key} {'on' if on else 'off'}")

    if not opts.get("tui", True):
        tui = subprocess.run([str(aprn), "tui"], capture_output=True, text=True, timeout=60)
        expect(tui.returncode == 1 and "built without TUI support" in tui.stderr,
               f"a disabled TUI is refused by name (exit {tui.returncode}: {tui.stderr.strip()[:80]})")
        unknown = subprocess.run([str(aprn), "no-such-command"], capture_output=True, text=True, timeout=60)
        expect(unknown.stderr != tui.stderr, "and differently from an unknown command")

    profile = ", ".join(f"{k} {'on' if v else 'off'}" for k, v in sorted(opts.items()))
    print(f"build profile: {profile}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
