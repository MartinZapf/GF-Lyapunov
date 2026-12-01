#!/usr/bin/env python3
"""Verify the certified convex Lyapunov functions in ``convex/``.

STDLIB ONLY (Python >= 3.9). Run from the root of the release:

    python3 tools/verify_convex.py

For each folder of ``convex/`` it runs, in a fresh interpreter in isolated mode,

    verification/standalone/verify_convex_certificate.py convex/<name>

which proves three things in exact rational arithmetic: the function is a strict Lyapunov
function of the stated system, gains and disturbance bound (the unchanged verifier of the
paper, ``verify_certificate.py``); the function is convex (``verify_convexity.py``); and both
proofs are about the identical function. It exits 0 iff every folder ends with a line
``CONVEX CERTIFICATE VERIFIED``. Nothing here decides a proof; the verifiers do.

These functions are an extension (``docs/convexity.md``). The certificates of the paper's
theorems and tables are in ``certificates/`` and are verified by ``tools/verify_all.py``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "verification" / "standalone" / "verify_convex_certificate.py"


def main() -> int:
    folders = sorted(p for p in (ROOT / "convex").iterdir() if p.is_dir())
    if not folders:
        print("no folder in convex/")
        return 1
    ok = True
    for folder in folders:
        run = subprocess.run([sys.executable, "-I", str(VERIFIER), str(folder)],
                             capture_output=True, text=True, cwd=ROOT)
        lines = [ln for ln in run.stdout.splitlines() if ln.strip()]
        last = lines[-1] if lines else ""
        good = run.returncode == 0 and last.startswith("CONVEX CERTIFICATE VERIFIED")
        ok = ok and good
        print(f"{folder.name}: {'VERIFIED' if good else 'FAILED'} (exit code {run.returncode})")
        print(f"  {last}" if last else f"  {run.stderr.strip()[:400]}")
    print("ALL OK" if ok else "NOT ALL VERIFIED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
