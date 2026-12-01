"""MOSEK licence lookup for the convexity stage (never prints or copies the licence)."""
from __future__ import annotations

import os
from pathlib import Path

#: ``<GF>/mosek.lic``: this file is ``<GF>/src/gf_framework/convexity/_mosek_env.py``.
GF_ROOT = Path(__file__).resolve().parents[3]


def ensure_mosek_license() -> None:
    """Leave ``MOSEKLM_LICENSE_FILE`` alone when it is set; otherwise point it at
    ``<GF>/mosek.lic`` if that file exists. Only the environment variable is set."""
    if "MOSEKLM_LICENSE_FILE" in os.environ:
        return
    lic = GF_ROOT / "mosek.lic"
    if lic.exists():
        os.environ["MOSEKLM_LICENSE_FILE"] = str(lic)
