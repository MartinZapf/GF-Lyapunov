"""Convexity of generalized-form Lyapunov functions (opt-in stage).

A convex strict Lyapunov function also decreases along the implicit Euler recursion, so it
certifies implicit discretizations. This subpackage holds

- :mod:`.block`: the convexity SOS block appended to the MOSEK_DIRECT joint design
  (``ConvexityConfig``, ``linear_map``, ``build_groups``, ``group_to_mosek_blocks``,
  ``solve_with_convexity``);
- :mod:`.prove`: the exact-rational convexity prover (``python -m gf_framework.convexity.prove``),
  whose records are re-checked by ``verification/standalone/verify_convexity.py``;
- :mod:`.sos_basis`: the exact Newton-basis helpers shared by both.

It is opt-in: neither ``gf_framework`` nor ``gf_framework.verification`` imports it, and it
imports no solver (mosek, cvxpy) at module import time. Ported from the research prototype in
``research/convex_gf`` (2026-11-18).
"""
from gf_framework.convexity.block import (
    ConvexityConfig,
    ConvexityGroup,
    build_groups,
    group_to_mosek_blocks,
    linear_map,
    solve_with_convexity,
)
from gf_framework.convexity.errors import ConvexityError, ConvexityUnsupportedError
from gf_framework.convexity.sos_basis import newton_basis, pair_key, parity_blocks

__all__ = [
    "ConvexityConfig", "ConvexityGroup", "linear_map", "build_groups",
    "group_to_mosek_blocks", "solve_with_convexity",
    "ConvexityError", "ConvexityUnsupportedError",
    "newton_basis", "parity_blocks", "pair_key",
]
