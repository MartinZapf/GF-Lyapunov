"""Typed errors of the opt-in convexity stage (no solver imports)."""
from __future__ import annotations


class ConvexityError(Exception):
    """Base class of the convexity stage's typed errors."""


class ConvexityUnsupportedError(ConvexityError, ValueError):
    """Convexity was requested in a configuration that cannot pose it.

    The convexity blocks exist only in the MOSEK Task-API encoding of the joint
    design (``solver="MOSEK_DIRECT"``). Any other backend, and any fallback to
    one, would silently return a design WITHOUT the convexity constraint, so it
    is refused instead.
    """
