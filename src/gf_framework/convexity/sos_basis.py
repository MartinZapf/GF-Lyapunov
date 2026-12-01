"""Exact helpers shared by the convexity design block and the convexity prover.

Ported unchanged from the research prototype ``research/convex_gf/cvx_cert/prove_convexity.py``
(2026-11-18). Polynomials are dicts keyed by ``(i, j, gamma)`` with ``i <= j``: the coefficient of
``v_i v_j y^gamma``. A basis element is ``(i, beta)``: the monomial ``v_i y^beta``.

No solver imports at module level. ``_in_hull`` imports scipy (HiGHS LP) lazily.
"""
from __future__ import annotations

import itertools

import numpy as np

__all__ = ["newton_basis", "parity_blocks", "pair_key", "check_representable"]


def _in_hull(points, q):
    """Exact-ish membership of q in conv(points) via LP (scipy/HiGHS)."""
    from scipy.optimize import linprog
    P = np.array(points, dtype=float)
    m = len(points)
    A_eq = np.vstack([P.T, np.ones((1, m))])
    b_eq = np.concatenate([np.array(q, dtype=float), [1.0]])
    res = linprog(np.zeros(m), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * m, method="highs")
    return res.status == 0


def newton_basis(T, n):
    """Per v-index i: integer beta with 2*beta in conv(supp of the v_i^2 coefficient)."""
    basis = []
    for i in range(n):
        P = sorted({g for (a, b, g) in T if a == i and b == i})
        if not P:
            continue
        degs = {sum(g) for g in P}
        lo = [min(g[l] for g in P) for l in range(n)]
        hi = [max(g[l] for g in P) for l in range(n)]
        ranges = [range((lo[l] + 1) // 2, hi[l] // 2 + 1) for l in range(n)]
        for beta in itertools.product(*ranges):
            if len(degs) == 1 and 2 * sum(beta) != next(iter(degs)):
                continue
            q = tuple(2 * b for b in beta)
            if q in P or _in_hull(P, q):
                basis.append((i, beta))
    return basis


def parity_blocks(basis):
    blocks = {}
    for (i, beta) in basis:
        blocks.setdefault(tuple(b % 2 for b in beta), []).append((i, beta))
    return [blocks[p] for p in sorted(blocks)]


def pair_key(e1, e2):
    (i, b1), (j, b2) = e1, e2
    g = tuple(x + y for x, y in zip(b1, b2))
    return (i, j, g) if i <= j else (j, i, g)


def check_representable(T, blocks):
    produced = set()
    for B in blocks:
        for e1 in B:
            for e2 in B:
                produced.add(pair_key(e1, e2))
    return [kk for kk in T if kk not in produced]
