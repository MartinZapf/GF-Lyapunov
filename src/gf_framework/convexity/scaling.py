"""Exact gain-scaling families of a generalized-form vector field (opt-in, no solver imports).

Why
---
A directly designed convex Lyapunov function of the PID-like loop is badly scaled: at degree 10
its diagonal coefficients span six orders of magnitude, and at higher degree the original
coordinates stop working (from degree 13 the solver returns no usable design there) although a
certificate exists. A change of coordinates
cures this, but the weighted dilation of a homogeneous system cannot help (it only multiplies a
homogeneous function by a constant). What helps is a diagonal state scaling that is NOT a
dilation, combined with a time scaling. Such a map turns the system into the same system at
other gains and another disturbance bound; the certificate is then produced for that scaled
system and carried back exactly.

What this module does
---------------------
For a field ``dx_i/dt = sum_t kappa_t * prod_j phi(x_j)^{a_tj}`` and the map

    z_j = c^{p_j} x_j,        dt = c^{q} dtau          (c > 0),

every coefficient is multiplied by ``c^E`` with ``E = q + p_i - sum_j p_j a_tj``. The module

1. finds, from exact evaluations of the dynamics builder alone, how each coefficient depends on
   each gain and on the disturbance bound (the dynamics are affine in both; this is checked),
2. solves the linear system "structural coefficients keep exponent 0, all coefficients of one
   gain share one exponent" over the rationals, removes the symmetries (solutions with all gain
   exponents 0, i.e. the dilation), and returns the remaining integer directions
   (:class:`ScalingDirection`),
3. maps gains, bound and a function along a direction in exact arithmetic, and
4. re-checks, term by term in exact arithmetic, that the transformed original field IS the
   field built at the scaled gains (:func:`check_equivalence`). Nothing is trusted from steps 1
   and 2 without this check.

Consequence used by the pipeline: if ``U_z`` is a convex strict Lyapunov function of the scaled
system (gains ``c^{e_g} g``, bound ``c^{e_d} delta0``), then ``U(x) = U_z(c^{p} x)`` is a convex
strict Lyapunov function of the original system at bound ``delta0``: a positive diagonal linear
map preserves convexity, positive definiteness and homogeneity, and
``dU/dt = c^{-q} dU_z/dtau`` along corresponding solutions, for every admissible disturbance
(the inclusion's endpoints are mapped onto each other because ``c^{e_d} > 0``).

A vertex "dynamics" is any sequence of objects with ``.terms``, each term having
``.coefficient``, ``.exponents`` and ``.term_types`` (the package's ``GeneralizedForm``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .errors import ConvexityError

__all__ = [
    "ScalingError", "ScalingDirection", "field_table", "rational_power",
    "derive_scaling_directions", "transform_field", "check_equivalence",
    "map_function", "balance_parameter", "simple_rational",
]

TermKey = Tuple[int, Tuple[Fraction, ...], Tuple[str, ...]]
FieldTable = Dict[TermKey, Fraction]


class ScalingError(ConvexityError):
    """A scaling could not be derived, applied exactly, or verified."""


# ---------------------------------------------------------------------------
# Exact helpers
# ---------------------------------------------------------------------------

def _frac(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        raise ScalingError(f"float {x!r} where an exact rational is required")
    return Fraction(str(x))


def _iroot(n: int, k: int) -> Optional[int]:
    """The exact k-th root of the non-negative integer n, or None."""
    if n < 0:
        return None
    if n in (0, 1) or k == 1:
        return n
    # integers only (a float start overflows for huge n): the root has at most
    # ceil(bit_length / k) bits
    lo, hi = 0, 1 << ((n.bit_length() + k - 1) // k)
    while lo < hi:
        mid = (lo + hi) // 2
        if mid ** k < n:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo ** k == n else None


def rational_power(c: Fraction, k) -> Fraction:
    """``c**k`` for rational c > 0 and rational k, exactly; ScalingError if it is irrational."""
    c, k = _frac(c), _frac(k)
    if c <= 0:
        raise ScalingError(f"the scaling parameter must be positive, got {c}")
    if k.denominator != 1:
        num = _iroot(c.numerator, k.denominator)
        den = _iroot(c.denominator, k.denominator)
        if num is None or den is None:
            raise ScalingError(f"({c})**({k}) is not rational")
        c = Fraction(num, den)
    return c ** k.numerator


def field_table(dynamics) -> FieldTable:
    """{(equation index, exponents, types): coefficient} of one vertex dynamics, zeros dropped."""
    out: FieldTable = {}
    for i, gf in enumerate(dynamics):
        for t in gf.terms:
            key = (i, tuple(_frac(e) for e in t.exponents), tuple(str(ty) for ty in t.term_types))
            out[key] = out.get(key, Fraction(0)) + _frac(t.coefficient)
    return {k: v for k, v in out.items() if v != 0}


def _combine(tables: Sequence[FieldTable], coeffs: Sequence[Fraction]) -> FieldTable:
    out: FieldTable = {}
    for tab, w in zip(tables, coeffs):
        for k, v in tab.items():
            out[k] = out.get(k, Fraction(0)) + w * v
    return {k: v for k, v in out.items() if v != 0}


def _nullspace(rows: List[List[Fraction]], ncols: int) -> List[List[Fraction]]:
    """A basis of {x : rows x = 0} over the rationals (reduced row echelon form)."""
    m = [list(r) for r in rows]
    pivots: List[int] = []
    r = 0
    for col in range(ncols):
        piv = next((i for i in range(r, len(m)) if m[i][col] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        pv = m[r][col]
        m[r] = [x / pv for x in m[r]]
        for i in range(len(m)):
            if i != r and m[i][col] != 0:
                f = m[i][col]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        pivots.append(col)
        r += 1
        if r == len(m):
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fcol in free:
        v = [Fraction(0)] * ncols
        v[fcol] = Fraction(1)
        for row_i, pcol in enumerate(pivots):
            v[pcol] = -m[row_i][fcol]
        basis.append(v)
    return basis


def _integerise(v: List[Fraction]) -> List[int]:
    den = 1
    for x in v:
        den = den * x.denominator // math.gcd(den, x.denominator)
    ints = [int(x * den) for x in v]
    g = 0
    for x in ints:
        g = math.gcd(g, abs(x))
    return [x // g for x in ints] if g else ints


# ---------------------------------------------------------------------------
# The direction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScalingDirection:
    """One integer direction of the scaling family: ``z_j = c^{p_j} x_j``, ``dt = c^q dtau``.

    The system at gains ``g`` and bound ``delta0`` in ``x`` is the system at gains
    ``c^{gain_exponents[name]} g`` and bound ``c^{bound_exponent} delta0`` in ``z``.
    """
    p: Tuple[int, ...]
    q: int
    gain_exponents: Tuple[Tuple[str, int], ...]
    bound_exponent: Optional[int]

    def scaled_gains(self, gains: Dict[str, Fraction], c) -> Dict[str, Fraction]:
        c = _frac(c)
        e = dict(self.gain_exponents)
        return {n: _frac(v) * rational_power(c, e.get(n, 0)) for n, v in gains.items()}

    def scaled_bound(self, delta0, c) -> Fraction:
        d = _frac(delta0)
        if d == 0 or self.bound_exponent is None:
            return d
        return d * rational_power(_frac(c), self.bound_exponent)

    def function_exponent(self, exponents) -> Fraction:
        return sum((Fraction(pj) * _frac(a) for pj, a in zip(self.p, exponents)), Fraction(0))

    def as_dict(self) -> dict:
        return {"state_exponents_p": list(self.p), "time_exponent_q": self.q,
                "gain_exponents": {n: e for n, e in self.gain_exponents},
                "bound_exponent": self.bound_exponent,
                "convention": "z_j = c^{p_j} x_j, dt = c^{q} dtau; scaled gain = "
                              "c^{gain exponent} * gain; scaled bound = c^{bound exponent} * "
                              "bound; U(x) = U_z(c^{p} x)"}

    @classmethod
    def from_dict(cls, d: dict) -> "ScalingDirection":
        be = d.get("bound_exponent")
        return cls(p=tuple(int(x) for x in d["state_exponents_p"]), q=int(d["time_exponent_q"]),
                   gain_exponents=tuple(sorted((str(n), int(e))
                                               for n, e in d["gain_exponents"].items())),
                   bound_exponent=None if be is None else int(be))


def derive_scaling_directions(
    build: Callable[[Dict[str, Fraction], Fraction], Sequence],
    gains: Dict[str, Fraction],
    delta0,
    *,
    scalable: Optional[Sequence[str]] = None,
) -> List[ScalingDirection]:
    """All scaling directions of a system that are not symmetries, from its exact builder.

    ``build(gains, delta0)`` returns the vertex dynamics (one per inclusion endpoint, in a fixed
    order) in exact arithmetic. ``scalable`` names the gains that may change (default: all keys
    of ``gains``); every other parameter is treated as part of the structure. An empty list
    means that only symmetries (the dilation) exist. The result is derived by probing and linear
    algebra; use :func:`check_equivalence` on the concrete scaled system before relying on it.
    """
    gains = {n: _frac(v) for n, v in gains.items()}
    delta0 = _frac(delta0)
    names = list(gains) if scalable is None else [n for n in scalable if n in gains]
    base = [field_table(v) for v in build(dict(gains), delta0)]
    n_vert = len(base)
    if n_vert == 0:
        raise ScalingError("the builder returned no dynamics")
    n_state = len(next(iter(base[0]))[1]) if base[0] else 0
    if n_state == 0:
        raise ScalingError("the field has no terms")

    def probe(g, d):
        tabs = [field_table(v) for v in build(g, d)]
        if len(tabs) != n_vert:
            raise ScalingError("the number of vertex dynamics changed under a probe")
        return tabs

    # derivative of every coefficient with respect to each gain and the bound (affinity checked)
    parts: Dict[str, List[FieldTable]] = {}
    for name in names:
        g1 = dict(gains); g1[name] = gains[name] + 1
        g2 = dict(gains); g2[name] = gains[name] + 2
        t1, t2 = probe(g1, delta0), probe(g2, delta0)
        d1 = [_combine([a, b], [Fraction(1), Fraction(-1)]) for a, b in zip(t1, base)]
        d2 = [_combine([a, b], [Fraction(1), Fraction(-1)]) for a, b in zip(t2, base)]
        for x, y in zip(d1, d2):
            if _combine([y, x], [Fraction(1), Fraction(-2)]):
                raise ScalingError(f"the dynamics are not affine in the gain {name!r}")
        parts[name] = d1
    bound_part: Optional[List[FieldTable]] = None
    if delta0 != 0:
        t1, t2 = probe(dict(gains), delta0 + 1), probe(dict(gains), delta0 + 2)
        d1 = [_combine([a, b], [Fraction(1), Fraction(-1)]) for a, b in zip(t1, base)]
        d2 = [_combine([a, b], [Fraction(1), Fraction(-1)]) for a, b in zip(t2, base)]
        for x, y in zip(d1, d2):
            if _combine([y, x], [Fraction(1), Fraction(-2)]):
                raise ScalingError("the dynamics are not affine in the disturbance bound")
        bound_part = d1
    structure = []
    for v in range(n_vert):
        tabs = [base[v]] + [parts[n][v] for n in names]
        ws = [Fraction(1)] + [-gains[n] for n in names]
        if bound_part is not None:
            tabs.append(bound_part[v])
            ws.append(-delta0)
        structure.append(_combine(tabs, ws))

    # unknowns: p_1..p_n, q, e_<gain>..., e_bound
    n_unk = n_state + 1 + len(names) + (1 if bound_part is not None else 0)
    col_q = n_state
    col_gain = {n: n_state + 1 + k for k, n in enumerate(names)}
    col_bound = n_state + 1 + len(names)

    def exponent_row(key: TermKey) -> List[Fraction]:
        i, exps, _ = key
        row = [Fraction(0)] * n_unk
        row[col_q] = Fraction(1)
        row[i] += 1
        for j, a in enumerate(exps):
            row[j] -= a
        return row

    rows: List[List[Fraction]] = []
    for v in range(n_vert):
        for key in structure[v]:
            rows.append(exponent_row(key))
        for name in names:
            for key in parts[name][v]:
                row = exponent_row(key)
                row[col_gain[name]] -= 1
                rows.append(row)
        if bound_part is not None:
            for key in bound_part[v]:
                row = exponent_row(key)
                row[col_bound] -= 1
                rows.append(row)
    full = _nullspace(rows, n_unk)
    e_cols = list(col_gain.values()) + ([col_bound] if bound_part is not None else [])
    sym_rows = list(rows)
    for c_ in e_cols:
        r = [Fraction(0)] * n_unk
        r[c_] = Fraction(1)
        sym_rows.append(r)
    symmetries = _nullspace(sym_rows, n_unk)

    # family = full nullspace modulo the symmetries; reduce each candidate against the
    # symmetries on the state coordinates so that leading state exponents are 0
    directions: List[ScalingDirection] = []
    span: List[List[Fraction]] = [list(s) for s in symmetries]

    def rank(vectors) -> int:
        return n_unk - len(_nullspace([list(v) for v in vectors], n_unk)) if vectors else 0

    for cand in full:
        if rank(span + [cand]) == rank(span):
            continue
        v = list(cand)
        used = set()
        for s in symmetries:
            col = next((j for j in range(n_state) if s[j] != 0 and j not in used), None)
            if col is None:
                continue
            used.add(col)
            f = v[col] / s[col]
            v = [a - f * b for a, b in zip(v, s)]
        ints = _integerise(v)
        lead = next((ints[c_] for c_ in reversed(e_cols) if ints[c_] != 0), 1)
        if lead < 0:
            ints = [-x for x in ints]
        directions.append(ScalingDirection(
            p=tuple(ints[:n_state]), q=ints[col_q],
            gain_exponents=tuple(sorted((n, ints[col_gain[n]]) for n in names)),
            bound_exponent=ints[col_bound] if bound_part is not None else None))
        span.append(cand)
    return directions


# ---------------------------------------------------------------------------
# Applying and checking
# ---------------------------------------------------------------------------

def transform_field(table: FieldTable, direction: ScalingDirection, c) -> FieldTable:
    """The field of ``z = c^p x`` in the time ``tau`` (``dt = c^q dtau``), exactly."""
    c = _frac(c)
    out: FieldTable = {}
    for (i, exps, types), kappa in table.items():
        e = Fraction(direction.q + direction.p[i]) - direction.function_exponent(exps)
        out[(i, exps, types)] = kappa * rational_power(c, e)
    return out


def check_equivalence(original_vertices, scaled_vertices, direction: ScalingDirection, c) -> dict:
    """Exact check: the transformed original field equals the field built at the scaled gains.

    Both arguments are vertex lists in the same order. Raises :class:`ScalingError` on the first
    difference; returns a small record of what was compared.
    """
    orig = [field_table(v) for v in original_vertices]
    scal = [field_table(v) for v in scaled_vertices]
    if len(orig) != len(scal):
        raise ScalingError(f"{len(orig)} original vertex dynamics, {len(scal)} scaled ones")
    n_terms = 0
    for v, (a, b) in enumerate(zip(orig, scal)):
        t = transform_field(a, direction, c)
        if set(t) != set(b):
            raise ScalingError(f"vertex {v}: the scaled system has other terms than the "
                               f"transformed original one")
        for key, val in t.items():
            if val != b[key]:
                raise ScalingError(
                    f"vertex {v}, equation {key[0] + 1}, exponents "
                    f"{[str(e) for e in key[1]]}: transformed coefficient {val} differs from "
                    f"the scaled system's {b[key]}")
        n_terms += len(t)
    return {"vertices": len(orig), "terms_compared": n_terms, "exact": True}


def map_function(U: dict, direction: ScalingDirection, c, *, to_original: bool = True) -> dict:
    """Carry a function between the coordinates, exactly.

    ``U`` is the prover's format ``{"weights", "degree", "terms": [(coefficient, exponents,
    types)]}``. With ``to_original`` the input is ``U_z`` and the result is
    ``U(x) = U_z(c^{p} x)`` (coefficient times ``c^{sum_j p_j a_j}``); otherwise the inverse.
    """
    c = _frac(c)
    terms = []
    for coeff, exps, types in U["terms"]:
        k = direction.function_exponent(exps)
        f = rational_power(c, k if to_original else -k)
        terms.append((_frac(coeff) * f, tuple(_frac(e) for e in exps), tuple(types)))
    return {**U, "terms": terms}


# ---------------------------------------------------------------------------
# Choosing the parameter
# ---------------------------------------------------------------------------

def simple_rational(x: float, *, max_height: int = 12, tolerance: float = 0.06) -> Fraction:
    """A rational of small height near x > 0: the lowest a+b with |log(a/b / x)| <= tolerance,
    else the nearest a/b with a, b <= max_height."""
    if not (x > 0 and math.isfinite(x)):
        raise ScalingError(f"cannot round {x!r} to a positive rational")
    best_close, best_any = None, None
    for a in range(1, max_height + 1):
        for b in range(1, max_height + 1):
            if math.gcd(a, b) != 1:
                continue
            err = abs(math.log(a / b) - math.log(x))
            if best_any is None or err < best_any[0]:
                best_any = (err, a + b, Fraction(a, b))
            if err <= tolerance and (best_close is None or (a + b, err) < best_close[:2]):
                best_close = (a + b, err, Fraction(a, b))
    return best_close[2] if best_close is not None else best_any[2]


def balance_parameter(direction: ScalingDirection, diagonal: Dict[int, float], degree,
                      weights: Sequence[int]) -> float:
    """The parameter c that balances the diagonal coefficients of a designed function.

    ``diagonal[j]`` is the coefficient of the pure term ``|x_j|^{degree/weights[j]}`` of a
    function designed in the CURRENT coordinates. In ``z = c^p x`` that coefficient becomes
    ``diagonal[j] * c^{-p_j degree / weights[j]}``; c is the least-squares solution that makes
    the logarithms of the scaled diagonal coefficients equal. Returns 1.0 when the direction
    does not separate the diagonal (all p_j degree / r_j equal).
    """
    js = [j for j in sorted(diagonal) if diagonal[j] > 0]
    if len(js) < 2:
        return 1.0
    w = [direction.p[j] * float(degree) / float(weights[j]) for j in js]
    ell = [math.log(diagonal[j]) for j in js]
    wm, lm = sum(w) / len(w), sum(ell) / len(ell)
    den = sum((a - wm) ** 2 for a in w)
    if den <= 0:
        return 1.0
    return math.exp(sum((a - wm) * (b - lm) for a, b in zip(w, ell)) / den)
