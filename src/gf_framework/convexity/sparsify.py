"""Few-term convex generalized-form Lyapunov functions with short dyadic coefficients (WP5).

Generalises the research prototype ``research/convex_gf/design/sparse_print.py`` and
``sparse_round3.py`` (frozen, PID-like loop only) to any system the package can design for.
The search is a design-level heuristic; nothing here proves anything. A function leaves this
module as *certified* only through the caller's ``certifier`` callable, which must run both
exact proofs (decrease, convexity) on the identical rational function and both
standard-library verifiers.

Stages (all MOSEK_DIRECT designs with the convexity block, ``JointSOSOptimizer(convexity=...)``):

  scale     a diagonal state scaling x = S z, s_j = 2^{e_j}, e_0 = 0, e_j a multiple of the lcm
            of the exponent denominators on axis j (so every rescaled coefficient
            c_x = c_z * 2^{-sum_j e_j a_j} is an exact dyadic rational). Chosen by a grid over
            |e_j| <= scale_range and a hill climb from the best grid point, maximising the
            convexity margin eps_H* of the full library (prototype ``choose_scale``).
  eliminate greedy backward elimination on the library (prototype ``eliminate``): rank the
            removable (non-diagonal) terms by |coefficient| (seed > 0: times a log-normal
            factor), try removing the smallest half, quarter, ... (batch), then single terms;
            a removal is accepted while the design stays feasible with eps_H* >= frac * eps_H*
            of the full library. Several fractions and seeds.
  swap      for the smallest supports: exchange one term for a library term outside the support
            and test whether a term can then be dropped (prototype ``sparse_round3.swap``).
  round     coefficients in printed coordinates (z), normalised to the first diagonal term,
            rounded to m significant bits and to b fractional bits; float pre-checks in the
            original coordinates (U > 0, decrease at every vertex, positive scaled Hessian) on
            seeded samples before any exact step; the caller's certifier on the survivors,
            cheapest first.

"Fewest terms" is always a local minimum of this greedy search, never a proven minimum.
Every random choice is seeded (``eliminate``: numpy default_rng(1000 + seed); float check:
default_rng(float_seed)) and the seeds are written to the logs.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "gf_convex_sparsify/1"

__all__ = [
    "ScalingError", "SearchProblem", "DesignContext", "build_library", "even_library",
    "round_sig", "round_frac", "sig_bits", "frac_bits", "is_dyadic", "axis_denominators",
    "scale_lattice_steps", "pow2_factor", "to_original_terms", "to_printed_terms",
    "swap_candidates", "support_key", "distinct_supports", "rounding_candidates",
    "float_check", "eliminate", "swap", "choose_scale", "certify_candidate",
    "default_convexity", "U_dict", "terms_json", "format_terms", "candidate_label",
    "problem_identity",
]


class ScalingError(ValueError):
    """A scaling exponent would make a rescaled coefficient non-dyadic."""


# ---------------------------------------------------------------------------
# Pure helpers (no solver)
# ---------------------------------------------------------------------------

def is_dyadic(q) -> bool:
    q = Fraction(q)
    d = q.denominator
    return d & (d - 1) == 0


def round_sig(x, m: int) -> Fraction:
    """Nearest dyadic rational with at most ``m`` significant bits (prototype ``round_sig``)."""
    if m < 1:
        raise ValueError("m must be >= 1")
    if x == 0:
        return Fraction(0)
    xq = Fraction(x)
    e = math.floor(math.log2(abs(float(xq))))
    # guard the float log2 against an off-by-one at exact powers of two
    while Fraction(2) ** e > abs(xq):
        e -= 1
    while Fraction(2) ** (e + 1) <= abs(xq):
        e += 1
    step = Fraction(2) ** (e - m + 1)
    out = Fraction(round(xq / step)) * step
    return out


def round_frac(x, b: int) -> Fraction:
    """Nearest multiple of 2^-b (prototype round 1: common denominator 2^b)."""
    if b < 0:
        raise ValueError("b must be >= 0")
    return Fraction(round(Fraction(x) * 2 ** b), 2 ** b)


def sig_bits(q) -> int:
    """Significant bits of a dyadic rational (odd part of the numerator); 0 for zero."""
    q = Fraction(q)
    if not is_dyadic(q):
        raise ValueError(f"{q} is not dyadic")
    n = abs(q.numerator)
    if n == 0:
        return 0
    while n % 2 == 0:
        n //= 2
    return n.bit_length()


def frac_bits(q) -> int:
    """b with denominator 2^b (0 for an integer)."""
    q = Fraction(q)
    if not is_dyadic(q):
        raise ValueError(f"{q} is not dyadic")
    return q.denominator.bit_length() - 1


def axis_denominators(library, n: int) -> List[int]:
    """Per axis the lcm of the exponent denominators over the library."""
    dens = [1] * n
    for t in library:
        for j, a in enumerate(t.exponents):
            d = Fraction(a).denominator
            dens[j] = dens[j] * d // math.gcd(dens[j], d)
    return dens


def scale_lattice_steps(library, n: int) -> List[int]:
    """Lattice step of e_j (s_j = 2^{e_j}): e_j * a must be an integer for every exponent a on
    axis j, i.e. e_j a multiple of the axis denominator. Axis 0 is fixed (step 0)."""
    dens = axis_denominators(library, n)
    return [0] + dens[1:]


def pow2_factor(e: Sequence[int], exponents: Sequence) -> Fraction:
    """prod_j s_j^{a_j} = 2^{sum_j e_j a_j} exactly; ScalingError unless every e_j a_j is an
    integer (then each factor, and so every rescaled coefficient, is an exact power of two)."""
    tot = 0
    for ej, a in zip(e, exponents):
        p = int(ej) * Fraction(a)
        if p.denominator != 1:
            raise ScalingError(f"scaling exponent {ej} times exponent {a} = {p} is not an integer")
        tot += int(p)
    return Fraction(2) ** tot


def to_original_terms(terms_z, e) -> list:
    """U(x) = U_z(x_1/s_1, ..., x_n/s_n): c_x = c_z / prod_j s_j^{a_j}, exactly."""
    return [(Fraction(c) / pow2_factor(e, a), tuple(Fraction(v) for v in a), tuple(ty))
            for c, a, ty in terms_z]


def to_printed_terms(terms_x, e) -> list:
    return [(Fraction(c) * pow2_factor(e, a), tuple(Fraction(v) for v in a), tuple(ty))
            for c, a, ty in terms_x]


def support_key(M: int, support: Iterable[int]) -> tuple:
    return (int(M), tuple(sorted(int(i) for i in support)))


def distinct_supports(rows: Sequence[dict], k: int) -> List[dict]:
    """Rows with a 'M', 'support', 'n_terms', 'eps_h_star': distinct (M, support), smallest
    first, larger margin first among equals, at most k."""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r["n_terms"], -(r.get("eps_h_star") or 0.0))):
        key = support_key(r["M"], r["support"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= k:
            break
    return out


def swap_candidates(support: Sequence[int], n_lib: int, protected: Iterable[int]) -> List[tuple]:
    """(removed, added, new sorted support) for every exchange of one removable term of
    ``support`` for one library term outside it, in the prototype's order (removed outer,
    added inner, both ascending)."""
    S = list(support)
    prot = set(protected)
    inside = set(S)
    outside = [i for i in range(n_lib) if i not in inside]
    out = []
    for r in [i for i in S if i not in prot]:
        for a in outside:
            out.append((r, a, sorted([i for i in S if i != r] + [a])))
    return out


def even_library(library) -> list:
    """Terms with an even number of signed factors (even functions); the prototype's library."""
    return [t for t in library
            if sum(1 for e, ty in zip(t.exponents, t.term_types)
                   if ty == "signed" and Fraction(e) != 0) % 2 == 0]


def term_key(t) -> tuple:
    return (tuple(str(Fraction(e)) for e in t.exponents), tuple(t.term_types))


def U_dict(weights, M, terms) -> dict:
    """The exact function in the format of the convexity prover / prototype pipeline."""
    return {"weights": [Fraction(w) for w in weights], "degree": Fraction(M),
            "terms": [(Fraction(c), tuple(Fraction(v) for v in a), tuple(ty))
                      for c, a, ty in terms if Fraction(c) != 0]}


def terms_json(terms) -> List[dict]:
    return [{"coefficient": str(Fraction(c)), "exponents": [str(Fraction(v)) for v in a],
             "types": list(ty)} for c, a, ty in terms]


def _fmt_factor(j, a, ty, var="z"):
    a = Fraction(a)
    if a == 0:
        return ""
    name = f"{var}{j + 1}"
    if ty == "signed":
        if a == 1:
            return name
        return f"⌊{name}⌉^({a})" if a.denominator != 1 else f"⌊{name}⌉^{a}"
    if a.denominator == 1 and a.numerator % 2 == 0:
        return f"{name}^{a}"
    return f"|{name}|^({a})" if a.denominator != 1 else f"|{name}|^{a}"


def format_terms(terms, var="z") -> str:
    parts = []
    for c, a, ty in terms:
        f = " ".join(s for s in (_fmt_factor(j, aj, tj, var) for j, (aj, tj) in
                                 enumerate(zip(a, ty))) if s)
        c = Fraction(c)
        parts.append(("- " if c < 0 else "+ ") + (f"{abs(c)} " if abs(c) != 1 else "") + f)
    s = " ".join(parts)
    return s[2:] if s.startswith("+ ") else s


def rounding_candidates(coef_rel: Sequence[float], max_bits: int, max_frac: Optional[int] = None,
                        n_diag_positive: Sequence[int] = ()) -> List[dict]:
    """Rounded coefficient vectors (first diagonal coefficient normalised to 1 beforehand).

    Two families: m significant bits per coefficient (m = 2..max_bits) and a common
    denominator 2^b (b = 0..max_frac). Identical vectors are merged; vectors that make a
    diagonal coefficient non-positive or drop a term to zero are discarded. Sorted by cost
    (max significant bits, then max fractional bits), cheapest first: the significant bits
    measure how short a printed coefficient is whatever its magnitude.
    """
    max_frac = max_bits if max_frac is None else max_frac
    seen, out = {}, []
    trials = [("sig", m, [round_sig(c, m) for c in coef_rel]) for m in range(2, max_bits + 1)]
    trials += [("frac", b, [round_frac(c, b) for c in coef_rel]) for b in range(0, max_frac + 1)]
    for mode, k, q in trials:
        if any(v == 0 for v in q):
            continue
        if any(q[i] <= 0 for i in n_diag_positive):
            continue
        key = tuple(q)
        sb = max(sig_bits(v) for v in q)
        fb = max(frac_bits(v) for v in q)
        if key in seen:
            seen[key]["modes"].append(f"{mode}{k}")
            continue
        rec = {"q": q, "modes": [f"{mode}{k}"], "max_sig_bits": sb, "max_frac_bits": fb,
               "cost": (sb, fb)}
        seen[key] = rec
        out.append(rec)
    out.sort(key=lambda r: r["cost"])
    return out


# ---------------------------------------------------------------------------
# Float evaluation (pre-checks only; never a proof)
# ---------------------------------------------------------------------------

def _phi(x, a: float, signed: bool, d: int):
    """d-th derivative of |x|^a (signed=False) or |x|^a sgn x (signed=True)."""
    if d == 0:
        coef, p, s = 1.0, a, signed
    elif d == 1:
        coef, p, s = a, a - 1.0, not signed
    else:
        coef, p, s = a * (a - 1.0), a - 2.0, signed
    if coef == 0.0:
        return np.zeros_like(x)
    ax = np.abs(x)
    v = coef * (ax ** p if p != 0.0 else np.ones_like(x))
    return v * np.sign(x) if s else v


def evaluate_U(terms, X):
    """U, gradient, Hessian of sum c prod phi(x_j) at the rows of X (float)."""
    N, n = X.shape
    U = np.zeros(N)
    G = np.zeros((N, n))
    H = np.zeros((N, n, n))
    for c, a, ty in terms:
        c = float(c)
        a = [float(v) for v in a]
        sg = [t == "signed" for t in ty]
        ph = [[_phi(X[:, j], a[j], sg[j], d) if a[j] != 0 else
               (np.ones(N) if d == 0 else np.zeros(N)) for d in range(3)] for j in range(n)]
        U += c * np.prod([ph[j][0] for j in range(n)], axis=0)
        for j in range(n):
            G[:, j] += c * np.prod([ph[l][1 if l == j else 0] for l in range(n)], axis=0)
            for k in range(j, n):
                if j == k:
                    v = c * np.prod([ph[l][2 if l == j else 0] for l in range(n)], axis=0)
                else:
                    v = c * np.prod([ph[l][1 if l in (j, k) else 0] for l in range(n)], axis=0)
                H[:, j, k] += v
                if k != j:
                    H[:, k, j] += v
    return U, G, H


def sample_points(weights, scale, n: int, seed: int):
    """Seeded samples spread over the weighted sphere, in original coordinates (prototype
    ``float_check``): w_i = |N(0,1)|^p, p in {1,3,8} per row, normalised to max 1,
    x_i = w_i^{r_i} s_i sgn_i."""
    rng = np.random.default_rng(seed)
    k = len(weights)
    w = np.abs(rng.standard_normal((n, k))) ** rng.choice([1.0, 3.0, 8.0], size=(n, 1))
    w /= w.max(axis=1, keepdims=True)
    r = np.array([float(v) for v in weights])
    s = np.array([float(v) for v in scale])
    return (w ** r) * s * rng.choice([-1.0, 1.0], size=(n, k))


def float_check(terms_x, problem: "SearchProblem", scale, n: int = 150000, seed: int = 3,
                hess_tol: float = 1e-7) -> Tuple[bool, str, dict]:
    """U > 0, dU/dt < 0 at every vertex dynamics, positive diagonally scaled Hessian, on seeded
    samples in ORIGINAL coordinates. A necessary-condition filter, never a proof."""
    from gf_framework.algebra.core import GeneralizedForm, GFTerm
    from gf_framework.algebra.lie_derivative import (compute_lie_derivative_gf,
                                                     evaluate_gf_with_composites)
    X = sample_points(problem.weights_r, scale, n, seed)
    U, G, H = evaluate_U(terms_x, X)
    info = {"n_samples": n, "seed": seed}
    if not np.all(np.isfinite(U)) or not (U > 0).all():
        return False, "U not positive", info
    V = GeneralizedForm(degree_m=problem.degree_m, weights_r=tuple(problem.weights_r),
                        terms=[GFTerm(coefficient=float(c), exponents=tuple(Fraction(v) for v in a),
                                      term_types=tuple(ty)) for c, a, ty in terms_x])
    worst = -np.inf
    for vi, dyn in enumerate(problem.vertices):
        L = compute_lie_derivative_gf(V, list(dyn), validate=False)
        vals = evaluate_gf_with_composites(L, X)
        rel = vals / np.maximum(np.abs(U), 1e-300)
        worst = max(worst, float(np.max(rel)))
        if (vals >= 0).any() or not np.all(np.isfinite(vals)):
            info["worst_dUdt_over_U"] = worst
            return False, f"decrease fails on samples (vertex {vi})", info
    info["worst_dUdt_over_U"] = worst
    dg = np.einsum("nii->ni", H)
    if (dg <= 0).any() or not np.all(np.isfinite(H)):
        return False, "Hessian diagonal not positive", info
    d = np.sqrt(dg)
    ev = np.linalg.eigvalsh(H / (d[:, :, None] * d[:, None, :]))[:, 0]
    info["min_scaled_hessian_eig"] = float(ev.min())
    if ev.min() < hess_tol:
        return False, f"Hessian min scaled eigenvalue {ev.min():.2e}", info
    return True, f"min scaled eig {ev.min():.2e}", info


# ---------------------------------------------------------------------------
# Design on a support, in scaled coordinates
# ---------------------------------------------------------------------------

@dataclass
class SearchProblem:
    """Everything the search needs about one (system, gains, bound, degree); no scripts/ import.

    ``library``: the full design library (TermSpec list) in a fixed order; ``nominal``: float
    nominal dynamics; ``vertices``: float dynamics at every corner x endpoint (the same list the
    design gets as ``dynamics_gf_vertices``)."""
    weights_r: Tuple[int, ...]
    degree_m: int
    library: list
    nominal: list
    vertices: list
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.weights_r)

    def diag(self) -> List[int]:
        return [i for i, t in enumerate(self.library) if t.is_diagonal()]


def build_library(M: int, weights_r, nominal, parity: str = "even") -> list:
    """The library of ``certify_gain_point.run_design`` (C^1 diagonal terms + the complete
    mu-compatible cross slice), optionally restricted to even terms (the prototype's choice)."""
    from gf_framework.algebra.enumerate import enumerate_diagonal_terms
    from gf_framework.discovery.gf_discovery import mu_filtered_cross
    diag = enumerate_diagonal_terms(M, tuple(weights_r), c1_only=True)
    _, _, cross = mu_filtered_cross(M, tuple(weights_r), diag, nominal)
    lib = list(diag) + list(cross)
    if parity == "even":
        lib = even_library(lib)
    elif parity != "all":
        raise ValueError(f"parity must be 'even' or 'all', got {parity!r}")
    return lib


def scale_dynamics(dyn, s) -> list:
    """z' = S^{-1} f(S z) for s_j = float scale (float design only)."""
    out = []
    for i, g in enumerate(dyn):
        if getattr(g, "composite_terms", None):
            raise ScalingError("composite dynamics terms cannot be rescaled; use scale 1")
        terms = []
        for t in g.terms:
            f = float(np.prod([float(sj) ** float(a) for sj, a in zip(s, t.exponents)]))
            terms.append(dataclasses.replace(t, coefficient=float(t.coefficient) * f / float(s[i])))
        out.append(dataclasses.replace(g, terms=terms))
    return out


def default_convexity() -> dict:
    """The prototype's setting: full margin, maximised then re-solved at half, tight MOSEK."""
    return {"margin": "full", "eps_mode": "max", "mosek_tight": True}


_SOLVE_CACHE: Dict[tuple, dict] = {}
_SOLVE_CACHE_MAX = 50000


def problem_identity(problem: SearchProblem) -> str:
    """A short digest of what defines a design problem: its meta (system, gains, bound,
    preset, parity), weights, degree and the exact library."""
    payload = json.dumps({"meta": problem.meta, "weights_r": [int(r) for r in problem.weights_r],
                          "degree_m": int(problem.degree_m),
                          "library": [repr(term_key(t)) for t in problem.library]},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class DesignContext:
    """Convex design on sub-libraries of ``problem.library`` in the coordinates z = S^{-1} x,
    S = diag(2^{e_j}). ``solve(support)`` is memoised per process."""

    def __init__(self, problem: SearchProblem, e: Sequence[int], epsilon: float,
                 convexity: Optional[dict] = None, cache_tag: str = ""):
        self.problem = problem
        self.e = [int(v) for v in e]
        self.s = [Fraction(2) ** v for v in self.e]
        self.epsilon = float(epsilon)
        self.convexity = dict(convexity or default_convexity())
        self.cache_tag = cache_tag
        sf = [float(v) for v in self.s]
        self.nominal = scale_dynamics(problem.nominal, sf) if any(self.e) else list(problem.nominal)
        self.vlist = ([scale_dynamics(v, sf) for v in problem.vertices] if any(self.e)
                      else [list(v) for v in problem.vertices])
        self.diag = problem.diag()
        self.n_solve = 0

    def _key(self, support):
        # The cache is per process and outlives one problem: the key names the problem
        # (system, gains, bound, parity, weights, library), not only the degree.
        return (problem_identity(self.problem), self.cache_tag, self.problem.degree_m,
                tuple(self.e), self.epsilon, json.dumps(self.convexity, sort_keys=True),
                tuple(sorted(support)))

    def solve(self, support: Sequence[int]) -> dict:
        key = self._key(support)
        hit = _SOLVE_CACHE.get(key)
        if hit is not None:
            return dict(hit, cached=True)
        out = self._solve(sorted(support))
        if len(_SOLVE_CACHE) < _SOLVE_CACHE_MAX:
            _SOLVE_CACHE[key] = out
        return dict(out, cached=False)

    def _solve(self, support) -> dict:
        from gf_framework.verification.joint_sos import JointSOSOptimizer
        self.n_solve += 1
        lib = self.problem.library
        sub = [lib[i] for i in support]
        t0 = time.time()
        try:
            opt = JointSOSOptimizer(weights_r=tuple(self.problem.weights_r), epsilon=self.epsilon,
                                    solver="MOSEK_DIRECT", strict_solver=True,
                                    allow_solver_fallback=False, verbose=False,
                                    parity_reduction=False, capture_design_grams=True,
                                    design_screen="reject", design_screen_budget="achieved",
                                    convexity=self.convexity)
            res = opt.find_lyapunov_with_dynamics(
                degree_m=self.problem.degree_m, dynamics_gf=self.nominal, active_terms=sub,
                dynamics_gf_vertices=self.vlist if len(self.vlist) > 1 else None)
        except Exception as exc:  # noqa: BLE001 - a failed solve is an infeasible point
            return {"feasible": False, "eps_h_star": None, "status": "error",
                    "error": repr(exc)[:300], "time_s": round(time.time() - t0, 3)}
        cv = res.convexity or {}
        ok = bool(res.feasible and res.V_gf is not None)
        out = {"feasible": ok, "eps_h_star": cv.get("eps_h_star"), "status": str(res.solver_status),
               "time_s": round(time.time() - t0, 3)}
        if ok:
            byk = {term_key(t): float(t.coefficient) for t in res.V_gf.terms}
            out["coef"] = {int(i): byk.get(term_key(lib[i]), 0.0) for i in support}
        return out


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class JsonlLog:
    """Append-only JSONL files in one directory; an optional multiprocessing lock."""

    def __init__(self, directory, lock=None):
        self.dir = Path(directory)
        self.lock = lock

    def __call__(self, name: str, row: dict) -> None:
        row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid(), **row}
        line = json.dumps(row, default=str) + "\n"
        path = self.dir / name
        if self.lock is not None:
            with self.lock:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(line)
        else:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)


def _nolog(name, row):
    return None


# ---------------------------------------------------------------------------
# Stage: scale
# ---------------------------------------------------------------------------

def scale_grid(steps: Sequence[int], scale_range: int) -> List[tuple]:
    """All e with e_0 = 0 and e_j a multiple of steps[j] with |e_j| <= scale_range."""
    axes = []
    for j, st in enumerate(steps):
        if j == 0 or st == 0:
            axes.append([0])
            continue
        k = scale_range // st
        axes.append([st * v for v in range(-k, k + 1)])
    return [tuple(p) for p in itertools.product(*axes)]


def scale_neighbours(e: Sequence[int], steps: Sequence[int], cap: int) -> List[tuple]:
    out = []
    for j, st in enumerate(steps):
        if j == 0 or st == 0:
            continue
        for d in (-st, st):
            f = list(e)
            f[j] += d
            if abs(f[j]) <= cap:
                out.append(tuple(f))
    return out


def evaluate_scale(problem: SearchProblem, e, epsilons: Sequence[float], convexity=None,
                   log: Callable = _nolog, tag: str = "") -> dict:
    """Full-library design at scale e, first feasible design margin of the ladder."""
    res = None
    for eps in epsilons:
        ctx = DesignContext(problem, e, eps, convexity, cache_tag=tag)
        res = ctx.solve(list(range(len(problem.library))))
        row = {"tag": tag, "M": problem.degree_m, "e": list(e),
               "s": [str(Fraction(2) ** v) for v in e], "design_epsilon": eps,
               "n_lib": len(problem.library), "feasible": res["feasible"],
               "eps_h_star": res.get("eps_h_star"), "status": res.get("status"),
               "error": res.get("error"), "time_s": res.get("time_s")}
        log("scale.jsonl", row)
        if res["feasible"]:
            return row
    return row


# ---------------------------------------------------------------------------
# Stage: greedy backward elimination
# ---------------------------------------------------------------------------

def eliminate(problem: SearchProblem, e, epsilon: float, frac: float, seed: int,
              eps_full: float, *, sigma: float = 0.7, convexity=None,
              log: Callable = _nolog, job: str = "", deadline: Optional[float] = None,
              start_support: Optional[Sequence[int]] = None) -> Optional[dict]:
    """Prototype ``sparse_print.eliminate``, generic. Returns a 'final' row or None."""
    ctx = DesignContext(problem, e, epsilon, convexity, cache_tag=job.split("|")[0])
    rng = np.random.default_rng(1000 + seed)
    thr = frac * eps_full
    S = sorted(start_support) if start_support is not None else list(range(len(problem.library)))
    sol = ctx.solve(S)
    if not sol["feasible"]:
        log("eliminate.jsonl", {"job": job, "event": "start_infeasible",
                                "status": sol.get("status"), "error": sol.get("error")})
        return None
    n_solve = 1
    stopped = ""

    def ok(r):
        return r["feasible"] and r["eps_h_star"] is not None and r["eps_h_star"] >= thr

    while True:
        cand = [i for i in S if i not in ctx.diag]
        w = {i: abs(sol["coef"][i]) * (np.exp(sigma * rng.standard_normal()) if seed else 1.0)
             for i in cand}
        cand.sort(key=lambda i: w[i])
        removed = False
        k = len(cand) // 2
        while k >= 2 and not removed:
            if deadline is not None and time.time() > deadline:
                stopped = "time_budget"
                break
            drop = set(cand[:k])
            S2 = [i for i in S if i not in drop]
            r = ctx.solve(S2)
            n_solve += 1
            if ok(r):
                S, sol, removed = S2, r, True
            else:
                k //= 2
        if not removed and not stopped:
            for t in cand:
                if deadline is not None and time.time() > deadline:
                    stopped = "time_budget"
                    break
                S2 = [i for i in S if i != t]
                r = ctx.solve(S2)
                n_solve += 1
                if ok(r):
                    S, sol, removed = S2, r, True
                    break
        if removed:
            log("eliminate.jsonl", {"job": job, "event": "removed", "n_terms": len(S),
                                    "eps_h_star": sol["eps_h_star"], "n_solve": n_solve})
        if not removed or stopped:
            break
    row = {"job": job, "event": "final", "M": problem.degree_m, "e": list(e),
           "s": [str(Fraction(2) ** v) for v in e], "design_epsilon": epsilon, "frac": frac,
           "seed": seed, "sigma": sigma, "rng": f"numpy default_rng({1000 + seed})",
           "thr": thr, "n_terms": len(S), "eps_h_star": sol["eps_h_star"], "n_solve": n_solve,
           "stopped": stopped or None, "support": list(S),
           "coef_z": {str(i): sol["coef"][i] for i in S},
           "terms": [{"exponents": [str(Fraction(v)) for v in problem.library[i].exponents],
                      "types": list(problem.library[i].term_types)} for i in S]}
    log("eliminate.jsonl", row)
    return row


# ---------------------------------------------------------------------------
# Stage: one-term swap
# ---------------------------------------------------------------------------

def swap(problem: SearchProblem, row: dict, *, convexity=None, max_solves: int = 1500,
         log: Callable = _nolog, job: str = "", deadline: Optional[float] = None
         ) -> Optional[dict]:
    """Prototype ``sparse_round3.swap``, generic; threshold = the start row's ``thr``."""
    ctx = DesignContext(problem, row["e"], row["design_epsilon"], convexity,
                        cache_tag=job.split("|")[0])
    thr = float(row["thr"])
    S = list(row["support"])
    n = 0

    def ok(r):
        return r["feasible"] and r["eps_h_star"] is not None and r["eps_h_star"] >= thr

    for r_idx, a_idx, S2 in swap_candidates(S, len(problem.library), ctx.diag):
        if n >= max_solves or (deadline is not None and time.time() > deadline):
            log("swap.jsonl", {"job": job, "event": "budget_exhausted", "n_solve": n,
                               "n_terms": len(S)})
            return None
        r2 = ctx.solve(S2)
        n += 1
        if not ok(r2):
            continue
        for t in sorted([i for i in S2 if i not in ctx.diag], key=lambda i: abs(r2["coef"][i])):
            S3 = [i for i in S2 if i != t]
            r3 = ctx.solve(S3)
            n += 1
            if ok(r3):
                cur, sol, improved = S3, r3, True
                while improved:
                    improved = False
                    for u in sorted([i for i in cur if i not in ctx.diag],
                                    key=lambda i: abs(sol["coef"][i])):
                        S4 = [i for i in cur if i != u]
                        r4 = ctx.solve(S4)
                        n += 1
                        if ok(r4):
                            cur, sol, improved = S4, r4, True
                            break
                new = {**{k: row[k] for k in ("M", "e", "s", "design_epsilon", "frac", "seed",
                                              "thr")},
                       "job": job, "event": "final", "n_terms": len(cur),
                       "eps_h_star": sol["eps_h_star"], "n_solve": n, "support": list(cur),
                       "coef_z": {str(i): sol["coef"][i] for i in cur},
                       "from": row["job"], "swap": {"removed": r_idx, "added": a_idx,
                                                     "then_dropped": t}}
                log("swap.jsonl", new)
                return new
    log("swap.jsonl", {"job": job, "event": "no_improvement", "n_terms": len(S), "n_solve": n})
    return None


# ---------------------------------------------------------------------------
# Stage: rounding, float pre-checks, certification
# ---------------------------------------------------------------------------

def candidate_label(job: str, terms_x, rc: dict, support: Sequence[int]) -> str:
    """Directory label of one rounded candidate. Two candidates can share terms, bits and
    centre and still differ in their coefficients; a short hash of the exact rounded
    coefficient vector (with the support) keeps their directories apart."""
    digest = hashlib.sha256(json.dumps(
        {"q": [str(Fraction(q)) for q in rc["q"]], "support": [int(i) for i in support]},
        sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return (f"{job.replace('|', '_')}_n{len(terms_x)}_sig{rc['max_sig_bits']}"
            f"_frac{rc['max_frac_bits']}_c{rc['centre_epsilon']:g}_q{digest}")


def certify_candidate(problem: SearchProblem, row: dict, certifier: Callable, out_root: Path,
                      *, convexity=None, max_bits: int = 8, max_frac_bits: int = 8,
                      max_exact: int = 3, recentre_factors: Sequence[float] = (100.0, 10.0),
                      float_samples: int = 150000, float_seed: int = 3,
                      log: Callable = _nolog, job: str = "", deadline: Optional[float] = None
                      ) -> Optional[dict]:
    """Round the support's design (and re-centred designs at larger decrease margins), float
    pre-check in original coordinates, then ``certifier`` on the cheapest survivors.

    ``certifier(U, out_dir, label) -> dict`` must return ``{"certified": bool, ...}`` and may
    only say True when both exact proofs and both standard-library verifiers passed for U.
    """
    e = [int(v) for v in row["e"]]
    eps0 = float(row["design_epsilon"])
    S = list(row["support"])
    lib = problem.library
    diag = [i for i in S if lib[i].is_diagonal()]
    centres = []
    for fct in list(recentre_factors) + [1.0]:
        eps = eps0 * fct
        ctx = DesignContext(problem, e, eps, convexity, cache_tag=job.split("|")[0])
        sol = ctx.solve(S)
        log("certify.jsonl", {"job": job, "event": "centre", "design_epsilon": eps,
                              "feasible": sol["feasible"], "eps_h_star": sol.get("eps_h_star")})
        if sol["feasible"]:
            centres.append((eps, sol))
    if not centres:
        log("certify.jsonl", {"job": job, "event": "no_feasible_centre"})
        return None
    cands, seen = [], set()
    for eps, sol in centres:
        c0 = sol["coef"][diag[0]]
        rel = [sol["coef"][i] / c0 for i in S]
        pos = [k for k, i in enumerate(S) if lib[i].is_diagonal()]
        for rc in rounding_candidates(rel, max_bits, max_frac_bits, pos):
            key = tuple(rc["q"])
            if key in seen:
                continue
            seen.add(key)
            cands.append({**rc, "centre_epsilon": eps})
    cands.sort(key=lambda r: (r["cost"], -r["centre_epsilon"]))
    n_exact = 0
    for rc in cands:
        if deadline is not None and time.time() > deadline:
            log("certify.jsonl", {"job": job, "event": "time_budget"})
            return None
        terms_z = [(q, tuple(Fraction(v) for v in lib[i].exponents), tuple(lib[i].term_types))
                   for q, i in zip(rc["q"], S)]
        terms_x = to_original_terms(terms_z, e)
        okf, why, finfo = float_check(terms_x, problem, [Fraction(2) ** v for v in e],
                                      n=float_samples, seed=float_seed)
        log("certify.jsonl", {"job": job, "event": "float_check", "modes": rc["modes"],
                              "max_sig_bits": rc["max_sig_bits"],
                              "max_frac_bits": rc["max_frac_bits"],
                              "centre_epsilon": rc["centre_epsilon"], "n_terms": len(terms_x),
                              "ok": okf, "why": why, **finfo})
        if not okf:
            continue
        n_exact += 1
        label = candidate_label(job, terms_x, rc, S)
        out = Path(out_root) / label
        out.mkdir(parents=True, exist_ok=True)
        U = U_dict(problem.weights_r, problem.degree_m, terms_x)
        t0 = time.time()
        try:
            cert = certifier(U, out, label)
        except Exception as exc:  # noqa: BLE001 - recorded as not certified
            cert = {"certified": False, "error": repr(exc)[:500],
                    "traceback": traceback.format_exc()[-2000:]}
        res = {"job": job, "event": "exact", "M": problem.degree_m, "e": e,
               "s": [str(Fraction(2) ** v) for v in e], "support": S, "n_terms": len(terms_x),
               "modes": rc["modes"], "max_sig_bits": rc["max_sig_bits"],
               "max_frac_bits": rc["max_frac_bits"], "centre_epsilon": rc["centre_epsilon"],
               "float_check": finfo, "certified": bool(cert.get("certified")),
               "certification": cert, "time_s": round(time.time() - t0, 1),
               "terms_z": terms_json(terms_z), "terms_x": terms_json(terms_x),
               "printed_z": format_terms(terms_z, "z"), "result_dir": str(out)}
        log("certify.jsonl", res)
        if res["certified"]:
            (out / "printed.json").write_text(json.dumps(
                {"schema": SCHEMA, "statement":
                 "U(x) = U_z(x_1/s_1, ..., x_n/s_n) with s_j = 2^{e_j}; terms_z are the "
                 "coefficients of U_z, terms_x those of U; both exact proofs are for U(x) in the "
                 "original coordinates and gains", **problem.meta, **res}, indent=1, default=str),
                encoding="utf-8")
            return res
        if n_exact >= max_exact:
            break
    log("certify.jsonl", {"job": job, "event": "no_rounding_certified", "n_exact": n_exact,
                          "n_candidates": len(cands)})
    return None
