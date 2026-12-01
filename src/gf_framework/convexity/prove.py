"""Exact-rational convexity prover for generalized forms (GF).

Ported from the research prototype ``research/convex_gf/cvx_cert/prove_convexity.py``
(2026-11-18); the record it writes (schema ``cvx_cert/1``) is read by
``verification/standalone/verify_convexity.py``.

U(x) = sum_k c_k prod_i phi_{k,i}(x_i),  phi = |x_i|^a ("abs") or |x_i|^a sign(x_i) ("signed").

Proof chain (research/convex_gf/MATH_SPEC.md, section 3):
  * U is C^1 (checked syntactically per factor: abs a = 0 or a > 1, signed a >= 1).
  * On orthant s, with t = |x| > 0, D grad^2 p_s D = H_s(t) = sum_k c_k s^sigma_k t^alpha_k A(alpha_k),
    A(alpha) = alpha alpha^T - diag(alpha).  grad^2 U >= 0 on the open orthant iff H_s(t) >= 0, t > 0.
  * t_i = y_i^mu_i (mu even integers, mu*alpha integer):  T_s(y, v) = (sum y^2)^k v^T H_s(y^mu) v
    is a polynomial with rational coefficients.
  * T_s = sum_b z_b^T Q_b z_b with rational Q_b, identity exact, Q_b >= 0 by exact LDL^T
    => H_s >= 0 on the open orthant => U convex on every closed orthant => (C^1) U convex on R^n.

The floating-point SDP is only a search heuristic; the record's proof is the rational Grams.

Usage:  python -m gf_framework.convexity.prove INPUT.json [-o OUT.record.json] [--max-k 2]
        [--solver MOSEK] [--no-diagnosis]
Exit codes: 0 CERTIFIED, 1 NOT CERTIFIED, 2 input refused.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction
from math import gcd

import numpy as np

from gf_framework.convexity._mosek_env import ensure_mosek_license as _ensure_mosek_license
from gf_framework.convexity.sos_basis import (  # noqa: F401  (re-exported for callers)
    _in_hull, check_representable, newton_basis, pair_key, parity_blocks,
)

SCHEMA = "cvx_cert/1"


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def _to_frac(val, what, notes):
    if isinstance(val, bool):
        raise ValueError(f"{what}: boolean not allowed")
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        f = Fraction(val)
        notes.append(f"{what}: float {val!r} converted exactly to {f}")
        return f
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ValueError(f"{what}: unsupported value {val!r}")


def parse_U(obj):
    """Return (U, notes); U = dict(weights=[Fraction], degree=Fraction, terms=[(c, (a_i), (type_i))])."""
    notes = []
    if "U" in obj and isinstance(obj["U"], dict):  # our own record
        obj = obj["U"]
    if "V" in obj and isinstance(obj["V"], dict):  # project proof record
        notes.append("input read from the 'V' section of a proof record")
        obj = obj["V"]
    weights = obj.get("weights", obj.get("weights_r"))
    degree = obj.get("degree", obj.get("degree_m"))
    if weights is None or degree is None:
        raise ValueError("input needs 'weights'/'weights_r' and 'degree'/'degree_m'")
    r = [_to_frac(w, "weight", notes) for w in weights]
    M = _to_frac(degree, "degree", notes)
    n = len(r)
    terms = []
    for k, t in enumerate(obj["terms"]):
        c = _to_frac(t["coefficient"], f"term {k} coefficient", notes)
        a = tuple(_to_frac(e, f"term {k} exponent", notes) for e in t["exponents"])
        ty = t.get("types", t.get("term_types"))
        if ty is None:
            raise ValueError(f"term {k}: missing types")
        ty = tuple(str(x) for x in ty)
        if len(a) != n or len(ty) != n:
            raise ValueError(f"term {k}: wrong length")
        for x in ty:
            if x not in ("abs", "signed"):
                raise ValueError(f"term {k}: unknown type {x!r}")
        terms.append((c, a, ty))
    return {"weights": r, "degree": M, "terms": terms}, notes


def U_to_json(U):
    return {
        "weights": [str(w) for w in U["weights"]],
        "degree": str(U["degree"]),
        "terms": [
            {"coefficient": str(c), "exponents": [str(x) for x in a], "types": list(ty)}
            for (c, a, ty) in U["terms"]
        ],
    }


# ---------------------------------------------------------------------------
# Syntactic checks
# ---------------------------------------------------------------------------

def check_U(U):
    """Raise ValueError if U is not an admissible C^1 homogeneous GF."""
    r, M = U["weights"], U["degree"]
    if any(w <= 0 for w in r):
        raise ValueError("weights must be positive")
    for k, (c, a, ty) in enumerate(U["terms"]):
        for i, (ai, ti) in enumerate(zip(a, ty)):
            if ai < 0:
                raise ValueError(f"term {k}, x{i+1}: negative exponent {ai}")
            if ti == "abs" and not (ai == 0 or ai > 1):
                raise ValueError(f"term {k}, x{i+1}: |x|^{ai} is not C^1 (abs needs a = 0 or a > 1)")
            if ti == "signed" and not (ai >= 1):
                raise ValueError(f"term {k}, x{i+1}: sign(x)|x|^{ai} is not C^1 (signed needs a >= 1)")
        deg = sum(ri * ai for ri, ai in zip(r, a))
        if deg != M:
            raise ValueError(f"term {k}: weighted degree {deg} != M = {M}")


def is_even(U):
    return all(sum(1 for ai, ti in zip(a, ty) if ti == "signed" and ai > 0) % 2 == 0
               for (_, a, ty) in U["terms"])


def sign_of_term(a, ty, s):
    v = 1
    for ai, ti, si in zip(a, ty, s):
        if ti == "signed" and ai > 0:
            v *= si
    return v


# ---------------------------------------------------------------------------
# Substitution exponents mu
# ---------------------------------------------------------------------------

def _lcm(a, b):
    return a * b // gcd(a, b)


def choose_mu(U):
    """mu = kappa*r with the smallest kappa making every mu_i and mu_i*alpha_{k,i} even integers."""
    r = U["weights"]
    vals = [ri / 2 for ri in r]
    for (_, a, _) in U["terms"]:
        for ri, ai in zip(r, a):
            if ai != 0:
                vals.append(ri * ai / 2)
    L, G = 1, 0
    for v in vals:
        L = _lcm(L, v.denominator)
        G = gcd(G, v.numerator)
    kappa = Fraction(L, G)
    mu = [kappa * ri for ri in r]
    assert all(m.denominator == 1 and m.numerator % 2 == 0 for m in mu)
    mu = [int(m) for m in mu]
    for (_, a, _) in U["terms"]:
        for mi, ai in zip(mu, a):
            e = mi * ai
            assert e.denominator == 1 and e.numerator % 2 == 0
    return mu, f"mu = kappa*r with minimal kappa = {kappa}"


# ---------------------------------------------------------------------------
# Exact polynomial T_s(y, v)
#   key (i, j, gamma) with i <= j  ->  coefficient of v_i v_j y^gamma
# ---------------------------------------------------------------------------

def build_T(U, s, mu, k=0):
    n = len(U["weights"])
    T = {}
    for (c, a, ty) in U["terms"]:
        cs = c * sign_of_term(a, ty, s)
        gamma = tuple(int(mi * ai) for mi, ai in zip(mu, a))
        for i in range(n):
            for j in range(i, n):
                Aij = a[i] * a[j] - (a[i] if i == j else 0)
                if Aij == 0:
                    continue
                w = Aij if i == j else 2 * Aij
                key = (i, j, gamma)
                T[key] = T.get(key, Fraction(0)) + cs * w
    T = {kk: v for kk, v in T.items() if v != 0}
    for _ in range(k):
        T2 = {}
        for (i, j, g), v in T.items():
            for l in range(n):
                g2 = list(g)
                g2[l] += 2
                key = (i, j, tuple(g2))
                T2[key] = T2.get(key, Fraction(0)) + v
        T = {kk: v for kk, v in T2.items() if v != 0}
    return T


# ---------------------------------------------------------------------------
# SDP (numerical search) and exact rounding/projection
# ---------------------------------------------------------------------------

def solve_sdp(T, blocks, solver="MOSEK"):
    import cvxpy as cp
    import scipy.sparse as sp
    _ensure_mosek_license()
    keys = sorted({pair_key(e1, e2) for B in blocks for e1 in B for e2 in B} | set(T))
    kidx = {kk: m for m, kk in enumerate(keys)}
    lam = cp.Variable()
    Qs, cons = [], []
    expr = 0
    for B in blocks:
        nb = len(B)
        Q = cp.Variable((nb, nb), symmetric=True)
        Qs.append(Q)
        cons.append(Q - lam * np.eye(nb) >> 0)
        rows, cols = [], []
        for a in range(nb):
            for b in range(nb):
                rows.append(kidx[pair_key(B[a], B[b])])
                cols.append(b * nb + a)  # cp.vec is column-major
        Am = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(keys), nb * nb))
        expr = expr + Am @ cp.vec(Q, order="F")
    rhs = np.array([float(T.get(kk, 0)) for kk in keys])
    cons.append(expr == rhs)
    prob = cp.Problem(cp.Maximize(lam), cons)
    t0 = time.perf_counter()
    try:
        prob.solve(solver=solver)
    except Exception as exc:  # fall back
        prob.solve(solver="CLARABEL")
        solver = f"CLARABEL (after {type(exc).__name__})"
    dt = time.perf_counter() - t0
    if prob.status not in ("optimal", "optimal_inaccurate") or lam.value is None:
        return None, None, {"status": prob.status, "solver": solver, "seconds": dt}
    return float(lam.value), [np.array(Q.value) for Q in Qs], {
        "status": prob.status, "solver": solver, "seconds": dt, "n_constraints": len(keys)}


def round_and_project(T, blocks, Qf, bits):
    """Round to 2^-bits, then project exactly onto {Q : sum_blocks z^T Q z == T}."""
    scale = 1 << bits
    Q = [[[Fraction(int(round(x * scale)), scale) for x in row] for row in Qb] for Qb in Qf]
    for Qb in Q:  # symmetrise exactly
        nb = len(Qb)
        for a in range(nb):
            for b in range(a + 1, nb):
                m = (Qb[a][b] + Qb[b][a]) / 2
                Qb[a][b] = Qb[b][a] = m
    entries = {}
    for bi, B in enumerate(blocks):
        nb = len(B)
        for a in range(nb):
            for b in range(nb):
                entries.setdefault(pair_key(B[a], B[b]), []).append((bi, a, b))
    for kk, lst in entries.items():
        cur = sum((Q[bi][a][b] for (bi, a, b) in lst), Fraction(0))
        delta = (T.get(kk, Fraction(0)) - cur) / len(lst)
        if delta:
            for (bi, a, b) in lst:
                Q[bi][a][b] += delta
    return Q


def ldl_psd(A):
    """Exact PSD test (symmetric elimination, largest-diagonal pivot)."""
    try:
        from gf_framework.verification.exact_gate import ldl_psd as _ext
        return _ext([list(row) for row in A])
    except Exception:
        pass
    n = len(A)
    Mx = [list(row) for row in A]
    rem = list(range(n))
    while rem:
        p = max(rem, key=lambda i: Mx[i][i])
        piv = Mx[p][p]
        if piv < 0:
            return False
        if piv == 0:
            return all(Mx[i][j] == 0 for i in rem for j in rem)
        rem.remove(p)
        col = {i: Mx[i][p] for i in rem}
        for i in rem:
            if col[i]:
                for j in rem:
                    if col[j]:
                        Mx[i][j] -= col[i] * col[j] / piv
    return True


def identity_holds(T, blocks, Q):
    acc = {}
    for B, Qb in zip(blocks, Q):
        for a in range(len(B)):
            for b in range(len(B)):
                if Qb[a][b]:
                    kk = pair_key(B[a], B[b])
                    acc[kk] = acc.get(kk, Fraction(0)) + Qb[a][b]
    acc = {kk: v for kk, v in acc.items() if v != 0}
    return acc == T


# ---------------------------------------------------------------------------
# Sampled diagnosis (floating point; NOT part of any proof)
# ---------------------------------------------------------------------------

def exact_witness(U, s, t, vec, den=10**6):
    """Exact refutation attempt: rational t' near t, rational v near vec, evaluate
    v^T H_s(t') v exactly with t'^alpha computed from rational y = t'^(1/mu) (mu from choose_mu).
    A negative value proves grad^2 U(s*t') is not PSD, i.e. U is not convex."""
    mu, _ = choose_mu(U)
    M = float(U["degree"])
    r = [float(w) for w in U["weights"]]
    # exact binary values of the floats (no further rounding: tiny components matter near axes)
    y = [Fraction(float(ti) ** (1.0 / mi)) for ti, mi in zip(t, mu)]
    if any(yi <= 0 for yi in y):
        return {"found": False, "reason": "rational y not positive"}
    # vec is an eigenvector of the normalized matrix E^-1/2 H E^-1/2: undo the scaling
    w = np.array([float(vi) / math.sqrt(float(ti)) ** (M / ri) for vi, ti, ri in zip(vec, t, r)])
    w = w / np.abs(w).max()
    v = [Fraction(float(wi)) for wi in w]
    T = build_T(U, s, mu, 0)
    n = len(mu)
    H = [[Fraction(0)] * n for _ in range(n)]
    for (i, j, g), c in T.items():
        mono = Fraction(1)
        for yl, gl in zip(y, g):
            mono *= yl ** gl
        if i == j:
            H[i][i] += c * mono
        else:
            H[i][j] += c * mono / 2
            H[j][i] += c * mono / 2
    val = sum((v[i] * H[i][j] * v[j] for i in range(n) for j in range(n)), Fraction(0))
    not_psd = not ldl_psd(H)
    return {"found": not_psd, "y": [str(q) for q in y], "mu": mu, "v": [str(q) for q in v],
            "vT_H_v_float": float(val),
            "meaning": "if found: the exact rational matrix H_s(y^mu) = D grad^2 U(x) D at x = s*y^mu "
                       "is not PSD (exact LDL^T), so U is not convex"}


def _grid(n):
    lin = np.linspace(0.0, 1.0, 241 if n == 2 else 61)[1:]
    log = np.logspace(-8, 0, 321 if n == 2 else 81)
    return np.unique(np.concatenate([lin, log]))


def sampled_diagnosis(U, orthants=None):
    """min over a dense sample of the weighted sphere of lambda_min(E^-1/2 H_s(t) E^-1/2),
    E = diag(t^(M/r)).  Points: rho = t^(1/r), max_i rho_i = 1, others on a grid dense near 0."""
    r = np.array([float(w) for w in U["weights"]])
    M = float(U["degree"])
    n = len(r)
    if orthants is None:
        orthants = list(itertools.product((1, -1), repeat=n))
    g = _grid(n)
    pts = []
    for m in range(n):
        for rest in itertools.product(g, repeat=n - 1):
            rho = list(rest)
            rho.insert(m, 1.0)
            pts.append(rho)
    rho = np.array(pts)
    logt = r[None, :] * np.log(rho)  # t_i = rho_i^{r_i}
    half = (M / r) / 2.0
    alphas = np.array([[float(x) for x in a] for (_, a, _) in U["terms"]])
    best = None
    per_orthant = []
    for s in orthants:
        cs = np.array([float(c) * sign_of_term(a, ty, s) for (c, a, ty) in U["terms"]])
        H = np.zeros((len(rho), n, n))
        for kk in range(len(cs)):
            al = alphas[kk]
            A = np.outer(al, al) - np.diag(al)
            for i in range(n):
                for j in range(n):
                    if A[i, j] == 0:
                        continue
                    ex = logt @ al - half[i] * logt[:, i] - half[j] * logt[:, j]
                    H[:, i, j] += cs[kk] * A[i, j] * np.exp(ex)
        ev, evec = np.linalg.eigh(H)
        lm = ev[:, 0]
        # Jacobi-scaled matrix (congruent, so same inertia; well conditioned): reliable sign test
        d = np.sqrt(np.abs(np.einsum("kii->ki", H)))
        d[d == 0] = 1.0
        J = H / (d[:, :, None] * d[:, None, :])
        lmJ = np.linalg.eigvalsh(J)[:, 0]
        neg = np.where(lmJ < -1e-8)[0]
        cand = neg if len(neg) else np.arange(len(lm))
        idx = int(cand[int(np.argmin(lm[cand]))])
        t = np.exp(logt[idx])
        jj = int(np.argmin(lmJ))
        tJ = np.exp(logt[jj])
        rec = {"s": list(s), "min_normalized_eig": float(lm[idx]),
               "rho": rho[idx].tolist(), "t": t.tolist(),
               "x": (np.array(s) * t).tolist(),
               "eigvec": evec[idx][:, 0].tolist(),
               "min_jacobi_eig": float(lmJ[jj]),
               "x_at_min_jacobi": (np.array(s) * tJ).tolist(),
               "n_reliably_negative_points": int(len(neg))}
        bulk = np.where(rho.min(axis=1) >= 1e-2)[0]
        if len(bulk):
            bc = np.intersect1d(bulk, neg) if len(np.intersect1d(bulk, neg)) else bulk
            jb = int(bc[int(np.argmin(lm[bc]))])
            rec["min_normalized_eig_bulk"] = float(lm[jb])
            rec["x_at_min_bulk"] = (np.array(s) * np.exp(logt[jb])).tolist()
        if len(neg):
            rec["exact_witness"] = exact_witness(U, s, tJ, np.ones(n))
            if not rec["exact_witness"]["found"]:
                rec["exact_witness"] = exact_witness(U, s, t, evec[idx][:, 0])
        per_orthant.append(rec)
        keyf = lambda q: (q["n_reliably_negative_points"] == 0, q["min_normalized_eig"])  # noqa: E731
        if best is None or keyf(rec) < keyf(best):
            best = rec
    return {"note": "floating-point sample, not a proof; rho = t^(1/r) with max rho = 1, "
                    "grid densified to rho = 1e-8; eig of diag(t^(M/r))^-1/2 H_s(t) diag(t^(M/r))^-1/2. "
                    "'bulk' = points with min rho >= 1e-2. 'jacobi' = lambda_min of the "
                    "unit-diagonal (Jacobi-scaled) matrix: same inertia, robust sign. Normalized "
                    "minima are taken over points with jacobi eig < -1e-8 when any exist "
                    "(the normalized matrix is badly scaled near the axes).",
            "n_points_per_orthant": int(len(rho)),
            "minimum": best, "per_orthant": per_orthant}


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def certify_orthant(U, s, mu, k, solver="MOSEK", bits_list=(20, 30, 40, 53), lam_tol=1e-10):
    n = len(U["weights"])
    t0 = time.perf_counter()
    T = build_T(U, s, mu, k)
    basis = newton_basis(T, n)
    blocks = parity_blocks(basis)
    out = {"s": list(s), "multiplier_k": k, "n_monomials_T": len(T),
           "basis_size": len(basis), "block_sizes": [len(B) for B in blocks]}
    missing = check_representable(T, blocks)
    if missing:
        out["status"] = "not certified: Newton-reduced basis cannot represent T (T is not SOS in this form)"
        out["unrepresentable_monomials"] = [[i, j, list(g)] for (i, j, g) in missing[:10]]
        out["seconds"] = time.perf_counter() - t0
        return out, None
    t1 = time.perf_counter()
    lam, Qf, info = solve_sdp(T, blocks, solver)
    out["sdp"] = info
    out["lambda_float"] = lam
    t2 = time.perf_counter()
    if lam is None or lam <= lam_tol:
        out["status"] = "not certified at this relaxation (SDP lambda <= 0 or tiny)"
        out["seconds"] = time.perf_counter() - t0
        return out, None
    for bits in bits_list:
        Q = round_and_project(T, blocks, Qf, bits)
        if not identity_holds(T, blocks, Q):  # cannot happen; defensive
            continue
        if all(ldl_psd(Qb) for Qb in Q):
            t3 = time.perf_counter()
            out["status"] = "certified"
            out["rounding_bits"] = bits
            out["seconds"] = t3 - t0
            out["seconds_setup"] = t1 - t0
            out["seconds_exact"] = t3 - t2
            cert = {"s": list(s), "multiplier_k": k,
                    "blocks": [{"basis": [[i, list(b)] for (i, b) in B],
                                "gram": [[str(x) for x in row] for row in Qb]}
                               for B, Qb in zip(blocks, Q)]}
            return out, cert
    out["status"] = "not certified: rounded and projected Gram not PSD at any precision"
    out["seconds"] = time.perf_counter() - t0
    return out, None


def prove(U, notes=None, max_k=2, solver="MOSEK", diagnosis=True, refine_if_sample_ok=True):
    t_start = time.perf_counter()
    notes = list(notes or [])
    check_U(U)
    n = len(U["weights"])
    mu, mu_rule = choose_mu(U)
    even = is_even(U)
    all_s = list(itertools.product((1, -1), repeat=n))
    # group orthants with identical T (exact)
    groups = {}
    for s in all_s:
        T = build_T(U, s, mu, 0)
        key = tuple(sorted((kk, v) for kk, v in T.items()))
        groups.setdefault(key, []).append(s)
    reps = [grp[0] for grp in groups.values()]
    symmetry = "even" if even else ("identical_T" if len(reps) < len(all_s) else "none")
    record = {"schema": SCHEMA, "U": U_to_json(U), "input_notes": notes,
              "mu": mu, "mu_rule": mu_rule, "even": even, "symmetry": symmetry,
              "orthant_groups": [[list(s) for s in grp] for grp in groups.values()],
              "orthants": [], "attempts": []}
    diag = None
    ok_all = True
    for s in reps:
        cert = None
        for k in range(0, max_k + 1):
            if k > 0 and refine_if_sample_ok:
                if diag is None and diagnosis:
                    diag = sampled_diagnosis(U)
                if diag is not None and diag["minimum"]["n_reliably_negative_points"] > 0:
                    break  # sampled non-convexity: refinement cannot help
            info, cert = certify_orthant(U, s, mu, k, solver)
            record["attempts"].append(info)
            if cert is not None:
                cert["lambda_float"] = info["lambda_float"]
                cert["block_sizes"] = info["block_sizes"]
                record["orthants"].append(cert)
                break
        if cert is None:
            ok_all = False
    record["status"] = "CERTIFIED" if ok_all else "NOT CERTIFIED"
    if not ok_all:
        record["status_detail"] = "not certified at this relaxation (k <= %d)" % max_k
        if diagnosis and diag is None:
            diag = sampled_diagnosis(U)
    if diag is not None:
        record["sampled_diagnosis"] = diag
    record["timing_seconds"] = time.perf_counter() - t_start
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--max-k", type=int, default=2)
    ap.add_argument("--solver", default="MOSEK")
    ap.add_argument("--no-diagnosis", action="store_true")
    args = ap.parse_args(argv)
    with open(args.input, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    try:
        U, notes = parse_U(obj)
        check_U(U)
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2
    rec = prove(U, notes, max_k=args.max_k, solver=args.solver, diagnosis=not args.no_diagnosis)
    out = args.output or os.path.splitext(args.input)[0] + ".cvx.record.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print(rec["status"], f"({rec['timing_seconds']:.2f} s)  record: {out}")
    for a in rec["attempts"]:
        print(f"  s={a['s']} k={a['multiplier_k']} blocks={a['block_sizes']} "
              f"lambda={a.get('lambda_float')} -> {a['status']}")
    if "sampled_diagnosis" in rec:
        m = rec["sampled_diagnosis"]["minimum"]
        print(f"  sampled min normalized eig = {m['min_normalized_eig']:.4g} at s={m['s']} x={m['x']}; "
              f"min Jacobi-scaled eig = {m['min_jacobi_eig']:.4g} at x={m['x_at_min_jacobi']}")
        w = m.get("exact_witness")
        if w:
            print(f"  exact non-convexity witness found: {w['found']} (exact LDL of H_s at the sampled minimiser)")
    return 0 if rec["status"] == "CERTIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
