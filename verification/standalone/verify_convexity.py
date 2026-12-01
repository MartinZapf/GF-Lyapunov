"""Independent verifier for cvx_cert convexity records. Python standard library only.

It reads from the record only: U (weights, degree, terms), and per certified orthant the sign
vector s, the substitution exponents mu, the multiplier power k, the bases and the rational Grams.
mu, s and k are claims that are validated, not trusted (any valid mu or k gives a valid proof).
Everything else (lambda, timings, status fields, orthant groups, diagnosis) is ignored.

Checks, in order:
  1. U well formed; every factor C^1 (abs: a = 0 or a > 1; signed: a >= 1); weighted homogeneity.
  2. mu: positive even integers with mu_i * alpha_{k,i} integer for every term.
  3. For every certified orthant: T_s(y, v) = (sum_l y_l^2)^k * v^T H_s(y^mu) v recomputed from U;
     sum_b z_b^T Q_b z_b equals T_s coefficient by coefficient (exact); every Q_b symmetric and
     PSD by exact LDL^T over Fractions.
  4. Coverage: every s in {+1,-1}^n is certified, or -s is certified and U is even (checked:
     every term has an even number of signed factors with a > 0), or T_s equals (exactly) the
     T of a certified orthant with the same k.

Prints VERIFIED or the first failing check. Exit code 0 / 1.
"""
import itertools
import json
import sys
from fractions import Fraction


class Fail(Exception):
    pass


def _frac(x, what):
    if isinstance(x, bool) or not isinstance(x, (str, int)):
        raise Fail(f"{what}: expected rational string or int, got {x!r}")
    try:
        return Fraction(x)
    except (ValueError, ZeroDivisionError):
        raise Fail(f"{what}: not a rational {x!r}")


def read_U(rec):
    if "U" not in rec:
        raise Fail("record has no U")
    u = rec["U"]
    r = [_frac(w, "weight") for w in u["weights"]]
    M = _frac(u["degree"], "degree")
    n = len(r)
    if n == 0 or any(w <= 0 for w in r):
        raise Fail("C1/U check: weights must be positive")
    terms = []
    for k, t in enumerate(u["terms"]):
        c = _frac(t["coefficient"], f"term {k} coefficient")
        a = [_frac(e, f"term {k} exponent") for e in t["exponents"]]
        ty = list(t["types"])
        if len(a) != n or len(ty) != n:
            raise Fail(f"U check: term {k} has wrong length")
        for i in range(n):
            if ty[i] not in ("abs", "signed"):
                raise Fail(f"U check: term {k} type {ty[i]!r}")
            if a[i] < 0:
                raise Fail(f"U check: term {k} negative exponent")
            if ty[i] == "abs" and not (a[i] == 0 or a[i] > 1):
                raise Fail(f"C1 check: term {k}, x{i+1}: |x|^{a[i]} is not C^1")
            if ty[i] == "signed" and not (a[i] >= 1):
                raise Fail(f"C1 check: term {k}, x{i+1}: sign(x)|x|^{a[i]} is not C^1")
        if sum(r[i] * a[i] for i in range(n)) != M:
            raise Fail(f"homogeneity check: term {k} has weighted degree != {M}")
        terms.append((c, a, ty))
    return r, M, terms


def term_sign(a, ty, s):
    p = 1
    for i in range(len(a)):
        if ty[i] == "signed" and a[i] > 0:
            p = p * s[i]
    return p


def u_is_even(terms):
    for (c, a, ty) in terms:
        odd = 0
        for i in range(len(a)):
            if ty[i] == "signed" and a[i] > 0:
                odd += 1
        if odd % 2:
            return False
    return True


def check_mu(mu, terms, n):
    if not isinstance(mu, list) or len(mu) != n:
        raise Fail("mu check: wrong length")
    for m in mu:
        if isinstance(m, bool) or not isinstance(m, int) or m <= 0 or m % 2:
            raise Fail(f"mu check: {m!r} is not a positive even integer")
    for k, (c, a, ty) in enumerate(terms):
        for i in range(n):
            if (mu[i] * a[i]).denominator != 1:
                raise Fail(f"mu check: mu_{i+1} * alpha = {mu[i] * a[i]} not integer (term {k})")


def poly_T(terms, s, mu, k, n):
    """Coefficients of v_i v_j y^g (i <= j) of (sum y^2)^k v^T H_s(y^mu) v."""
    P = {}
    for (c, a, ty) in terms:
        cc = c * term_sign(a, ty, s)
        g = tuple(int(mu[l] * a[l]) for l in range(n))
        for i in range(n):
            for j in range(n):
                hij = a[i] * a[j]
                if i == j:
                    hij -= a[i]
                if hij == 0:
                    continue
                key = (min(i, j), max(i, j), g)  # ordered (i,j) and (j,i) both counted
                P[key] = P.get(key, 0) + cc * hij
    for _ in range(k):
        Q = {}
        for (i, j, g), val in P.items():
            for l in range(n):
                g2 = g[:l] + (g[l] + 2,) + g[l + 1:]
                Q[(i, j, g2)] = Q.get((i, j, g2), 0) + val
        P = Q
    return {key: val for key, val in P.items() if val != 0}


def exact_psd(A):
    n = len(A)
    M = [[A[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                raise Fail("Gram not symmetric")
    left = list(range(n))
    while left:
        p = left[0]
        for i in left:
            if M[i][i] > M[p][p]:
                p = i
        d = M[p][p]
        if d < 0:
            return False
        if d == 0:
            for i in left:
                for j in left:
                    if M[i][j] != 0:
                        return False
            return True
        left.remove(p)
        for i in left:
            f = M[i][p]
            if f == 0:
                continue
            f = f / d
            for j in left:
                if M[p][j] != 0:
                    M[i][j] -= f * M[p][j]
    return True


def gram_poly(blocks, n):
    P = {}
    for bi, blk in enumerate(blocks):
        basis = blk["basis"]
        G = blk["gram"]
        nb = len(basis)
        if len(G) != nb or any(len(row) != nb for row in G):
            raise Fail(f"block {bi}: Gram size does not match basis")
        el = []
        for e in basis:
            if not (isinstance(e, list) and len(e) == 2):
                raise Fail(f"block {bi}: bad basis entry {e!r}")
            i, beta = e
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
                raise Fail(f"block {bi}: bad v-index {i!r}")
            if len(beta) != n or any(isinstance(b, bool) or not isinstance(b, int) or b < 0 for b in beta):
                raise Fail(f"block {bi}: bad exponent {beta!r}")
            el.append((i, tuple(beta)))
        Q = [[_frac(x, f"block {bi} Gram entry") for x in row] for row in G]
        if not exact_psd(Q):
            raise Fail(f"PSD check: block {bi} (size {nb}) is not positive semidefinite")
        for a in range(nb):
            for b in range(nb):
                q = Q[a][b]
                if q == 0:
                    continue
                i, ba = el[a]
                j, bb = el[b]
                key = (min(i, j), max(i, j), tuple(x + y for x, y in zip(ba, bb)))
                P[key] = P.get(key, 0) + q
    return {key: val for key, val in P.items() if val != 0}


def verify(rec):
    r, M, terms = read_U(rec)
    n = len(r)
    mu = rec.get("mu")
    check_mu(mu, terms, n)
    certified = {}
    for idx, o in enumerate(rec.get("orthants", [])):
        s = o.get("s")
        # ``type(x) is int``: a JSON float 1.0 equals 1 but would turn every product below into
        # rounded float arithmetic, and a rounded identity can hide a non-zero coefficient
        # (adversarial review 2026-11-18; the research prototype's copy accepted floats here).
        if not (isinstance(s, list) and len(s) == n and all(type(x) is int and x in (1, -1) for x in s)):
            raise Fail(f"orthant {idx}: bad sign vector {s!r}")
        k = o.get("multiplier_k", 0)
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise Fail(f"orthant {idx}: bad multiplier power {k!r}")
        T = poly_T(terms, s, mu, k, n)
        G = gram_poly(o["blocks"], n)
        # the identity is only meaningful in exact arithmetic: refuse anything else outright
        for name, poly in (("T_s", T), ("Gram", G)):
            for val in poly.values():
                if type(val) is not int and type(val) is not Fraction:
                    raise Fail(f"exactness check: orthant {idx}: a {name} coefficient is of type "
                               f"{type(val).__name__}, not an exact rational")
        if G != T:
            keys = sorted(set(G) | set(T))
            for key in keys:
                if G.get(key, 0) != T.get(key, 0):
                    raise Fail(f"identity check: orthant s={s}, monomial v{key[0]+1}*v{key[1]+1}*y^{list(key[2])}: "
                               f"Gram gives {G.get(key, 0)}, T_s has {T.get(key, 0)}")
        certified[tuple(s)] = (k, T)
    if not certified:
        raise Fail("coverage check: no certified orthant")
    even = u_is_even(terms)
    how = {}
    for s in itertools.product((1, -1), repeat=n):
        if s in certified:
            how[s] = "direct"
            continue
        ms = tuple(-x for x in s)
        if even and ms in certified:
            how[s] = "even symmetry"
            continue
        found = False
        for s2, (k2, T2) in certified.items():
            if poly_T(terms, list(s), mu, k2, n) == T2:
                found = True
                how[s] = f"identical T as {list(s2)}"
                break
        if not found:
            raise Fail(f"coverage check: orthant s={list(s)} is not covered")
    return how


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python verify_convexity.py RECORD.json")
        return 1
    try:
        with open(argv[0], "r", encoding="utf-8") as fh:
            rec = json.load(fh)
        how = verify(rec)
    except Fail as exc:
        print(f"FAILED: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - any error is a failure, never a pass
        print(f"FAILED: malformed record ({type(exc).__name__}: {exc})")
        return 1
    print("VERIFIED: U is convex on R^n")
    for s, h in how.items():
        print(f"  orthant {list(s)}: {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
