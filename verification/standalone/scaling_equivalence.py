#!/usr/bin/env python3
"""Exact check of a gain-scaling equivalence (standard library only).

A convex certificate may be produced for a SCALED copy of a system, because the scaled problem
is numerically well conditioned where the original one is not. This file checks, in exact
rational arithmetic and from the equations rebuilt by ``verify_certificate.py`` alone, that the
scaled system is the original system in other coordinates:

    z_j = c^{p_j} x_j,     dt = c^{q} dtau          (c > 0 rational, p_j and q integers).

Every coefficient kappa of a term ``kappa * prod_j phi(x_j)^{a_j}`` in equation i becomes
``kappa * c^{q + p_i - sum_j p_j a_j}``. If the result equals, term by term and for every
endpoint of the disturbance inclusion, the system rebuilt at the scaled gains and the scaled
bound, then a function ``U_z`` that is a convex strict Lyapunov function of the scaled system
gives the convex strict Lyapunov function ``U(x) = U_z(c^{p} x)`` of the original system: a
positive diagonal linear map preserves convexity and positive definiteness, and
``dU/dt = c^{-q} dU_z/dtau`` along corresponding solutions.

Used by ``verify_convex_certificate.py``; can also be run alone:

    python scaling_equivalence.py EQUIVALENCE.json [--json]

The file must contain an object of schema ``gf_scaling_equivalence/1`` (see ``REQUIRED``) with
the scaled function under ``function_scaled`` when run alone.
"""
import json
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_certificate as vc  # noqa: E402  (sibling file, standard library only)

SCHEMA = "gf_scaling_equivalence/1"
REQUIRED = ("schema", "system", "original", "scaled", "direction", "parameter_c",
            "function_original")


class EquivalenceError(Exception):
    pass


def _q(text, what):
    if isinstance(text, bool) or isinstance(text, float):
        raise EquivalenceError("%s: %r is not an exact rational" % (what, text))
    try:
        return Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        raise EquivalenceError("%s: %r is not an exact rational" % (what, text))


def _int(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise EquivalenceError("%s: %r is not an integer" % (what, value))
    return value


def _iroot(n, k):
    if n in (0, 1) or k == 1:
        return n
    lo, hi = 0, 1
    while hi ** k < n:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if mid ** k < n:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo ** k == n else None


def rational_power(c, k):
    """c**k for rational c > 0 and rational k; EquivalenceError if the value is irrational."""
    if c <= 0:
        raise EquivalenceError("the scaling parameter must be positive")
    if k.denominator != 1:
        num, den = _iroot(c.numerator, k.denominator), _iroot(c.denominator, k.denominator)
        if num is None or den is None:
            raise EquivalenceError("(%s)**(%s) is not rational" % (c, k))
        c = Fraction(num, den)
    return c ** k.numerator


def _table(dynamics):
    out = {}
    for i, terms in enumerate(dynamics):
        for coeff, exps, types in terms:
            key = (i, tuple(Fraction(e) for e in exps), tuple(types))
            out[key] = out.get(key, Fraction(0)) + Fraction(coeff)
    return dict((k, v) for k, v in out.items() if v != 0)


def _function_terms(obj, n, what):
    """{(exponents, types): coefficient} of a function given as {"terms": [...]}; zeros dropped."""
    out = {}
    for t in obj["terms"]:
        exps = tuple(_q(e, what + " exponent") for e in t["exponents"])
        types = tuple(t.get("types", t.get("term_types")))
        if len(exps) != n or len(types) != n:
            raise EquivalenceError("%s: a term does not have %d factors" % (what, n))
        key = (exps, types)
        out[key] = out.get(key, Fraction(0)) + _q(t["coefficient"], what + " coefficient")
    return dict((k, v) for k, v in out.items() if v != 0)


def check_equivalence(eq, scaled_function_terms=None):
    """Raise EquivalenceError unless the record's claim holds exactly; return a summary dict.

    ``scaled_function_terms``: the function of the scaled system as
    ``{(exponents, types): coefficient}`` in exact rationals (taken by the caller from the
    verified decrease record). When given, ``function_original`` is checked against it.
    """
    for key in REQUIRED:
        if key not in eq:
            raise EquivalenceError("equivalence record lacks %r" % key)
    if eq["schema"] != SCHEMA:
        raise EquivalenceError("unknown equivalence schema %r" % (eq["schema"],))
    system = eq["system"]
    if system not in vc.SYSTEMS:
        raise EquivalenceError("unknown system %r" % (system,))
    cfg = vc.SYSTEMS[system]
    n = len(cfg["weights_r"])
    c = _q(eq["parameter_c"], "parameter_c")
    if c <= 0:
        raise EquivalenceError("parameter_c must be positive")
    d = eq["direction"]
    p = [_int(x, "state exponent") for x in d["state_exponents_p"]]
    if len(p) != n:
        raise EquivalenceError("%d state exponents for %d states" % (len(p), n))
    q = _int(d["time_exponent_q"], "time exponent")
    ge = dict((str(k), _int(v, "gain exponent")) for k, v in d["gain_exponents"].items())
    be = d.get("bound_exponent")
    if be is not None:
        be = _int(be, "bound exponent")

    g0 = dict((str(k), _q(v, "original gain " + str(k))) for k, v in eq["original"]["gains"].items())
    g1 = dict((str(k), _q(v, "scaled gain " + str(k))) for k, v in eq["scaled"]["gains"].items())
    d0 = _q(eq["original"]["delta0"], "original delta0")
    d1 = _q(eq["scaled"]["delta0"], "scaled delta0")
    if set(g0) != set(g1):
        raise EquivalenceError("original and scaled gain names differ")
    fixed = cfg.get("fixed", {})
    for name in ge:
        if name not in g0:
            raise EquivalenceError("gain exponent for unknown gain %r" % name)
        if name in fixed and ge[name] != 0:
            raise EquivalenceError("fixed parameter %r cannot be scaled" % name)
    for name in g0:
        want = g0[name] * rational_power(c, Fraction(ge.get(name, 0)))
        if g1[name] != want:
            raise EquivalenceError("scaled gain %s = %s, expected c^%d * %s = %s"
                                   % (name, g1[name], ge.get(name, 0), g0[name], want))
    if d0 != 0:
        if be is None:
            raise EquivalenceError("a perturbed system needs a bound exponent")
        want = d0 * rational_power(c, Fraction(be))
        if d1 != want:
            raise EquivalenceError("scaled delta0 = %s, expected %s" % (d1, want))
    elif d1 != 0:
        raise EquivalenceError("original delta0 is 0 but the scaled one is %s" % d1)

    endpoints = (None,) if d0 == 0 else (1, -1)
    compared = 0
    for sign in endpoints:
        a = _table(vc.build_system_dynamics(system, dict(g0), d0, sign))
        b = _table(vc.build_system_dynamics(system, dict(g1), d1, sign))
        t = {}
        for (i, exps, types), kappa in a.items():
            e = Fraction(q + p[i]) - sum((Fraction(pj) * aj for pj, aj in zip(p, exps)), Fraction(0))
            t[(i, exps, types)] = kappa * rational_power(c, e)
        if set(t) != set(b):
            raise EquivalenceError("endpoint %s: the scaled system has other terms than the "
                                   "transformed original system" % (sign,))
        for key in t:
            if t[key] != b[key]:
                raise EquivalenceError(
                    "endpoint %s, equation %d: transformed coefficient %s differs from the "
                    "scaled system's %s" % (sign, key[0] + 1, t[key], b[key]))
        compared += len(t)

    n_function = None
    if scaled_function_terms is not None:
        fo = _function_terms(eq["function_original"], n, "function_original")
        want = {}
        for (exps, types), coeff in scaled_function_terms.items():
            k = sum((Fraction(pj) * aj for pj, aj in zip(p, exps)), Fraction(0))
            want[(exps, types)] = Fraction(coeff) * rational_power(c, k)
        want = dict((k, v) for k, v in want.items() if v != 0)
        if set(fo) != set(want):
            raise EquivalenceError("function_original has other terms than U_z(c^p x)")
        for key in want:
            if fo[key] != want[key]:
                raise EquivalenceError("function_original: coefficient %s differs from the "
                                       "mapped one %s" % (fo[key], want[key]))
        n_function = len(want)
    return {"system": system, "parameter_c": str(c), "state_exponents_p": p, "time_exponent_q": q,
            "endpoints": len(endpoints), "field_terms_compared": compared,
            "function_terms_compared": n_function,
            "original": {"gains": dict((k, str(v)) for k, v in sorted(g0.items())), "delta0": str(d0)},
            "scaled": {"gains": dict((k, str(v)) for k, v in sorted(g1.items())), "delta0": str(d1)}}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print(__doc__)
        return 2
    try:
        with open(paths[0], "r", encoding="utf-8") as fh:
            eq = json.load(fh)
        if not isinstance(eq, dict) or "function_scaled" not in eq:
            raise EquivalenceError("run alone, the file must contain function_scaled; without "
                                   "it function_original cannot be checked")
        n = len(vc.SYSTEMS[eq["system"]]["weights_r"])
        scaled = _function_terms(eq["function_scaled"], n, "function_scaled")
        out = check_equivalence(eq, scaled)
    except Exception as exc:  # noqa: BLE001 - any error is a failure, never a pass
        if as_json:
            print(json.dumps({"verdict": "FAILED", "reason": str(exc)}))
        else:
            print("SCALING EQUIVALENCE FAILED: %s" % exc)
        return 1
    if as_json:
        print(json.dumps(dict(out, verdict="VERIFIED")))
    else:
        print("SCALING EQUIVALENCE VERIFIED: %s at c = %s, %d field terms compared exactly"
              % (out["system"], out["parameter_c"], out["field_terms_compared"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
