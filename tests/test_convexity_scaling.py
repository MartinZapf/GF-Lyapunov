"""Exact gain-scaling families (``gf_framework.convexity.scaling``). No solver needed."""
from __future__ import annotations

import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gf_framework.convexity import scaling as sc  # noqa: E402


def _builder(system):
    import certify_gain_point as cgp  # noqa: PLC0415

    def build(gains, delta0):
        text = ",".join(f"{n}={v}" for n, v in gains.items())
        spec = cgp.build_gain_spec(system, [text], [], [], str(delta0), None)
        return cgp.build_vertices(spec, cgp.check_gain_names(spec)).exact
    return build


CASES = {
    # system: (gains, delta0, p, q, gain exponents, bound exponent)
    "twisting": ({"r1": F(2), "r2": F(3, 2)}, F(1, 4), (0, 1), 1, {"r1": 2, "r2": 2}, 2),
    "sta": ({"k1": F(3, 2), "k2": F(11, 10)}, F(1), (0, 1), 1, {"k1": 1, "k2": 2}, 2),
    "pidsmc": ({"lambda1": F(27, 10), "lambda2": F(1069, 200), "lambda3": F(11, 10)},
               F(11, 20), (0, 2, 4), 2, {"lambda1": 4, "lambda2": 3, "lambda3": 6}, 6),
}


@pytest.mark.parametrize("system", sorted(CASES))
def test_direction_is_derived_from_the_equations(system):
    gains, d0, p, q, ge, be = CASES[system]
    dirs = sc.derive_scaling_directions(_builder(system), gains, d0)
    assert len(dirs) == 1
    d = dirs[0]
    assert d.p == p and d.q == q
    assert dict(d.gain_exponents) == ge and d.bound_exponent == be
    assert sc.ScalingDirection.from_dict(d.as_dict()) == d


@pytest.mark.parametrize("system", sorted(CASES))
@pytest.mark.parametrize("c", [F(2, 3), F(5, 4)])
def test_scaled_system_is_the_transformed_original(system, c):
    gains, d0, *_ = CASES[system]
    build = _builder(system)
    d = sc.derive_scaling_directions(build, gains, d0)[0]
    g2, d2 = d.scaled_gains(gains, c), d.scaled_bound(d0, c)
    rec = sc.check_equivalence(build(gains, d0), build(g2, d2), d, c)
    assert rec["exact"] and rec["terms_compared"] > 0
    # a wrong bound is caught
    with pytest.raises(sc.ScalingError):
        sc.check_equivalence(build(gains, d0), build(g2, d2 * 2), d, c)
    # a wrong gain is caught
    name = sorted(g2)[0]
    g_bad = dict(g2)
    g_bad[name] = g2[name] + F(1, 1000)
    with pytest.raises(sc.ScalingError):
        sc.check_equivalence(build(gains, d0), build(g_bad, d2), d, c)


def test_pid_like_values_of_the_research_route():
    gains, d0, *_ = CASES["pidsmc"]
    d = sc.derive_scaling_directions(_builder("pidsmc"), gains, F(127, 128))[0]
    c = F(2, 3)
    assert d.scaled_gains(gains, c) == {"lambda1": F(8, 15), "lambda2": F(1069, 675),
                                        "lambda3": F(352, 3645)}
    assert d.scaled_bound(F(127, 128), c) == F(127, 128) * F(64, 729)


def test_nominal_system_has_no_bound_exponent():
    gains = CASES["sta"][0]
    d = sc.derive_scaling_directions(_builder("sta"), gains, F(0))[0]
    assert d.bound_exponent is None and d.p == (0, 1)
    assert d.scaled_bound(F(0), F(2, 3)) == 0


def test_function_map_is_exact_and_invertible():
    d = sc.ScalingDirection(p=(0, 2, 4), q=2, gain_exponents=(), bound_exponent=None)
    U = {"weights": [F(3), F(2), F(1)], "degree": F(8),
         "terms": [(F(1), (F(8, 3), F(0), F(0)), ("abs", "abs", "abs")),
                   (F(5, 7), (F(4, 3), F(3, 2), F(1)), ("abs", "abs", "signed")),
                   (F(3), (F(0), F(0), F(8)), ("abs", "abs", "abs"))]}
    c = F(2, 3)
    Ux = sc.map_function(U, d, c)
    assert Ux["terms"][0][0] == 1
    assert Ux["terms"][1][0] == F(5, 7) * c ** 7          # 2*(3/2) + 4*1
    assert Ux["terms"][2][0] == 3 * c ** 32
    back = sc.map_function(Ux, d, c, to_original=False)
    assert back["terms"] == U["terms"]


def test_rational_power():
    assert sc.rational_power(F(4, 9), F(3, 2)) == F(8, 27)
    assert sc.rational_power(F(2, 3), -2) == F(9, 4)
    with pytest.raises(sc.ScalingError):
        sc.rational_power(F(2, 3), F(1, 2))
    with pytest.raises(sc.ScalingError):
        sc.rational_power(F(-1), 2)


def test_balance_reproduces_the_hand_tuned_parameter():
    # diagonal coefficients of the directly designed degree-10 function of the PID-like loop
    d = sc.ScalingDirection(p=(0, 2, 4), q=2, gain_exponents=(), bound_exponent=None)
    c = sc.balance_parameter(d, {0: 1.0, 1: 2.75, 2: 9e-7}, 10, (3, 2, 1))
    assert 0.6 < c < 0.75
    assert sc.simple_rational(c) == F(2, 3)
    assert sc.simple_rational(1.02) == 1
    assert sc.balance_parameter(d, {0: 1.0}, 10, (3, 2, 1)) == 1.0


def test_non_affine_builder_is_refused():
    class T:
        def __init__(self, c, e, ty):
            self.coefficient, self.exponents, self.term_types = c, e, ty

    class G:
        def __init__(self, terms):
            self.terms = terms

    def build(gains, delta0):
        k = gains["k"]
        return [[G([T(-k * k, (F(1),), ("signed",))])]]

    with pytest.raises(sc.ScalingError):
        sc.derive_scaling_directions(build, {"k": F(2)}, F(0))


# ---------------------------------------------------------------------------
# The standard-library check of the same equivalence (verification/standalone)
# ---------------------------------------------------------------------------

def _stdlib_checker():
    d = str(ROOT / "verification" / "standalone")
    if d not in sys.path:
        sys.path.insert(0, d)
    import scaling_equivalence as se  # noqa: PLC0415
    return se


def _equivalence_record(system, c, delta0=None):
    gains, d0, *_ = CASES[system]
    d0 = d0 if delta0 is None else delta0
    d = sc.derive_scaling_directions(_builder(system), gains, d0)[0]
    n = len(d.p)
    weights = {"twisting": (2, 1), "sta": (2, 1), "pidsmc": (3, 2, 1)}[system]
    m = 8
    Uz = {"weights": [F(w) for w in weights], "degree": F(m),
          "terms": [(F(k + 1, 3), tuple(F(m, weights[j]) if j == k else F(0) for j in range(n)),
                     ("abs",) * n) for k in range(n)]}
    Ux = sc.map_function(Uz, d, c)
    as_json = lambda U: {"terms": [{"coefficient": str(co), "exponents": [str(e) for e in ex],  # noqa: E731
                                    "types": list(ty)} for co, ex, ty in U["terms"]]}
    eq = {"schema": "gf_scaling_equivalence/1", "system": system,
          "original": {"gains": {k: str(v) for k, v in gains.items()}, "delta0": str(d0)},
          "scaled": {"gains": {k: str(v) for k, v in d.scaled_gains(gains, c).items()},
                     "delta0": str(d.scaled_bound(d0, c))},
          "direction": d.as_dict(), "parameter_c": str(c),
          "function_original": as_json(Ux)}
    scaled_terms = {(ex, ty): co for co, ex, ty in Uz["terms"]}
    return eq, scaled_terms


@pytest.mark.parametrize("system", sorted(CASES))
def test_stdlib_checker_accepts_the_derived_equivalence(system):
    se = _stdlib_checker()
    eq, scaled_terms = _equivalence_record(system, F(2, 3))
    out = se.check_equivalence(eq, scaled_terms)
    assert out["field_terms_compared"] > 0 and out["function_terms_compared"] == len(scaled_terms)


def test_stdlib_checker_nominal_case():
    se = _stdlib_checker()
    eq, scaled_terms = _equivalence_record("sta", F(3, 4), delta0=F(0))
    assert se.check_equivalence(eq, scaled_terms)["endpoints"] == 1


@pytest.mark.parametrize("tamper", ["gain", "bound", "p", "q", "function", "c"])
def test_stdlib_checker_rejects_tampering(tamper):
    se = _stdlib_checker()
    eq, scaled_terms = _equivalence_record("pidsmc", F(2, 3))
    if tamper == "gain":
        eq["scaled"]["gains"]["lambda2"] = "1069/676"
    elif tamper == "bound":
        eq["original"]["delta0"] = "1"
    elif tamper == "p":
        eq["direction"]["state_exponents_p"] = [0, 2, 5]
    elif tamper == "q":
        eq["direction"]["time_exponent_q"] = 3
    elif tamper == "function":
        eq["function_original"]["terms"][1]["coefficient"] = "1"
    elif tamper == "c":
        eq["parameter_c"] = "3/4"
    with pytest.raises(se.EquivalenceError):
        se.check_equivalence(eq, scaled_terms)


def test_stdlib_checker_imports_only_the_standard_library():
    import ast  # noqa: PLC0415
    src = (ROOT / "verification" / "standalone" / "scaling_equivalence.py").read_text("utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names <= {"json", "os", "sys", "fractions", "verify_certificate"}, names
