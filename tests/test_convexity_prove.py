"""Exact convexity prover (gf_framework.convexity.prove) and its standard-library verifier
(verification/standalone/verify_convexity.py).

Ported from the research prototype's ``research/convex_gf/cvx_cert/tests/test_cvx_cert.py``
(16 tests). Tests that run the prover's SDP search are marked ``mosek`` and skip without MOSEK;
the verifier-only and parser tests run everywhere.
"""
import ast
import copy
import importlib.util
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from gf_framework.convexity import prove as pc

GF_ROOT = Path(__file__).resolve().parents[1]
VERIFIER = GF_ROOT / "verification" / "standalone" / "verify_convexity.py"
EX = Path(__file__).resolve().parent / "data" / "convexity"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_convexity_standalone", VERIFIER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vc = _load_verifier()


def _mosek_available() -> bool:
    """MOSEK importable AND a licence can be checked out (an installed MOSEK without a licence
    must skip these tests, not error), plus cvxpy for the prover."""
    try:
        import cvxpy  # noqa: F401
        import mosek
    except Exception:  # noqa: BLE001
        return False
    import os
    if not os.environ.get("MOSEKLM_LICENSE_FILE") and (GF_ROOT / "mosek.lic").exists():
        os.environ["MOSEKLM_LICENSE_FILE"] = str(GF_ROOT / "mosek.lic")
    try:
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pton)
        return True
    except Exception:  # noqa: BLE001
        return False


needs_mosek = [pytest.mark.mosek,
               pytest.mark.skipif(not _mosek_available(), reason="the prover's SDP needs MOSEK")]


def _mark(f):
    for m in needs_mosek:
        f = m(f)
    return f


def load(name):
    with open(EX / name, encoding="utf-8") as fh:
        return pc.parse_U(json.load(fh))


def prove_file(name, **kw):
    U, notes = load(name)
    return pc.prove(U, notes, **kw)


def verify_ok(rec):
    vc.verify(json.loads(json.dumps(rec)))  # raises vc.Fail on failure


def verify_fails(rec, fragment):
    with pytest.raises(vc.Fail) as ei:
        vc.verify(json.loads(json.dumps(rec)))
    assert fragment in str(ei.value), str(ei.value)


@pytest.fixture(scope="module")
def rec_a():
    return prove_file("a_diag_convex.json")


@pytest.fixture(scope="module")
def rec_c():
    return prove_file("c_three_state.json")


ODD_U = {"weights": ["2", "1"], "degree": "5", "terms": [
    {"coefficient": "1", "exponents": ["5/2", "0"], "types": ["abs", "abs"]},
    {"coefficient": "1", "exponents": ["0", "5"], "types": ["abs", "abs"]},
    {"coefficient": "1/2", "exponents": ["0", "5"], "types": ["abs", "signed"]}]}


@pytest.fixture(scope="module")
def rec_odd():
    U, notes = pc.parse_U(ODD_U)
    return pc.prove(U, notes)


# (a) convex diagonal form
@_mark
def test_a_certified_and_verified(rec_a):
    assert rec_a["status"] == "CERTIFIED"
    verify_ok(rec_a)


# (b) not convex: refused, diagnosis negative, exact witness
@_mark
def test_b_refused_with_diagnosis():
    rec = prove_file("b_nonconvex.json")
    assert rec["status"] == "NOT CERTIFIED"
    m = rec["sampled_diagnosis"]["minimum"]
    assert m["min_normalized_eig"] < 0
    assert m["exact_witness"]["found"] is True
    with pytest.raises(vc.Fail):
        vc.verify(json.loads(json.dumps(rec)))


# (c) three-state convex with genuine cross terms
@_mark
def test_c_certified_and_verified(rec_c):
    assert rec_c["status"] == "CERTIFIED"
    verify_ok(rec_c)
    assert len([t for t in rec_c["U"]["terms"] if sum(e != "0" for e in t["exponents"]) > 1]) == 3


@_mark
def test_odd_U_needs_two_orthant_groups(rec_odd):
    assert rec_odd["status"] == "CERTIFIED" and not rec_odd["even"]
    assert len(rec_odd["orthants"]) == 2
    verify_ok(rec_odd)


# (d) tampering
@_mark
def test_tamper_gram_entry(rec_c):
    r = copy.deepcopy(rec_c)
    g = r["orthants"][0]["blocks"][0]["gram"]
    g[0][0] = str(Fraction(g[0][0]) + Fraction(1, 1000))
    verify_fails(r, "identity check")


@_mark
def test_tamper_offdiagonal_symmetric(rec_c):
    r = copy.deepcopy(rec_c)
    g = r["orthants"][0]["blocks"][0]["gram"]
    x = str(Fraction(g[0][1]) + Fraction(1, 7))
    g[0][1] = g[1][0] = x
    verify_fails(r, "identity check")


@_mark
def test_tamper_gram_not_psd_but_identity_kept(rec_a):
    # move weight between two Gram entries producing the same monomial is impossible in 1x1
    # blocks; instead make a negative diagonal in a fake block that adds a zero polynomial
    r = copy.deepcopy(rec_a)
    r["orthants"][0]["blocks"].append({"basis": [[0, [5, 0]], [0, [5, 1]]],
                                       "gram": [["-1", "0"], ["0", "0"]]})
    verify_fails(r, "PSD check")


@_mark
def test_tamper_U_coefficient(rec_c):
    r = copy.deepcopy(rec_c)
    r["U"]["terms"][3]["coefficient"] = "21/10"
    verify_fails(r, "identity check")


@_mark
def test_tamper_drop_orthant(rec_odd):
    r = copy.deepcopy(rec_odd)
    del r["orthants"][1]
    verify_fails(r, "coverage check")


@_mark
def test_tamper_false_evenness(rec_odd):
    # claim only s=(1,1) and (1,-1)... drop the group containing (1,-1): evenness must not save it
    r = copy.deepcopy(rec_odd)
    r["orthants"] = [o for o in r["orthants"] if o["s"][1] == 1]
    verify_fails(r, "coverage check")


@_mark
def test_tamper_mu(rec_a):
    r = copy.deepcopy(rec_a)
    r["mu"] = [3, 2]
    verify_fails(r, "mu check")


# (e) non-C^1 input refused by prover and by verifier
@_mark
def test_e_non_c1_refused(rec_a):
    U, _ = load("e_not_c1.json")
    with pytest.raises(ValueError, match="not C\\^1"):
        pc.check_U(U)
    r = copy.deepcopy(rec_a)
    r["U"]["terms"].append({"coefficient": "0", "exponents": ["2", "1"], "types": ["abs", "abs"]})
    verify_fails(r, "C1 check")


@_mark
def test_cli_exit_codes(tmp_path, rec_a):
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(rec_a))
    ok = subprocess.run([sys.executable, str(VERIFIER), str(p)],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.startswith("VERIFIED")
    bad = copy.deepcopy(rec_a)
    bad["U"]["terms"][0]["coefficient"] = "2"
    p.write_text(json.dumps(bad))
    ko = subprocess.run([sys.executable, str(VERIFIER), str(p)],
                        capture_output=True, text=True)
    assert ko.returncode == 1 and ko.stdout.startswith("FAILED")


@_mark
def test_multiplier_k1_path_verifies(rec_c):
    U, _ = load("c_three_state.json")
    mu, _ = pc.choose_mu(U)
    info, cert = pc.certify_orthant(U, (1, 1, 1), mu, 1)
    assert cert is not None, info
    r = copy.deepcopy(rec_c)
    r["orthants"] = [cert]
    verify_ok(r)
    r["orthants"][0]["multiplier_k"] = 0  # claim the wrong multiplier
    verify_fails(r, "identity check")


def test_record_V_format_and_float_coefficients():
    obj = {"V": {"degree_m": 5, "weights_r": [2, 1], "terms": [
        {"coefficient": 1.0, "exponents": ["5/2", "0"], "term_types": ["abs", "abs"]},
        {"coefficient": 0.1, "exponents": ["0", "5"], "term_types": ["abs", "abs"]}]}}
    U, notes = pc.parse_U(obj)
    assert U["terms"][1][0] == Fraction(0.1)
    assert any("float" in n for n in notes)


def test_verifier_is_stdlib_only():
    src = VERIFIER.read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    assert mods <= set(sys.stdlib_module_names), mods


def test_cli_refuses_non_c1_input(tmp_path):
    """The module CLI keeps the prototype's exit code 2 for refused input (no solver runs)."""
    rc = pc.main([str(EX / "e_not_c1.json"), "-o", str(tmp_path / "x.json")])
    assert rc == 2
    assert not (tmp_path / "x.json").exists()
