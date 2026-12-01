"""Regression tests for the adversarial review of the convexity verifiers (2026-11-18).

Each test rebuilds an input that the verifiers accepted before the fix, or pins a check that the
review found missing. No solver is needed. The review's scripts and logs are kept in
``research/convex_gf/integration/review/``.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STANDALONE = ROOT / "verification" / "standalone"
DATA = ROOT / "tests" / "data" / "convex_certificate"
STEM = "twisting_tb_m5_delta1_4"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_soundness_{name}", STANDALONE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vcx = _load("verify_convexity")
vcc = _load("verify_convex_certificate")


def _concave_record(sign):
    """U = 2^60 sgn(x)|x|^2 - (2^60 + 1) sgn(x)|x|^2 = -x|x|, with NO Gram block.

    In exact arithmetic T_s has the coefficient -2 on x > 0 and the identity fails. With a float
    sign the two products round to the same float64 and cancel, so an empty Gram "matched"."""
    return {"schema": "cvx_cert/1",
            "U": {"weights": ["1"], "degree": "2",
                  "terms": [{"coefficient": str(2 ** 60), "exponents": ["2"], "types": ["signed"]},
                            {"coefficient": str(-(2 ** 60 + 1)), "exponents": ["2"],
                             "types": ["signed"]}]},
            "mu": [2],
            "orthants": [{"s": [sign], "multiplier_k": 0, "blocks": []},
                         {"s": [-sign], "multiplier_k": 0, "blocks": []}]}


def test_float_orthant_signs_are_refused():
    with pytest.raises(vcx.Fail, match="bad sign vector"):
        vcx.verify(_concave_record(1.0))


def test_the_same_record_with_integer_signs_fails_the_identity():
    with pytest.raises(vcx.Fail, match="identity check"):
        vcx.verify(_concave_record(1))


@pytest.mark.parametrize("bad", [True, 1.0, "1", 2, 0, None])
def test_only_integer_plus_minus_one_is_a_sign(bad):
    rec = _concave_record(1)
    rec["orthants"][0]["s"] = [bad]
    with pytest.raises(vcx.Fail, match="bad sign vector"):
        vcx.verify(rec)


def test_cli_reports_any_crash_as_a_failure(tmp_path):
    rec = _concave_record(1)
    rec["orthants"] = [["not", "an", "object"]]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", str(STANDALONE / "verify_convexity.py"), str(path)],
                       capture_output=True, text=True)
    assert p.returncode == 1 and p.stdout.startswith("FAILED")


def test_decrease_verifier_must_have_proved_the_bound_bytes(tmp_path):
    # The wrapper hashes the record, then a subprocess reads the file again. The subprocess'
    # own summary names the sha256 of what it proved; a different one is refused.
    d = tmp_path / "cert"
    d.mkdir()
    for name in (f"{STEM}.record.json.gz", f"{STEM}.grams.json.gz"):
        shutil.copyfile(DATA / name, d / name)
    with pytest.raises(vcc.Fail) as exc:
        vcc.run_decrease_verifier(str(d / f"{STEM}.record.json.gz"), "0" * 64)
    assert exc.value.check == "decrease" and "not the record bound" in str(exc.value)


def test_scaling_checker_alone_needs_the_scaled_function(tmp_path):
    eq = {"schema": "gf_scaling_equivalence/1", "system": "twisting",
          "original": {"gains": {"r1": "1/2", "r2": "3/8"}, "delta0": "1/16"},
          "scaled": {"gains": {"r1": "2", "r2": "3/2"}, "delta0": "1/4"},
          "direction": {"state_exponents_p": [0, 1], "time_exponent_q": 1,
                        "gain_exponents": {"r1": 2, "r2": 2}, "bound_exponent": 2},
          "parameter_c": "2",
          "function_original": {"terms": [{"coefficient": "-1", "exponents": ["1/2", "0"],
                                           "types": ["abs", "abs"]}]}}
    path = tmp_path / "eq.json"
    path.write_text(json.dumps(eq), encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", str(STANDALONE / "scaling_equivalence.py"),
                        str(path), "--json"], capture_output=True, text=True)
    assert p.returncode == 1
    assert json.loads(p.stdout.strip().splitlines()[-1])["verdict"] == "FAILED"
    # malformed input: still a FAILED JSON, never a traceback without a verdict
    path.write_text("{not json", encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", str(STANDALONE / "scaling_equivalence.py"),
                        str(path), "--json"], capture_output=True, text=True)
    assert p.returncode == 1
    assert json.loads(p.stdout.strip().splitlines()[-1])["verdict"] == "FAILED"
