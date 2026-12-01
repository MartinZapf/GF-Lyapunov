"""The companion record of a convex certificate and its standalone verifier (WP3).

Solver-free. The fixture ``tests/data/convex_certificate/`` is one certificate made by
``certify_gain_point.py --convex`` (twisting r1=2, r2=3/2, delta0=1/4, degree 5): the decrease
record and its Grams, the companion, plus ``other_function.cvx.record.json``, a valid
convexity record of a DIFFERENT function (first coefficient doubled). Every tampering must be
caught by ``verification/standalone/verify_convex_certificate.py`` with the right check named.
"""
from __future__ import annotations

import ast
import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from gf_framework.convexity import record as cr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "convex_certificate"
STEM = "twisting_tb_m5_delta1_4"
WRAPPER = ROOT / "verification" / "standalone" / "verify_convex_certificate.py"
RECORD_PY = ROOT / "src" / "gf_framework" / "convexity" / "record.py"


def _load_wrapper():
    spec = importlib.util.spec_from_file_location("verify_convex_certificate_t", WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vcc = _load_wrapper()


def _imports(path: Path) -> set:
    mods = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


@pytest.fixture
def cert(tmp_path):
    """A writable copy of the fixture certificate directory."""
    d = tmp_path / "cert"
    d.mkdir()
    for name in (f"{STEM}.record.json.gz", f"{STEM}.grams.json.gz",
                 f"{STEM}{cr.COMPANION_SUFFIX}"):
        shutil.copyfile(DATA / name, d / name)
    return d


def _companion(d: Path) -> dict:
    return json.loads((d / f"{STEM}{cr.COMPANION_SUFFIX}").read_text(encoding="utf-8"))


def _write_companion(d: Path, comp: dict) -> None:
    (d / f"{STEM}{cr.COMPANION_SUFFIX}").write_text(json.dumps(comp, indent=1), encoding="utf-8")


def _verify(target) -> tuple:
    """(code, line, failed_check) of the wrapper, in process."""
    try:
        line, _ = vcc.verify(str(target))
        return 0, line, None
    except vcc.Fail as exc:
        return 1, str(exc), exc.check


# ---------------------------------------------------------------------------
# record.py
# ---------------------------------------------------------------------------

def test_record_module_imports_no_solver():
    assert _imports(RECORD_PY) <= set(sys.stdlib_module_names) | {"gf_framework"}


def test_wrapper_verifier_is_stdlib_only():
    mods = _imports(WRAPPER)
    assert mods <= set(sys.stdlib_module_names), mods


@pytest.mark.parametrize("raw, value", [
    (3, Fraction(3)), (0.1, Fraction(0.1)), ("0x1.8p+0", Fraction(3, 2)),
    ("-0x1.0p-2", Fraction(-1, 4)), ("3/7", Fraction(3, 7)), ("1.25", Fraction(5, 4)),
])
def test_parse_coefficient_is_exact(raw, value):
    assert cr.parse_coefficient(raw) == value


@pytest.mark.parametrize("raw", [True, "nan", "inf", float("nan"), None, [1]])
def test_parse_coefficient_refuses(raw):
    with pytest.raises((ValueError, TypeError)):
        cr.parse_coefficient(raw)


def test_function_from_decrease_record_matches_the_companion():
    _, _, rec = cr.read_record(DATA / f"{STEM}.record.json.gz")
    U = cr.function_from_decrease_record(rec)
    comp = json.loads((DATA / f"{STEM}{cr.COMPANION_SUFFIX}").read_text(encoding="utf-8"))
    assert cr.U_to_json(U) == comp["function"]
    assert cr.function_sha256(U) == comp["function_sha256"]
    assert cr.functions_equal(U, comp["convexity_record"]["U"])
    # every coefficient is the exact value of the record's hex float
    raw = {(tuple(Fraction(e) for e in t["exponents"]), tuple(t["term_types"])):
           Fraction(float.fromhex(t["coefficient"])) for t in rec["V"]["terms"]}
    assert {(a, ty): c for (c, a, ty) in U["terms"]} == {k: v for k, v in raw.items() if v}


def test_canonical_function_sums_equal_monomials_and_drops_zeros():
    U = {"weights": [Fraction(2), Fraction(1)], "degree": Fraction(4), "terms": [
        (Fraction(1), (Fraction(2), Fraction(0)), ("abs", "abs")),
        (Fraction(1, 2), (Fraction(0), Fraction(4)), ("abs", "abs")),
        (Fraction(1, 2), (Fraction(0), Fraction(4)), ("abs", "abs")),
        (Fraction(0), (Fraction(1), Fraction(2)), ("signed", "signed")),
    ]}
    same = {"weights": ["2", "1"], "degree": "4", "terms": [
        {"coefficient": "1", "exponents": ["0", "4"], "types": ["abs", "abs"]},
        {"coefficient": "0x1.0p+0", "exponents": ["4/2", "0"], "types": ["abs", "abs"]},
    ]}
    assert cr.functions_equal(U, same)
    assert len(cr.canonical_function(U)["terms"]) == 2
    other = json.loads(json.dumps(same))
    other["terms"][0]["coefficient"] = "1001/1000"
    assert not cr.functions_equal(U, other)


def test_binding_and_names():
    _, _, rec = cr.read_record(DATA / f"{STEM}.record.json.gz")
    b = cr.binding_from_decrease_record(rec)
    assert b["system"] == "twisting"
    assert b["rational_gains"] == {"r1": "2", "r2": "3/2"}
    assert b["delta0_exact"] == "1/4" and b["nominal"] is False
    assert cr.record_stem(f"x/{STEM}.record.json.gz") == STEM
    assert cr.companion_path_for(Path("d") / f"{STEM}.record.json.gz").name == \
        f"{STEM}.convex.record.json"
    with pytest.raises(ValueError):
        cr.record_stem("foo.json")


def test_build_companion_reproduces_the_fixture(tmp_path):
    comp = json.loads((DATA / f"{STEM}{cr.COMPANION_SUFFIX}").read_text(encoding="utf-8"))
    new = cr.build_companion(DATA / f"{STEM}.record.json.gz", comp["convexity_record"],
                             prover_settings={"max_k": 2, "solver": "MOSEK", "diagnosis": True})
    for key in ("schema", "claim", "decrease_record", "binding", "function", "function_sha256",
                "convexity_record"):
        assert new[key] == comp[key], key
    path = cr.write_companion(new, directory=tmp_path)
    assert path.name == f"{STEM}.convex.record.json"
    assert list(json.loads(path.read_text(encoding="utf-8"))) == list(new)


def test_build_companion_refuses_a_refused_or_foreign_convexity_record():
    comp = json.loads((DATA / f"{STEM}{cr.COMPANION_SUFFIX}").read_text(encoding="utf-8"))
    refused = dict(comp["convexity_record"], status="NOT CERTIFIED")
    with pytest.raises(ValueError, match="no companion"):
        cr.build_companion(DATA / f"{STEM}.record.json.gz", refused)
    other = json.loads((DATA / "other_function.cvx.record.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="different function"):
        cr.build_companion(DATA / f"{STEM}.record.json.gz", other)


# ---------------------------------------------------------------------------
# The standalone wrapper verifier: positive case, then one test per tampering
# ---------------------------------------------------------------------------

def test_wrapper_verifies_the_fixture_with_an_isolated_interpreter(cert, tmp_path):
    """The three verifier files alone in one directory, run with ``-I``."""
    vdir = tmp_path / "verifiers"
    vdir.mkdir()
    for name in ("verify_convex_certificate.py", "verify_certificate.py", "verify_convexity.py"):
        shutil.copyfile(WRAPPER.parent / name, vdir / name)
    proc = subprocess.run([sys.executable, "-I", str(vdir / "verify_convex_certificate.py"),
                           str(cert)], capture_output=True, text=True, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = proc.stdout.strip()
    assert line.startswith("CONVEX CERTIFICATE VERIFIED twisting r1=2,r2=3/2 delta0=1/4 "
                           "degree=5 terms=10"), line
    proc = subprocess.run([sys.executable, "-I", str(vdir / "verify_convex_certificate.py"),
                           str(cert / f"{STEM}.convex.record.json"), "--json"],
                          capture_output=True, text=True)
    doc = json.loads(proc.stdout)
    assert doc["verdict"] == "VERIFIED" and doc["failed_check"] is None
    assert set(doc["checks"]) == {"hash", "convexity", "binding", "decrease"}


def test_tampered_coefficient_in_the_companion_fails(cert):
    comp = _companion(cert)
    t = comp["function"]["terms"][3]
    t["coefficient"] = str(Fraction(t["coefficient"]) * Fraction(1000001, 1000000))
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "binding"
    assert "companion function != decrease record function" in msg and "coefficient of" in msg


def test_convexity_record_of_another_function_fails(cert):
    comp = _companion(cert)
    comp["convexity_record"] = json.loads(
        (DATA / "other_function.cvx.record.json").read_text(encoding="utf-8"))
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "binding"
    assert "convexity record function != decrease record function" in msg


@pytest.mark.parametrize("field, value, word", [
    ("rational_gains", {"r1": "2", "r2": "8/5"}, "rational_gains"),
    ("delta0_exact", "1/3", "delta0_exact"),
    ("system", "sta", "system"),
])
def test_changed_stated_binding_fails(cert, field, value, word):
    comp = _companion(cert)
    comp["binding"][field] = value
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "binding" and word in msg


def test_corrupted_hash_fails(cert):
    comp = _companion(cert)
    comp["decrease_record"]["sha256"] = "0" * 64
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "hash" and "sha256" in msg


def test_replaced_decrease_record_fails(cert):
    """Same JSON content, different bytes: the stored-bytes hash catches it."""
    p = cert / f"{STEM}.record.json.gz"
    p.write_bytes(gzip.compress(gzip.decompress(p.read_bytes()), mtime=12345))
    code, msg, check = _verify(cert)
    assert code == 1 and check == "hash" and "sha256 of" in msg


def test_missing_decrease_record_and_path_names_fail(cert):
    comp = _companion(cert)
    comp["decrease_record"]["file"] = "../" + comp["decrease_record"]["file"]
    _write_companion(cert, comp)
    assert _verify(cert)[2] == "hash"
    (cert / f"{STEM}.record.json.gz").unlink()
    comp["decrease_record"]["file"] = f"{STEM}.record.json.gz"
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert check == "hash" and "not found" in msg


def test_tampered_convexity_gram_fails(cert):
    comp = _companion(cert)
    block = comp["convexity_record"]["orthants"][0]["blocks"][0]
    q = Fraction(block["gram"][0][0])
    block["gram"][0][0] = str(q + 1)   # still PSD; the Gram identity breaks
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "convexity", msg


def test_tampered_decrease_record_with_fixed_hashes_fails_in_the_decrease_check(cert):
    """A decrease record edited outside the bound fields (its margin) and the companion
    re-hashed: the binding still holds, the decrease verifier must refuse it."""
    p = cert / f"{STEM}.record.json.gz"
    rec = json.loads(gzip.decompress(p.read_bytes()))
    rec["epsilon_exact"] = "1/100"
    rec["epsilon"] = 0.01
    content = json.dumps(rec).encode("utf-8")
    p.write_bytes(gzip.compress(content, mtime=0))
    comp = _companion(cert)
    import hashlib
    comp["decrease_record"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    comp["decrease_record"]["content_sha256"] = hashlib.sha256(content).hexdigest()
    _write_companion(cert, comp)
    code, msg, check = _verify(cert)
    assert code == 1 and check == "decrease", msg
    # the decrease verifier's own verdict refuses it, not the sha comparison after it
    assert msg.startswith("[decrease] verify_certificate.py exit 1, verdict "), msg
    assert "proved a record with sha256" not in msg


def test_directory_needs_exactly_one_companion(cert):
    shutil.copyfile(cert / f"{STEM}.convex.record.json", cert / "copy.convex.record.json")
    code, msg, check = _verify(cert)
    assert check == "input" and "exactly one" in msg


def test_main_exit_codes_and_line(cert, capsys):
    assert vcc.main([str(cert / f"{STEM}.convex.record.json")]) == 0
    assert capsys.readouterr().out.startswith("CONVEX CERTIFICATE VERIFIED")
    comp = _companion(cert)
    comp["binding"]["delta0_exact"] = "1/2"
    _write_companion(cert, comp)
    assert vcc.main([str(cert)]) == 1
    assert capsys.readouterr().out.startswith("CONVEX CERTIFICATE FAILED [binding]")
