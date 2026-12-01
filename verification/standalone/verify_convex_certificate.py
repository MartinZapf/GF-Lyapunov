"""Verify a convex certificate (decrease proof + convexity proof of ONE function). Stdlib only.

usage:  python verify_convex_certificate.py COMPANION.convex.record.json [--json]
        python verify_convex_certificate.py DIRECTORY [--json]   (exactly one companion in it)

A convex certificate is a companion record (schema ``gf_convex_certificate/1``) next to the
decrease record it names. This command needs only the three verifier files in one directory:
this file, ``verify_certificate.py`` and ``verify_convexity.py``; no package is imported.

Checks (the first failing one is reported):
  hash         the decrease record named by the companion exists in the companion's directory,
               and its sha256 (bytes as stored) and content sha256 (decompressed) match;
  convexity    ``verify_convexity.verify`` accepts the embedded cvx_cert/1 record;
  binding      the function of the decrease record (its V, coefficients read exactly), the
               function of the convexity record and the function stated in the companion are
               the same rational function (equal monomials summed, zero terms dropped);
               system, gains, brackets, box, disturbance bound, nominal flag and channel stated
               in the companion equal those of the decrease record;
  decrease     ``verify_certificate.py`` run on the decrease record (as the package's stage P
               runs it: a subprocess with ``--json``) exits 0 with verdict VERIFIED.
The cheap checks run first; the decrease verifier is the slow one.

Exit 0 and one line ``CONVEX CERTIFICATE VERIFIED ...`` only if all hold; otherwise exit 1 and
``CONVEX CERTIFICATE FAILED [<check>]: ...``. With ``--json`` stdout is one JSON object
(``verdict``, ``line``, ``failed_check``, ``checks``) instead of the line.
"""
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from fractions import Fraction

SCHEMA = "gf_convex_certificate/1"
SUFFIX = ".convex.record.json"
HERE = os.path.dirname(os.path.abspath(__file__))


class Fail(Exception):
    def __init__(self, check, message):
        super().__init__(f"[{check}] {message}")
        self.check = check
        self.message = message


# ---------------------------------------------------------------------------
# Exact numbers and functions (same rules as gf_framework.convexity.record)
# ---------------------------------------------------------------------------

def coef(raw, what):
    """JSON int, JSON number (exact float64), hex float string or rational string."""
    if isinstance(raw, bool):
        raise ValueError(f"{what}: boolean")
    if isinstance(raw, int):
        return Fraction(raw)
    if isinstance(raw, float):
        if raw != raw or raw in (float("inf"), float("-inf")):
            raise ValueError(f"{what}: non-finite")
        return Fraction(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.lower().lstrip("+-").startswith("0x"):
            val = float.fromhex(text)
            if val != val or val in (float("inf"), float("-inf")):
                raise ValueError(f"{what}: non-finite")
            return Fraction(val)
        if "inf" in text.lower() or "nan" in text.lower():
            raise ValueError(f"{what}: non-finite")
        return Fraction(text)
    raise ValueError(f"{what}: unsupported value {raw!r}")


def rat(raw, what):
    """An exact rational from an int or a rational string (no floats)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise ValueError(f"{what}: expected an int or a rational string, got {raw!r}")
    return Fraction(raw.strip()) if isinstance(raw, str) else Fraction(raw)


def qs(x):
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def canon(weights, degree, terms, what):
    """(weights, degree, {(exponents, types): c}) with equal monomials summed, zeros dropped."""
    w = tuple(rat(x, f"{what} weight") for x in weights)
    acc = {}
    for k, (c, a, ty) in enumerate(terms):
        a = tuple(rat(e, f"{what} term {k} exponent") for e in a)
        ty = tuple(str(t) for t in ty)
        if len(a) != len(w) or len(ty) != len(w):
            raise ValueError(f"{what} term {k}: wrong length")
        cc = coef(c, f"{what} term {k} coefficient")
        acc[(a, ty)] = acc.get((a, ty), Fraction(0)) + cc
    return w, rat(degree, f"{what} degree"), {k: v for k, v in acc.items() if v != 0}


def fn_from_record_V(V):
    return canon(V["weights_r"], V["degree_m"],
                 [(t["coefficient"], t["exponents"], t["term_types"]) for t in V["terms"]],
                 "decrease record V")


def fn_from_U(U, what):
    return canon(U["weights"], U["degree"],
                 [(t["coefficient"], t["exponents"], t.get("types", t.get("term_types")))
                  for t in U["terms"]], what)


def describe_difference(f1, f2, n1, n2):
    if f1[0] != f2[0]:
        return f"weights differ: {n1} {[qs(x) for x in f1[0]]} vs {n2} {[qs(x) for x in f2[0]]}"
    if f1[1] != f2[1]:
        return f"degree differs: {n1} {qs(f1[1])} vs {n2} {qs(f2[1])}"
    for key in sorted(set(f1[2]) | set(f2[2])):
        a, b = f1[2].get(key, Fraction(0)), f2[2].get(key, Fraction(0))
        if a != b:
            mono = "*".join(f"{t}|x{i + 1}|^{qs(e)}" for i, (e, t) in enumerate(zip(*key)))
            return f"coefficient of {mono}: {n1} {qs(a)} vs {n2} {qs(b)}"
    return "functions differ"


# ---------------------------------------------------------------------------
# Binding of system, gains and bound
# ---------------------------------------------------------------------------

def binding_of(rec):
    def rmap(obj, what):
        return {str(k): qs(rat(v, f"{what} {k}")) for k, v in sorted((obj or {}).items())}
    br = {}
    for name, b in sorted((rec.get("brackets") or {}).items()):
        br[str(name)] = {"lo": qs(rat(b["lo"], f"bracket {name} lo")),
                         "hi": qs(rat(b["hi"], f"bracket {name} hi")),
                         "power_k": int(b["power_k"]),
                         "power_target": qs(rat(b["power_target"], f"bracket {name} q"))}
    box = rec.get("box")
    box = None if not box else {str(n): {"lo": qs(rat(v["lo"], f"box {n} lo")),
                                         "hi": qs(rat(v["hi"], f"box {n} hi"))}
                                for n, v in sorted(box.items())}
    return {"system": str(rec["system"]),
            "rational_gains": rmap(rec.get("rational_gains"), "gain"),
            "brackets": br, "box": box,
            "delta0_exact": qs(rat(rec["delta0_exact"], "delta0_exact")),
            "nominal": bool(rec.get("nominal", False)),
            "channel": rec.get("channel")}


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def locate(target):
    if os.path.isdir(target):
        found = sorted(f for f in os.listdir(target) if f.endswith(SUFFIX))
        if len(found) != 1:
            raise Fail("input", f"{target}: expected exactly one *{SUFFIX}, found {len(found)}")
        return os.path.join(target, found[0])
    if not os.path.isfile(target):
        raise Fail("input", f"{target}: no such file or directory")
    return target


def load_sibling(name):
    path = os.path.join(HERE, name)
    if not os.path.isfile(path):
        raise Fail("input", f"{name} must sit next to this verifier ({HERE})")
    spec = importlib.util.spec_from_file_location(f"_vcc_{name[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_decrease_verifier(rec_path, expect_sha256):
    """verify_certificate.py as stage P runs it: subprocess, --json, verdict from the JSON.

    ``expect_sha256`` is the sha256 of the record bytes that were hashed and bound by the
    caller. The subprocess reads the file again; its own summary states the sha256 of what it
    proved, and the two must agree, so that a file exchanged between the two reads cannot be
    verified in place of the bound one (adversarial review 2026-11-18)."""
    vc = os.path.join(HERE, "verify_certificate.py")
    if not os.path.isfile(vc):
        raise Fail("input", f"verify_certificate.py must sit next to this verifier ({HERE})")
    fd, js = tempfile.mkstemp(suffix=".verification.json")
    os.close(fd)
    os.unlink(js)
    flags = ["-I"] if sys.flags.isolated else []
    cmd = [sys.executable, *flags, "-X", "utf8", vc, rec_path, "--json", js]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=os.path.dirname(rec_path), env=env)
        doc = None
        if os.path.exists(js):
            with open(js, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
    finally:
        if os.path.exists(js):
            os.unlink(js)
    verdict = (doc or {}).get("verdict")
    if proc.returncode != 0 or verdict != "VERIFIED":
        tail = ((proc.stderr or "").strip().splitlines()[-1:]
                or (proc.stdout or "").strip().splitlines()[-1:] or [""])
        raise Fail("decrease", f"verify_certificate.py exit {proc.returncode}, verdict "
                               f"{verdict!r}: {tail[0][:300]}")
    proved = (((doc or {}).get("proof_inputs") or {}).get("record") or {}).get("sha256")
    if proved != expect_sha256:
        raise Fail("decrease", f"verify_certificate.py proved a record with sha256 {proved!r}, "
                               f"not the record bound by the companion ({expect_sha256!r})")
    return doc


def verify(target):
    checks = {}
    path = locate(target)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            comp = json.load(fh)
    except (OSError, ValueError) as exc:
        raise Fail("input", f"{path}: not a JSON file ({exc})")
    if not isinstance(comp, dict) or comp.get("schema") != SCHEMA:
        raise Fail("input", f"{path}: schema {comp.get('schema') if isinstance(comp, dict) else None!r}, "
                            f"expected {SCHEMA!r}")
    try:
        dref = comp["decrease_record"]
        name = dref["file"]
        stated_fn = comp["function"]
        stated_binding = comp["binding"]
        cvx = comp["convexity_record"]
    except (KeyError, TypeError) as exc:
        raise Fail("input", f"companion is missing {exc}")

    # hash
    if not isinstance(name, str) or os.path.basename(name) != name or name in ("", ".", ".."):
        raise Fail("hash", f"decrease record name {name!r} is not a plain file name")
    rec_path = os.path.join(os.path.dirname(os.path.abspath(path)), name)
    if not os.path.isfile(rec_path):
        raise Fail("hash", f"decrease record {name} not found next to the companion")
    with open(rec_path, "rb") as fh:
        raw = fh.read()
    content = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    if hashlib.sha256(raw).hexdigest() != dref.get("sha256"):
        raise Fail("hash", f"sha256 of {name} does not match the companion")
    if hashlib.sha256(content).hexdigest() != dref.get("content_sha256"):
        raise Fail("hash", f"content sha256 of {name} does not match the companion")
    rec = json.loads(content.decode("utf-8"))
    checks["hash"] = "sha256 and content sha256 of the decrease record match"

    # convexity
    vcx = load_sibling("verify_convexity.py")
    if not isinstance(cvx, dict) or cvx.get("schema") != "cvx_cert/1":
        raise Fail("convexity", "embedded convexity record is not of schema cvx_cert/1")
    try:
        how = vcx.verify(cvx)
    except vcx.Fail as exc:
        raise Fail("convexity", f"verify_convexity: {exc}")
    except (KeyError, TypeError, ValueError) as exc:
        raise Fail("convexity", f"verify_convexity: malformed record ({type(exc).__name__}: {exc})")
    checks["convexity"] = f"verify_convexity VERIFIED ({len(how)} orthants covered)"

    # binding
    try:
        f_rec = fn_from_record_V(rec["V"])
        f_cvx = fn_from_U(cvx["U"], "convexity record U")
        f_comp = fn_from_U(stated_fn, "companion function")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise Fail("binding", f"cannot read a function exactly ({type(exc).__name__}: {exc})")
    if f_cvx != f_rec:
        raise Fail("binding", "convexity record function != decrease record function: "
                   + describe_difference(f_cvx, f_rec, "convexity", "decrease"))
    if f_comp != f_rec:
        raise Fail("binding", "companion function != decrease record function: "
                   + describe_difference(f_comp, f_rec, "companion", "decrease"))
    try:
        b_rec = binding_of(rec)
        b_comp = binding_of(stated_binding)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise Fail("binding", f"cannot read system/gains/bound ({type(exc).__name__}: {exc})")
    for key in ("system", "rational_gains", "brackets", "box", "delta0_exact", "nominal",
                "channel"):
        if b_comp[key] != b_rec[key]:
            raise Fail("binding", f"{key} stated in the companion {b_comp[key]!r} != decrease "
                                  f"record {b_rec[key]!r}")
    checks["binding"] = (f"one function ({len(f_rec[2])} terms, degree {qs(f_rec[1])}) in all "
                         f"three; system, gains and bound agree")

    # scaling equivalence (optional): the records above are about a SCALED copy of the system;
    # check exactly that it is the stated original system in other coordinates and that
    # ``function_original`` is the certified function carried back (scaling_equivalence.py)
    eq = comp.get("scaling_equivalence")
    original = None
    if eq is not None:
        seq = load_sibling("scaling_equivalence.py")
        try:
            if b_rec["brackets"] or b_rec["box"]:
                raise seq.EquivalenceError("a scaling equivalence needs a rational gain point")
            if str(eq.get("system")) != b_rec["system"]:
                raise seq.EquivalenceError("the equivalence names another system")
            sg = {str(k): qs(rat(v, f"scaled gain {k}"))
                  for k, v in sorted(eq["scaled"]["gains"].items())}
            if sg != b_rec["rational_gains"]:
                raise seq.EquivalenceError(f"scaled gains {sg} != decrease record "
                                           f"{b_rec['rational_gains']}")
            if qs(rat(eq["scaled"]["delta0"], "scaled delta0")) != b_rec["delta0_exact"]:
                raise seq.EquivalenceError("scaled delta0 != decrease record delta0")
            original = seq.check_equivalence(eq, f_rec[2])
        except seq.EquivalenceError as exc:
            raise Fail("scaling", str(exc))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise Fail("scaling", f"malformed scaling equivalence ({type(exc).__name__}: {exc})")
        checks["scaling"] = (f"the verified system is the original one in the coordinates "
                             f"z_j = c^p_j x_j with c = {original['parameter_c']}, p = "
                             f"{original['state_exponents_p']} ({original['field_terms_compared']}"
                             f" field terms and {original['function_terms_compared']} function "
                             f"terms compared exactly)")

    # decrease
    doc = run_decrease_verifier(rec_path, hashlib.sha256(raw).hexdigest())
    checks["decrease"] = (f"verify_certificate VERIFIED, eps_certified "
                          f"{doc.get('eps_certified_exact')}")
    gains = ",".join(f"{k}={v}" for k, v in b_rec["rational_gains"].items())
    if b_rec["brackets"]:
        gains += "".join(f",{k} in [{b['lo']},{b['hi']}]" for k, b in b_rec["brackets"].items())
    eps = doc.get("eps_certified_exact")
    try:
        eps_txt = f"{float(Fraction(eps)):.3e}"
    except (TypeError, ValueError, ZeroDivisionError):
        eps_txt = str(eps)
    if original is not None:
        og = ",".join(f"{k}={v}" for k, v in original["original"]["gains"].items())
        line = (f"CONVEX CERTIFICATE VERIFIED {b_rec['system']} {og} "
                f"delta0={original['original']['delta0']} degree={qs(f_rec[1])} "
                f"terms={len(f_rec[2])} via scaling c={original['parameter_c']} of the verified "
                f"system ({gains} delta0={b_rec['delta0_exact']}) decrease eps_certified={eps_txt} "
                f"(of the verified system) "
                f"convexity orthants={len(how)} record={name}")
        return line, checks
    line = (f"CONVEX CERTIFICATE VERIFIED {b_rec['system']} {gains} delta0={b_rec['delta0_exact']} "
            f"degree={qs(f_rec[1])} terms={len(f_rec[2])} decrease eps_certified={eps_txt} "
            f"convexity orthants={len(how)} record={name}")
    return line, checks


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    as_json = "--json" in argv
    rest = [a for a in argv if a != "--json"]
    if len(rest) != 1:
        print("usage: python verify_convex_certificate.py COMPANION_OR_DIRECTORY [--json]")
        return 1
    checks = {}
    try:
        line, checks = verify(rest[0])
        verdict, failed, code = "VERIFIED", None, 0
    except Fail as exc:
        line = f"CONVEX CERTIFICATE FAILED [{exc.check}]: {exc.message}"
        verdict, failed, code = "FAILED", exc.check, 1
    except Exception as exc:  # noqa: BLE001 - any crash is a failure, never a pass
        line = f"CONVEX CERTIFICATE FAILED [error]: {type(exc).__name__}: {exc}"
        verdict, failed, code = "FAILED", "error", 1
    if as_json:
        print(json.dumps({"verdict": verdict, "line": line, "failed_check": failed,
                          "checks": checks}))
    else:
        print(line.encode("ascii", "replace").decode("ascii"))
    return code


if __name__ == "__main__":
    sys.exit(main())
