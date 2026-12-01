"""The scaled route of ``certify_gain_point.py --convex`` and the wrapper verifier's
``scaling_equivalence`` check (integration plan WP4)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gf_framework.convexity import record as cr  # noqa: E402
from gf_framework.convexity import scaling as sc  # noqa: E402

DATA = ROOT / "tests" / "data" / "convex_certificate"
STEM = "twisting_tb_m5_delta1_4"
WRAPPER = ROOT / "verification" / "standalone" / "verify_convex_certificate.py"


def _load_wrapper():
    spec = importlib.util.spec_from_file_location("verify_convex_certificate_s", WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vcc = _load_wrapper()


def _mosek_ok() -> bool:
    try:
        import mosek  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    if not os.environ.get("MOSEKLM_LICENSE_FILE") and (ROOT / "mosek.lic").exists():
        os.environ["MOSEKLM_LICENSE_FILE"] = str(ROOT / "mosek.lic")
    try:
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pton)
        return True
    except Exception:  # noqa: BLE001
        return False


needs_mosek = pytest.mark.skipif(not _mosek_ok(), reason="MOSEK (with a licence) is required")


def _twisting_builder():
    import certify_gain_point as cgp  # noqa: PLC0415

    def build(gains, delta0):
        text = ",".join(f"{n}={v}" for n, v in gains.items())
        spec = cgp.build_gain_spec("twisting", [text], [], [], str(delta0), None)
        return cgp.build_vertices(spec, cgp.check_gain_names(spec)).exact
    return build


@pytest.fixture
def scaled_cert(tmp_path):
    """The fixture certificate (twisting, r1=2, r2=3/2, delta0=1/4), presented as the scaled
    copy, at c = 2, of the original system r1=1/2, r2=3/8, delta0=1/16."""
    d = tmp_path / "cert"
    d.mkdir()
    for name in (f"{STEM}.record.json.gz", f"{STEM}.grams.json.gz",
                 f"{STEM}{cr.COMPANION_SUFFIX}"):
        shutil.copyfile(DATA / name, d / name)
    c = F(2)
    original = {"r1": F(1, 2), "r2": F(3, 8)}
    d0 = F(1, 16)
    direction = sc.derive_scaling_directions(_twisting_builder(), original, d0)[0]
    scaled = direction.scaled_gains(original, c)
    assert scaled == {"r1": F(2), "r2": F(3, 2)} and direction.scaled_bound(d0, c) == F(1, 4)
    _, _, rec = cr.read_record(d / f"{STEM}.record.json.gz")
    U_x = sc.map_function(cr.function_from_decrease_record(rec), direction, c)
    comp_path = d / f"{STEM}{cr.COMPANION_SUFFIX}"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    comp["scaling_equivalence"] = {
        "schema": "gf_scaling_equivalence/1", "system": "twisting",
        "original": {"gains": {k: str(v) for k, v in original.items()}, "delta0": str(d0)},
        "scaled": {"gains": {k: str(v) for k, v in scaled.items()}, "delta0": "1/4"},
        "direction": direction.as_dict(), "parameter_c": str(c),
        "function_original": cr.U_to_json(U_x)}
    comp_path.write_text(json.dumps(comp, indent=1), encoding="utf-8")
    return d, comp_path


def _verify(path):
    try:
        line, checks = vcc.verify(str(path))
        return 0, line, checks
    except vcc.Fail as exc:
        return 1, str(exc), exc.check


def test_wrapper_states_the_original_system(scaled_cert):
    _, comp_path = scaled_cert
    code, line, checks = _verify(comp_path)
    assert code == 0, line
    assert "scaling" in checks
    assert "r1=1/2,r2=3/8 delta0=1/16" in line and "via scaling c=2" in line
    assert "r1=2,r2=3/2 delta0=1/4" in line


def test_wrapper_with_scaling_runs_on_an_isolated_interpreter(scaled_cert, tmp_path):
    _, comp_path = scaled_cert
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("verify_convex_certificate.py", "verify_certificate.py",
                 "verify_convexity.py", "scaling_equivalence.py"):
        shutil.copyfile(ROOT / "verification" / "standalone" / name, tools / name)
    p = subprocess.run([sys.executable, "-I", "-X", "utf8",
                        str(tools / "verify_convex_certificate.py"), str(comp_path)],
                       capture_output=True, text=True, cwd=str(tmp_path))
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.startswith("CONVEX CERTIFICATE VERIFIED twisting r1=1/2,r2=3/8")


@pytest.mark.parametrize("tamper, message", [
    ("function", "function_original: coefficient 7 differs from the mapped one"),
    ("original_bound", "scaled delta0 = 1/4, expected 1/2"),
    ("original_gain", "scaled gain r2 = 3/2, expected c^2 * 1/2 = 2"),
    ("p", "endpoint 1, equation 1: transformed coefficient 1/2 differs from the scaled "
          "system's 1"),
    ("scaled_gain", "scaled gains {'r1': '3', 'r2': '3/2'} != decrease record"),
    ("system", "the equivalence names another system"),
    ("c", "scaled gain r1 = 2, expected c^2 * 1/2 = 9/2"),
])
def test_wrapper_rejects_a_wrong_equivalence(scaled_cert, tamper, message):
    _, comp_path = scaled_cert
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    eq = comp["scaling_equivalence"]
    if tamper == "function":
        eq["function_original"]["terms"][0]["coefficient"] = "7"
    elif tamper == "original_bound":
        eq["original"]["delta0"] = "1/8"
    elif tamper == "original_gain":
        eq["original"]["gains"]["r2"] = "1/2"
    elif tamper == "p":
        eq["direction"]["state_exponents_p"] = [0, 2]
    elif tamper == "scaled_gain":
        eq["scaled"]["gains"]["r1"] = "3"
    elif tamper == "system":
        eq["system"] = "sta"
    elif tamper == "c":
        eq["parameter_c"] = "3"
    comp_path.write_text(json.dumps(comp, indent=1), encoding="utf-8")
    code, msg, check = _verify(comp_path)
    assert code == 1 and check == "scaling", (msg, check)
    assert msg.startswith("[scaling] " + message), msg


def _run_cli(argv):
    import certify_gain_point as cgp  # noqa: PLC0415
    return cgp.main(argv)


@needs_mosek
@pytest.mark.mosek
def test_no_convex_function_at_a_low_degree_is_a_negative_on_both_routes(tmp_path):
    out = tmp_path / "run"
    code = _run_cli(["--system", "twisting", "--gains", "r1=2,r2=3/2", "--delta0", "1/4",
                     "--degrees", "3", "--convex", "--p-python", sys.executable,
                     "--out-dir", str(out)])
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert code == 1 and run["status"].startswith("not_certified_convex")
    assert run["convex"]["scaling"] == "auto"
    assert [a["m"] for a in run["scaled_attempts"]] == [3]
    assert run["scaled_attempts"][0]["status"] != "certified_convex"


@needs_mosek
@pytest.mark.mosek
def test_scaling_off_never_tries_the_scaled_route(tmp_path):
    out = tmp_path / "run"
    code = _run_cli(["--system", "twisting", "--gains", "r1=2,r2=3/2", "--delta0", "1/4",
                     "--degrees", "3", "--convex", "--convex-scaling", "off",
                     "--p-python", sys.executable, "--out-dir", str(out)])
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert code == 1 and "scaled_attempts" not in run


def test_scaling_options_need_convex(tmp_path):
    for extra in (["--convex-scaling", "off"], ["--convex-scaling-c", "2/3"]):
        out = tmp_path / ("o" + extra[0].strip("-").replace("-", "_") + extra[1].replace("/", "_"))
        code = _run_cli(["--system", "twisting", "--gains", "r1=2,r2=3/2", "--delta0", "1/4",
                         "--degrees", "5", *extra, "--out-dir", str(out)])
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        assert code != 0 and run["status"] == "refused:bad_usage"


@needs_mosek
@pytest.mark.mosek
@pytest.mark.slow
def test_pid_like_loop_is_certified_through_the_scaled_route(tmp_path):
    # At the design margin 1e-4 the original coordinates give no design with the convexity
    # constraint (maximal convexity margin about 6e-5); the scaled copy at the automatically
    # chosen c = 2/3 does, and the wrapper verifier states the result for the original system.
    out = tmp_path / "run"
    code = _run_cli(["--system", "pidsmc",
                     "--gains", "lambda1=27/10,lambda2=1069/200,lambda3=11/10",
                     "--delta0", "11/20", "--degrees", "8", "--convex",
                     "--convex-design-epsilons", "1e-4", "--p-python", sys.executable,
                     "--out-dir", str(out)])
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert code == 0 and run["status"] == "certified_convex_via_scaling_and_emitted"
    s = run["scaling"]
    assert s["parameter_c"] == "2/3" and s["parameter_source"] == "diagonal balance"
    assert s["direction"]["state_exponents_p"] == [0, 2, 4]
    line = s["verifier"]["line"]
    assert "lambda1=27/10,lambda2=1069/200,lambda3=11/10 delta0=11/20" in line
    assert "via scaling c=2/3" in line
    assert (out / s["companion"]).exists()
