"""``scripts/certify_gain_point.py --convex`` (integration plan WP3).

Solver-free: the typed refusals and the automatic ladders (``--check-only``). MOSEK (marked
``mosek``, twisting only, a few seconds each): the degree ladder certifies at the first degree
with BOTH proofs, the automatic ladder, ``--v-row --convex`` for a convex and for a non-convex
function (the latter is refused by the exact prover), and a run without ``--convex`` writes no
convexity file. P runs under ``sys.executable`` (``python3`` is a store stub on Windows).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "certify_gain_point.py"
TWISTING = ["--system", "twisting", "--gains", "r1=2,r2=3/2"]


def _load():
    spec = importlib.util.spec_from_file_location("certify_gain_point", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


tb = _load()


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


def needs_mosek(f):
    f = pytest.mark.skipif(not _mosek_ok(), reason="the D path needs MOSEK")(f)
    return pytest.mark.mosek(f)


def _run(tmp_path, *argv):
    code = tb.main([*argv, "--out-dir", str(tmp_path)])
    return code, json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))


def _convex_files(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if ".convex." in p.name)


# ---------------------------------------------------------------------------
# Solver-free
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra, kind", [
    (["--convex", "--point", "r1=2", "--gains", "r2=3/2", "--degrees", "5"], "bad_usage"),
    (["--convex", "--design-solver", "CLARABEL", "--degrees", "5"], "bad_usage"),
    (["--convex", "--no-emit", "--degrees", "5"], "bad_usage"),
    (["--convex", "--convex-config", "[1, 2]", "--degrees", "5"], "bad_convex_config"),
    (["--convex", "--convex-config", '{"margin": "sideways"}', "--degrees", "5"],
     "bad_convex_config"),
    (["--convex-max-k", "3", "--degrees", "5"], "bad_usage"),
    (["--convex-design-epsilons", "1e-6", "--degrees", "5"], "bad_usage"),
])
def test_typed_refusals(tmp_path, extra, kind):
    gains = [] if "--point" in extra else ["--gains", "r1=2,r2=3/2"]
    code, run = _run(tmp_path, "--system", "twisting", *gains, "--delta0", "1/4", *extra)
    assert code == tb.EXIT_REFUSED
    assert run["refusal"]["kind"] == kind, run["refusal"]
    assert not _convex_files(tmp_path)


def test_auto_ladders_in_the_plan(tmp_path):
    code, run = _run(tmp_path, *TWISTING, "--delta0", "1/4", "--convex", "--check-only")
    assert code == tb.EXIT_OK
    c = run["convex"]
    assert c["degree_ladder"] == list(range(3, 13)) and c["degree_ladder_automatic"]
    assert c["design_epsilon_ladder"] == [1e-4, 1e-6, 1e-8]
    assert c["config"]["eps_mode"] == "max" and c["prover_max_k"] == 2
    assert c["config"]["mosek_tight"] is True        # the CLI default under --convex
    # an explicit --design-epsilon is the only margin; explicit degrees are kept
    code, run = _run(tmp_path / "b", *TWISTING, "--delta0", "1/4", "--convex", "--check-only",
                     "--design-epsilon", "1e-6", "--degrees", "5", "6")
    c = run["convex"]
    assert c["design_epsilon_ladder"] == [1e-6] and c["degree_ladder"] == [5, 6]
    assert not c["degree_ladder_automatic"]
    assert "_design_epsilon_explicit" not in run["args"]
    code, run = _run(tmp_path / "c", *TWISTING, "--delta0", "1/4", "--convex", "--check-only",
                     "--convex-design-epsilons", "1e-5", "1e-7", "--design-epsilon", "1e-6")
    assert run["convex"]["design_epsilon_ladder"] == [1e-5, 1e-7]


def test_without_convex_the_plan_has_no_convex_key(tmp_path):
    code, run = _run(tmp_path, *TWISTING, "--delta0", "1/4", "--degrees", "5", "--check-only")
    assert code == tb.EXIT_OK and "convex" not in run
    assert "_design_epsilon_explicit" not in run["args"]


# ---------------------------------------------------------------------------
# MOSEK, twisting
# ---------------------------------------------------------------------------

@needs_mosek
def test_convex_degree_ladder_certifies_at_5(tmp_path):
    code, run = _run(tmp_path, *TWISTING, "--delta0", "1/4", "--convex", "--degrees", "4", "5",
                     "--p-python", sys.executable)
    assert code == tb.EXIT_OK, run["status"]
    assert run["status"] == "certified_convex_and_emitted"
    assert run["certified_degree"] == 5 and run["design_epsilon_used"] == 1e-4
    assert run["stage_label"] == tb.STAGE_D and run["P"]["verdict"] == "VERIFIED"
    # degree 4: no design with the convexity constraint at any of the three margins
    m4 = [e for e in run["degrees"] if e["m"] == 4]
    assert [e["dir"] for e in m4] == ["m4_eps0.0001", "m4_eps1e-06", "m4_eps1e-08"]
    assert all(e["design"]["feasible"] is False for e in m4)
    cs = run["convexity"]
    assert cs["status"] == "certified_convex" and cs["prover_status"] == "CERTIFIED"
    assert cs["verifier"]["line"].startswith("CONVEX CERTIFICATE VERIFIED twisting")
    design = json.loads((tmp_path / "m5_eps0.0001" / "design.json").read_text(encoding="utf-8"))
    assert design["convexity"]["status"] in ("optimal", "unknown_accepted")
    companion = tmp_path / cs["companion"]
    assert companion.name.endswith(".convex.record.json") and companion.parent.name == "portable"
    comp = json.loads(companion.read_text(encoding="utf-8"))
    assert comp["schema"] == "gf_convex_certificate/1"
    assert comp["binding"]["delta0_exact"] == "1/4"
    assert comp["decrease_record"]["file"] == run["emission"]["record"]


@needs_mosek
def test_convex_auto_ladder(tmp_path):
    code, run = _run(tmp_path, *TWISTING, "--delta0", "2047/4096", "--convex",
                     "--p-python", sys.executable)
    assert code == tb.EXIT_OK, run["status"]
    assert run["convex"]["degree_ladder"] == list(range(3, 13))
    # The prototype tried the margin 1e-4 only and needed degree 6; with the margin
    # ladder degree 5 has a design at 1e-6 that passes both proofs (measured 2026-11-18).
    assert run["certified_degree"] == 5 and run["design_epsilon_used"] == 1e-6
    assert [e["dir"] for e in run["degrees"]][-2:] == ["m5_eps0.0001", "m5_eps1e-06"]
    assert run["convexity"]["status"] == "certified_convex"


@needs_mosek
def test_without_convex_no_convexity_file_then_v_row_refused_as_not_convex(tmp_path):
    """A plain run writes nothing convex; its (non-convex) function, handed back with
    ``--v-row --convex``, has its decrease proved and its convexity refused."""
    plain = tmp_path / "plain"
    code, run = _run(plain, *TWISTING, "--delta0", "1/4", "--degrees", "5",
                     "--p-python", sys.executable)
    assert code == tb.EXIT_OK and run["status"] == "certified_and_emitted"
    assert not _convex_files(plain)
    assert "convex" not in run and "convexity" not in run
    design = json.loads((plain / "m5" / "design.json").read_text(encoding="utf-8"))
    assert "convexity" not in design
    assert [p.name for p in plain.iterdir() if p.is_dir()] == ["m5"]

    out = tmp_path / "vrow"
    code, run = _run(out, *TWISTING, "--delta0", "1/4", "--convex",
                     "--v-row", str(plain / "m5" / "row.json"), "--p-python", sys.executable)
    assert code == tb.EXIT_NOT_CERTIFIED
    assert run["status"] == "not_certified_convex:convexity_proof_missing"
    stage = run["degrees"][0]["convexity_stage"]
    assert stage["status"] == "convexity_refused" and stage["prover_status"] != "CERTIFIED"
    assert "diagnosis" in stage
    assert run["degrees"][0]["decrease_certified"]["P"]["verdict"] == "VERIFIED"
    files = _convex_files(out)
    assert files and all(f.endswith(".convex.refused.json") for f in files)


@needs_mosek
def test_v_row_convex_certifies_a_given_convex_function(tmp_path):
    comp = json.loads((ROOT / "tests" / "data" / "convex_certificate"
                       / "twisting_tb_m5_delta1_4.convex.record.json").read_text(encoding="utf-8"))
    terms = []
    for t in comp["function"]["terms"]:
        c = Fraction(t["coefficient"])
        assert Fraction(float(c)) == c
        terms.append({"coefficient": float(c), "exponents": t["exponents"],
                      "term_types": t["types"]})
    row = {"system": "twisting", "certified": True, "degree_used": 5, "n_terms": len(terms),
           "weights_r": [2, 1], "delta0": "1/4", "V_terms": terms}
    row_path = tmp_path / "row.json"
    row_path.write_text(json.dumps(row), encoding="utf-8")
    out = tmp_path / "run"
    code, run = _run(out, *TWISTING, "--delta0", "1/4", "--convex", "--v-row", str(row_path),
                     "--p-python", sys.executable)
    assert code == tb.EXIT_OK, run["status"]
    assert run["status"] == "certified_convex_and_emitted"
    assert run["stage_label"] == tb.STAGE_FIXED_V
    assert run["convexity"]["function_sha256"] == comp["function_sha256"]


# ---------------------------------------------------------------------------
# discover_gf(convex=...): threading and typed refusals (solver-free)
# ---------------------------------------------------------------------------

def test_discover_gf_convex_refusals():
    from gf_framework.convexity.errors import ConvexityUnsupportedError
    from gf_framework.discovery import universal_discovery as ud
    from gf_framework.discovery.gf_discovery import discover_gf
    spec = ud.create_sta_spec()
    with pytest.raises(ConvexityUnsupportedError):
        discover_gf(spec, solver="CLARABEL", convex=True)
    with pytest.raises(ConvexityUnsupportedError):
        discover_gf(spec, solver="MOSEK_DIRECT", sparsify="reweighted_l1", convex=True)
    with pytest.raises(ValueError):
        discover_gf(spec, solver="MOSEK_DIRECT", convex={"margin": "sideways"})


def test_discover_gf_threads_convex_only_when_given(monkeypatch):
    from gf_framework.convexity.block import ConvexityConfig
    from gf_framework.discovery import gf_discovery as gd
    from gf_framework.discovery import universal_discovery as ud
    seen = []

    class StubOpt:
        epsilon = 1e-4

        def __init__(self, **kw):
            seen.append(kw)

        def find_lyapunov_with_dynamics(self, **kw):
            raise RuntimeError("stub: no solve")

    monkeypatch.setattr(gd, "JointSOSOptimizer", StubOpt)
    spec = ud.create_sta_spec()
    gd.discover_gf(spec, max_extra_degree=0, time_budget=1e9)
    assert seen and all("convexity" not in kw for kw in seen)
    seen.clear()
    res = gd.discover_gf(spec, max_extra_degree=0, time_budget=1e9,
                         convex={"eps_mode": "fixed"})
    assert seen and all(isinstance(kw.get("convexity"), ConvexityConfig) for kw in seen)
    assert seen[0]["convexity"].eps_mode == "fixed"
    assert res.certified is False and res.convexity is None
