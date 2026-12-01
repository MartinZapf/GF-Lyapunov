"""The opt-in convexity hook of ``JointSOSOptimizer`` (integration plan WP2).

Three properties:

* off by default: ``convexity=None`` never imports ``gf_framework.convexity.block``;
* a typed refusal instead of a silent design without the constraint;
* with the hook on, the design Gram bundle is exactly as wide as without it (the convexity Grams
  never enter the hash-bound bundle) and the designed function passes the exact convexity proof,
  while the default design of the same point does not.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _mosek_ok() -> bool:
    try:
        import mosek  # noqa: F401,PLC0415
    except Exception:  # noqa: BLE001
        return False
    lic = os.environ.get("MOSEKLM_LICENSE_FILE")
    if not lic and (ROOT / "mosek.lic").exists():
        os.environ["MOSEKLM_LICENSE_FILE"] = str(ROOT / "mosek.lic")
    try:
        import mosek  # noqa: PLC0415
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pton)
        return True
    except Exception:  # noqa: BLE001
        return False


needs_mosek = pytest.mark.skipif(not _mosek_ok(), reason="MOSEK (with a licence) is required")


def test_default_does_not_import_the_convexity_blocks():
    code = (
        "import sys\n"
        "from gf_framework.verification.joint_sos import JointSOSOptimizer\n"
        "opt = JointSOSOptimizer(weights_r=(2, 1), solver='MOSEK_DIRECT')\n"
        "assert opt.convexity is None\n"
        "bad = [m for m in sys.modules if m.startswith('gf_framework.convexity')]\n"
        "assert not bad, bad\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout + p.stderr


def test_non_direct_solver_is_refused_with_a_typed_error():
    from gf_framework.convexity.errors import ConvexityUnsupportedError
    from gf_framework.verification.joint_sos import JointSOSOptimizer

    with pytest.raises(ConvexityUnsupportedError):
        JointSOSOptimizer(weights_r=(2, 1), solver="CLARABEL", convexity=True)
    # False and None both mean "off"
    assert JointSOSOptimizer(weights_r=(2, 1), solver="CLARABEL", convexity=False).convexity is None
    assert JointSOSOptimizer(weights_r=(2, 1), solver="CLARABEL").convexity is None


def test_config_forms_are_accepted():
    from gf_framework.convexity.block import ConvexityConfig
    from gf_framework.verification.joint_sos import JointSOSOptimizer

    a = JointSOSOptimizer(weights_r=(2, 1), solver="MOSEK_DIRECT", convexity=True).convexity
    b = JointSOSOptimizer(weights_r=(2, 1), solver="MOSEK_DIRECT",
                          convexity={"eps_mode": "fixed", "eps_h": 1e-3}).convexity
    c = JointSOSOptimizer(weights_r=(2, 1), solver="MOSEK_DIRECT",
                          convexity=ConvexityConfig(margin="axis")).convexity
    assert isinstance(a, ConvexityConfig) and a == ConvexityConfig()
    assert b.eps_mode == "fixed" and b.eps_h == 1e-3
    assert c.margin == "axis"
    with pytest.raises(ValueError, match=r"ConvexityConfig\.margin must be one of"):
        JointSOSOptimizer(weights_r=(2, 1), solver="MOSEK_DIRECT", convexity={"margin": "nope"})


def _twisting_design(convexity, m=5):
    import certify_gain_point as cgp  # noqa: PLC0415
    from gf_framework.algebra.enumerate import enumerate_diagonal_terms  # noqa: PLC0415
    from gf_framework.discovery.gf_discovery import mu_filtered_cross  # noqa: PLC0415
    from gf_framework.verification.joint_sos import JointSOSOptimizer  # noqa: PLC0415

    spec = cgp.build_gain_spec("twisting", ["r1=2,r2=3/2"], [], [], "1/4", None)
    verts = cgp.build_vertices(spec, cgp.check_gain_names(spec))
    weights = verts.weights_r
    diag = enumerate_diagonal_terms(m, weights, c1_only=True)
    _, _, cross = mu_filtered_cross(m, weights, diag, verts.float_nominal)
    opt = JointSOSOptimizer(weights_r=weights, epsilon=1e-4, solver="MOSEK_DIRECT",
                            strict_solver=True, allow_solver_fallback=False, verbose=False,
                            parity_reduction=False, capture_design_grams=True,
                            design_screen="reject", convexity=convexity)
    res = opt.find_lyapunov_with_dynamics(
        degree_m=m, dynamics_gf=verts.float_nominal, active_terms=list(diag) + list(cross),
        dynamics_gf_vertices=verts.floats if len(verts.floats) > 1 else None)
    return res


def _as_U(V_gf, weights=(2, 1)):
    from fractions import Fraction  # noqa: PLC0415
    terms = []
    for t in V_gf.terms:
        terms.append((Fraction(float(t.coefficient)), tuple(Fraction(e) for e in t.exponents),
                      tuple(t.term_types)))
    deg = sum(Fraction(w) * a for w, a in zip(weights, terms[0][1]))
    return {"weights": [Fraction(w) for w in weights], "degree": deg, "terms": terms}


@needs_mosek
@pytest.mark.mosek
def test_hook_designs_a_provably_convex_function_and_keeps_the_bundle():
    from gf_framework.convexity import prove as cprove  # noqa: PLC0415

    plain = _twisting_design(None)
    convex = _twisting_design(True)
    assert plain.feasible and convex.feasible
    assert plain.convexity is None
    info = convex.convexity
    assert info and info["status"] in ("optimal", "unknown_accepted")
    assert info["eps_h"] > 0 and info["eps_h_star"] >= info["eps_h"]

    # the bundle holds V and W entries only, as many as without the hook
    kinds = lambda r: sorted(str(e.get("kind", e.get("block", ""))) for e in r.gram_certificates)  # noqa: E731
    assert len(convex.gram_certificates) == len(plain.gram_certificates)
    assert kinds(convex) == kinds(plain)

    rec_convex = cprove.prove(_as_U(convex.V_gf), diagnosis=False)
    assert rec_convex["status"] == "CERTIFIED", rec_convex.get("status")
    rec_plain = cprove.prove(_as_U(plain.V_gf), diagnosis=True)
    assert rec_plain["status"] != "CERTIFIED"


@needs_mosek
@pytest.mark.mosek
def test_infeasible_convexity_is_a_typed_negative_not_a_fallback():
    # degree 3 has a (non-convex) twisting design region but no convex one at this point
    res = _twisting_design(True, m=3)
    assert not res.feasible
    assert res.solver_used == "MOSEK_DIRECT", res.solver_used
    assert not res.solver_fallback_used


@needs_mosek
@pytest.mark.mosek
def test_maximal_margin_does_not_depend_on_the_coefficient_scale():
    # The research prototype divided the maximal margin by ``coefficient_scale`` twice; the
    # package reports it in true units for any scale.
    import certify_gain_point as cgp  # noqa: PLC0415
    from gf_framework.algebra.enumerate import enumerate_diagonal_terms  # noqa: PLC0415
    from gf_framework.discovery.gf_discovery import mu_filtered_cross  # noqa: PLC0415
    from gf_framework.verification.joint_sos import JointSOSOptimizer  # noqa: PLC0415

    spec = cgp.build_gain_spec("twisting", ["r1=2,r2=3/2"], [], [], "1/4", None)
    verts = cgp.build_vertices(spec, cgp.check_gain_names(spec))
    weights = verts.weights_r
    diag = enumerate_diagonal_terms(5, weights, c1_only=True)
    _, _, cross = mu_filtered_cross(5, weights, diag, verts.float_nominal)
    stars = []
    for scale in (1.0, 1e-2):
        opt = JointSOSOptimizer(weights_r=weights, epsilon=1e-4, solver="MOSEK_DIRECT",
                                strict_solver=True, allow_solver_fallback=False,
                                parity_reduction=False, design_screen="off",
                                coefficient_scale=scale, convexity=True)
        res = opt.find_lyapunov_with_dynamics(
            degree_m=5, dynamics_gf=verts.float_nominal, active_terms=list(diag) + list(cross),
            dynamics_gf_vertices=verts.floats)
        assert res.convexity and res.convexity.get("eps_h_star") is not None, res.message
        stars.append(res.convexity["eps_h_star"])
    assert stars[0] > 0
    assert abs(stars[1] - stars[0]) <= 1e-4 * abs(stars[0]), stars
