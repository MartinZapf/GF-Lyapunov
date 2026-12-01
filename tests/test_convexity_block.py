"""Convexity design block (gf_framework.convexity.block).

(a) Solver-free: ConvexityConfig validation, the linear map on a hand-checked library, orthant
    classes, MOSEK row assembly, solve_with_convexity with a stand-in base solve (Gram cut,
    parameter merge, record), and the opt-in import boundary.
(b) MOSEK: solve_with_convexity on tiny synthetic SDPs (max phase, negative margin, infeasible
    max phase), with the real ``mosek_direct.solve_joint_sos_direct`` as base solve.

The prototype tests that need the optimizer hook (WP2) are not here.
"""
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from gf_framework.convexity import block as cb
from gf_framework.convexity import prove as pc
from gf_framework.convexity.block import ConvexityConfig

GF_ROOT = Path(__file__).resolve().parents[1]


def _mosek_available() -> bool:
    """MOSEK importable AND a licence can be checked out (an installed MOSEK without a licence
    must skip these tests, not error)."""
    try:
        import mosek
    except Exception:  # noqa: BLE001
        return False
    if not os.environ.get("MOSEKLM_LICENSE_FILE") and (GF_ROOT / "mosek.lic").exists():
        os.environ["MOSEKLM_LICENSE_FILE"] = str(GF_ROOT / "mosek.lic")
    try:
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pton)
        return True
    except Exception:  # noqa: BLE001
        return False


@dataclass
class Spec:
    exponents: Tuple
    term_types: Tuple


# U = c0 x1^2 + c1 x2^2 + c2 x1 x2  (r = (1, 1), M = 2, mu = (2, 2))
SQ1 = Spec((2, 0), ("abs", "abs"))
SQ2 = Spec((0, 2), ("abs", "abs"))
X1X2 = Spec((1, 1), ("signed", "signed"))
ODD2 = Spec((0, 2), ("abs", "signed"))   # sign(x2) |x2|^2
MU = (2, 2)


# ---------------------------------------------------------------------------
# (a) ConvexityConfig
# ---------------------------------------------------------------------------

def test_config_defaults_and_as_dict():
    c = ConvexityConfig()
    assert c.as_dict() == {"margin": "full", "eps_mode": "max", "eps_h": 1e-4,
                           "max_fraction": 0.5, "max_cap": 1e3, "multiplier_k": 0,
                           "orthants": "dedup", "mosek_tight": False}
    json.dumps(c.as_dict())
    import dataclasses
    with pytest.raises(dataclasses.FrozenInstanceError, match="margin"):
        c.margin = "none"   # frozen


@pytest.mark.parametrize("kw", [
    {"margin": "half"}, {"eps_mode": "min"}, {"eps_h": -1e-3}, {"eps_h": float("nan")},
    {"eps_h": "1e-4"}, {"max_fraction": 0.0}, {"max_fraction": 1.5}, {"max_cap": 0},
    {"max_cap": float("inf")}, {"multiplier_k": -1}, {"multiplier_k": 1.0},
    {"multiplier_k": True}, {"orthants": "some"}, {"mosek_tight": 1},
])
def test_config_rejects_bad_values(kw):
    (field_name,) = kw
    with pytest.raises(ValueError, match=rf"^ConvexityConfig\.{field_name} must "):
        ConvexityConfig(**kw)


def test_config_from_any():
    assert ConvexityConfig.from_any(None) is None
    assert ConvexityConfig.from_any(False) is None
    assert ConvexityConfig.from_any(True) == ConvexityConfig()
    c = ConvexityConfig(margin="axis", eps_mode="fixed")
    assert ConvexityConfig.from_any(c) is c
    assert ConvexityConfig.from_any({"margin": "none", "multiplier_k": 1}) == \
        ConvexityConfig(margin="none", multiplier_k=1)
    with pytest.raises(ValueError, match=r"ConvexityConfig\.margin must be one of"):
        ConvexityConfig.from_any({"margin": "bogus"})
    with pytest.raises(ValueError, match=r"unknown field\(s\) \['enabled'\]"):
        ConvexityConfig.from_any({"enabled": True})
    with pytest.raises(TypeError, match="cannot make a ConvexityConfig from str"):
        ConvexityConfig.from_any("full")
    with pytest.raises(TypeError, match="cannot make a ConvexityConfig from int"):
        ConvexityConfig.from_any(1)


# ---------------------------------------------------------------------------
# (a) linear map, groups, rows
# ---------------------------------------------------------------------------

def test_linear_map_by_hand():
    # Hessian of U is [[2 c0, c2], [c2, 2 c1]]; D H D with D = diag(t), t = y^2, x = s*t:
    # v^T H_s v = 2 c0 y1^4 v1^2 + 2 s1 s2 c2 y1^2 y2^2 v1 v2 + 2 c1 y2^4 v2^2.
    lib = [SQ1, SQ2, X1X2]
    F = Fraction
    for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        L = cb.linear_map(lib, MU, s)
        assert L == {(0, 0, (4, 0)): {0: F(2)},
                     (1, 1, (0, 4)): {1: F(2)},
                     (0, 1, (2, 2)): {2: F(2 * s[0] * s[1])}}
    # one multiplier (y1^2 + y2^2)
    L1 = cb.linear_map(lib, MU, (1, -1), 1)
    assert L1 == {(0, 0, (6, 0)): {0: F(2)}, (0, 0, (4, 2)): {0: F(2)},
                  (1, 1, (2, 4)): {1: F(2)}, (1, 1, (0, 6)): {1: F(2)},
                  (0, 1, (4, 2)): {2: F(-2)}, (0, 1, (2, 4)): {2: F(-2)}}
    # the odd term sign(x2)|x2|^2 enters with the sign s2
    assert cb.linear_map([ODD2], MU, (1, -1)) == {(1, 1, (0, 4)): {0: F(-2)}}
    with pytest.raises(ValueError, match="not an even integer"):
        cb.linear_map([Spec(("3/2", "0"), ("abs", "abs"))], MU, (1, 1))   # mu1*a1 = 3


def test_linear_map_matches_prover_T():
    """At any coefficient vector the design map is the prover's T_s (also with a multiplier)."""
    lib = [SQ1, SQ2, X1X2, ODD2]
    c = [Fraction(3, 2), Fraction(-1, 3), Fraction(5, 7), Fraction(2)]
    U = {"weights": [Fraction(1), Fraction(1)], "degree": Fraction(2),
         "terms": [(c[k], tuple(Fraction(e) for e in t.exponents), t.term_types)
                   for k, t in enumerate(lib)]}
    for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        for k in (0, 1, 2):
            L = cb.linear_map(lib, MU, s, k)
            T = {key: sum(c[i] * w for i, w in d.items()) for key, d in L.items()}
            assert {kk: v for kk, v in T.items() if v} == pc.build_T(U, s, list(MU), k)


def test_build_groups_dedup_classes():
    cfg = ConvexityConfig()
    even = cb.build_groups([SQ1, SQ2], MU, cfg)
    assert len(even) == 1 and len(even[0][0].orthants) == 4
    g, T = even[0]
    assert g.basis == [(0, (2, 0)), (1, (0, 2))]
    assert g.blocks == [[(0, (2, 0)), (1, (0, 2))]]
    assert g.margin_keys == {(0, 0, (4, 0)), (1, 1, (0, 4))}
    assert g.y_degree == 4
    # x1*x2 is even in x but its map depends on s1*s2: two classes {s, -s}
    cross = cb.build_groups([SQ1, SQ2, X1X2], MU, cfg)
    assert sorted(sorted(g.orthants) for g, _ in cross) == \
        [[(-1, -1), (1, 1)], [(-1, 1), (1, -1)]]
    # odd in x2: classes by s2
    odd = cb.build_groups([SQ1, SQ2, ODD2], MU, cfg)
    assert sorted(sorted(g.orthants) for g, _ in odd) == \
        [[(-1, -1), (1, -1)], [(-1, 1), (1, 1)]]
    assert len(cb.build_groups([SQ1, SQ2], MU, ConvexityConfig(orthants="all"))) == 4
    assert all(not g.margin_keys
               for g, _ in cb.build_groups([SQ1, SQ2], MU, ConvexityConfig(margin="none")))
    ax = cb.build_groups([SQ1, SQ2, X1X2], MU, ConvexityConfig(margin="axis"))
    assert all(g.margin_keys == {(0, 0, (4, 0)), (1, 1, (0, 4))} for g, _ in ax)


def test_group_to_mosek_blocks_rows():
    (g, T), = cb.build_groups([SQ1, SQ2], MU, ConvexityConfig())
    blocks = cb.group_to_mosek_blocks(g, T, 1.0, 0.25, None, "C")
    assert [b.dim for b in blocks] == [2] and blocks[0].name == "C#p0"
    rows = blocks[0].rows
    assert g.n_rows == len(rows) == 3     # v1^2 y1^4, v1 v2 y1^2 y2^2, v2^2 y2^4
    r0, r1, r2 = rows
    assert r0.a_cols.tolist() == [0] and r0.a_vals.tolist() == [2.0] and r0.rhs == 0.25
    assert (r0.pairs_k.tolist(), r0.pairs_l.tolist()) == ([0], [0])
    assert r1.a_cols.tolist() == [] and r1.rhs == 0.0
    assert (r1.pairs_k.tolist(), r1.pairs_l.tolist()) == ([1], [0])
    assert r2.a_cols.tolist() == [1] and r2.rhs == 0.25
    # margin as a variable (max phase): column eps_var with -scale, rhs 0
    vb = cb.group_to_mosek_blocks(g, T, 4.0, 0.0, 2, "C")[0]
    assert vb.rows[0].a_cols.tolist() == [0, 2] and vb.rows[0].a_vals.tolist() == [2.0, -4.0]
    assert vb.rows[0].rhs == 0.0
    # two parity classes: rows of the second class reach it through GramRow.extra
    (g2, T2), = cb.build_groups([SQ1, SQ2], MU, ConvexityConfig(multiplier_k=1))
    assert len(g2.blocks) == 2
    mb = cb.group_to_mosek_blocks(g2, T2, 1.0, 0.0, None, "K")
    assert len(mb) == 2 and all(not b.rows for b in mb[1:])
    assert any(r.extra and r.extra[0][0] == 1 for r in mb[0].rows)


# ---------------------------------------------------------------------------
# (a) solve_with_convexity with a stand-in base solve
# ---------------------------------------------------------------------------

def _vw_block(name="V0"):
    from gf_framework.verification import mosek_direct as md
    return md.GramBlock(dim=1, name=name)


class FakeSolve:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        from gf_framework.verification import mosek_direct as md
        self.calls.append(kw)
        return md.DirectSolveOutcome(
            status="optimal", alpha=np.ones(kw["n_terms"]), objective=0.0, solve_time=0.0,
            gram_min_eig=np.float64(0.5), gram_residual_l1=0.0,
            grams=[np.eye(b.dim) * (1 + j) for j, b in enumerate(kw["blocks"])],
            message="fake")


def _kwargs(blocks, **over):
    kw = dict(n_terms=2, blocks=blocks, diag_indices=[0, 1], scaled_epsilon=1e-6,
              coefficient_scale=1.0, l1_weights_cross=None, minimize_gram_trace=False,
              timeout=None, mosek_params={"MSK_DPAR_INTPNT_CO_TOL_PFEAS": "1e-9"},
              verbose=False)
    kw.update(over)
    return kw


def test_solve_with_convexity_cuts_grams_and_merges_params():
    from gf_framework.verification import mosek_direct as md
    vw = [_vw_block("V0"), _vw_block("W0")]
    kw = _kwargs(vw)
    fake = FakeSolve()
    cfg = ConvexityConfig(eps_mode="fixed", eps_h=1e-3, mosek_tight=True)
    out, rec = cb.solve_with_convexity(fake, cfg, term_specs=[SQ1, SQ2], mu=MU,
                                       degree_m=Fraction(2), solver_kwargs=kw)
    assert len(fake.calls) == 1
    sent = fake.calls[0]
    assert len(sent["blocks"]) == 3 and sent["blocks"][:2] == vw   # V/W first, then convexity
    assert len(kw["blocks"]) == 2                                  # caller's dict untouched
    assert sent["mosek_params"]["MSK_DPAR_INTPNT_CO_TOL_PFEAS"] == "1e-9"   # caller wins
    for k, v in md.POLY_SOS_MOSEK_PARAMS.items():
        if k != "MSK_DPAR_INTPNT_CO_TOL_PFEAS":
            assert sent["mosek_params"][k] == v
    assert len(out.grams) == 2                                     # convexity Grams removed
    assert rec["status"] == "optimal" and rec["convexity_block"] is True
    assert rec["eps_h"] == 1e-3 and rec["n_cvx_psd_blocks"] == 1 and rec["n_vw_psd_blocks"] == 2
    assert rec["cvx_gram_min_eig"] == 3.0 and rec["vw_gram_min_eig"] == 1.0
    assert rec["degree_m"] == 2 and rec["config"] == cfg.as_dict()
    assert rec["orthant_classes"] == [[[1, 1], [1, -1], [-1, 1], [-1, -1]]]
    json.dumps(rec)
    # margin rows carry eps_h * scale
    cblk = sent["blocks"][2]
    assert sorted(r.rhs for r in cblk.rows) == [0.0, 1e-3, 1e-3]


def test_solve_with_convexity_without_tight_keeps_params_and_none_config():
    fake = FakeSolve()
    kw = _kwargs([_vw_block()], mosek_params=None)
    cb.solve_with_convexity(fake, {"eps_mode": "fixed", "margin": "none"}, term_specs=[SQ1, SQ2],
                            mu=MU, degree_m=2, solver_kwargs=kw)
    assert fake.calls[0]["mosek_params"] is None
    assert all(r.rhs == 0.0 for r in fake.calls[0]["blocks"][1].rows)
    out, rec = cb.solve_with_convexity(fake, None, term_specs=[SQ1, SQ2], mu=MU, degree_m=2,
                                       solver_kwargs=kw)
    assert rec["convexity_block"] is False and len(fake.calls[1]["blocks"]) == 1
    with pytest.raises(ValueError, match=r"n_terms'\] = 2 but 1 term specs"):
        cb.solve_with_convexity(fake, True, term_specs=[SQ1], mu=MU, degree_m=2,
                                solver_kwargs=kw)


# ---------------------------------------------------------------------------
# (a) opt-in boundary
# ---------------------------------------------------------------------------

def test_default_imports_do_not_load_convexity():
    code = ("import sys, gf_framework, gf_framework.verification, "
            "gf_framework.verification.joint_sos\n"
            "bad = [m for m in sys.modules if m.startswith('gf_framework.convexity')]\n"
            "assert not bad, bad\n"
            "import gf_framework.convexity, gf_framework.convexity.prove\n"
            "print('ok')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GF_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                       cwd=str(GF_ROOT))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_convexity_import_loads_no_solver():
    code = ("import sys\n"
            "import gf_framework.convexity, gf_framework.convexity.prove, "
            "gf_framework.convexity.block, gf_framework.convexity.sos_basis\n"
            "bad = [m for m in ('mosek', 'cvxpy', 'gf_framework.verification.mosek_direct') "
            "if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GF_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                       cwd=str(GF_ROOT))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


# ---------------------------------------------------------------------------
# Ported from research/convex_gf/design/tests (the two that need no optimizer hook)
# ---------------------------------------------------------------------------

def _cgp():
    import importlib.util
    if "certify_gain_point" in sys.modules:
        return sys.modules["certify_gain_point"]
    spec = importlib.util.spec_from_file_location(
        "certify_gain_point", GF_ROOT / "scripts" / "certify_gain_point.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _spec_verts(system, gains, delta0):
    cgp = _cgp()
    spec = cgp.build_gain_spec(system, [gains] if gains else [], [], [], delta0, None)
    cfg = cgp.check_gain_names(spec)
    return cgp, spec, cgp.build_vertices(spec, cfg)


def test_linear_map_matches_prover_T_on_pidsmc_library():
    """Prototype design test 1: on the real 3-state pidsmc library at M = 7 the design block's
    map, evaluated at a coefficient vector, is the prover's T_s (k = 0, 1; all 8 orthants)."""
    import itertools
    from gf_framework.algebra.enumerate import enumerate_diagonal_terms
    from gf_framework.discovery.gf_discovery import mu_filtered_cross
    from gf_framework.verification.joint_sos import compute_mu_exponents_with_dynamics
    _, _, verts = _spec_verts("pidsmc", "lambda1=27/10,lambda2=1069/200,lambda3=11/10", "0")
    diag = enumerate_diagonal_terms(7, verts.weights_r, c1_only=True)
    _, _, cross = mu_filtered_cross(7, verts.weights_r, diag, verts.float_nominal)
    terms = list(diag) + list(cross)
    _, mu = compute_mu_exponents_with_dynamics(term_specs=terms, weights_r=verts.weights_r,
                                               dynamics_gf=verts.float_nominal,
                                               ensure_even_exponents=True)
    mu = tuple(int(v) for v in mu)
    c = [Fraction((7 * k) % 11 - 5, 3 + k % 4) for k in range(len(terms))]
    U = {"weights": [Fraction(w) for w in verts.weights_r], "degree": Fraction(7),
         "terms": [(c[k], tuple(Fraction(e) for e in t.exponents), tuple(t.term_types))
                   for k, t in enumerate(terms)]}
    for s in itertools.product((1, -1), repeat=3):
        for kmult in (0, 1):
            L = cb.linear_map(terms, mu, s, kmult)
            T_design = {}
            for key, d in L.items():
                v = sum(c[k] * w for k, w in d.items())
                if v:
                    T_design[key] = v
            assert T_design == pc.build_T(U, s, list(mu), kmult)


@pytest.mark.mosek
@pytest.mark.skipif(not _mosek_available(), reason="the design needs MOSEK")
def test_prover_rejects_plain_nonconvex_design(tmp_path):
    """Prototype design test 5: without the convexity block the plain MOSEK_DIRECT design of
    twisting at delta0 = 2047/4096, M = 5 is not proved convex (prover + standalone verifier)."""
    import argparse
    cgp, spec, verts = _spec_verts("twisting", "r1=2,r2=3/2", "2047/4096")
    args = argparse.Namespace(design_epsilon=1e-4, design_solver="MOSEK_DIRECT", sparsify=None,
                              margin_policy="achieved")
    V, _rec, _res = cgp.run_design(spec, verts, 5, args, "MOSEK")
    assert V is not None
    U = {"weights": [Fraction(2), Fraction(1)], "degree": Fraction(5),
         "terms": [(Fraction(t.coefficient), tuple(Fraction(e) for e in t.exponents),
                    tuple(t.term_types)) for t in V.terms if t.coefficient != 0]}
    rec = pc.prove(U, [], max_k=1, diagnosis=True)
    assert rec["status"] == "NOT CERTIFIED"
    p = tmp_path / "ctrl.cvx.record.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    r = subprocess.run([sys.executable, str(GF_ROOT / "verification" / "standalone"
                                            / "verify_convexity.py"), str(p)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout.startswith("FAILED")


# ---------------------------------------------------------------------------
# (b) MOSEK: tiny synthetic SDPs through the real base solve
# ---------------------------------------------------------------------------

def _eq_block(name, col, value):
    """A 1x1 'V/W' block whose single row pins alpha[col] = value (no Gram pair)."""
    from gf_framework.verification import mosek_direct as md
    b = md.GramBlock(dim=1, name=name)
    b.rows.append(md.GramRow(a_cols=np.array([col], dtype=np.int32),
                             a_vals=np.array([1.0]), rhs=float(value),
                             pairs_k=np.empty(0, dtype=np.int32),
                             pairs_l=np.empty(0, dtype=np.int32)))
    return b


def _psd_block(name, col):
    """A 1x1 block: alpha[col] - Q = 0, Q >= 0."""
    from gf_framework.verification import mosek_direct as md
    b = md.GramBlock(dim=1, name=name)
    b.rows.append(md.GramRow(a_cols=np.array([col], dtype=np.int32), a_vals=np.array([1.0]),
                             rhs=0.0, pairs_k=np.array([0], dtype=np.int32),
                             pairs_l=np.array([0], dtype=np.int32)))
    return b


mosek_only = pytest.mark.skipif(not _mosek_available(), reason="needs MOSEK")


@pytest.mark.mosek
@mosek_only
def test_mosek_max_phase_and_gram_cut():
    from gf_framework.verification import mosek_direct as md
    # c0 = 1 (pinned), c1 >= 0 free: the margin is limited by 2 c0 = 2 -> eps* = 2, eps = 1
    kw = _kwargs([_psd_block("V0", 1)], mosek_params=None)
    out, rec = cb.solve_with_convexity(md.solve_joint_sos_direct, ConvexityConfig(),
                                       term_specs=[SQ1, SQ2], mu=MU, degree_m=2,
                                       solver_kwargs=kw)
    assert out.status in ("optimal", "unknown_accepted"), out.message
    assert len(out.grams) == 1
    assert rec["eps_h_star"] == pytest.approx(2.0, rel=1e-6)
    assert rec["eps_h"] == pytest.approx(1.0, rel=1e-6)
    assert rec["max_phase"]["status"] == "optimal"
    assert rec["cvx_gram_min_eig"] >= -1e-7
    json.dumps(rec)


@pytest.mark.mosek
@mosek_only
def test_mosek_negative_margin_is_typed_infeasible():
    from gf_framework.verification import mosek_direct as md
    # c0 = 1, c1 = 1, c2 = 3: Hessian [[2, 3], [3, 2]] is indefinite -> eps* = -1
    kw = _kwargs([_eq_block("V0", 1, 1.0), _eq_block("V1", 2, 3.0)], n_terms=3,
                 mosek_params=None)
    out, rec = cb.solve_with_convexity(md.solve_joint_sos_direct, ConvexityConfig(),
                                       term_specs=[SQ1, SQ2, X1X2], mu=MU, degree_m=2,
                                       solver_kwargs=kw)
    assert out.status == "infeasible" and out.alpha is None
    assert rec["status"] == "convexity_margin_not_positive"
    assert rec["eps_h_star"] == pytest.approx(-1.0, rel=1e-5)
    assert "<= 0" in out.message
    json.dumps(rec)


@pytest.mark.mosek
@mosek_only
def test_mosek_infeasible_max_phase_is_typed():
    from gf_framework.verification import mosek_direct as md
    kw = _kwargs([_eq_block("V0", 1, 1.0), _eq_block("V1", 1, 2.0)], mosek_params=None)
    out, rec = cb.solve_with_convexity(md.solve_joint_sos_direct, ConvexityConfig(),
                                       term_specs=[SQ1, SQ2], mu=MU, degree_m=2,
                                       solver_kwargs=kw)
    assert out.status == "infeasible"
    assert rec["status"] == "max_phase_infeasible" and rec["eps_h"] is None
    json.dumps(rec)
