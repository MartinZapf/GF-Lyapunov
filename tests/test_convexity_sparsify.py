"""Tests of the convex sparsifier (WP5): ``gf_framework.convexity.sparsify``,
``scripts/sparsify_convex.py`` and the opt-in ``SparseDesignConfig.convexity``.

Solver-free: rounding to significant / fractional bits, bit counts, exact rescaling with
fractional exponents, scale lattice and grid, swap candidates, support bookkeeping, rounding
candidates, the float evaluator. MOSEK-marked: one end-to-end driver run on twisting (search
and certification, both exact proofs, stdlib verifiers) and the convexity pass-through of
``sparse_sos``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from gf_framework.convexity import sparsify as sp

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts" / "sparsify_convex.py"
os.environ.setdefault("MOSEKLM_LICENSE_FILE", str(ROOT / "mosek.lic"))


def _mosek_available() -> bool:
    """MOSEK importable AND a licence can be checked out (an installed MOSEK without a licence
    must skip these tests, not error)."""
    try:
        import mosek
    except Exception:  # noqa: BLE001
        return False
    try:
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pton)
        return True
    except Exception:  # noqa: BLE001
        return False


def _load_driver():
    if str(DRIVER.parent) not in sys.path:
        sys.path.insert(0, str(DRIVER.parent))
    spec = importlib.util.spec_from_file_location("sparsify_convex", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class _T:
    exponents: tuple
    term_types: tuple

    def is_diagonal(self):
        return sum(1 for e in self.exponents if e != 0) == 1


# ---------------------------------------------------------------------------
# rounding and bit counts
# ---------------------------------------------------------------------------

def test_round_sig_known_values():
    assert sp.round_sig(F(347, 8), 5) == 44
    assert sp.round_sig(F(347, 8), 9) == F(347, 8)
    assert sp.round_sig(8, 2) == 8
    assert sp.round_sig(-0.3, 2) == F(-1, 4)        # neighbours 0.25 and 0.375
    assert sp.round_sig(-0.35, 2) == F(-3, 8)
    assert sp.round_sig(0, 3) == 0
    assert sp.round_sig(F(1, 3), 1) == F(1, 4)


def test_round_sig_bits_and_error_bound():
    rng = np.random.default_rng(0)
    for x in rng.standard_normal(400) * 10.0 ** rng.integers(-4, 5, 400):
        for m in (1, 2, 3, 5, 8):
            q = sp.round_sig(float(x), m)
            assert sp.is_dyadic(q)
            assert sp.sig_bits(q) <= m
            e = np.floor(np.log2(abs(x)))
            assert abs(float(q) - x) <= 2.0 ** (e - m) * (1 + 1e-12)


def test_round_frac_and_bit_counts():
    assert sp.round_frac(F(347, 8), 3) == F(347, 8)
    assert sp.round_frac(F(347, 8), 1) == F(87, 2)
    assert sp.round_frac(0.3, 0) == 0
    assert sp.sig_bits(F(347, 8)) == 9 and sp.frac_bits(F(347, 8)) == 3
    assert sp.sig_bits(1088) == 5 and sp.frac_bits(1088) == 0
    assert sp.sig_bits(F(-45, 32)) == 6 and sp.frac_bits(F(-45, 32)) == 5
    assert sp.sig_bits(0) == 0
    with pytest.raises(ValueError):
        sp.sig_bits(F(1, 3))
    with pytest.raises(ValueError):
        sp.frac_bits(F(2, 5))


def test_rounding_candidates_sorted_deduplicated_and_guarded():
    rel = [1.0, 43.37, -0.3, 0.0011]
    cands = sp.rounding_candidates(rel, max_bits=6, max_frac=4, n_diag_positive=[0, 1])
    costs = [c["cost"] for c in cands]
    assert costs == sorted(costs)
    keys = [tuple(c["q"]) for c in cands]
    assert len(keys) == len(set(keys))
    for c in cands:
        assert all(v != 0 for v in c["q"])            # a term rounded to 0 is not offered
        assert c["q"][0] > 0 and c["q"][1] > 0
        assert c["max_sig_bits"] == max(sp.sig_bits(v) for v in c["q"])
    # the common-denominator family cannot keep 0.0011 at <= 4 fractional bits
    assert not any(m.startswith("frac") for c in cands for m in c["modes"])


# ---------------------------------------------------------------------------
# scaling
# ---------------------------------------------------------------------------

PID_LIB = [_T((F(8, 3), 0, 0), ("abs",) * 3), _T((0, F(4), 0), ("abs",) * 3),
           _T((0, 0, F(8)), ("abs",) * 3), _T((F(4, 3), F(3, 2), F(2)), ("abs",) * 3),
           _T((F(5, 3), 0, F(3)), ("signed", "abs", "signed"))]


def test_scale_lattice_and_grid():
    assert sp.axis_denominators(PID_LIB, 3) == [3, 2, 1]
    steps = sp.scale_lattice_steps(PID_LIB, 3)
    assert steps == [0, 2, 1]
    grid = sp.scale_grid(steps, 3)
    assert len(grid) == 3 * 7 and (0, 2, 3) in grid and all(e[0] == 0 for e in grid)
    assert all(e[1] % 2 == 0 for e in grid)
    nb = sp.scale_neighbours((0, 2, 3), steps, 4)
    assert sorted(nb) == [(0, 0, 3), (0, 2, 2), (0, 2, 4), (0, 4, 3)]


def test_pow2_factor_fractional_exponents():
    assert sp.pow2_factor((0, 2, 3), (F(4, 3), F(3, 2), F(2))) == 2 ** 9
    assert sp.pow2_factor((3, 0, 0), (F(8, 3), 0, 0)) == 2 ** 8
    assert sp.pow2_factor((0, -2, 0), (0, F(3, 2), 0)) == F(1, 8)
    with pytest.raises(sp.ScalingError):
        sp.pow2_factor((0, 1, 0), (0, F(3, 2), 0))
    with pytest.raises(sp.ScalingError):
        sp.pow2_factor((1, 0, 0), (F(4, 3), 0, 0))


def test_rescaling_is_exact_and_matches_evaluation():
    """U(x) = U_z(x/s): the prototype's printed design-A terms (s = 1, 4, 8)."""
    terms_z = [(F(1), (F(8, 3), F(0), F(0)), ("abs",) * 3),
               (F(347, 8), (F(0), F(4), F(0)), ("abs",) * 3),
               (F(-45, 8), (F(4, 3), F(1), F(2)), ("abs", "signed", "signed")),
               (F(30), (F(0), F(3, 2), F(5)), ("abs",) * 3)]
    e = (0, 2, 3)
    terms_x = sp.to_original_terms(terms_z, e)
    assert terms_x[1][0] == F(347, 8) / 4 ** 4
    assert terms_x[3][0] == F(30) / (2 ** 3 * 2 ** 15)
    assert all(sp.is_dyadic(c) for c, _, _ in terms_x)
    assert sp.to_printed_terms(terms_x, e) == terms_z
    X = np.random.default_rng(1).standard_normal((50, 3))
    s = np.array([1.0, 4.0, 8.0])
    Ux, _, _ = sp.evaluate_U(terms_x, X)
    Uz, _, _ = sp.evaluate_U(terms_z, X / s)
    assert np.allclose(Ux, Uz, rtol=1e-12, atol=0)


def test_evaluate_U_derivatives_match_finite_differences():
    terms = [(F(1), (F(8, 3), F(0), F(0)), ("abs",) * 3),
             (F(3, 8), (F(2), F(1), F(0)), ("signed", "signed", "abs")),
             (F(-11), (F(5, 3), F(0), F(3)), ("signed", "abs", "signed")),
             (F(30), (F(0), F(3, 2), F(5)), ("abs",) * 3)]
    x = np.array([[0.7, -0.4, 0.9]])
    U, G, H = sp.evaluate_U(terms, x)
    h = 1e-6
    for j in range(3):
        dx = np.zeros((1, 3))
        dx[0, j] = h
        Up, Gp, _ = sp.evaluate_U(terms, x + dx)
        Um, Gm, _ = sp.evaluate_U(terms, x - dx)
        assert np.isclose(G[0, j], (Up - Um)[0] / (2 * h), rtol=1e-6)
        assert np.allclose(H[0, :, j], (Gp - Gm)[0] / (2 * h), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# supports
# ---------------------------------------------------------------------------

def test_swap_candidates_order_and_protection():
    out = sp.swap_candidates([0, 1, 2, 5, 6], 8, protected=[0, 1, 2])
    assert [(r, a) for r, a, _ in out] == [(5, 3), (5, 4), (5, 7), (6, 3), (6, 4), (6, 7)]
    assert out[0][2] == [0, 1, 2, 3, 6]
    assert all(len(S) == 5 and S == sorted(S) for _, _, S in out)


def test_distinct_supports_and_keys():
    rows = [{"M": 8, "support": [0, 3, 1], "n_terms": 3, "eps_h_star": 0.1},
            {"M": 8, "support": [1, 0, 3], "n_terms": 3, "eps_h_star": 0.5},
            {"M": 9, "support": [0, 1, 3], "n_terms": 3, "eps_h_star": 0.2},
            {"M": 8, "support": [0, 1, 2, 4], "n_terms": 4, "eps_h_star": 0.9}]
    assert sp.support_key(8, [3, 0, 1]) == (8, (0, 1, 3))
    got = sp.distinct_supports(rows, 5)
    assert [(r["M"], r["eps_h_star"]) for r in got] == [(8, 0.5), (9, 0.2), (8, 0.9)]
    assert len(sp.distinct_supports(rows, 1)) == 1


def test_even_library_and_formatting():
    lib = [_T((F(2), F(1)), ("signed", "signed")), _T((F(2), F(1)), ("abs", "signed")),
           _T((F(5, 2), F(0)), ("abs", "abs")), _T((F(1), F(3)), ("signed", "abs"))]
    assert sp.even_library(lib) == [lib[0], lib[2]]
    s = sp.format_terms([(F(1), (F(5, 2), F(0)), ("abs", "abs")),
                         (F(-64), (F(1), F(3)), ("signed", "signed"))])
    assert s == "|z1|^(5/2) - 64 z1 ⌊z2⌉^3"


# ---------------------------------------------------------------------------
# MOSEK
# ---------------------------------------------------------------------------

@pytest.mark.mosek
@pytest.mark.skipif(not _mosek_available(), reason="needs MOSEK")
def test_driver_end_to_end_twisting(tmp_path):
    drv = _load_driver()
    code = drv.main(["--system", "twisting", "--gains", "r1=2,r2=3/2", "--delta0", "1/4",
                     "--degrees", "5", "--fracs", "0.3", "--seeds", "0", "--no-swap",
                     "--jobs", "1", "--bare-python", sys.executable,
                     "--out-dir", str(tmp_path)])
    assert code == 0
    printed = json.loads((tmp_path / "printed.json").read_text(encoding="utf-8"))
    assert printed["M"] == 5 and printed["n_terms"] <= 5
    assert printed["max_sig_bits"] <= 8
    rows = [json.loads(l) for l in (tmp_path / "certify.jsonl").read_text(
        encoding="utf-8").splitlines()]
    ok = [r for r in rows if r.get("event") == "exact" and r["certified"]]
    assert ok
    chk = ok[0]["certification"]["checks"]
    assert chk["decrease_record_holds_U"] and chk["convexity_record_holds_U"]
    assert chk["decrease_verifier"]["verdict"] == "VERIFIED"
    assert chk["convexity_verifier"]["verdict"] == "VERIFIED"
    # printed coefficients map exactly onto the certified function
    e = printed["e"]
    tz = [(F(t["coefficient"]), tuple(F(v) for v in t["exponents"]), tuple(t["types"]))
          for t in printed["terms_z"]]
    tx = [(F(t["coefficient"]), tuple(F(v) for v in t["exponents"]), tuple(t["types"]))
          for t in printed["terms_x"]]
    assert sp.to_original_terms(tz, e) == tx


@pytest.mark.mosek
@pytest.mark.skipif(not _mosek_available(), reason="needs MOSEK")
def test_sparse_sos_convexity_pass_through():
    from gf_framework.convexity.errors import ConvexityUnsupportedError
    from gf_framework.verification.sparse_sos import (SparseDesignConfig, backward_eliminate,
                                                      design_sparse_lyapunov)
    drv = _load_driver()
    pr = drv.build_problem("twisting", "r1=2,r2=3/2", "1/4", None, "even", 5)
    cfg = SparseDesignConfig(convexity=True, mu_guard="off", max_reweight_iters=3)
    res = design_sparse_lyapunov(pr.weights_r, 5, pr.nominal, pr.library,
                                 dynamics_gf_vertices=pr.vertices, solver="MOSEK_DIRECT",
                                 config=cfg)
    assert res.feasible
    feasible_iters = [it for it in res.iterations if it.get("feasible")]
    assert feasible_iters, res.iterations
    assert all(it.get("convexity_eps_h_star") is not None for it in feasible_iters)
    assert res.remargin_result is not None and res.remargin_result.convexity is not None
    # the returned V is the remargin design (carries the constraint), never the pruned l1 one
    assert res.V_gf is res.remargin_result.V_gf
    with pytest.raises(ConvexityUnsupportedError):
        design_sparse_lyapunov(pr.weights_r, 5, pr.nominal, pr.library,
                               dynamics_gf_vertices=pr.vertices, solver="MOSEK", config=cfg)
    probes = []
    bwd = backward_eliminate(pr.weights_r, 5, pr.nominal, pr.library,
                             list(range(len(pr.library))), dynamics_gf_vertices=pr.vertices,
                             solver="MOSEK_DIRECT",
                             config=SparseDesignConfig(convexity=True, mu_guard="off",
                                                       backward_max_passes=1),
                             charge_fn=lambda V, r: probes.append(1) or sp_probe(r))
    assert bwd.n_solves >= 1
    assert probes, "no backward re-solve reached the charge probe"
    assert bwd.design_result is None or bwd.design_result.convexity is not None
    # off by default: the field exists and is None
    assert SparseDesignConfig().convexity is None


def sp_probe(design_result):
    from gf_framework.verification.sparse_sos import ChargeProbe
    assert design_result.convexity is not None      # every backward re-solve carried the block
    return ChargeProbe(ratio=0.0, exact_ok=True)
