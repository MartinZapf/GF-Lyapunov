"""Convexity block for the MOSEK_DIRECT joint design (opt-in).

Ported from the research prototype ``research/convex_gf/design/convex_pipeline.py``
(``cvx_linear_map``, ``build_cvx_groups``, ``group_to_mosek_blocks``, ``solve_direct_ext`` and
``ConvexityAttachment._solve`` for ``form == "sos"``), 2026-11-18. The maths is in
``research/convex_gf/MATH_SPEC.md`` section 3:

On orthant s, with t_i = y_i^{mu_i},
    T_s(y, v) = (sum_l y_l^2)^k * sum_j c_j s^{sigma_j} y^{mu*alpha_j} v^T A(alpha_j) v,
    A(alpha) = alpha alpha^T - diag(alpha),
must be SOS in the monomials v_i y^beta. Rows: coefficient of v_i v_j y^gamma (i <= j), linear in
the coefficient vector c. Basis: per v-index i, the beta with 2 beta in the Newton polytope of the
support of the (i, i) entry over the LIBRARY terms, blocked by the parity of beta. Margin modes:
  full : Q_H >= eps_H * I                (eps_H subtracted on every squared basis monomial)
  axis : eps_H * sum_i v_i^2 y_i^D
  none : eps_H = 0
and ``eps_mode = fixed | max`` (max: maximise eps_H with eps_H free, then re-solve at
``max_fraction * eps_H*`` as a centred feasibility problem).

The design-time margin only makes the exact rounding robust. Convexity is proved only by the
separate exact run of :mod:`gf_framework.convexity.prove` on the final rational function.

No solver import at module level: ``mosek`` and ``gf_framework.verification.mosek_direct``
(which imports ``mosek``) are imported inside the functions that need them.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from gf_framework.convexity._mosek_env import ensure_mosek_license
from gf_framework.convexity.sos_basis import newton_basis, pair_key, parity_blocks

if TYPE_CHECKING:  # pragma: no cover
    from gf_framework.verification.mosek_direct import DirectSolveOutcome, GramBlock

__all__ = [
    "ConvexityConfig", "ConvexityGroup", "linear_map", "build_groups",
    "group_to_mosek_blocks", "solve_with_convexity",
]

_MARGINS = ("full", "axis", "none")
_EPS_MODES = ("max", "fixed")
_ORTHANTS = ("dedup", "all")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _is_real(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class ConvexityConfig:
    """Settings of the convexity block (prototype ``CvxConfig`` without ``enabled``/``form``/
    ``n_grid``: the block is on when a config is given, and only the SOS form exists here)."""
    margin: str = "full"        # "full" | "axis" | "none"
    eps_mode: str = "max"       # "max" | "fixed"
    eps_h: float = 1e-4         # used in "fixed" mode
    max_fraction: float = 0.5   # "max" mode: re-solve at this fraction of the maximal margin
    max_cap: float = 1e3        # "max" mode: upper bound on the margin variable
    multiplier_k: int = 0       # (sum y^2)^k on the convexity block
    orthants: str = "dedup"     # "dedup" (identical maps share one block) | "all"
    mosek_tight: bool = False   # merge mosek_direct.POLY_SOS_MOSEK_PARAMS under mosek_params

    def __post_init__(self):
        if self.margin not in _MARGINS:
            raise ValueError(f"ConvexityConfig.margin must be one of {_MARGINS}, got {self.margin!r}")
        if self.eps_mode not in _EPS_MODES:
            raise ValueError(f"ConvexityConfig.eps_mode must be one of {_EPS_MODES}, "
                             f"got {self.eps_mode!r}")
        if not _is_real(self.eps_h) or self.eps_h < 0:
            raise ValueError(f"ConvexityConfig.eps_h must be a finite number >= 0, got {self.eps_h!r}")
        if not _is_real(self.max_fraction) or not (0 < self.max_fraction <= 1):
            raise ValueError(f"ConvexityConfig.max_fraction must be in (0, 1], "
                             f"got {self.max_fraction!r}")
        if not _is_real(self.max_cap) or self.max_cap <= 0:
            raise ValueError(f"ConvexityConfig.max_cap must be a finite number > 0, "
                             f"got {self.max_cap!r}")
        if isinstance(self.multiplier_k, bool) or not isinstance(self.multiplier_k, int) \
                or self.multiplier_k < 0:
            raise ValueError(f"ConvexityConfig.multiplier_k must be an int >= 0, "
                             f"got {self.multiplier_k!r}")
        if self.orthants not in _ORTHANTS:
            raise ValueError(f"ConvexityConfig.orthants must be one of {_ORTHANTS}, "
                             f"got {self.orthants!r}")
        if not isinstance(self.mosek_tight, bool):
            raise ValueError(f"ConvexityConfig.mosek_tight must be a bool, got {self.mosek_tight!r}")

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_any(cls, value) -> Optional["ConvexityConfig"]:
        """None/False -> None; True -> defaults; a ConvexityConfig -> itself; a dict -> cls(**dict)."""
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            unknown = set(value) - set(cls.__dataclass_fields__)
            if unknown:
                raise ValueError(f"ConvexityConfig: unknown field(s) {sorted(unknown)}")
            return cls(**value)
        raise TypeError(f"cannot make a ConvexityConfig from {type(value).__name__}: {value!r}")


# ---------------------------------------------------------------------------
# Convexity block construction (generic over the library)
# ---------------------------------------------------------------------------

def _sign(spec, s) -> int:
    """Sign of a term on the orthant s. The library must be C^1: a signed factor needs an
    exponent >= 1. A signed factor with exponent 0 would be sign(x_i) (the package's term
    algebra), and one with exponent in (0, 1) is not C^1; both are refused here instead of
    being treated as the constant 1 (final review 2026-11-18)."""
    v = 1
    for e, ty, si in zip(spec.exponents, spec.term_types, s):
        if ty == "signed":
            if Fraction(e) < 1:
                raise ValueError(f"convexity blocks need a C^1 library: signed factor with "
                                 f"exponent {e} (must be >= 1)")
            v *= si
    return v


def linear_map(term_specs, mu, s, k_mult: int = 0) -> Dict[tuple, Dict[int, Fraction]]:
    """key (i, j, gamma), i <= j  ->  {term index: exact coefficient} of v_i v_j y^gamma in T_s.

    ``term_specs``: anything with ``.exponents`` and ``.term_types`` per term.
    """
    n = len(mu)
    T: Dict[tuple, Dict[int, Fraction]] = {}
    for kidx, spec in enumerate(term_specs):
        a = [Fraction(e) for e in spec.exponents]
        sg = _sign(spec, s)
        g = []
        for i in range(n):
            e = mu[i] * a[i]
            if e.denominator != 1 or e.numerator % 2:
                raise ValueError(f"term {kidx}: mu_i*alpha_i = {e} is not an even integer")
            g.append(int(e))
        gamma = tuple(g)
        for i in range(n):
            for j in range(i, n):
                aij = a[i] * a[j] - (a[i] if i == j else 0)
                if aij == 0:
                    continue
                w = aij if i == j else 2 * aij
                d = T.setdefault((i, j, gamma), {})
                d[kidx] = d.get(kidx, Fraction(0)) + sg * w
    for _ in range(k_mult):
        T2: Dict[tuple, Dict[int, Fraction]] = {}
        for (i, j, g0), d in T.items():
            for l in range(n):
                g2 = list(g0)
                g2[l] += 2
                dd = T2.setdefault((i, j, tuple(g2)), {})
                for kk, v in d.items():
                    dd[kk] = dd.get(kk, Fraction(0)) + v
        T = T2
    out = {}
    for key, d in T.items():
        d = {kk: v for kk, v in d.items() if v != 0}
        if d:
            out[key] = d
    return out


def _map_signature(T) -> tuple:
    return tuple(sorted((key, tuple(sorted(d.items()))) for key, d in T.items()))


@dataclass
class ConvexityGroup:
    """One orthant class: its orthants, Newton basis, parity blocks and margin keys."""
    orthants: List[tuple]
    basis: list
    blocks: list            # list of list of (i, beta)
    margin_keys: set
    n_rows: int = 0
    y_degree: int = 0


def build_groups(term_specs, mu, config: ConvexityConfig) -> List[Tuple[ConvexityGroup, dict]]:
    """One (group, linear map) per orthant class (``dedup``: orthants with an identical map share
    one class; ``all``: one class per orthant)."""
    cfg = config
    n = len(mu)
    groups: Dict[tuple, Tuple[ConvexityGroup, dict]] = {}
    for s in itertools.product((1, -1), repeat=n):
        T = linear_map(term_specs, mu, s, cfg.multiplier_k)
        sig = _map_signature(T) if cfg.orthants == "dedup" else (s,)
        if sig in groups:
            groups[sig][0].orthants.append(s)
            continue
        support = {key: 1 for key in T}
        basis = newton_basis(support, n)
        blocks = parity_blocks(basis)
        degs = {sum(g) for (_, _, g) in T}
        D = max(degs) if degs else 0
        if cfg.margin == "full":
            mk = {(i, i, tuple(2 * b for b in beta)) for (i, beta) in basis}
        elif cfg.margin == "axis":
            mk = set()
            for i in range(n):
                beta = tuple((D // 2) if l == i else 0 for l in range(n))
                if (i, beta) in basis and cfg.multiplier_k == 0:
                    mk.add((i, i, tuple(2 * b for b in beta)))
                elif cfg.multiplier_k > 0:
                    # with a multiplier the axis margin is eps*(sum y^2)^k * sum_i v_i^2 y_i^D0;
                    # keep it simple: margin on the pure-power square only (still a valid SOS).
                    if (i, beta) in basis:
                        mk.add((i, i, tuple(2 * b for b in beta)))
        else:
            mk = set()
        groups[sig] = (ConvexityGroup(orthants=[s], basis=basis, blocks=blocks,
                                      margin_keys=mk, y_degree=D), T)
    return list(groups.values())


def group_to_mosek_blocks(group: ConvexityGroup, T, scale: float, eps_h_scaled: float,
                          eps_var: Optional[int], name: str) -> List["GramBlock"]:
    """MOSEK GramBlocks (one per parity class) with rows a.alpha [- eps] - <A,Q> = rhs.

    Rows are owned by the first block of the group and reach the others through
    ``GramRow.extra`` (relative offsets), the convention of ``mosek_direct``.
    """
    from gf_framework.verification import mosek_direct as md
    grp = group
    produced: Dict[tuple, Dict[int, List[Tuple[int, int]]]] = {}
    for p, B in enumerate(grp.blocks):
        for a in range(len(B)):
            for b in range(a + 1):
                key = pair_key(B[a], B[b])
                produced.setdefault(key, {}).setdefault(p, []).append((a, b))
    mblocks = [md.GramBlock(dim=len(B), name=f"{name}#p{p}") for p, B in enumerate(grp.blocks)]
    keys = sorted(set(T) | set(produced))
    for key in keys:
        d = T.get(key, {})
        cols = sorted(d)
        vals = [float(d[c]) for c in cols]
        rhs = 0.0
        if key in grp.margin_keys:
            if eps_var is None:
                rhs = eps_h_scaled
            else:
                cols = cols + [eps_var]
                vals = vals + [-1.0 * scale]
        own_k = np.empty(0, dtype=np.int32)
        own_l = np.empty(0, dtype=np.int32)
        extra = []
        for p, pairs in sorted(produced.get(key, {}).items()):
            pk = np.array([q[0] for q in pairs], dtype=np.int32)
            pl = np.array([q[1] for q in pairs], dtype=np.int32)
            if p == 0:
                own_k, own_l = pk, pl
            else:
                extra.append((p, pk, pl))
        if not cols and not own_k.size and not extra and rhs == 0.0:
            continue
        mblocks[0].rows.append(md.GramRow(
            a_cols=np.array(cols, dtype=np.int32), a_vals=np.array(vals, dtype=float),
            rhs=float(rhs), pairs_k=own_k, pairs_l=own_l, extra=tuple(extra)))
    grp.n_rows = len(mblocks[0].rows)
    return mblocks


# ---------------------------------------------------------------------------
# Extended Task-API solve (extra scalar variables + linear objective); used only
# for the "maximise eps_H" phase. Same encoding conventions as mosek_direct.
# ---------------------------------------------------------------------------

def _solve_direct_ext(*, n_terms: int, blocks, diag_indices, scaled_epsilon: float,
                      coefficient_scale: float, n_extra: int, extra_lb, extra_ub,
                      extra_obj, mosek_params=None, timeout=None):
    ensure_mosek_license()
    import mosek
    t0 = time.time()
    numvar = n_terms + n_extra
    n_rows = sum(len(b.rows) for b in blocks)
    try:
        with mosek.Env() as env, env.Task(0, 0) as task:
            task.appendvars(numvar)
            task.appendbarvars([b.dim for b in blocks])
            task.appendcons(n_rows)
            bk = [mosek.boundkey.fr] * numvar
            bl = [0.0] * numvar
            bu = [0.0] * numvar
            for pos, i in enumerate(diag_indices):
                if pos == 0:
                    bk[i] = mosek.boundkey.fx
                    bl[i] = bu[i] = coefficient_scale
                else:
                    bk[i] = mosek.boundkey.lo
                    bl[i] = scaled_epsilon
            for e in range(n_extra):
                lo, hi = extra_lb[e], extra_ub[e]
                j = n_terms + e
                if lo is None and hi is None:
                    bk[j] = mosek.boundkey.fr
                elif lo is None:
                    bk[j], bu[j] = mosek.boundkey.up, hi
                elif hi is None:
                    bk[j], bl[j] = mosek.boundkey.lo, lo
                else:
                    bk[j], bl[j], bu[j] = mosek.boundkey.ra, lo, hi
            task.putvarboundlist(list(range(numvar)), bk, bl, bu)
            sub, ptrb, ptre, asub, aval = [], [], [], [], []
            cbk, cbl, cbu = [], [], []
            ti, tj, tk, tl, tv = [], [], [], [], []
            rid = 0
            for j, b in enumerate(blocks):
                for row in b.rows:
                    sub.append(rid)
                    ptrb.append(len(asub))
                    asub.extend(int(c) for c in row.a_cols)
                    aval.extend(float(v) for v in row.a_vals)
                    ptre.append(len(asub))
                    cbk.append(mosek.boundkey.fx)
                    cbl.append(row.rhs)
                    cbu.append(row.rhs)
                    if row.pairs_k.size:
                        npr = row.pairs_k.size
                        ti.extend([rid] * npr)
                        tj.extend([j] * npr)
                        tk.extend(int(x) for x in row.pairs_k)
                        tl.extend(int(x) for x in row.pairs_l)
                        tv.extend([-1.0] * npr)
                    for off, pk, pl in row.extra:
                        if not len(pk):
                            continue
                        ti.extend([rid] * len(pk))
                        tj.extend([j + int(off)] * len(pk))
                        tk.extend(int(x) for x in pk)
                        tl.extend(int(x) for x in pl)
                        tv.extend([-1.0] * len(pk))
                    rid += 1
            task.putarowlist(sub, ptrb, ptre, asub, aval)
            task.putconboundlist(list(range(n_rows)), cbk, cbl, cbu)
            if ti:
                task.putbarablocktriplet(ti, tj, tk, tl, tv)
            task.putclist([n_terms + e for e in range(n_extra)], [float(c) for c in extra_obj])
            task.putobjsense(mosek.objsense.minimize)
            if timeout is not None:
                task.putdouparam(mosek.dparam.optimizer_max_time, float(timeout))
            for k_, v_ in (mosek_params or {}).items():
                task.putparam(str(k_), str(v_))
            task.optimize()
            solsta = task.getsolsta(mosek.soltype.itr)
            prosta = task.getprosta(mosek.soltype.itr)
            if solsta == mosek.solsta.prim_infeas_cer or prosta == mosek.prosta.prim_infeas:
                return {"status": "infeasible", "time": time.time() - t0}
            xx = np.array(task.getxx(mosek.soltype.itr))
            return {"status": "optimal" if solsta == mosek.solsta.optimal else f"unknown:{solsta}",
                    "alpha": xx[:n_terms], "extra": xx[n_terms:].tolist(),
                    "time": time.time() - t0}
    except mosek.Error as exc:
        return {"status": "error", "message": str(exc), "time": time.time() - t0}


# ---------------------------------------------------------------------------
# The joint solve with the convexity blocks appended
# ---------------------------------------------------------------------------

def _f(x):
    return None if x is None else float(x)


def _jsonable_number(x):
    """int for an integral value, else the exact rational as a string (degree M may be a
    Fraction, a float or an int depending on the caller)."""
    if x is None or isinstance(x, str):
        return x
    try:
        q = Fraction(x)
    except (TypeError, ValueError):
        return str(x)
    return int(q) if q.denominator == 1 else str(q)


def solve_with_convexity(base_solve: Callable[..., "DirectSolveOutcome"], config, *,
                         term_specs, mu, degree_m,
                         solver_kwargs: Dict[str, Any]) -> Tuple["DirectSolveOutcome", dict]:
    """Joint V/W design with the convexity blocks appended (prototype ``ConvexityAttachment._solve``,
    ``form == "sos"``).

    ``base_solve`` is ``gf_framework.verification.mosek_direct.solve_joint_sos_direct``;
    ``solver_kwargs`` is exactly the keyword dict the caller would have passed to it. The
    convexity blocks are appended after ``solver_kwargs["blocks"]``; with ``eps_mode == "max"``
    a max-margin phase runs first; then ``base_solve`` is called once with the extended block
    list. On return ``outcome.grams`` holds only the Grams of the blocks that were passed in (the
    first ``len(solver_kwargs["blocks"])``): the convexity Grams are removed. The second return
    value is a JSON-serialisable diagnostics record.

    ``config`` goes through :meth:`ConvexityConfig.from_any`; if that gives ``None`` the plain
    ``base_solve`` runs and the record says ``convexity_block: False``.
    """
    from gf_framework.verification import mosek_direct as md
    cfg = ConvexityConfig.from_any(config)
    kw = dict(solver_kwargs)
    mu = tuple(int(v) for v in mu)
    if cfg is not None and cfg.mosek_tight:
        mp = dict(md.POLY_SOS_MOSEK_PARAMS)
        mp.update(kw.get("mosek_params") or {})
        kw["mosek_params"] = mp
    if cfg is None:
        out = base_solve(**kw)
        return out, {"convexity_block": False, "status": out.status,
                     "solve_time_s": _f(out.solve_time), "n_terms": int(kw["n_terms"]),
                     "mu": list(mu)}
    t0 = time.time()
    scale = float(kw["coefficient_scale"])
    n_terms = int(kw["n_terms"])
    term_specs = list(term_specs)
    if n_terms != len(term_specs):
        raise ValueError(f"solver_kwargs['n_terms'] = {n_terms} but {len(term_specs)} term specs")
    groups = build_groups(term_specs, mu, cfg)
    t_build = time.time() - t0
    rec: Dict[str, Any] = {
        "convexity_block": True, "config": cfg.as_dict(), "mu": list(mu),
        "n_terms": n_terms, "degree_m": _jsonable_number(degree_m),
        "n_orthant_classes": len(groups),
        "orthant_classes": [[list(s) for s in g.orthants] for g, _ in groups],
        "basis_size": [len(g.basis) for g, _ in groups],
        "block_sizes": [[len(B) for B in g.blocks] for g, _ in groups],
        "n_margin_keys": [len(g.margin_keys) for g, _ in groups],
        "y_degree": [g.y_degree for g, _ in groups],
        "build_time_s": t_build}
    vw_blocks = list(kw["blocks"])
    n_vw = len(vw_blocks)

    def assemble(eps_scaled, eps_var):
        out = []
        for gi, (g, T) in enumerate(groups):
            out.extend(group_to_mosek_blocks(g, T, scale, eps_scaled, eps_var, f"C_cls{gi}"))
        return out

    eps_h = 0.0 if cfg.margin == "none" else float(cfg.eps_h)
    # Without any margin key (possible with margin="axis") the margin variable would appear in
    # no row and the "maximal margin" would be the cap; the max phase is skipped then.
    has_margin = any(g.margin_keys for g, _ in groups)
    rec["has_margin_keys"] = has_margin
    max_phase_status = None
    if cfg.eps_mode == "max" and cfg.margin != "none" and has_margin:
        cb = assemble(0.0, n_terms)
        r1 = _solve_direct_ext(n_terms=n_terms, blocks=vw_blocks + cb,
                               diag_indices=kw["diag_indices"],
                               scaled_epsilon=kw["scaled_epsilon"],
                               coefficient_scale=kw["coefficient_scale"], n_extra=1,
                               extra_lb=[None], extra_ub=[cfg.max_cap], extra_obj=[-1.0],
                               mosek_params=kw.get("mosek_params"), timeout=kw.get("timeout"))
        rec["max_phase"] = {k: v for k, v in r1.items() if k != "alpha"}
        max_phase_status = r1["status"]
        if r1.get("alpha") is not None:   # kept for diagnosis (also when eps* < 0)
            rec["max_phase_alpha_true"] = (np.asarray(r1["alpha"]) / scale).tolist()
        if r1["status"] in ("infeasible", "error") or not r1.get("extra"):
            rec.update(status=f"max_phase_{r1['status']}", eps_h=None,
                       solve_time_s=time.time() - t0)
            return md.DirectSolveOutcome(status="infeasible", alpha=None, objective=None,
                                         solve_time=time.time() - t0,
                                         message=f"convexity max phase: {r1['status']}"), rec
        # The margin column carries the factor ``scale`` (row: a.alpha_scaled - scale*e - <A,Q>
        # = 0), so the extra variable is the margin in TRUE units, exactly like ``eps_h`` in
        # the re-solve below (rhs ``eps_h * scale``). The research prototype divided by
        # ``scale`` once more, which is the same number only for coefficient_scale == 1 (the
        # value of every prototype run); corrected here on 2026-11-18.
        eps_star = float(r1["extra"][0])
        rec["eps_h_star"] = eps_star
        if eps_star <= 0.0:
            rec.update(status="convexity_margin_not_positive", eps_h=None,
                       solve_time_s=time.time() - t0)
            return md.DirectSolveOutcome(
                status="infeasible", alpha=None, objective=None, solve_time=time.time() - t0,
                message=f"max eps_H = {eps_star:.3e} <= 0: no SOS-convex design "
                        f"with a positive margin"), rec
        eps_h = cfg.max_fraction * eps_star
    cblocks = assemble(eps_h * scale, None)
    rec["eps_h"] = eps_h
    rec["n_cvx_psd_blocks"] = len(cblocks)
    rec["n_cvx_rows"] = sum(len(b.rows) for b in cblocks)
    rec["n_vw_psd_blocks"] = n_vw
    kw2 = dict(kw)
    kw2["blocks"] = vw_blocks + cblocks
    out = base_solve(**kw2)
    if (max_phase_status is not None and max_phase_status != "optimal"
            and out.status == "infeasible"):
        # The max phase did not reach optimality, so its margin is not a reliable number and
        # half of it may be unattainable. Before reporting "no design", try the fixed margin.
        rec["max_phase_fallback"] = {"reason": f"max phase status {max_phase_status}, re-solve "
                                               f"at half its margin infeasible",
                                     "eps_h_tried": eps_h, "eps_h_fixed": float(cfg.eps_h)}
        eps_h = float(cfg.eps_h)
        cblocks = assemble(eps_h * scale, None)
        rec["eps_h"] = eps_h
        kw2["blocks"] = vw_blocks + cblocks
        out = base_solve(**kw2)
    rec["status"] = out.status
    rec["message"] = out.message
    rec["solve_time_s"] = time.time() - t0
    rec["gram_min_eig_all"] = _f(out.gram_min_eig)
    rec["gram_residual_all"] = _f(out.gram_residual_l1)
    if out.grams is not None:
        cg = out.grams[n_vw:]
        rec["cvx_gram_min_eig"] = float(min(np.linalg.eigvalsh(Q).min() for Q in cg)) if cg else None
        vw = out.grams[:n_vw]
        rec["vw_gram_min_eig"] = float(min(np.linalg.eigvalsh(Q).min() for Q in vw)) if vw else None
        out.grams = out.grams[:n_vw]   # the bundle must never see convexity blocks
    return out, rec
