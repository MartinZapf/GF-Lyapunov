#!/usr/bin/env python3
"""Few-term convex GF Lyapunov function with short dyadic coefficients, certified (WP5, A3).

One command: for a system, rational gains and a disturbance bound, search (design level) for a
convex generalized-form Lyapunov function with as few terms as possible and short dyadic
coefficients, then certify the final rational function: exact decrease proof (X, EM, P) and
exact convexity proof for the identical function, both standard-library verifiers passing.

    python scripts/sparsify_convex.py --system twisting --gains r1=2,r2=3/2 --delta0 1/4
    python scripts/sparsify_convex.py --system pidsmc \
        --gains lambda1=27/10,lambda2=1069/200,lambda3=11/10 --delta0 11/20 --degrees 8 9

Stages (``gf_framework.convexity.sparsify``): automatic dyadic diagonal scaling, greedy backward
elimination (batch, then single terms) for several margin fractions and seeds, a one-term swap
move, rounding to significant / fractional bits with float pre-checks, certification of the
cheapest survivors. Supports and results are local minima of a greedy search, never proven
minimal. Exit 0 iff at least one function was certified.

Certification route (``certify_function``): ``certify_gain_point.py --v-row ROW --convex`` for
each exact decrease margin of ``--decrease-epsilon`` in turn (``--certify-route`` accepts
``auto`` and ``cli``, both meaning this route; the earlier route through the frozen research
prototype was removed). The decrease record and the companion convexity record are then
re-verified with the standard-library verifiers under a bare interpreter (``--bare-python``, run
with ``-I``) and both records are checked to hold exactly the searched function.

``--resume DIR`` is refused (exit 2) when the earlier run was for another system, gains, bound,
preset, degree set or library parity (read from its ``summary.json``).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import gzip
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
GF_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("MOSEKLM_LICENSE_FILE", str(GF_ROOT / "mosek.lic"))

from gf_framework.convexity import sparsify as sp  # noqa: E402

VC_SCRIPT = GF_ROOT / "verification" / "standalone" / "verify_certificate.py"
VCVX_SCRIPT = GF_ROOT / "verification" / "standalone" / "verify_convexity.py"
VWRAP_SCRIPT = GF_ROOT / "verification" / "standalone" / "verify_convex_certificate.py"
#: Interpreter for the standard-library re-verification. Set GF_BARE_PYTHON to a Python without
#: packages (for example a system interpreter); otherwise this interpreter runs with -I.
DEFAULT_BARE = os.environ.get("GF_BARE_PYTHON") or None
MAX_JOBS = 4


# ---------------------------------------------------------------------------
# Problem construction (the builders certify_gain_point uses)
# ---------------------------------------------------------------------------

def system_weights(system: str, gains: str, delta0: str, preset: Optional[str]) -> tuple:
    import certify_gain_point as cgp
    spec = cgp.build_gain_spec(system, [gains] if gains else [], [], [], delta0, preset)
    cfg = cgp.check_gain_names(spec)
    return tuple(int(r) for r in cfg["weights_r"])


def build_problem(system: str, gains: str, delta0: str, preset: Optional[str], parity: str,
                  M: int) -> sp.SearchProblem:
    import certify_gain_point as cgp
    spec = cgp.build_gain_spec(system, [gains] if gains else [], [], [], delta0, preset)
    cfg = cgp.check_gain_names(spec)
    verts = cgp.build_vertices(spec, cfg)
    lib = sp.build_library(M, verts.weights_r, verts.float_nominal, parity)
    return sp.SearchProblem(
        weights_r=tuple(verts.weights_r), degree_m=int(M), library=lib,
        nominal=verts.float_nominal, vertices=list(verts.floats),
        meta={"system": system, "gains": gains, "delta0": str(delta0), "preset": preset,
              "parity": parity, "weights_r": [int(r) for r in verts.weights_r],
              "n_vertices": len(verts.floats), "vertex_labels": list(verts.labels)})


# ---------------------------------------------------------------------------
# Certification (one function; switchable route)
# ---------------------------------------------------------------------------

def _run(cmd, timeout=None):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=str(GF_ROOT), env=env, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _read_json_any(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _signature(U) -> tuple:
    return (tuple(Fraction(w) for w in U["weights"]), Fraction(U["degree"]),
            tuple(sorted((tuple(Fraction(v) for v in a), tuple(ty), Fraction(c))
                         for c, a, ty in U["terms"] if Fraction(c) != 0)))


def _U_from_decrease_record(path) -> dict:
    V = _read_json_any(path)["V"]
    terms = []
    for t in V["terms"]:
        c = t["coefficient"]       # JSON number, hex-float string or exact rational string
        if isinstance(c, str) and c.strip().lower().lstrip("+-").startswith("0x"):
            c = Fraction(float.fromhex(c))
        else:
            c = Fraction(c)
        terms.append((c, tuple(Fraction(e) for e in t["exponents"]), tuple(t["term_types"])))
    return {"weights": [Fraction(w) for w in V["weights_r"]], "degree": Fraction(V["degree_m"]),
            "terms": terms}


def _Us_from_convexity_record(path) -> List[dict]:
    """The function(s) a convexity record states: for a companion gf_convex_certificate/1
    record the stated function and the function of the embedded convexity record; for a bare
    cvx_cert/1 record its function."""
    from gf_framework.convexity.prove import parse_U
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(d.get("schema", "")).startswith("gf_convex_certificate"):
        return [parse_U(d["function"])[0], parse_U(d["convexity_record"])[0]]
    return [parse_U(d)[0]]


def cli_has_convex() -> bool:
    try:
        text = (HERE / "certify_gain_point.py").read_text(encoding="utf-8")
    except OSError:
        return False
    return '"--convex"' in text


def _row_json(U, system, delta0) -> dict:
    row = {"system": system, "certified": True, "degree_used": int(U["degree"]),
           "n_terms": len(U["terms"]), "method": "sparsify_convex (fixed V)",
           "delta0": str(delta0), "weights_r": [int(w) for w in U["weights"]], "V_terms": []}
    for c, a, ty in U["terms"]:
        f = float(c)
        if Fraction(f) != Fraction(c):
            raise ValueError(f"coefficient {c} is not an exact float64")
        row["V_terms"].append({"coefficient": f, "exponents": [str(e) for e in a],
                               "term_types": list(ty)})
    return row


def _route_cli(U, out, label, system, gains, delta0, preset, eps_ladder, p_python):
    """certify_gain_point --v-row ROW --convex (the integrated route)."""
    import certify_gain_point as cgp
    tries = []
    if not eps_ladder:
        return False, {"run_dir": None,
                       "reason": "empty exact decrease margin ladder (--decrease-epsilon); "
                                 "nothing was tried"}, tries
    row_path = out / "fixedV_row.json"
    row_path.write_text(json.dumps(_row_json(U, system, delta0), indent=1), encoding="utf-8")
    d = None
    for eps in eps_ladder:
        d = out / f"cli_eps{eps:g}"
        argv = ["--system", system, "--delta0", str(delta0), "--v-row", str(row_path), "--convex",
                "--epsilon", repr(eps), "--out-dir", str(d), "--campaign-block", "CVX",
                "--stem-tag", f"{label}_fixedV", "--p-python", p_python]
        if gains:
            argv += ["--gains", gains]
        if preset:
            argv += ["--preset", preset]
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            code = cgp.main(argv)
        (out / f"cli_eps{eps:g}.log").write_text(buf.getvalue(), encoding="utf-8")
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        tries.append({"eps": eps, "exit_code": code, "status": run.get("status")})
        if code == 0 and run.get("status") == "certified_convex_and_emitted":
            return True, {"run_dir": str(d), "run": run}, tries
    return False, {"run_dir": str(d), "reason": "cli route did not certify"}, tries


def _find(pattern_dir: Path, suffix: str) -> List[Path]:
    return sorted(p for p in pattern_dir.rglob(f"*{suffix}"))


def certify_function(U, out_dir, label, *, system, gains, delta0, preset, eps_ladder,
                     route="auto", bare_python=None) -> dict:
    """The single certification entry point of the search. Certified iff the exact decrease
    proof and the exact convexity proof exist for U itself (both records checked to hold U)
    and both standard-library verifiers pass under the bare interpreter."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bare = str(bare_python) if bare_python else sys.executable
    bare_cmd = [bare, "-I"]
    if route not in ("auto", "cli"):
        raise ValueError(f"unknown certification route {route!r} (only 'auto' and 'cli')")
    if not cli_has_convex():
        res = {"route": "cli", "certified": False,
               "reason": "certify_gain_point.py has no --convex option"}
        return res
    used = "cli"
    res = {"route": used, "bare_python": bare, "decrease_epsilons": list(eps_ladder)}
    dec_record = cvx_record = None
    ok, info, tries = _route_cli(U, out, label, system, gains, delta0, preset, eps_ladder,
                                 bare)
    res.update(cli=tries)
    if not ok:
        res.update(certified=False, reason=info.get("reason") or "cli route did not certify",
                   time_s=round(time.time() - t0, 1))
        return res
    run_dir = Path(info["run_dir"])
    recs = [p for p in _find(run_dir, ".record.json.gz") if "portable" in p.parts]
    cvxs = _find(run_dir, ".convex.record.json")
    dec_record = recs[0] if recs else None
    cvx_record = cvxs[0] if cvxs else None
    res["run_dir"] = str(run_dir)
    # Independent re-checks: same function in both records; both stdlib verifiers, bare Python.
    checks = {}
    sigU = _signature(U)
    checks["decrease_record_holds_U"] = bool(dec_record) and \
        _signature(_U_from_decrease_record(dec_record)) == sigU
    checks["convexity_record_holds_U"] = bool(cvx_record) and all(
        _signature(Uc) == sigU for Uc in _Us_from_convexity_record(cvx_record))
    if dec_record:
        js = out / "bare_decrease_verification.json"
        code, log = _run(bare_cmd + [str(VC_SCRIPT), str(dec_record), "--json", str(js)])
        (out / "bare_decrease_verification.log").write_text(log, encoding="utf-8")
        verdict = json.loads(js.read_text(encoding="utf-8")).get("verdict") if js.exists() else None
        checks["decrease_verifier"] = {"returncode": code, "verdict": verdict}
    if cvx_record:
        # the companion: the wrapper verifier runs both stdlib verifiers and the binding check
        code, log = _run(bare_cmd + [str(VWRAP_SCRIPT), str(cvx_record)])
        (out / "bare_convex_certificate_verification.log").write_text(log, encoding="utf-8")
        checks["convexity_verifier"] = {
            "script": VWRAP_SCRIPT.name, "returncode": code,
            "verdict": "VERIFIED" if code == 0 and "CONVEX CERTIFICATE VERIFIED" in log
            else "FAILED", "tail": log.strip()[-300:]}
    res["checks"] = checks
    res["records"] = {"decrease": str(dec_record) if dec_record else None,
                      "convexity": str(cvx_record) if cvx_record else None}
    res["certified"] = bool(
        checks.get("decrease_record_holds_U") and checks.get("convexity_record_holds_U")
        and (checks.get("decrease_verifier") or {}).get("returncode") == 0
        and (checks.get("decrease_verifier") or {}).get("verdict") == "VERIFIED"
        and (checks.get("convexity_verifier") or {}).get("verdict") == "VERIFIED")
    res["time_s"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

_W = {"lock": None, "problems": {}}


def _init_worker(lock, license_path):
    _W["lock"] = lock
    if license_path:
        os.environ["MOSEKLM_LICENSE_FILE"] = license_path


def _problem(pargs, M) -> sp.SearchProblem:
    key = (tuple(pargs), int(M))
    if key not in _W["problems"]:
        _W["problems"][key] = build_problem(*pargs, int(M))
    return _W["problems"][key]


def _log(out_dir):
    return sp.JsonlLog(out_dir, _W["lock"])


def job_scale(a):
    pargs, M, e, epsilons, cvx, out_dir = a
    pr = _problem(pargs, M)
    return sp.evaluate_scale(pr, e, epsilons, cvx, _log(out_dir), tag=f"M{M}")


def job_eliminate(a):
    pargs, M, e, eps, frac, seed, eps_full, sigma, cvx, out_dir, deadline = a
    job = f"M{M}|f{frac}_s{seed}"
    try:
        pr = _problem(pargs, M)
        return sp.eliminate(pr, e, eps, frac, seed, eps_full, sigma=sigma, convexity=cvx,
                            log=_log(out_dir), job=job, deadline=deadline)
    except Exception as exc:  # noqa: BLE001
        import traceback
        _log(out_dir)("eliminate.jsonl", {"job": job, "event": "ERROR", "error": repr(exc),
                                          "tb": traceback.format_exc()[-1500:]})
        return None


def job_swap(a):
    pargs, row, cvx, max_solves, out_dir, deadline = a
    job = f"M{row['M']}|{row['job'].split('|')[-1]}_swap"
    try:
        pr = _problem(pargs, row["M"])
        return sp.swap(pr, row, convexity=cvx, max_solves=max_solves, log=_log(out_dir),
                       job=job, deadline=deadline)
    except Exception as exc:  # noqa: BLE001
        import traceback
        _log(out_dir)("swap.jsonl", {"job": job, "event": "ERROR", "error": repr(exc),
                                     "tb": traceback.format_exc()[-1500:]})
        return None


def job_certify(a):
    pargs, row, cvx, certifier, kw, out_dir, deadline = a
    job = f"M{row['M']}|{row['job'].split('|')[-1]}"
    try:
        pr = _problem(pargs, row["M"])
        return sp.certify_candidate(pr, row, certifier, Path(out_dir) / "certified_runs",
                                    convexity=cvx, log=_log(out_dir), job=job,
                                    deadline=deadline, **kw)
    except Exception as exc:  # noqa: BLE001
        import traceback
        _log(out_dir)("certify.jsonl", {"job": job, "event": "ERROR", "error": repr(exc),
                                        "tb": traceback.format_exc()[-1500:]})
        return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _floats(text):
    return [float(v) for v in str(text).split(",") if v.strip()]


def _ints(text):
    return [int(v) for v in str(text).split(",") if v.strip()]


def _parse_scale(text, steps) -> List[int]:
    e = []
    for j, v in enumerate(str(text).split(",")):
        q = Fraction(v.strip())
        if q <= 0 or not sp.is_dyadic(q) or (q.numerator & (q.numerator - 1)) != 0:
            raise SystemExit(f"--scale: {v} is not a power of two")
        ej = q.numerator.bit_length() - q.denominator.bit_length()
        if j == 0 and ej != 0:
            raise SystemExit("--scale: s_1 must be 1")
        if j > 0 and steps[j] and ej % steps[j]:
            raise SystemExit(f"--scale: s_{j + 1} = 2^{ej} is off the exact lattice "
                             f"(exponent must be a multiple of {steps[j]})")
        e.append(ej)
    return e


def run_identity(args) -> dict:
    """What a resumed run must share with the earlier one: system, gains, bound, preset,
    degree set and library parity (gains and bound compared as exact rationals)."""
    gains = args.gains if isinstance(args.gains, (list, tuple)) else [args.gains]
    gmap = {}
    for item in ",".join(str(g) for g in gains if g).split(","):
        if item.strip():
            name, _, value = item.partition("=")
            try:
                gmap[name.strip()] = str(Fraction(value.strip()))
            except (ValueError, ZeroDivisionError):
                gmap[name.strip()] = value.strip()
    try:
        delta0 = str(Fraction(str(args.delta0)))
    except (ValueError, ZeroDivisionError):
        delta0 = str(args.delta0)
    degrees = [str(d) for d in args.degrees]
    ident = {"system": args.system, "gains": dict(sorted(gmap.items())), "delta0": delta0,
             "preset": args.preset, "parity": args.parity, "degrees": degrees}
    if degrees == ["auto"]:
        ident["auto_degree_set"] = {"max_degree": int(args.max_degree),
                                    "extra_degrees": int(args.extra_degrees)}
    return ident


def check_resume(args) -> Optional[str]:
    """None if ``--resume DIR`` is for the same problem, else the reason to refuse."""
    path = Path(args.resume) / "summary.json"
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"--resume {args.resume}: cannot read {path.name} of the earlier run ({exc})"
    eargs = earlier.get("args")
    if not isinstance(eargs, dict):
        return f"--resume {args.resume}: {path.name} has no 'args'"
    try:
        then = run_identity(argparse.Namespace(**{**vars(build_parser().parse_args(
            ["--system", str(eargs.get("system"))])), **eargs}))
    except (TypeError, ValueError, AttributeError) as exc:
        return f"--resume {args.resume}: cannot read the earlier run's problem ({exc})"
    now = run_identity(args)
    diff = sorted(k for k in set(now) | set(then) if now.get(k) != then.get(k))
    if diff:
        return (f"--resume {args.resume}: the earlier run was for another problem ("
                + "; ".join(f"{k}: earlier {then.get(k)!r}, now {now.get(k)!r}" for k in diff)
                + ")")
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--gains", action="append", default=[],
                    help="name=RATIONAL,... (repeatable; joined)")
    ap.add_argument("--delta0", default="0")
    ap.add_argument("--preset", choices=("flagship", "benchmark"), default=None)
    ap.add_argument("--degrees", nargs="+", default=["auto"],
                    help="degrees to search, or 'auto' (lowest degree whose full convex library "
                         "is feasible, plus --extra-degrees)")
    ap.add_argument("--extra-degrees", type=int, default=1)
    ap.add_argument("--max-degree", type=int, default=12)
    ap.add_argument("--design-epsilon", default="1e-4,1e-6",
                    help="design margin ladder (first feasible on the full library is used)")
    ap.add_argument("--max-bits", type=int, default=8,
                    help="largest number of significant bits tried in rounding")
    ap.add_argument("--max-frac-bits", type=int, default=8,
                    help="largest number of fractional bits (common denominator) tried")
    ap.add_argument("--fracs", default="0.3,0.1,0.03",
                    help="elimination thresholds as fractions of the full-library eps_H*")
    ap.add_argument("--seeds", default="0,1,2",
                    help="elimination seeds (0 = deterministic |coef| order)")
    ap.add_argument("--sigma", type=float, default=0.7)
    ap.add_argument("--scale", default=None,
                    help="explicit printing scale s_1,...,s_n (powers of two, s_1 = 1); "
                         "default: chosen automatically")
    ap.add_argument("--scale-range", type=int, default=3,
                    help="scale grid: |log2 s_j| <= this (default 3, the prototype's range)")
    ap.add_argument("--scale-climb", action="store_true",
                    help="continue with a hill climb beyond the grid (up to twice the range); "
                         "off by default: eps_H* tends to grow without bound toward extreme "
                         "scalings, which only makes the printed coefficients large")
    ap.add_argument("--parity", choices=("even", "all"), default="even")
    ap.add_argument("--top-k", type=int, default=6, help="distinct supports to certify")
    ap.add_argument("--swap-k", type=int, default=5, help="supports to try the swap move on")
    ap.add_argument("--swap-max-solves", type=int, default=1500)
    ap.add_argument("--max-exact", type=int, default=3,
                    help="exact certification attempts per support")
    ap.add_argument("--decrease-epsilon", default="1e-6,1e-8,1e-10",
                    help="exact decrease margin ladder of the fixed-V proof")
    ap.add_argument("--certify-route", choices=("auto", "cli"), default="auto",
                    help="both values mean certify_gain_point.py --v-row ROW --convex")
    ap.add_argument("--bare-python", default=DEFAULT_BARE,
                    help="interpreter for the standard-library re-verification (run with -I; "
                         "default: $GF_BARE_PYTHON, else this interpreter)")
    ap.add_argument("--time-budget", type=float, default=7200.0, help="seconds")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--jobs", type=int, default=3, help=f"worker processes (at most {MAX_JOBS})")
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--recentre-factors", default="100,10",
                    help="before rounding, re-solve each support at these multiples of its "
                         "design margin (larger decrease headroom survives coarser rounding)")
    ap.add_argument("--resume", default=None, metavar="DIR",
                    help="skip scale/elimination/swap: take the 'final' supports from the "
                         "eliminate.jsonl and swap.jsonl of an earlier run directory")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_start = time.time()
    deadline = t_start + float(args.time_budget)
    gains = ",".join(args.gains)
    jobs = max(1, min(int(args.jobs), MAX_JOBS))
    out = Path(args.out_dir or (Path.cwd() / "sparsify_convex_runs" /
                                f"{args.system}_{time.strftime('%Y%m%d-%H%M%S')}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pargs = (args.system, gains, str(args.delta0), args.preset, args.parity)
    epsilons = _floats(args.design_epsilon)
    cvx = sp.default_convexity()
    fracs, seeds = _floats(args.fracs), _ints(args.seeds)
    dec_eps = _floats(args.decrease_epsilon)
    license_path = os.environ.get("MOSEKLM_LICENSE_FILE", "")
    certifier = functools.partial(certify_function, system=args.system, gains=gains,
                                  delta0=str(args.delta0), preset=args.preset,
                                  eps_ladder=dec_eps, route=args.certify_route,
                                  bare_python=args.bare_python)
    summary = {"schema": sp.SCHEMA, "argv": list(sys.argv[1:] if argv is None else argv),
               "args": vars(args), "jobs": jobs, "convexity": cvx, "out_dir": str(out),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "random": {"eliminate": "numpy default_rng(1000 + seed), seeds " + str(seeds),
                          "float_check": "numpy default_rng(3), 150000 samples"},
               "wording": "certified = both exact proofs for the identical rational function "
                          "and both standard-library verifiers pass; supports are local minima "
                          "of a greedy search, never proven minimal"}

    def say(msg):
        print(f"[sparsify {time.time() - t_start:7.0f}s] {msg}", flush=True)

    def write_summary():
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str),
                                          encoding="utf-8")

    summary["problem_identity"] = run_identity(args)
    if args.resume:
        why = check_resume(args)
        if why:
            print(f"[sparsify] REFUSED: {why}", file=sys.stderr, flush=True)
            summary["outcome"] = "resume_refused"
            summary["refusal"] = why
            if out != Path(args.resume).resolve():   # never overwrite the earlier summary
                write_summary()
            return 2
    say(f"{args.system} gains {gains or args.preset} delta0 {args.delta0}; out {out}; "
        f"{jobs} worker(s)")
    ctx = mp.get_context("spawn")
    lock = ctx.Lock()
    finals, swaps, certs = [], [], []
    with ctx.Pool(jobs, initializer=_init_worker, initargs=(lock, license_path)) as pool:
        # ---- scale and degrees -------------------------------------------------
        def scale_for(M):
            pr = build_problem(*pargs, M)
            steps = sp.scale_lattice_steps(pr.library, pr.n)
            if args.scale:
                e0 = tuple(_parse_scale(args.scale, steps))
                rows = pool.map(job_scale, [(pargs, M, e0, epsilons, cvx, str(out))])
            else:
                grid = sp.scale_grid(steps, args.scale_range)
                rows = pool.map(job_scale, [(pargs, M, e, epsilons, cvx, str(out)) for e in grid])
                seen = {tuple(r["e"]) for r in rows}
                cap = 2 * args.scale_range
                for _ in range(8 if args.scale_climb else 0):
                    feas = [r for r in rows if r["feasible"]]
                    if not feas:
                        break
                    best = max(feas, key=lambda r: r["eps_h_star"])
                    nb = [e for e in sp.scale_neighbours(best["e"], steps, cap) if e not in seen]
                    if not nb:
                        break
                    seen.update(nb)
                    new = pool.map(job_scale, [(pargs, M, e, epsilons, cvx, str(out)) for e in nb])
                    rows += new
                    if not any(r["feasible"] and r["eps_h_star"] > best["eps_h_star"]
                               for r in new):
                        break
            feas = [r for r in rows if r["feasible"]]
            best = max(feas, key=lambda r: r["eps_h_star"]) if feas else None
            rec = {"M": M, "n_lib": len(pr.library), "lattice_steps": steps,
                   "n_points": len(rows), "chosen": best}
            sp.JsonlLog(out, lock)("scale.jsonl", {"event": "chosen", **rec})
            say(f"M={M}: library {len(pr.library)} terms, {len(rows)} scale point(s); chosen "
                + (f"s={best['s']} eps={best['design_epsilon']:g} eps_H*={best['eps_h_star']:.4g}"
                   if best else "none feasible"))
            return rec

        scales = []
        if args.resume:
            for name, dest in (("eliminate.jsonl", finals), ("swap.jsonl", swaps)):
                p = Path(args.resume) / name
                if p.exists():
                    dest += [r for r in (json.loads(l) for l in
                                         p.read_text(encoding="utf-8").splitlines() if l.strip())
                             if r.get("event") == "final"]
            summary["resumed_from"] = str(Path(args.resume).resolve())
            say(f"resume: {len(finals)} elimination and {len(swaps)} swap support(s) from "
                f"{args.resume}")
        elif args.degrees == ["auto"]:
            M = max(system_weights(*pargs[:4])) + 1
            first = None
            while M <= args.max_degree and time.time() < deadline:
                rec = scale_for(M)
                if rec["chosen"]:
                    scales.append(rec)
                    first = M if first is None else first
                if first is not None and M >= first + args.extra_degrees:
                    break
                M += 1
        else:
            for M in [int(v) for v in args.degrees]:
                rec = scale_for(M)
                if rec["chosen"]:
                    scales.append(rec)
        summary["scales"] = scales
        write_summary()
        if not scales and not args.resume:
            say("no degree has a feasible convex design on the full library")
            summary["outcome"] = "no_feasible_design"
            write_summary()
            return 1
        # ---- elimination ---------------------------------------------------------
        ejobs = []    # empty when resuming (no scales)
        for rec in scales:
            b = rec["chosen"]
            for frac in fracs:
                for seed in seeds:
                    ejobs.append((pargs, rec["M"], b["e"], b["design_epsilon"], frac, seed,
                                  b["eps_h_star"], args.sigma, cvx, str(out), deadline))
        ejobs.sort(key=lambda j: (j[1], -j[4]))
        say(f"elimination: {len(ejobs)} job(s)")
        for r in pool.imap_unordered(job_eliminate, ejobs):
            if r:
                finals.append(r)
                say(f"  eliminate {r['job']}: {r['n_terms']} terms, eps_H*={r['eps_h_star']:.3g}, "
                    f"{r['n_solve']} solves" + (f" ({r['stopped']})" if r.get("stopped") else ""))
        summary["eliminate"] = [{k: r[k] for k in ("job", "M", "n_terms", "eps_h_star", "n_solve",
                                                    "support")} for r in finals]
        write_summary()
        # ---- swap -----------------------------------------------------------------
        if not args.no_swap and not args.resume and time.time() < deadline:
            starts = sp.distinct_supports(finals, args.swap_k)
            say(f"swap: {len(starts)} start support(s) {[s['n_terms'] for s in starts]}")
            for r in pool.imap_unordered(job_swap, [(pargs, s, cvx, args.swap_max_solves,
                                                     str(out), deadline) for s in starts]):
                if r:
                    swaps.append(r)
                    say(f"  swap {r['job']}: {r['n_terms']} terms (from {r['from']})")
        summary["swap"] = [{k: r[k] for k in ("job", "M", "n_terms", "eps_h_star", "support",
                                               "from")} for r in swaps]
        write_summary()
        # ---- rounding and certification -------------------------------------------
        cands = sp.distinct_supports(finals + swaps, args.top_k)
        groups = sorted({c["n_terms"] for c in cands})
        kw = {"max_bits": args.max_bits, "max_frac_bits": args.max_frac_bits,
              "max_exact": args.max_exact,
              "recentre_factors": tuple(_floats(args.recentre_factors))}
        for n in groups:
            if time.time() > deadline:
                say("time budget exhausted before certification finished")
                break
            grp = [c for c in cands if c["n_terms"] == n]
            say(f"certify: {len(grp)} support(s) with {n} terms")
            got = [r for r in pool.map(job_certify, [(pargs, c, cvx, certifier, kw, str(out),
                                                      deadline) for c in grp]) if r]
            for r in got:
                say(f"  CERTIFIED {r['job']}: {r['n_terms']} terms, {r['max_sig_bits']} sig bits, "
                    f"{r['max_frac_bits']} frac bits, s={r['s']}")
            certs += got
            if got:
                break
    best = sorted(certs, key=lambda r: (r["n_terms"], r["max_sig_bits"], r["max_frac_bits"]))
    summary["certified"] = [{k: r[k] for k in ("job", "M", "n_terms", "max_sig_bits",
                                               "max_frac_bits", "s", "result_dir", "printed_z")}
                            for r in best]
    summary["best_uncertified_support"] = (sp.distinct_supports(finals + swaps, 1) or [None])[0]
    summary["total_time_s"] = round(time.time() - t_start, 1)
    if best:
        b = best[0]
        summary["outcome"] = "certified"
        summary["best"] = {**{k: b[k] for k in ("M", "e", "s", "n_terms", "max_sig_bits",
                                                 "max_frac_bits", "support", "terms_z", "terms_x",
                                                 "printed_z", "result_dir")},
                           "records": b["certification"].get("records"),
                           "route": b["certification"].get("route")}
        (out / "printed.json").write_text(json.dumps(
            {"schema": sp.SCHEMA, "statement": "U(x) = U_z(x_1/s_1, ..., x_n/s_n), s_j = 2^{e_j}; "
             "both exact proofs are for U in the original coordinates and gains",
             "system": args.system, "gains": gains, "preset": args.preset,
             "delta0": str(args.delta0), **summary["best"],
             "search_logs": {n: str(out / n) for n in ("scale.jsonl", "eliminate.jsonl",
                                                       "swap.jsonl", "certify.jsonl")}},
            indent=1, default=str), encoding="utf-8")
        say(f"BEST certified: M={b['M']}, {b['n_terms']} terms, {b['max_sig_bits']} sig bits, "
            f"{b['max_frac_bits']} frac bits, s={b['s']}")
        say(f"U_z = {b['printed_z']}")
    else:
        summary["outcome"] = "nothing_certified"
        say("nothing certified")
    write_summary()
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
