"""The scaled route of ``certify_gain_point.py --convex`` (integration plan WP4).

When the original coordinates do not give both proofs at a degree, the same degree is tried
for a SCALED copy of the system, ``z_j = c^{p_j} x_j`` with a time scaling. The scaled system
is the same system at other gains and another disturbance bound
(``gf_framework.convexity.scaling``), and its design problem is far better conditioned: for the
PID-like loop at degree 8 the maximal convexity margin of the design rises from 6e-5 to 0.26.

Everything here is automatic:

1. the scaling direction is derived from the exact equations (no table per system);
2. the parameter ``c`` is chosen by balancing the diagonal coefficients of a probe design and
   rounded to a simple rational; the rule is iterated in the scaled coordinates;
3. the unchanged CLI certifies the scaled system (decrease record, convexity record, wrapper
   verifier), with ``--convex-scaling off``;
4. the companion record receives a ``scaling_equivalence`` section (the original gains and
   bound, the map, and the function carried back to the original coordinates), and the
   standard-library wrapper verifier re-checks, exactly, that the verified system is the
   original one in other coordinates.

What is then certified is stated by the verifier line: the ORIGINAL system at the ORIGINAL
bound, "via scaling" of the verified scaled system.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional

SCRIPTS = Path(__file__).resolve().parent
GF_ROOT = SCRIPTS.parent
WRAPPER = GF_ROOT / "verification" / "standalone" / "verify_convex_certificate.py"
EQUIVALENCE_SCHEMA = "gf_scaling_equivalence/1"
MAX_BALANCE_ITERATIONS = 3


def _qs(x: Fraction) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _gains_text(gains: Dict[str, Fraction]) -> str:
    return ",".join(f"{n}={_qs(v)}" for n, v in gains.items())


def _diagonal(V) -> Dict[int, float]:
    out = {}
    for t in V.terms:
        nz = [j for j, e in enumerate(t.exponents) if Fraction(str(e)) != 0]
        if len(nz) == 1:
            out[nz[0]] = float(t.coefficient)
    return out


def applicability(spec) -> Optional[str]:
    """None if the scaled route can be tried for this gain point, else the reason."""
    if spec.brackets or spec.box:
        return "the gain point has brackets or a box; the scaling needs rational gains"
    return None


def run_scaled_attempt(cgp, *, spec, verts, args, m: int, out_root: Path, gate_solver,
                       log=print) -> dict:
    """One degree through the scaled route. Returns a record with ``status`` in
    {"certified_convex", "not_applicable", "identity", "no_probe_design", "not_certified",
    "equivalence_failed", "verifier_failed"}; never raises for an ordinary negative. On
    "verifier_failed" the companion is restored to its bytes before the ``scaling_equivalence``
    section was added and ``*.function_original.json`` is removed
    (``equivalence_rolled_back``)."""
    from gf_framework.convexity import record as crec  # noqa: PLC0415
    from gf_framework.convexity import scaling as sc  # noqa: PLC0415

    t0 = time.time()
    rec: dict = {"m": m, "route": "scaled"}
    reason = applicability(spec)
    if reason:
        return {**rec, "status": "not_applicable", "detail": reason}
    system = spec.system
    cfg = cgp.check_gain_names(spec)
    gains = {n: Fraction(v) for n, v in spec.rational.items()}
    scalable = [n for n in cfg["gain_names"] if n in gains]
    delta0 = Fraction(spec.delta0)

    def build(g, d):
        s = cgp.build_gain_spec(system, [_gains_text(g)], [], [], _qs(d), None)
        return s, cgp.build_vertices(s, cgp.check_gain_names(s))

    try:
        directions = sc.derive_scaling_directions(lambda g, d: build(g, d)[1].exact, gains,
                                                  delta0, scalable=scalable)
    except (sc.ScalingError, cgp.TBRefusal) as exc:
        return {**rec, "status": "not_applicable", "detail": f"no scaling direction: {exc}"}
    if not directions:
        return {**rec, "status": "not_applicable",
                "detail": "the equations admit no scaling besides their symmetries"}
    direction = directions[0]
    rec["direction"] = direction.as_dict()
    rec["n_directions"] = len(directions)

    # -- the parameter ------------------------------------------------------
    def probe(c: Fraction):
        """Diagonal coefficients of a design at parameter c. Only rough numbers are needed,
        but they should come from a design WITH the convexity constraint: designs without it
        are balanced by a noticeably different parameter (3/4 instead of 2/3 for the PID-like
        loop, and 3/4 is not good enough at degree 13). Order of the attempts:

        1. this degree at the stated bound, with the constraint;
        2. HALF the bound, with the constraint, degrees from the lowest one upwards (a convex
           function exists at a much lower degree there, and the scale of the system does not
           depend on the bound);
        3. the stated bound without the constraint, degrees from the lowest one upwards.

        Low degrees are solved or refuted in a second; in badly scaled coordinates the solver
        returns nothing usable at high degree, which is the reason this route exists. At each
        attempt the run's design margins are tried, then the default ladder."""
        g2 = direction.scaled_gains(gains, c)
        margins = list(dict.fromkeys(list(args.convex_epsilon_ladder)
                                     + list(cgp.DEFAULT_CONVEX_DESIGN_EPSILONS)))
        lowest = max(int(r) for r in verts.weights_r) + 1
        plan = [(m, True, Fraction(1))]
        if delta0 != 0:
            plan += [(k, True, Fraction(1, 2)) for k in range(lowest, m + 1)]
        plan += [(k, False, Fraction(1)) for k in range(lowest, m + 1)]
        built = {}
        tried = []
        for degree, convex, bound_factor in plan:
            if bound_factor not in built:
                built[bound_factor] = build(g2, direction.scaled_bound(delta0 * bound_factor, c))
            s2, v2 = built[bound_factor]
            for eps in margins:
                a2 = cgp.replace_namespace(args, design_epsilon=eps, sparsify=None, convex=convex)
                try:
                    V, drec, res = cgp.run_design(s2, v2, degree, a2, gate_solver)
                except Exception as exc:  # noqa: BLE001 - a probe never stops the run
                    V, drec, res = None, {"status": f"error:{type(exc).__name__}: {exc}"[:200]}, None
                tried.append({"degree": degree, "with_convexity_constraint": convex,
                              "bound_factor": _qs(bound_factor), "design_epsilon": eps,
                              "status": drec.get("status"),
                              "solver_status": drec.get("solver_status")})
                if V is not None:
                    star = (getattr(res, "convexity", None) or {}).get("eps_h_star")
                    return {"degree": degree, "with_convexity_constraint": convex,
                            "bound_factor": _qs(bound_factor), "design_epsilon": eps,
                            "diagonal": _diagonal(V), "eps_h_star": star, "tried": tried}
        return {"tried": tried}

    trace: List[dict] = []
    forced = getattr(args, "convex_scaling_c", None)
    if forced:
        c = Fraction(str(forced))
        if c <= 0:
            return {**rec, "status": "not_applicable", "detail": "--convex-scaling-c must be > 0"}
        rec["parameter_source"] = "--convex-scaling-c"
    else:
        c = Fraction(1)
        for it in range(MAX_BALANCE_ITERATIONS):
            p = probe(c)
            if "diagonal" not in p:
                trace.append({"c": _qs(c), **p})
                break
            factor = sc.balance_parameter(direction, p["diagonal"], p["degree"],
                                          verts.weights_r)
            c_new = sc.simple_rational(float(c) * factor)
            trace.append({"c": _qs(c), **p, "balance_factor": factor, "c_next": _qs(c_new)})
            log(f"[TB] m={m}: scaling probe at c={_qs(c)} (degree {p['degree']}, bound x "
                f"{p['bound_factor']}, "
                f"{'with' if p['with_convexity_constraint'] else 'without'} the convexity "
                f"constraint): diagonal {[float('%.3g' % p['diagonal'][j]) for j in sorted(p['diagonal'])]}"
                f" -> c={_qs(c_new)}")
            if c_new == c:
                break
            c = c_new
        rec["parameter_source"] = "diagonal balance"
        rec["balance_trace"] = trace
        if not any("diagonal" in t for t in trace):
            return {**rec, "status": "no_probe_design",
                    "detail": "no design with or without the convexity constraint at this "
                              "degree in the original coordinates; no parameter to choose",
                    "time_s": round(time.time() - t0, 2)}
    rec["parameter_c"] = _qs(c)
    if c == 1:
        return {**rec, "status": "identity",
                "detail": "the balanced parameter is 1: the scaled route equals the direct one",
                "time_s": round(time.time() - t0, 2)}

    # -- certify the scaled system with the unchanged CLI ---------------------
    g2 = direction.scaled_gains(gains, c)
    d2 = direction.scaled_bound(delta0, c)
    sub = out_root / f"m{m}_scaled_c{c.numerator}_{c.denominator}"
    argv = ["--system", system, "--gains", _gains_text({n: g2[n] for n in scalable}),
            "--delta0", _qs(d2), "--degrees", str(m), "--convex", "--convex-scaling", "off",
            "--convex-max-k", str(args.convex_max_k),
            "--convex-design-epsilons", *[repr(float(e)) for e in args.convex_epsilon_ladder],
            "--margin-policy", args.margin_policy, "--jobs", str(args.jobs),
            "--witness-solver", str(args.witness_solver),
            "--fallback-solver", str(args.fallback_solver or ""),
            "--campaign-block", str(args.campaign_block), "--out-dir", str(sub)]
    if args.convex_config:
        argv += ["--convex-config", args.convex_config]
    if args.p_python:
        argv += ["--p-python", args.p_python]
    if args.stem_tag:
        argv += ["--stem-tag", f"{args.stem_tag}_scaled"]
    if getattr(args, "allow_frozen_root", False):
        argv += ["--allow-frozen-root"]
    if getattr(args, "provenance_json", None):
        argv += ["--provenance-json", str(args.provenance_json)]
    rec["scaled"] = {"gains": {n: _qs(v) for n, v in g2.items()}, "delta0": _qs(d2),
                     "dir": sub.name, "argv": argv}
    log(f"[TB] m={m}: scaled route, c={_qs(c)}: gains {_gains_text({n: g2[n] for n in scalable})}"
        f", delta0 {_qs(d2)} -> {sub.name}")
    code = cgp.main(argv)
    try:
        sub_run = json.loads((sub / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sub_run = {}
    rec["scaled"]["exit_code"] = code
    rec["scaled"]["status"] = sub_run.get("status")
    rec["scaled"]["stage_label"] = sub_run.get("stage_label")
    rec["scaled"]["citable_chain"] = sub_run.get("citable_chain")
    if code != 0 or sub_run.get("status") != "certified_convex_and_emitted":
        return {**rec, "status": "not_certified", "time_s": round(time.time() - t0, 2)}

    # -- the equivalence -------------------------------------------------------
    companion_path = sub / sub_run["convexity"]["companion"]
    original_bytes = companion_path.read_bytes()
    # The nested run.json records this "before" value; the file changes below.
    rec["scaled"]["companion_sha256_before_equivalence"] = cgp.sha256_of(companion_path)
    companion = json.loads(original_bytes.decode("utf-8"))
    decrease_path = companion_path.parent / companion["decrease_record"]["file"]
    _, _, decrease = crec.read_record(decrease_path)
    U_z = crec.function_from_decrease_record(decrease)
    try:
        _, v2 = build(g2, d2)
        check = sc.check_equivalence(verts.exact, v2.exact, direction, c)
        U_x = sc.map_function(U_z, direction, c)
    except sc.ScalingError as exc:
        return {**rec, "status": "equivalence_failed", "detail": str(exc),
                "time_s": round(time.time() - t0, 2)}
    equivalence = {
        "schema": EQUIVALENCE_SCHEMA, "system": system,
        "original": {"gains": {n: _qs(v) for n, v in gains.items()}, "delta0": _qs(delta0)},
        "scaled": {"gains": {n: _qs(v) for n, v in g2.items()}, "delta0": _qs(d2)},
        "direction": direction.as_dict(), "parameter_c": _qs(c),
        "function_original": crec.U_to_json(U_x),
        "statement": "the system of the decrease record is the original system in the "
                     "coordinates z_j = c^{p_j} x_j with dt = c^{q} dtau; function_original(x) "
                     "= U(c^{p} x) for the certified function U of the companion, and is a "
                     "convex strict Lyapunov function of the original system at the original "
                     "bound",
        "package_check": check,
    }
    companion["scaling_equivalence"] = equivalence
    companion_path.write_text(json.dumps(companion, indent=1), encoding="utf-8")
    function_original_path = companion_path.parent / (
        companion_path.name.replace(".convex.record.json", "") + ".function_original.json")
    function_original_path.write_text(json.dumps(crec.U_to_json(U_x), indent=1),
                                      encoding="utf-8")
    rec["scaled"]["companion_sha256_after_equivalence"] = cgp.sha256_of(companion_path)

    py = args.p_python or sys.executable
    try:
        proc = subprocess.run([py, "-I", "-X", "utf8", str(WRAPPER), str(companion_path),
                               "--json"], capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
    except OSError as exc:  # the interpreter could not be started: not verified
        proc = subprocess.CompletedProcess([py], 127, "", f"{type(exc).__name__}: {exc}")
    try:
        verdict = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        verdict = {"verdict": "FAILED", "line": (proc.stdout + proc.stderr)[-400:]}
    rec["verifier"] = {"python": py, "returncode": proc.returncode, **verdict}
    rec["companion"] = str(companion_path.relative_to(out_root).as_posix())
    rec["companion_sha256"] = cgp.sha256_of(companion_path)
    rec["n_terms"] = len(U_x["terms"])
    rec["time_s"] = round(time.time() - t0, 2)
    ok = proc.returncode == 0 and verdict.get("verdict") == "VERIFIED" \
        and "scaling" in (verdict.get("checks") or {})
    rec["status"] = "certified_convex" if ok else "verifier_failed"
    if ok:
        rec["certified_degree"] = m
    if not ok:
        # No file on disk may claim an equivalence that was not verified: put the companion
        # back as the nested run wrote it and remove the carried-back function.
        companion_path.write_bytes(original_bytes)
        if function_original_path.exists():
            function_original_path.unlink()
        rec["equivalence_rolled_back"] = {
            "companion_restored": True,
            "companion_sha256": cgp.sha256_of(companion_path),
            "removed": str(function_original_path.relative_to(out_root).as_posix())}
        rec["companion_sha256"] = rec["equivalence_rolled_back"]["companion_sha256"]
    return rec
