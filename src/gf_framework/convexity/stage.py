"""The convexity stage of the certification chain (opt-in).

After the decrease chain D -> X -> EM -> P has written and verified a portable decrease record,
:func:`run_convexity_stage` proves convexity of the SAME rational function and binds the two:

1. read U exactly from the decrease record's ``V`` (:mod:`.record`);
2. prove U convex in exact arithmetic (:func:`gf_framework.convexity.prove.prove`);
3. if the prover certifies, write the companion ``<stem>.convex.record.json`` next to the
   decrease record (schema ``gf_convex_certificate/1``);
4. run ``verification/standalone/verify_convex_certificate.py`` on it in a subprocess (it
   re-runs the decrease verifier, the convexity verifier and the binding checks).

Status: ``certified_convex`` only if step 4 passes; ``convexity_refused`` when the prover does
not certify (no companion is written; the prover's record and its sampled diagnosis go to
``<stem>.convex.refused.json``); ``verifier_failed`` when the companion exists but the
standalone check fails. A rerun into the same directory removes the file of the other outcome
(an older refusal file when a companion is written, an older companion on refusal) and lists
it under ``removed_stale``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Union

from gf_framework.convexity import record as cr
from gf_framework.convexity._mosek_env import GF_ROOT

__all__ = ["run_convexity_stage", "WRAPPER_VERIFIER", "STATUS_CERTIFIED", "STATUS_REFUSED",
           "STATUS_VERIFIER_FAILED"]

WRAPPER_VERIFIER = GF_ROOT / "verification" / "standalone" / "verify_convex_certificate.py"
STATUS_CERTIFIED = "certified_convex"
STATUS_REFUSED = "convexity_refused"
STATUS_VERIFIER_FAILED = "verifier_failed"
REFUSED_SUFFIX = ".convex.refused.json"


def _diagnosis(rec: dict) -> dict:
    """The prover's refusal in a few fields (the full record is written to disk)."""
    out = {"prover_status": rec.get("status"), "status_detail": rec.get("status_detail"),
           "attempts": [{k: a.get(k) for k in ("s", "multiplier_k", "block_sizes",
                                                "lambda_float", "status")}
                        for a in rec.get("attempts", [])]}
    diag = (rec.get("sampled_diagnosis") or {}).get("minimum")
    if diag:
        out["sampled_diagnosis"] = {
            k: diag.get(k) for k in ("min_normalized_eig", "s", "x", "min_jacobi_eig",
                                     "x_at_min_jacobi", "n_reliably_negative_points")}
        out["sampled_diagnosis"]["exact_witness_found"] = (
            (diag.get("exact_witness") or {}).get("found"))
    return out


def run_convexity_stage(decrease_record_path: Union[str, Path], *,
                        out_dir: Union[str, Path, None] = None, max_k: int = 2,
                        verifier_python: Optional[str] = None,
                        solver: str = "MOSEK") -> dict:
    """Prove convexity of the function of a verified decrease record and bind the two.

    ``out_dir`` (default: the decrease record's directory) receives the companion. The
    standalone verifier looks for the decrease record next to the companion, so when
    ``out_dir`` differs the decrease record and its Gram file are copied there byte for byte.
    ``verifier_python`` runs the standalone verifier (default ``sys.executable``), always with
    ``-I -X utf8``: it must not need any installed package.
    """
    from gf_framework.convexity.prove import prove  # noqa: PLC0415 (imports numpy/cvxpy)

    t_all = time.time()
    rec_path = Path(decrease_record_path).resolve()
    out = Path(out_dir).resolve() if out_dir else rec_path.parent
    out.mkdir(parents=True, exist_ok=True)
    raw, content, drec = cr.read_record(rec_path)
    if out != rec_path.parent:
        shutil.copyfile(rec_path, out / rec_path.name)
        grams = drec.get("grams_file")
        if grams and (rec_path.parent / grams).exists():
            shutil.copyfile(rec_path.parent / grams, out / grams)
        rec_path = out / rec_path.name
    U = cr.function_from_decrease_record(drec)
    stem = cr.record_stem(rec_path)
    result = {
        "status": None,
        "decrease_record": str(rec_path),
        "decrease_record_sha256": hashlib.sha256(raw).hexdigest(),
        "decrease_record_content_sha256": hashlib.sha256(content).hexdigest(),
        "function_sha256": cr.function_sha256(U),
        "n_terms": len(U["terms"]),
        "prover": {"max_k": int(max_k), "solver": solver, "diagnosis": True},
    }
    t0 = time.time()
    cvx = prove(U, ["U read exactly from the decrease record " + rec_path.name],
                max_k=int(max_k), solver=solver, diagnosis=True)
    result["prove_time_s"] = round(time.time() - t0, 2)
    result["prover_status"] = cvx.get("status")
    if cvx.get("status") != "CERTIFIED":
        # A rerun into the same directory: a companion of an earlier run would contradict
        # this refusal, so it is removed (and the removal reported).
        stale = cr.companion_path_for(rec_path, out)
        if stale.exists():
            stale.unlink()
            result["removed_stale"] = [str(stale)]
        refused = out / f"{stem}{REFUSED_SUFFIX}"
        refused.write_text(json.dumps({
            "schema": "gf_convex_refusal/1",
            "note": "the exact convexity prover did not certify this function; NOT a "
                    "certificate. No companion record was written.",
            "decrease_record": rec_path.name,
            "decrease_record_sha256": result["decrease_record_sha256"],
            "function": cr.U_to_json(U),
            "convexity_record": cvx}, indent=1, default=str) + "\n", encoding="utf-8")
        result.update(status=STATUS_REFUSED, refusal_file=str(refused),
                      diagnosis=_diagnosis(cvx), total_time_s=round(time.time() - t_all, 2))
        return result

    companion = cr.build_companion(rec_path, cvx, prover_settings=result["prover"])
    cpath = cr.write_companion(companion, cr.companion_path_for(rec_path, out))
    result["companion"] = str(cpath)
    # A rerun into the same directory: a refusal file of an earlier run would contradict the
    # companion just written, so it is removed (and the removal reported).
    stale = out / f"{stem}{REFUSED_SUFFIX}"
    if stale.exists():
        stale.unlink()
        result["removed_stale"] = [str(stale)]
    result["companion_sha256"] = hashlib.sha256(cpath.read_bytes()).hexdigest()
    result["lambda_min_float"] = min((o.get("lambda_float") or 0.0)
                                     for o in cvx.get("orthants", [])) \
        if cvx.get("orthants") else None
    result["multiplier_k_used"] = max((o.get("multiplier_k", 0)
                                       for o in cvx.get("orthants", [])), default=None)

    py = verifier_python or sys.executable
    cmd = [py, "-I", "-X", "utf8", str(WRAPPER_VERIFIER), str(cpath), "--json"]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(out), env=env)
    result["verifier"] = {"command": cmd, "returncode": proc.returncode,
                          "time_s": round(time.time() - t0, 2)}
    log = out / f"{stem}.convex.verification.log"
    log.write_text(f"$ {' '.join(cmd)}\n\n{proc.stdout or ''}{proc.stderr or ''}",
                   encoding="utf-8")
    result["verifier"]["log"] = str(log)
    summary = None
    try:
        text = proc.stdout or ""
        summary = json.loads(text[text.index("{"):])
    except ValueError:
        summary = None
    if summary is not None:
        result["verifier"]["line"] = summary.get("line")
        result["verifier"]["verdict"] = summary.get("verdict")
        result["verifier"]["failed_check"] = summary.get("failed_check")
    ok = proc.returncode == 0 and summary is not None and summary.get("verdict") == "VERIFIED"
    result["status"] = STATUS_CERTIFIED if ok else STATUS_VERIFIER_FAILED
    result["total_time_s"] = round(time.time() - t_all, 2)
    return result
