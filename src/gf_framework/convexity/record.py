"""Companion record of a convex certificate (schema ``gf_convex_certificate/1``).

Standard library only (no solver, no numpy), so the format can be read anywhere.

A convex certificate is TWO exact proofs about ONE rational function U:

* the decrease record (``*.record.json.gz``, schema ``gf-certificate-record/2``, unchanged),
  proved by ``verification/standalone/verify_certificate.py``;
* the convexity record (schema ``cvx_cert/1``, written by :mod:`gf_framework.convexity.prove`),
  proved by ``verification/standalone/verify_convexity.py``.

The companion ``<stem>.convex.record.json`` sits in the SAME directory as the decrease record
``<stem>.record.json[.gz]`` and binds the two. ``verification/standalone/
verify_convex_certificate.py`` is the single command that checks the pair.

Format (JSON object, keys in this order)::

    schema            "gf_convex_certificate/1"
    claim             one sentence: what is certified once both verifiers pass
    decrease_record   {"file": file name (no directory) of the decrease record,
                       "sha256": sha256 of its bytes as stored (gzip included),
                       "content_sha256": sha256 of the decompressed JSON bytes,
                       "schema_version": its "schema_version",
                       "grams_file": its "grams_file"}
    binding           system, gain point and disturbance bound as read from the decrease
                      record: {"system", "rational_gains" {name: "p/q"}, "brackets"
                      {name: {"lo","hi","power_k","power_target"}}, "box" (or null),
                      "delta0_exact" "p/q", "nominal", "channel"}; rationals normalised to
                      "p/q" strings (integers as "p")
    function          U in the convexity prover's input format: {"weights": ["p/q"...],
                      "degree": "p/q", "terms": [{"coefficient": "p/q", "exponents":
                      ["p/q"...], "types": ["abs"|"signed"...]}]}; the exact value of
                      every coefficient of the decrease record's V (hex floats and JSON
                      numbers read exactly), equal monomials summed, zero terms dropped,
                      terms in canonical order
    function_sha256   sha256 of the canonical JSON of ``function`` (see ``canonical_json``)
    convexity_record  the complete ``cvx_cert/1`` record, verbatim
    provenance        {"package": "gf_framework", "package_version", "created_utc",
                       "prover": {"module", "max_k", "solver", "diagnosis"},
                       "prover_status", "prover_time_s", "producer"}

Function comparison (here and in the standalone verifier) is exact: weights, degree and the
map (exponents, types) -> coefficient, with equal monomials summed and zero coefficients
dropped. Exponents are compared as rationals, so "2" and "4/2" are the same exponent.

Wording: a companion whose two verifiers pass is a certified convex Lyapunov function for the
stated system, gains and disturbance bound. A design posed with the convexity blocks alone is
"designed with the convexity constraint", never "convex".
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

__all__ = [
    "SCHEMA", "COMPANION_SUFFIX", "parse_coefficient", "function_from_decrease_record",
    "canonical_function", "canonical_json", "function_sha256", "functions_equal",
    "U_to_json", "binding_from_decrease_record", "read_record", "companion_path_for",
    "record_stem", "build_companion", "write_companion",
]

SCHEMA = "gf_convex_certificate/1"
CONVEXITY_SCHEMA = "cvx_cert/1"
COMPANION_SUFFIX = ".convex.record.json"
_RECORD_SUFFIXES = (".record.json.gz", ".record.json")

CLAIM = ("certified convex: the function U below is a strict Lyapunov function of the stated "
         "system, gains and disturbance bound (decrease record, proved by verify_certificate.py) "
         "and U is convex on R^n (convexity record, proved by verify_convexity.py); both proofs "
         "are exact and about the identical rational function. Valid only when "
         "verify_convex_certificate.py reports CONVEX CERTIFICATE VERIFIED.")

Rational = Fraction
UType = Dict[str, object]


# ---------------------------------------------------------------------------
# Exact numbers
# ---------------------------------------------------------------------------

def parse_coefficient(raw) -> Fraction:
    """A V coefficient exactly as the decrease verifier reads it: a JSON integer, a JSON number
    (the exact value of that float64), a hex-float string (``float.hex()``) or an exact
    rational string ``"p/q"`` / decimal. Booleans and non-finite values are refused."""
    if isinstance(raw, bool):
        raise ValueError(f"boolean coefficient {raw!r}")
    if isinstance(raw, int):
        return Fraction(raw)
    if isinstance(raw, float):
        if raw != raw or raw in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite coefficient {raw!r}")
        return Fraction(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.lower().lstrip("+-").startswith("0x"):
            val = float.fromhex(text)
            if val != val or val in (float("inf"), float("-inf")):
                raise ValueError(f"non-finite hex coefficient {raw!r}")
            return Fraction(val)
        low = text.lower()
        if "inf" in low or "nan" in low:
            raise ValueError(f"non-finite coefficient {raw!r}")
        return Fraction(text)
    raise ValueError(f"unsupported coefficient {raw!r}")


def _q(raw, what: str) -> Fraction:
    """An exact rational for an exponent, weight or degree (ints, rational strings)."""
    if isinstance(raw, bool):
        raise ValueError(f"{what}: boolean {raw!r}")
    if isinstance(raw, (int, str)):
        return Fraction(str(raw).strip()) if isinstance(raw, str) else Fraction(raw)
    if isinstance(raw, float) and raw == raw and abs(raw) != float("inf"):
        return Fraction(raw)
    raise ValueError(f"{what}: unsupported value {raw!r}")


def _qs(x: Fraction) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


# ---------------------------------------------------------------------------
# The function
# ---------------------------------------------------------------------------

def function_from_decrease_record(record: dict) -> UType:
    """U (the convexity prover's format) from the ``V`` section of a decrease record.

    Returns ``{"weights": [Fraction], "degree": Fraction, "terms": [(c, (a_i), (type_i))]}``
    with every coefficient exact, equal monomials summed, zero terms dropped and terms in
    canonical order (that is :func:`canonical_function` of the raw V).
    """
    if not isinstance(record, dict) or not isinstance(record.get("V"), dict):
        raise ValueError("decrease record has no 'V' object")
    V = record["V"]
    for key in ("weights_r", "degree_m", "terms"):
        if key not in V:
            raise ValueError(f"decrease record V has no {key!r}")
    weights = [_q(w, "weight") for w in V["weights_r"]]
    degree = _q(V["degree_m"], "degree")
    n = len(weights)
    terms = []
    for k, t in enumerate(V["terms"]):
        c = parse_coefficient(t["coefficient"])
        a = tuple(_q(e, f"term {k} exponent") for e in t["exponents"])
        ty = tuple(str(x) for x in t["term_types"])
        if len(a) != n or len(ty) != n:
            raise ValueError(f"decrease record V term {k}: wrong length")
        terms.append((c, a, ty))
    return canonical_function({"weights": weights, "degree": degree, "terms": terms})


def _parse_U_json(obj: dict) -> UType:
    """U from its JSON form (``function`` of a companion, ``U`` of a cvx_cert record)."""
    weights = [_q(w, "weight") for w in obj["weights"]]
    degree = _q(obj["degree"], "degree")
    terms = []
    for k, t in enumerate(obj["terms"]):
        c = parse_coefficient(t["coefficient"])
        a = tuple(_q(e, f"term {k} exponent") for e in t["exponents"])
        ty = tuple(str(x) for x in t.get("types", t.get("term_types")))
        terms.append((c, a, ty))
    return {"weights": weights, "degree": degree, "terms": terms}


def canonical_function(U: Union[UType, dict]) -> UType:
    """Equal monomials summed, zero coefficients dropped, terms sorted by (exponents, types).

    Accepts U with Fraction entries or its JSON form (string entries)."""
    if U and isinstance(U.get("terms"), list) and U["terms"] and isinstance(U["terms"][0], dict):
        U = _parse_U_json(U)
    elif "weights" in U and U.get("weights") and isinstance(U["weights"][0], str):
        U = _parse_U_json(U)
    acc: Dict[Tuple[tuple, tuple], Fraction] = {}
    for c, a, ty in U["terms"]:
        key = (tuple(Fraction(e) for e in a), tuple(ty))
        acc[key] = acc.get(key, Fraction(0)) + Fraction(c)
    terms = [(c, a, ty) for (a, ty), c in sorted(acc.items()) if c != 0]
    return {"weights": [Fraction(w) for w in U["weights"]], "degree": Fraction(U["degree"]),
            "terms": terms}


def U_to_json(U: UType) -> dict:
    """The JSON form of U, rationals as ``"p/q"`` strings (the prover's input format)."""
    return {
        "weights": [_qs(w) for w in U["weights"]],
        "degree": _qs(U["degree"]),
        "terms": [{"coefficient": _qs(c), "exponents": [_qs(x) for x in a], "types": list(ty)}
                  for (c, a, ty) in U["terms"]],
    }


def canonical_json(U: Union[UType, dict]) -> str:
    """The canonical text of a function: ``U_to_json(canonical_function(U))``, sorted keys,
    no whitespace. Two functions are equal iff these strings are equal."""
    return json.dumps(U_to_json(canonical_function(U)), sort_keys=True, separators=(",", ":"))


def function_sha256(U: Union[UType, dict]) -> str:
    return hashlib.sha256(canonical_json(U).encode("utf-8")).hexdigest()


def functions_equal(U1, U2) -> bool:
    return canonical_json(U1) == canonical_json(U2)


# ---------------------------------------------------------------------------
# Decrease record: bytes, binding
# ---------------------------------------------------------------------------

def read_record(path: Union[str, Path]) -> Tuple[bytes, bytes, dict]:
    """(raw bytes, decompressed bytes, parsed JSON) of a record, gzip or plain."""
    raw = Path(path).read_bytes()
    content = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    return raw, content, json.loads(content.decode("utf-8"))


def _norm_rational_map(obj) -> Dict[str, str]:
    return {str(k): _qs(_q(v, f"gain {k}")) for k, v in sorted((obj or {}).items())}


def _norm_brackets(obj) -> Dict[str, dict]:
    out = {}
    for name, b in sorted((obj or {}).items()):
        out[str(name)] = {"lo": _qs(_q(b["lo"], f"bracket {name} lo")),
                          "hi": _qs(_q(b["hi"], f"bracket {name} hi")),
                          "power_k": int(b["power_k"]),
                          "power_target": _qs(_q(b["power_target"], f"bracket {name} q"))}
    return out


def _norm_box(obj):
    if not obj:
        return None
    return {str(name): {"lo": _qs(_q(v["lo"], f"box {name} lo")),
                        "hi": _qs(_q(v["hi"], f"box {name} hi"))}
            for name, v in sorted(obj.items())}


def binding_from_decrease_record(record: dict) -> dict:
    """System, gain point and disturbance bound of a decrease record, normalised."""
    for key in ("system", "rational_gains", "delta0_exact"):
        if key not in record:
            raise ValueError(f"decrease record has no {key!r}")
    return {
        "system": str(record["system"]),
        "rational_gains": _norm_rational_map(record.get("rational_gains")),
        "brackets": _norm_brackets(record.get("brackets")),
        "box": _norm_box(record.get("box")),
        "delta0_exact": _qs(_q(record["delta0_exact"], "delta0_exact")),
        "nominal": bool(record.get("nominal", False)),
        "channel": record.get("channel"),
    }


def record_stem(path: Union[str, Path]) -> str:
    name = Path(path).name
    for suf in _RECORD_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    raise ValueError(f"{name}: not a decrease record name (*.record.json[.gz])")


def companion_path_for(decrease_record_path: Union[str, Path],
                       out_dir: Optional[Union[str, Path]] = None) -> Path:
    p = Path(decrease_record_path)
    return Path(out_dir or p.parent) / f"{record_stem(p)}{COMPANION_SUFFIX}"


# ---------------------------------------------------------------------------
# Companion
# ---------------------------------------------------------------------------

def _package_version() -> Optional[str]:
    try:
        from gf_framework import __version__  # noqa: PLC0415
        return str(__version__)
    except Exception:  # noqa: BLE001 - provenance must not fail
        return None


def build_companion(decrease_record_path: Union[str, Path], convexity_record: dict, *,
                    prover_settings: Optional[dict] = None,
                    producer: Optional[str] = None) -> dict:
    """The companion record for ``decrease_record_path`` and a ``cvx_cert/1`` record.

    Refuses (``ValueError``) when the convexity record is not ``CERTIFIED`` or is about a
    different function than the decrease record: a companion is only ever written for a
    pair that can verify.
    """
    raw, content, rec = read_record(decrease_record_path)
    U = function_from_decrease_record(rec)
    if convexity_record.get("schema") != CONVEXITY_SCHEMA:
        raise ValueError(f"convexity record schema {convexity_record.get('schema')!r}, "
                         f"expected {CONVEXITY_SCHEMA!r}")
    if convexity_record.get("status") != "CERTIFIED":
        raise ValueError(f"convexity record status {convexity_record.get('status')!r}: "
                         f"no companion is written for a refused proof")
    if not functions_equal(U, convexity_record["U"]):
        raise ValueError("the convexity record is about a different function than the "
                         "decrease record")
    settings = dict(prover_settings or {})
    return {
        "schema": SCHEMA,
        "claim": CLAIM,
        "decrease_record": {
            "file": Path(decrease_record_path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "content_sha256": hashlib.sha256(content).hexdigest(),
            "schema_version": rec.get("schema_version"),
            "grams_file": rec.get("grams_file"),
        },
        "binding": binding_from_decrease_record(rec),
        "function": U_to_json(U),
        "function_sha256": function_sha256(U),
        "convexity_record": convexity_record,
        "provenance": {
            "package": "gf_framework",
            "package_version": _package_version(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "prover": {"module": "gf_framework.convexity.prove",
                       "max_k": settings.get("max_k"),
                       "solver": settings.get("solver"),
                       "diagnosis": settings.get("diagnosis")},
            "prover_status": convexity_record.get("status"),
            "prover_time_s": convexity_record.get("timing_seconds"),
            "producer": producer or "gf_framework.convexity.stage.run_convexity_stage",
        },
    }


def write_companion(companion: dict, path: Union[str, Path, None] = None, *,
                    directory: Union[str, Path, None] = None) -> Path:
    """Write ``companion`` as ``<stem>.convex.record.json`` (UTF-8, indent 1).

    ``path`` wins; otherwise the file goes to ``directory`` (default: the current directory)
    under the name derived from the decrease record it binds."""
    if path is None:
        stem = record_stem(companion["decrease_record"]["file"])
        path = Path(directory or ".") / f"{stem}{COMPANION_SUFFIX}"
    path = Path(path)
    path.write_text(json.dumps(companion, indent=1) + "\n", encoding="utf-8")
    return path
