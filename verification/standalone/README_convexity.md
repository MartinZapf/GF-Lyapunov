# Standalone verifiers of the convexity stage

Three more standard-library files live beside `verify_certificate.py`. They belong to the opt-in
convexity stage (`docs/convexity.md`). The paper mentions that stage in one remark and uses it in
no theorem or table; `verify_certificate.py` and its README
are unchanged by them. An export that leaves the stage out leaves these four files out:
`verify_convexity.py`, `verify_convex_certificate.py`, `scaling_equivalence.py` and this README.

| File | Checks |
|---|---|
| `verify_convexity.py RECORD.json` | A record of schema `cvx_cert/1`: the function is C¹ and convex. On every closed orthant the scaled Hessian form equals a Gram form with rational positive semidefinite blocks (identity coefficient by coefficient, exact LDLᵀ); orthants are covered directly, by evenness, or by an identical form |
| `verify_convex_certificate.py COMPANION_OR_DIRECTORY [--json]` | A companion of schema `gf_convex_certificate/1`: hashes of the decrease record, `verify_certificate.py` on it (and that it proved exactly the hashed bytes), `verify_convexity` on the embedded record, the same function in all three places, the same system, gains and bound, and the scaling equivalence if the companion has one. This is the one command to run |
| `scaling_equivalence.py FILE.json [--json]` | A section of schema `gf_scaling_equivalence/1`: the verified system is the stated original system under `z_j = c^{p_j} x_j`, `dt = c^q dτ`, term by term and for both endpoints of the disturbance, with the equations rebuilt from `verify_certificate.py`; and the function was carried back correctly |

Usage with any Python 3 in isolated mode, the four `.py` files in one directory (they
import only the standard library and each other):

```bash
python -I verify_convex_certificate.py path/to/portable
```

Exit code 0 and a line starting with `CONVEX CERTIFICATE VERIFIED` only if every check holds;
otherwise exit 1 and the name of the failed check (`input`, `hash`, `convexity`, `binding`,
`scaling`, `decrease`).

Inputs are validated before use: signs must be the integers 1 and −1, coefficients and Gram
entries exact rationals, and anything that would make the arithmetic inexact is refused. The
verifiers were tested adversarially on 2026-11-18, with about 130 crafted inputs. That test found
one hole (orthant signs given as floats made the identity check inexact), which is closed; the
record is in the authors' development repository (`research/convex_gf/INTEGRATION_PLAN.md`
there), and the regression tests are
`tests/test_convexity_verifier_soundness.py`.
