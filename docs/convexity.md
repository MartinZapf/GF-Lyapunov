# Convex Lyapunov functions (extension)

The framework can require the Lyapunov function to be **convex** and prove the convexity in exact
arithmetic. This is an opt-in stage of the code, added after the certificates of the paper were
made. It is off by default; with it off, designs, records and the verifier of the paper are
unchanged.

**Relation to the paper.** The paper mentions the stage in one remark (Remark 2, end of
Section 5), which points to the two functions in `convex/`. No theorem, table or listing of the
paper uses it, and the 19 certificates in `certificates/` do not depend on it. The functions of
the paper were designed without the convexity condition; convexity has to be imposed and may
cost degree.

## Why convexity

Let `U` be a continuously differentiable, convex, strict Lyapunov function of the inclusion
`x' ∈ F(x)`. If `x⁺ = x + T·v` with `v ∈ F(x⁺)`, `x⁺ ≠ 0` and `T > 0`, the gradient inequality
of a convex function gives

    U(x) ≥ U(x⁺) + ∇U(x⁺)·(x − x⁺) = U(x⁺) − T ∇U(x⁺)·v > U(x⁺).

So `U` decreases along the implicit Euler discretization for every step size. The argument is
known and is used for implicit discretizations of sliding-mode algorithms (Efimov, Polyakov,
Levant and Perruquetti 2017, Theorem 5; Brogliato, Polyakov and Efimov 2020, Lemma 5; Seeber and
Andritsch 2025, Lemma 6.2). This repository does not prove anything about a discretization and
writes no discrete-time record. It certifies the continuous-time convex function.

## What "certified convex" means

Two exact proofs about the identical rational function, checked by one command that uses only
the Python standard library:

1. **Strict Lyapunov function.** The decrease record and its Gram file are a certificate in the
   sense of the paper and are verified by the unchanged
   `verification/standalone/verify_certificate.py`.
2. **Convexity.** On an open orthant, the Hessian of a generalized form `U = Σ_j c_j t_j` with
   exponent vectors `a_j`, multiplied from both sides by `diag(x)`, is
   `Σ_j c_j t_j(x) (a_j a_jᵀ − diag(a_j))`. In the lifted variables its quadratic form in a
   vector `v` is a polynomial. The convexity record holds, for every orthant, rational Gram
   matrices that write this polynomial as a sum of squares: the coefficient identity holds
   exactly and each matrix is positive semidefinite by an exact LDLᵀ factorization
   (`verification/standalone/verify_convexity.py`). Then `U` is convex on every closed orthant,
   and a continuously differentiable function that is convex on every closed orthant is convex.
3. **Binding.** `verification/standalone/verify_convex_certificate.py` runs both verifiers and
   checks that the function is the same, term by term, in the decrease record, in the convexity
   record and in the companion file, and that system, gains and disturbance bound agree.

A design that was only posed with the convexity constraint is not a certificate. Solvers
propose; exact arithmetic proves.

## The two functions in `convex/`

| Folder | System | Gains | Bound δ0 | Degree | Terms | Function of the paper at these gains |
|---|---|---|---|---|---|---|
| `convex/super-twisting/` | super-twisting | (3/2, 11/10) | 1 | 7 | 10 | eq. (6): degree 6, 5 terms, not convex |
| `convex/twisting/` | twisting | (2, 3/2) | 2047/4096 | 5 | 6 | eq. (13): degree 5, 5 terms, not convex |

Each folder holds the decrease record (`*.record.json.gz`), its Gram file (`*.grams.json.gz`),
the companion with the convexity record (`*.convex.record.json`), the function as it was
designed (`row.json`) and the output of the verifier (`verifier_output.txt`).

Verify both (seconds, any Python 3.9 or newer, no package needed):

```
python3 tools/verify_convex.py
```

or one of them directly, in isolated mode:

```
python3 -I verification/standalone/verify_convex_certificate.py convex/twisting
```

The last line must start with `CONVEX CERTIFICATE VERIFIED`; the exit code is then 0.

**How they were made.** Both functions were designed on a machine without MOSEK, by a variant
of the design program with the convexity condition and the solver Clarabel; that script is not
part of this repository. They were then certified with this repository's command line in its
fixed-function mode, in which the exact phase computes its own Gram witnesses:

```
python scripts/certify_gain_point.py --system twisting --gains r1=2,r2=3/2 --delta0 2047/4096 \
    --v-row convex/twisting/row.json --convex --epsilon 1e-6 \
    --design-solver CLARABEL --witness-solver CLARABEL --out-dir runs/convex-twisting
```

(super-twisting: `--system sta --gains k1=3/2,k2=11/10 --delta0 1 --epsilon 1e-4`). The records
carry the file paths of that machine in their provenance fields; the verifier ignores these
fields. Neither function is claimed to have the lowest degree or the fewest terms.

## Designing convex functions (needs MOSEK)

Discover and certify; the degree and the design margin are escalated automatically:

```
python scripts/certify_gain_point.py --system sta --gains k1=3/2,k2=11/10 --delta0 1 \
    --convex --out-dir runs/convex-sta
```

Exit code 0 only with both proofs. Options that belong to the stage:

| Option | Meaning |
|---|---|
| `--convex` | require a convex function |
| `--degrees m ...` | degrees to try; without it `max(r)+1 … max(r)+10` |
| `--convex-design-epsilons e ...` | design margins tried at each degree (default `1e-4 1e-6 1e-8`) |
| `--convex-scaling auto\|off`, `--convex-scaling-c C` | the scaled route, see below |
| `--convex-max-k N` | largest multiplier power of the exact convexity prover (default 2) |
| `--p-python PY` | interpreter for the standard-library verifiers |

Per attempt the run writes a folder with the usual files of the chain and, in its `portable/`
folder, the decrease record, its Gram file and the companion `*.convex.record.json`, or
`*.convex.refused.json` with the prover's diagnosis if the exact convexity proof was refused.
A floating-point rerun is not expected to return the same function; whatever it returns is
checked by the same verifiers.

**Scaled route.** For some systems the designed convex functions are badly scaled in the
original coordinates. With `--convex-scaling auto`, if the original coordinates do not give
both proofs at a degree, the stage certifies the system in coordinates `z_j = c^{p_j} x_j` with
the time scaled by `c^q`, which is the same system at other gains and another bound. The
exponents are derived from the equations of the system and `c` is chosen by a heuristic. The
companion then has a section `scaling_equivalence`, and
`verification/standalone/scaling_equivalence.py` checks in exact arithmetic that the verified
system is the original one in the new coordinates and that the function was carried back
correctly. The route needs rational gains.

**Few terms.** `scripts/sparsify_convex.py` searches for a convex function with few terms and
short dyadic coefficients (greedy elimination, rounding, then both exact proofs). Its term
counts are local minima of the search.

## Code

| Path | Role |
|---|---|
| `src/gf_framework/convexity/` | the stage: design blocks (`block.py`), exact prover (`prove.py`), companion record and stage run (`record.py`, `stage.py`), scaling (`scaling.py`), search for few terms (`sparsify.py`) |
| `scripts/certify_gain_point.py --convex`, `scripts/_convex_scaled_route.py`, `scripts/sparsify_convex.py` | command line |
| `verification/standalone/verify_convexity.py`, `verify_convex_certificate.py`, `scaling_equivalence.py` | standard-library verifiers (`README_convexity.md` beside them) |
| `tools/verify_convex.py` | runs the verifier on every folder of `convex/` |
| `tests/test_convexity_*.py` | tests; those that need MOSEK are skipped without it |

The hooks of the stage in `joint_sos.py`, `sparse_sos.py`, `gf_discovery.py` and
`certify_gain_point.py` do nothing unless the option is set. Comments in the code that name
`research/convex_gf/` refer to the authors' development repository.

## Limits

- The design with the convexity condition needs MOSEK (`MOSEK_DIRECT`); the fixed-function mode
  and all verifiers do not.
- Systems with four or more states, gain boxes and irrational gains are untested with
  convexity.
- The convexity record proves that the Hessian form is positive semidefinite, not a stated
  margin.
- "Not certified convex" at a degree is a statement about this method at that degree and those
  design margins. It does not prove that no convex function exists.
- The exact convexity proof grows quickly with the degree and the number of states.
- The stage finds its verifier scripts relative to the checkout (`verification/standalone/`);
  it works from a checkout or an editable install.
