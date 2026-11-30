# Programs

Python 3.11; packages: sympy, numpy. Run in this folder. Every check is an `assert`: a failed check stops the
program with an error. Statement numbers are those of the paper. Saved outputs are in `outputs/`.

| Command | What it checks | Expected last line | Time |
|---|---|---|---|
| `python -X utf8 benchmark_check.py` | Proposition 1, Lemma 1; 2,000 random rational instances, exact | `ALL BENCHMARK CHECKS PASSED` | 1 s |
| `python -X utf8 static_checks.py` | Theorem 1 (T1a, T1b, T1c), Corollary 3 (T1e), Proposition 2 (T1d), Theorem 2 (T2), Proposition 3 (T3), Proposition 4 (P4), Theorem 3 (T4); exact rational matrices | `ALL STATIC CHECKS PASSED` | about 1 minute |
| `python -X utf8 dynamic_checks.py` | Lemma 2 scalar (A1), Theorem 5 (A2, A3, A4), Proposition 6 (A5), exact; Lemma 2 vector (B1), Theorem 4 (B2, B3), floating point with stated tolerances | `ALL DYNAMIC CHECKS PASSED` | about 2 minutes |
| `python -X utf8 micro_checks.py` | Section 3.3: the economy (M1), dispersed information (M2), exact error of the two-gain formula under anticipation effects (M3); exact | `ALL MICRO CHECKS PASSED` | 2 s |
| `python -X utf8 worked_examples.py` | the numbers of Section 10 | the six examples (no final line; exact identities are asserted) | 1 s |
| `python -X utf8 simulation.py` | Monte Carlo illustration, synthetic data, seed 20261130 | three parts with estimates next to theoretical values | about 1 minute |

All programs take an optional seed as first argument (default 20261130) and, where it applies, the number of
instances as second argument. The exact checks verify formulas on random instances; the proofs are in the paper.
The simulation supports the statements and proves nothing.
