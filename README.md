# Policy-Rule Counterfactuals after the Lucas Critique, Paper 1: When the policy instrument is also a signal

Tohid Atashbar. Version v1.0, 30 November 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24672023 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24672024 .

## What this is

A short paper (`paper/paper1_signal.pdf`, 16 pages, with its LaTeX source) and the programs that check its formulas
(`scripts/`).

When a policy instrument responds to information the public does not have, a movement of the instrument has a
direct effect and an effect through what the public infers; a new policy rule changes the second effect. The paper
gives a complete identification analysis of a simple linear-Gaussian model with both channels: outcome
`y = B u + G E[s | public] + noise`, instrument `u = Phi s + eps`.

## What is claimed

- The exact set of rule counterfactuals consistent with data from several regimes, and the condition under which it
  is a point (Theorem 1); one regime never suffices, even with data on beliefs, shocks and the fundamental.
- Experiments the public knows about identify equally well whether labeled or not (the unlabeled kind together with
  the regime without experiments); secret ones identify nothing (Theorem 2).
- The exact error of the policy-shock construction when the instrument is a signal (Proposition 3).
- Unknown gains: two regimes with a known ratio of response coefficients; the sign-flip and conjugate cases
  (Theorem 3).
- A dynamic model: under an exclusion restriction on lags, one regime identifies both channels iff a rank condition
  on the filter holds (Theorems 4 and 5); anticipation effects need a second regime (Proposition 6).

## What is not claimed

- The statements are elementary. That the informativeness of a signal depends on the rule, that one slope mixes
  the two effects, and the cross-regime design are known (Lucas 1973, 1976; Han and Jia 2023; Sargent 1976).
- The one-regime impossibility is in the tradition of Sargent (1976), and the mechanism of Theorems 4 and 5
  (a restriction on lags in the structural equation turns the law of motion of the instrument into a
  cross-equation restriction) is that of McCallum (1979), Wallis (1980) and Pesaran (1981). What is specific here is
  the filtering problem, the rule-dependent filter, the exact identified sets and the use for a rule
  counterfactual. The dynamic results are an application of a known mechanism, not a new identification principle.
- No inference theory, no real data, no machine-checked proof. Section 13 of the paper gives the limits of the
  model.

## How to check

    cd scripts
    python -X utf8 benchmark_check.py
    python -X utf8 static_checks.py
    python -X utf8 dynamic_checks.py
    python -X utf8 micro_checks.py
    python -X utf8 worked_examples.py
    python -X utf8 simulation.py

`scripts/README.md` gives what each program checks and its expected last line. To rebuild the paper:
`pdflatex paper1_signal.tex`, twice, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of the AI system Claude (Anthropic) and his own tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's
direction and step-by-step guidance; see the last section of the paper. The author is responsible for the content
and for any errors.

## Licence

Text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Policy-Rule Counterfactuals after the Lucas Critique, Paper 1: When the policy instrument is also a signal.* Version 1.0, 30 November 2026. https://doi.org/10.5281/zenodo.24672023 (all versions); https://github.com/tatashbar/lucas-critique-paper-1-policy-as-signal.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
