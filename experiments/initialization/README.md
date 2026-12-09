# Conditional initialization — Common Q7

Two controls answer different questions. `INIT-K-REMOVE / U_INIT_HIST` compares matched historical Full with `A17_PHYS_NO_INTER_TO_INTRA`, which initializes from the next problem alone, removing the inter-problem state's contribution. `INIT-Q / U_INIT` compares new fixed Full with `HEAD_ONLY_Q`, which initializes from the inter-problem state alone, removing the next-problem representation from initialization.

In HEAD_ONLY_Q, the next problem and skills still enter the prediction path and existing skill-memory readout; the currently observed problem still enters its normal GRU/summary inputs. Thus the name means “next problem excluded from initialization,” not exclusion from every other computation. Two GRUs, pooling, update timing, input representation and training settings are retained. This control has 65,536 fewer parameters because the initialization input is smaller.

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| INIT-Q | aizu_java | ALL | FULL − HEAD_ONLY_Q | +0.135 | [-0.034, +0.292] |
| INIT-Q | aizu_java | PROBLEM_TRANSITION | FULL − HEAD_ONLY_Q | +0.157 | [-0.149, +0.445] |
| INIT-Q | bepkt | ALL | FULL − HEAD_ONLY_Q | +0.336 | [+0.067, +0.576] |
| INIT-Q | bepkt | PROBLEM_TRANSITION | FULL − HEAD_ONLY_Q | +0.364 | [-0.096, +0.734] |
| INIT-Q | csedm_s19 | ALL | FULL − HEAD_ONLY_Q | -0.025 | [-0.243, +0.191] |
| INIT-Q | csedm_s19 | PROBLEM_TRANSITION | FULL − HEAD_ONLY_Q | +0.109 | [-0.184, +0.427] |

The next-problem initialization contribution is dataset-dependent: BePKT shows an overall positive interval, whereas Java/S19 overall and all three transition intervals cross zero. A seed t-test can be small while the joint student/seed interval crosses zero; both are retained. The new control shares its Holm family with SINGLE. Historical transfer results remain a separate cohort in all three scope tables.

[Config](config.csv), [metrics](metrics.csv), [summary](summary.csv), [paired](paired.csv).
