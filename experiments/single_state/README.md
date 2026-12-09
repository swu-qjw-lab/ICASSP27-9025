# Parameter-matched single GRU — Common Q6

`SINGLE / U_SINGLE` compares fixed HDS Full with `MATCHED_SINGLE` on all three unified datasets and five seeds. The original single-state ablation removed several modules and reduced capacity, so it cannot isolate state organization.

The new control keeps the same frozen inputs, 256-dimensional problem representation, 576-dimensional submission representation, prediction head and skill-memory interface. It uses one persistent 404-dimensional GRU and a 404→256 projection. The first state is problem-conditioned; subsequent problem switches do not reset it. All added parameters participate in prediction. The control has **483 more** downstream trainable parameters than Full (less than 0.02% in every dataset). Dynamic skill memory remains in both methods; “single state” here means a single GRU, not a single storage variable in the entire system.

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| SINGLE | aizu_java | ALL | FULL − MATCHED_SINGLE | +1.240 | [+0.858, +1.655] |
| SINGLE | bepkt | ALL | FULL − MATCHED_SINGLE | +0.957 | [+0.498, +1.417] |
| SINGLE | csedm_s19 | ALL | FULL − MATCHED_SINGLE | +0.703 | [+0.285, +1.143] |

These results support the complete dual-state organization relative to this specified, similarly sized alternative. They do not separate state count from pooling, reset rules and update timing, nor establish the best possible single-state architecture. S19's transition interval crosses zero despite clearer overall and within-problem gains. The t-tests share a six-comparison-per-scope Holm family with the initialization control.

[Config and counts](config.csv), [metrics](metrics.csv), [summary](summary.csv), [paired](paired.csv), [cost](../cost/README.md).
