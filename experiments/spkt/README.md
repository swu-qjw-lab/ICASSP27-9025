# Table 2 SPKT reproduction and pre-submission adaptation — Common Q3/Q5

`SPKT-H / U_HIST_TABLE2` preserves the HDS-PKT and SPKT predictions used in Table 2. In our SPKT reproduction (`SPKT_TABLE2_REPRODUCTION`), the target submission's source code, proximity metric and timestamp were available. This timing describes our implementation. On S19, the original Table 2 contrast was +0.120 pp (80.679% versus 80.560%), with a 95% CI of [−1.014, +1.222] pp and an unadjusted paired t-test p-value of approximately 0.691.

`SPKT-PRE / U_SPKT_PRE` retrains SPKT consistently before the target submission. PKR, CTE, SAI, historical code/proximity, skills, problems and feedback remain. Target code, proximity, label, future time and target attempts are excluded; the PKR query time is the last observed timestamp. Static next-problem information is allowed. Test-unseen students receive ability prior 0.5. [config.csv](config.csv) records availability explicitly. Three datasets × five seeds yielded 15 new runs; validation AUC selects checkpoints, with no new HPO.

Holm correction is applied separately within each prediction scope. Each SPKT-PRE family has six contrasts, from three datasets and two HDS-PKT references (`HDS_FIXED_FULL` and `PAPER_FULL`). The S19 overall contrast with `HDS_FIXED_FULL` has a Holm-adjusted p-value of 0.00020 in `SPKT-PRE_AUC_ALL`. `SPKT-TIMING` compares the pre-submission adaptation with our Table 2 reproduction to assess sensitivity to prediction timing. See [statistics.md](../../statistics.md) for the family definitions.

## Overall results

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| SPKT-H | aizu_java | ALL | PAPER_FULL − SPKT_TABLE2_REPRODUCTION | +4.690 | [+3.402, +6.116] |
| SPKT-H | bepkt | ALL | PAPER_FULL − SPKT_TABLE2_REPRODUCTION | +4.545 | [+3.187, +6.288] |
| SPKT-H | csedm_s19 | ALL | PAPER_FULL − SPKT_TABLE2_REPRODUCTION | +0.120 | [-1.014, +1.222] |
| SPKT-PRE | aizu_java | ALL | HDS_FIXED_FULL − SPKT_STRICT_NEXT | +4.300 | [+3.025, +5.714] |
| SPKT-PRE | bepkt | ALL | HDS_FIXED_FULL − SPKT_STRICT_NEXT | +4.520 | [+2.957, +6.240] |
| SPKT-PRE | csedm_s19 | ALL | HDS_FIXED_FULL − SPKT_STRICT_NEXT | +3.115 | [+2.330, +4.006] |

S19 contains 50 problems, 73.32% within-problem targets and a 26.68% transition fraction. SPKT explicitly models code-related history and repeated attempts; these can already be informative in this relatively concentrated exercise set. The separation of intra- and inter-problem states may therefore have a smaller effect on the overall ranking in the Table 2 comparison. This is a method/data explanation, not causal proof. S19's fragment P95 is 12, so “almost everyone submits once” is not a supported explanation. [AUC pair decomposition](auc_pair_decomposition.csv) separates within/transition positive-negative pair contributions; overall AUC is not a target-count-weighted average of the two scope AUCs.

The pre-submission adaptation shows higher overall HDS AUC under this frozen recipe. Input representations and independent tuning budgets are not fully controlled across methods; do not call this the original SPKT performance ceiling. [Metrics](metrics.csv), [summary](summary.csv), [paired results](paired.csv).
