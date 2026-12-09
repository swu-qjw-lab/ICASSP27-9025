# Statistical reporting

## Units and estimands

`auc_pct` and `auc_mean_pct` are 100 × ROC AUC. `auc_sd_pp`, `delta_pp` and CI endpoints are percentage points. AUC is computed over targets (micro AUC), then averaged across seeds; it is not the mean of student AUCs. Seed standard deviations use n−1. A paired difference is always variant A minus variant B, within the same dataset/protocol/scope.

## Paired uncertainty

The percentile 95% interval jointly resamples students with replacement and seed pairs with replacement. All targets belonging to a sampled student travel together. The same student multiplicities and paired seed samples are used for both variants. Each replicate recomputes the target-level AUC difference and averages over its sampled seed pairs. Rows report 5000 or 2000 replicates, according to the original experiment. Single-class replicates are excluded where required. These are unadjusted exploratory intervals, not simultaneous confidence bounds.

Previously missing intervals for 14 historical scope comparisons were computed from frozen, identity-aligned predictions for this release, with 5000 replicates and RNG seed 20261209 plus the dataset index (Java 0, BePKT 1, S19 2). Existing intervals were preserved. The added rows are identified in [additional_intervals.csv](data/additional_intervals.csv).

`p_raw` is the two-sided paired t-test across matched seed AUCs, equivalent to a one-sample t-test of the seed differences against zero. This conditions on the observed test cohort; it measures different uncertainty from the joint bootstrap. Exact sign-flip p-values are supplied separately. With only three or five seeds, neither test is strong evidence of equivalence, and a CI crossing zero does not establish no effect.

## Holm correction families

All exported t-test p-values are checked against the paired per-seed metrics. Every populated `p_holm` is recomputed from raw p-values, rather than copied from an old rounded table. For sorted p-values p(1) ≤ ... ≤ p(m), the adjusted value at rank i is min(1, max over j≤i of (m−j+1) × p(j)).

| Family prefix | Hypotheses per family | Exact scope |
|---|---:|---|
| SPKT-PRE_AUC | 6 | Three datasets × two contrasts (HDS_FIXED_FULL−SPKT_STRICT_NEXT and PAPER_FULL−SPKT_STRICT_NEXT) for each of ALL, WITHIN_PROBLEM and PROBLEM_TRANSITION separately |
| SPKT-TIMING_AUC | 3 | For one scope, SPKT_STRICT_NEXT−SPKT_TABLE2_REPRODUCTION on each dataset |
| RESET-TRAIN_AUC | 9 | For one scope: three datasets × reset100−reset200, reset400−reset200, carry200−reset200 |
| CONTROLS_AUC | 6 | For one scope: three datasets × Full−matched single and Full−head-only-next-problem; spans the single_state and initialization directories |
| POOL_AUC | 3 | For one scope: attention−uniform pooling across three datasets |
| LGS-U_AUC | 6 | For one scope: three datasets × graph LGS−no-graph LGS and HDS−graph LGS |
| CODA-DKT_AUC / CODA-HDS_AUC | 6 each | For one scope: three datasets × public adapter−backbone and public adapter−constant-cluster control |
| EXTERNAL_AUC_PROBLEM_TRANSITION | 36 | Three datasets × HDS−12 external or reference conditions, including SPKT_TABLE2_REPRODUCTION |
| MEMORY-LEGACY_AUC / MEMORY-SUPPLEMENTARY_AUC | 6 each | Separate run cohorts; for one scope, three datasets × Full−dual-state-without-memory and dual-state-without-memory−single-state-without-memory |

Families are separate for ALL, WITHIN_PROBLEM and PROBLEM_TRANSITION; they are not a correction across the entire repository or across AUC and RMSE. This release reports AUC tests only. The historical descriptive comparisons, native three-seed studies, encoder replacement and fixed-checkpoint reset analyses had no declared Holm family; their `p_holm` and `holm_family_id` are blank, not zero or one. Their raw tests and intervals remain exploratory.

[holm_families.csv](data/holm_families.csv) enumerates every member with its raw and recomputed adjusted p-value. [holm_corrections.csv](data/holm_corrections.csv) lists differences from the previous exports; a header-only file means no numerical correction was needed. Position-specific reset diagnostics are a separate exploratory analysis and are not members of the nine-comparison primary retraining families.

Per-target predictions are optional and omitted here. Per-seed CSVs support rechecking means, SDs, differences, t-tests and Holm values. Recomputing student-bootstrap intervals requires the archived target predictions and student grouping, which have not been replaced by row-independent bootstrapping.
