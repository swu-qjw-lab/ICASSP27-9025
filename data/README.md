# Dataset and table dictionary

[datasets.csv](datasets.csv) has one row per experimental population: three unified datasets, four LGS source reconstructions, and two Coda source reconstructions. Reference counts for the unified rows are HDS-PKT Table 1; LGS and Coda rows use the corresponding external paper's counts. Different rows can come from the same raw source and must not be pooled as independent populations.

`train/val/test_students` count assigned or represented students according to the documented split. Native LGS splits are by sequence, so these student counts overlap and do not sum to the total population. `*_retained_submissions`, `*_sequences` and `*_targets_before_formal_test_filter` describe the materialized split. `n_formal_test_targets` is the actual aligned target count used in the main comparisons; it can be smaller after the common test-problem restriction. Missing fields are not reported or not applicable, never zero.

`transition_target_fraction` is a fraction between 0 and 1 among formal test targets. `episode_length_p95` measures contiguous same-problem **fragments within evaluation chunks**, not uninterrupted full-student episodes. Artificial cuts can split an episode. Unified Java/BePKT/S19 have transition fractions of approximately 40.32%/37.19%/26.68% and fragment P95 values 7/8/12. [test_context.csv](test_context.csv) also gives label balance and single-submission-fragment frequencies for Q3/Q4.

The effective BePKT loader uses **at least 20** submissions, including 15 students with exactly 20 in the saved materialized population; the manuscript wording “more than 20” should be corrected. The CSEDM S19 loader retains all 329 students in the available export. Each has at least 29 materialized submissions. No filtering sensitivity experiment is implied by these descriptive checks.

For R4 Q2, hundreds of students are common in course-level PKT subsets: the [official CodeWorkout S19 catalogue](https://splice.cs.vt.edu/datasetcatalog/item/7) lists 413 students. The 329 students are the complete population of the available CSEDM S19 export from the same data source. LGS-KT reports 855/367/369/102 students in its Aizu C/Java/Python/JavaScript subsets. This contextualizes the scale but does not establish population-wide generalization. Submission counts must not be treated as independent student sample sizes; held-out cohorts and alternative splits remain untested here. [BePKT source publication](https://arxiv.org/abs/2112.08273) and [Project CodeNet](https://github.com/IBM/Project_CodeNet) describe the other data origins.

## Experiment tables

| File | One row represents | Important fields |
|---|---|---|
| metrics.csv | One seed and one prediction scope | experiment_id, dataset, protocol_id, variant, seed, scope, auc_pct, n_test_students, n_targets |
| summary.csv | One setting and prediction scope | n_seeds, auc_mean_pct, auc_sd_pp; the remaining identity fields match metrics.csv |
| paired.csv | One matched A/B comparison | variant_a, variant_b, delta_pp (A−B), CI endpoints, p_raw, p_holm, holm_family_id, n_seed_pairs |
| config.csv | One model/condition configuration | Input controls, budget and parameter differences; experiment-specific fields are documented locally |

`protocol_id` is an analysis-cohort identifier, not an assertion that every method has identical native input channels. `PAPER_FULL` in the Coda directory means the independently implemented full-component **Coda adapter**; elsewhere it denotes the historical paper-number **HDS reference**. Their protocol IDs and experiment descriptions distinguish these unrelated labels.
