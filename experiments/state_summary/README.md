# State summary and pooling — Common Q4; R2 Q1

These are two separate controls:

| Experiment / protocol | Change | Preserved | Parameter change |
|---|---|---|---:|
| SUMMARY-REMOVE / U_SUMMARY_HIST | Remove the state summary p_j and shrink the summary projection input | Final intra-problem state, problem, final response, episode length and inter-problem state update | −98,561 |
| POOL / U_POOL | Replace learned attention weights with uniform weights | Same summary network and input dimension, states, updates, inputs and training recipe | −33,025 attention-score parameters |

The manuscript label “w/o State Summary” should be interpreted more precisely as “without attention-pooled trajectory p_j”; it does not delete all episode-summary information. The historical removal comparison uses its own matched supplementary Full cohort; the uniform-pooling comparison uses the fixed newly trained Full cohort. Do not subtract across those cohorts. Paper Full/paper ablation hyperparameter equality is accepted.

## Overall and transition evidence

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| SUMMARY-REMOVE | aizu_java | ALL | FULL − A3_PHYS_NO_PJ | +0.139 | [-0.017, +0.311] |
| SUMMARY-REMOVE | aizu_java | PROBLEM_TRANSITION | FULL − A3_PHYS_NO_PJ | +0.387 | [+0.087, +0.696] |
| SUMMARY-REMOVE | bepkt | ALL | FULL − A3_PHYS_NO_PJ | +0.097 | [-0.217, +0.389] |
| SUMMARY-REMOVE | bepkt | PROBLEM_TRANSITION | FULL − A3_PHYS_NO_PJ | +0.047 | [-0.338, +0.373] |
| SUMMARY-REMOVE | csedm_s19 | ALL | FULL − A3_PHYS_NO_PJ | -0.072 | [-0.367, +0.234] |
| SUMMARY-REMOVE | csedm_s19 | PROBLEM_TRANSITION | FULL − A3_PHYS_NO_PJ | +0.105 | [-0.155, +0.375] |
| POOL | aizu_java | ALL | HDS_FIXED_FULL − MEAN_POOL | +0.020 | [-0.179, +0.209] |
| POOL | aizu_java | PROBLEM_TRANSITION | HDS_FIXED_FULL − MEAN_POOL | +0.115 | [-0.165, +0.352] |
| POOL | bepkt | ALL | HDS_FIXED_FULL − MEAN_POOL | +0.183 | [-0.052, +0.421] |
| POOL | bepkt | PROBLEM_TRANSITION | HDS_FIXED_FULL − MEAN_POOL | +0.104 | [-0.321, +0.492] |
| POOL | csedm_s19 | ALL | HDS_FIXED_FULL − MEAN_POOL | +0.095 | [-0.158, +0.357] |
| POOL | csedm_s19 | PROBLEM_TRANSITION | HDS_FIXED_FULL − MEAN_POOL | +0.085 | [-0.190, +0.335] |

All three scopes, including within-problem targets, appear in [metrics.csv](metrics.csv), [summary.csv](summary.csv) and [paired.csv](paired.csv). Uniform-pooling intervals cross zero in all nine dataset/scope comparisons; this does not establish statistical equivalence. Summary removal has clearer positive evidence for Java transitions, not a universal overall benefit.

The state summary contributes to the inter-problem state update at episode completion. S19 has fewer transition targets proportionally (26.68%) than Java (40.32%) or BePKT (37.19%), and the retained final intra-problem state and feedback already carry episode information. The P95 lengths are 7, 8 and 12 submissions for Aizu Java, BePKT and CSEDM S19, respectively, measured over consecutive same-problem fragments within evaluation chunks. These observations can explain limited marginal gains, without claiming that long trajectories inherently favor attention. [Episode-length analysis](episode_length_analysis.csv) does not show monotonic gains with more revisions; a single-submission episode has pooled state equal to its final state. [Config](config.csv), [dataset context](../../data/test_context.csv).
