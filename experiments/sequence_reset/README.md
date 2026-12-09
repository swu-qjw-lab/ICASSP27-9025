# Sequence length, cut position and state reset — Common Q10

Two separate result groups are supplied. They must not be pooled:

- `RESET-INFER / U_RESET_INFERENCE`: five fixed-checkpoint inference conditions per dataset/seed, 75 evaluations. Reset every 100, 200 or 400 observations; shift the first cut to 100 then reset every 200; or infer continuously through each student's retained history. No weights change. Only the common target intersection is compared.
- `RESET-TRAIN / U_RESET_RETRAIN`: four conditions × three datasets × five seeds, 60 fits. Train reset100/reset200/reset400/carry200 with the same student batching and supervision. Reset interval changes, while gradient detachment stays every 200 observations (TBPTT=200). carry200 preserves recurrent/memory state across windows, but not the computation graph. Use 32 students per batch, Adam weight decay 1e-4, fixed dataset learning rate/dropout, maximum 100 epochs and patience 15, selected by validation AUC.

[config.csv](config.csv) lists sequence length, first cut, state reset interval, carry policy and TBPTT separately. A 200-submission chunk limit does not mean retaining only the first 200 submissions of a student; later chunks are also used. The offset condition is inference-only, not an unreported retraining condition.

## Fixed-checkpoint results

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| RESET-INFER | aizu_java | ALL | continuous_student − reset200 | +0.214 | [+0.110, +0.311] |
| RESET-INFER | bepkt | ALL | continuous_student − reset200 | +0.082 | [+0.002, +0.158] |
| RESET-INFER | csedm_s19 | ALL | continuous_student − reset200 | +0.072 | [+0.013, +0.146] |

## Retraining results

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| RESET-TRAIN | aizu_java | ALL | reset100 − reset200 | -0.151 | [-0.376, +0.085] |
| RESET-TRAIN | aizu_java | ALL | reset400 − reset200 | +0.137 | [-0.136, +0.396] |
| RESET-TRAIN | aizu_java | ALL | carry200 − reset200 | +0.226 | [-0.107, +0.552] |
| RESET-TRAIN | bepkt | ALL | reset100 − reset200 | +0.426 | [-0.065, +1.004] |
| RESET-TRAIN | bepkt | ALL | reset400 − reset200 | +0.470 | [-0.024, +1.109] |
| RESET-TRAIN | bepkt | ALL | carry200 − reset200 | +1.131 | [+0.502, +1.875] |
| RESET-TRAIN | csedm_s19 | ALL | reset100 − reset200 | -0.404 | [-0.984, +0.205] |
| RESET-TRAIN | csedm_s19 | ALL | reset400 − reset200 | -0.390 | [-0.989, +0.133] |
| RESET-TRAIN | csedm_s19 | ALL | carry200 − reset200 | -1.894 | [-3.801, -0.357] |

Reset changes have measurable effects, but the stronger fixed-checkpoint carry signal does not establish a stable benefit after retraining. For S19, no formal test student has more than 400 retained submissions, although training/validation histories can be longer; reset400 and carry200 therefore share the test reset schedule but can learn different weights. The nine-test Holm family is three reset/carry contrasts across three datasets, separately per scope. Position-stratified diagnostics are separately exploratory.

Separate tables: [inference summary](inference_summary.csv), [inference paired](inference_paired.csv), [retraining summary](retraining_summary.csv), [retraining paired](retraining_paired.csv). Combined [metrics](metrics.csv), [summary](summary.csv), [paired](paired.csv) retain protocol IDs. [position_paired.csv](position_paired.csv) is supplementary and does not replace primary results.
