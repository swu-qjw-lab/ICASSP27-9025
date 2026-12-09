# Skill memory and the core state design — R4 Q1

Skill memory is an auxiliary component. These ablations measure the contribution of skill memory to HDS-PKT and the effect of the dual-state design when skill memory is removed.

The R4 Q1 rebuttal cites `MEMORY-LEGACY / U_MEMORY_LEGACY`. In this batch, `HDS-PKT w/o Memory` exceeds `Single State w/o Memory` in overall AUC by +1.416, +1.192 and +0.562 pp on Aizu Java, BePKT and CSEDM S19, respectively.

`MEMORY-SUPPLEMENTARY / U_MEMORY_SUPPLEMENTARY` pairs the HDS-PKT Full results from the paper (`PAPER_FULL`) with additional no-memory ablation runs using the paper's hyperparameter settings. Table 3 reports its original ablation runs. For example, the BePKT means for `HDS-PKT w/o Memory` and `Single State w/o Memory` are 74.67% and 73.48% in Table 3 and 74.76% and 73.18% in the additional batch. Compute each contrast within its listed batch.

For each cohort, compare Full−FULL_NO_SKILL_MEMORY for the memory increment, and FULL_NO_SKILL_MEMORY−SINGLE_NO_SKILL_MEMORY for the architecture difference after removing memory. Each comparison is provided for ALL, WITHIN_PROBLEM and PROBLEM_TRANSITION.

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| MEMORY-LEGACY | aizu_java | ALL | FULL − FULL_NO_SKILL_MEMORY | +0.036 | [-0.145, +0.222] |
| MEMORY-LEGACY | aizu_java | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +1.416 | [+1.008, +1.876] |
| MEMORY-LEGACY | bepkt | ALL | FULL − FULL_NO_SKILL_MEMORY | -0.060 | [-0.434, +0.242] |
| MEMORY-LEGACY | bepkt | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +1.192 | [+0.651, +1.796] |
| MEMORY-LEGACY | csedm_s19 | ALL | FULL − FULL_NO_SKILL_MEMORY | +0.063 | [-0.257, +0.377] |
| MEMORY-LEGACY | csedm_s19 | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +0.562 | [+0.157, +0.978] |
| MEMORY-SUPPLEMENTARY | aizu_java | ALL | PAPER_FULL − FULL_NO_SKILL_MEMORY | +0.219 | [-0.084, +0.500] |
| MEMORY-SUPPLEMENTARY | aizu_java | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +1.362 | [+0.880, +1.885] |
| MEMORY-SUPPLEMENTARY | bepkt | ALL | PAPER_FULL − FULL_NO_SKILL_MEMORY | -0.045 | [-0.245, +0.164] |
| MEMORY-SUPPLEMENTARY | bepkt | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +1.578 | [+0.956, +2.239] |
| MEMORY-SUPPLEMENTARY | csedm_s19 | ALL | PAPER_FULL − FULL_NO_SKILL_MEMORY | +0.190 | [-0.067, +0.474] |
| MEMORY-SUPPLEMENTARY | csedm_s19 | ALL | FULL_NO_SKILL_MEMORY − SINGLE_NO_SKILL_MEMORY | +0.572 | [+0.080, +1.120] |

Positive architecture differences without memory support discussing the core state design separately from the auxiliary memory module. Memory's incremental benefit is modest or inconsistent in some datasets/scenarios; the simpler variant can therefore be adequate under those conditions. These no-memory single-state variants are not parameter matched, so capacity-independent evidence must come from [SINGLE](../single_state/README.md). This analysis does not establish that every dataset needs memory or isolate a cognitive mechanism.

[Per-seed data](metrics.csv), [summary](summary.csv), [paired differences and intervals](paired.csv).
