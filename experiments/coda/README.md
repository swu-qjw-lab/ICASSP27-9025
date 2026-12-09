# Coda adaptations and independent full-component implementation — Common Q9

Coda is an adapter attached to a PKT backbone. This release distinguishes the public fusion module from an independent implementation of the paper's main components. Neither reconstructed population is the exact author population. The [author repository](https://github.com/bigdata-ustc/Coda-PKT), audited on 8 December 2026, did not supply a runnable full implementation matching all paper components.

| Experiment / protocol | Data and backbone | What is trained | Original prediction function |
|---|---|---|---|
| CODA-DKT / U_CODA_DKT | Three unified datasets; author-interface three-layer code-vector DKT | Backbone first; then public prefix-cluster adapter or equal-capacity constant-cluster adapter | Backbone frozen during adapter fit; a new fusion prediction head is trained |
| CODA-HDS / U_CODA_HDS | Three unified datasets; fixed HDS | Public adapter or constant-cluster control on the full 832-dimensional pre-head representation | HDS backbone frozen; original predictor replaced by a newly trained head |
| CODA-N-PUBLIC / N_CODA_PUBLIC | Reconstructed BePKT multilingual and BePKT_C++; HDS | Same public fusion adaptation and constant-cluster control | Frozen HDS; new prediction head |
| CODA-FULL / N_CODA_FULL | Same two reconstructed subsets and three frozen HDS checkpoints each | Independently implemented full-component adapter and same-capacity constant-cluster control | HDS backbone **and original prediction head frozen**; state correction only |

The code-vector DKT is not the generic DKT row in the manuscript. Unified studies use five seeds; reconstructed-source studies use 1025, 42 and 3407. Public prefix fusion uses observed same-problem history; full-component graphs use the complete currently visible prefix. Target code and labels never enter either adapter. Correct-answer references for full-component noise identification come only from the training partition.

## Independent implementation

The full-component version implements weighted code graphs/noise identification, cluster-aware GCN, low-rank state correction, weak/unwanted-state KL constraints and differentiable navigation regularization. It comprises 12 new fits: two subsets × three seeds × full/constant variants. The constant control keeps the same parameters, graph processing and losses but puts retained nodes into one cluster.

Necessary choices are documented in [implementation.md](implementation.md). `PAPER_FULL` is a local label for this independent adapter, not a claim of author-code equivalence. `PUBLIC_PARTIAL` and `PUBLIC_CONSTANT` are the earlier new-head references; their differences from the full version cannot be attributed solely to the added losses.

## Full-component results

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| CODA-FULL | coda_bepkt | ALL | PAPER_FULL − HDS | -0.046 | [-0.262, +0.095] |
| CODA-FULL | coda_bepkt | ALL | PAPER_FULL − PAPER_CONSTANT | +0.008 | [-0.012, +0.031] |
| CODA-FULL | coda_bepkt | PROBLEM_TRANSITION | PAPER_FULL − HDS | -0.150 | [-0.450, +0.021] |
| CODA-FULL | coda_bepkt | PROBLEM_TRANSITION | PAPER_FULL − PAPER_CONSTANT | -0.008 | [-0.063, +0.041] |
| CODA-FULL | coda_bepkt_cpp | ALL | PAPER_FULL − HDS | -0.068 | [-0.257, +0.058] |
| CODA-FULL | coda_bepkt_cpp | ALL | PAPER_FULL − PAPER_CONSTANT | -0.046 | [-0.107, +0.016] |
| CODA-FULL | coda_bepkt_cpp | PROBLEM_TRANSITION | PAPER_FULL − HDS | -0.125 | [-0.370, +0.087] |
| CODA-FULL | coda_bepkt_cpp | PROBLEM_TRANSITION | PAPER_FULL − PAPER_CONSTANT | -0.089 | [-0.269, +0.061] |

No stable added gain is observed over HDS or the new constant-cluster control in these comparisons. This does not establish equivalence or invalidate original Coda on other backbones/protocols. Some validation-state softmax distributions become highly concentrated; low KL therefore cannot by itself be interpreted as successful denoising. The diagnostic is retained without seed exclusion or post-test retuning.

The public module's gains depend on the backbone: it improves the simpler code-DKT in several settings, but shows no consistent extra gain on frozen HDS. Exact AUCs for all versions, including the constant controls, are in [metrics.csv](metrics.csv), [summary.csv](summary.csv), and [paired.csv](paired.csv). [training.csv](training.csv) and [state_diagnostics.csv](state_diagnostics.csv) cover the 12 independent full-component fits; `best_val_auc` in training.csv uses the 0–1 scale. No new AtCoder experiment or full-component experiment on the three unified datasets is claimed.


[config.csv](config.csv) explicitly lists the backbone, head-freezing rule, clustering control and training budget for each adapter group.
