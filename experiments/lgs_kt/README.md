# LGS-KT comparisons — Common Q2

There are two comparison directions. `LGS-U / U_LGS` evaluates the public-code-based causal LGS adaptation and its no-graph control on the three unified datasets (five seeds), alongside fixed HDS. `LGS-B` and `LGS-10` evaluate HDS and LGS on reconstructed Aizu source data (three seeds).

For Java/Python, `LGS-B / N_LGS_BUDGET` matches batch size 32, max 2600 Adam updates, validation every 13 updates and patience 20 checks. `*_SHORT130` selects within the first 130 updates; `*_EARLY_STOP` selects under the longer common rule. All checkpoint decisions preceded test evaluation. HDS uses learning rate 0.001/dropout 0.3 and LGS 0.003/dropout 0.03 with its fixed graph settings. Other method-specific inputs and hyperparameters remain fixed; this is not equal FLOPs or a pure state-architecture isolation.

For C/JavaScript, `LGS-10 / N_LGS_10E` compares HDS_FIRST10 with fixed LGS_E011. Both use a ten-epoch selection window, but HDS batch 64 and LGS batch 32 imply different update counts. HDS_FIRST10 is a saved first-ten-epoch view of a longer run, not a claim that the parent run stopped at epoch ten. [training_budget.csv](training_budget.csv) makes this explicit and records the actual longer-run stop in its note.

The author repository contains model code, but exact data cleaning, problem-graph assets and some grammar/quality features were unavailable. The local implementation reconstructs those inputs, uses disclosed proxy grammar features, and replaces future-dependent graph normalization with causal prefix normalization. Exact author sample counts and paper AUCs were not reproduced. The fixed E011 baseline was not replaced by a test-selected variant. [Author repository](https://github.com/xinjiesun-ustc/LGS-KT).

## Main results

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| LGS-U | aizu_java | ALL | LGS_CAUSAL_ADAPTED − LGS_NO_GRAPH | -0.354 | [-0.675, -0.066] |
| LGS-U | aizu_java | ALL | HDS_FULL − LGS_CAUSAL_ADAPTED | +2.184 | [+1.515, +2.984] |
| LGS-U | bepkt | ALL | LGS_CAUSAL_ADAPTED − LGS_NO_GRAPH | -0.165 | [-0.459, +0.087] |
| LGS-U | bepkt | ALL | HDS_FULL − LGS_CAUSAL_ADAPTED | +1.592 | [+0.825, +2.285] |
| LGS-U | csedm_s19 | ALL | LGS_CAUSAL_ADAPTED − LGS_NO_GRAPH | -0.373 | [-0.758, -0.056] |
| LGS-U | csedm_s19 | ALL | HDS_FULL − LGS_CAUSAL_ADAPTED | +1.765 | [+1.068, +2.571] |
| LGS-B | lgs_java | ALL | HDS_SHORT130 − LGS_SHORT130 | -0.003 | [-0.836, +0.886] |
| LGS-B | lgs_java | ALL | HDS_EARLY_STOP − LGS_EARLY_STOP | +1.829 | [+1.079, +2.590] |
| LGS-B | lgs_python | ALL | HDS_SHORT130 − LGS_SHORT130 | +0.107 | [-0.683, +0.801] |
| LGS-B | lgs_python | ALL | HDS_EARLY_STOP − LGS_EARLY_STOP | +1.273 | [+0.701, +1.873] |
| LGS-10 | lgs_c | ALL | HDS_FIRST10 − LGS_E011 | +0.100 | [-0.382, +0.584] |
| LGS-10 | lgs_javascript | ALL | HDS_FIRST10 − LGS_E011 | +1.301 | [-0.341, +2.793] |

Under the common long budget, HDS has higher overall AUC on Java/Python; this does not extend to every transition result. Java transition HDS−LGS is −1.489 pp with CI below zero; Python is −0.119 pp with CI crossing zero. The tiny Java short-budget difference (−0.003 pp) is not a robust ranking reversal. The no-graph LGS control is retained even where it scores higher than graph LGS. These are disclosed adapted-method comparisons, not upper-bound claims about the original LGS-KT.

[All per-seed/scenario results](metrics.csv), [summary](summary.csv), [paired results](paired.csv), [training budget](training_budget.csv), [dataset populations](../../data/datasets.csv).
