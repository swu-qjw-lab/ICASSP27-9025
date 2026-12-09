# Frozen encoder replacement and input fairness — Common Q5

Generic KT baselines test how general knowledge-tracing methods perform in programming education. Their inability to consume rich code features is a relevant domain-transfer limitation, not a reason to silently give them an unrelated encoder. Conversely, code, graph and diagnostic channels required by a PKT method are part of that complete method. Such native-input comparisons do not isolate architecture from representation quality.

`ENCODER / U_ENCODER` replaces both frozen code and problem-text encoders from GraphCodeBERT to CodeBERT, for HDS Full and the same parameter-matched single GRU. Inputs, source texts, split, targets, 768-dimensional CLS representation, maximum token length 256, optimizer recipe and seed list are held fixed; no new tuning is done. Both encoders process raw text without an explicit data-flow graph. [config.csv](config.csv) lists the controls and downstream parameters.

| Experiment | Dataset | Scope | A − B | ΔAUC (pp) | 95% CI (pp) |
|---|---|---|---|---:|---|
| ENCODER | bepkt | ALL | CodeBERT_FULL − GraphCodeBERT_FULL | -1.578 | [-2.221, -1.006] |
| ENCODER | bepkt | ALL | CodeBERT_FULL − CodeBERT_MATCHED_SINGLE | +3.008 | [+0.762, +6.179] |
| ENCODER | bepkt | ALL | GraphCodeBERT_FULL − GraphCodeBERT_MATCHED_SINGLE | +0.957 | [+0.509, +1.418] |
| ENCODER | aizu_java | ALL | CodeBERT_FULL − GraphCodeBERT_FULL | -0.397 | [-0.618, -0.164] |
| ENCODER | aizu_java | ALL | CodeBERT_FULL − CodeBERT_MATCHED_SINGLE | +1.107 | [+0.738, +1.470] |
| ENCODER | aizu_java | ALL | GraphCodeBERT_FULL − GraphCodeBERT_MATCHED_SINGLE | +1.240 | [+0.861, +1.662] |
| ENCODER | csedm_s19 | ALL | CodeBERT_FULL − GraphCodeBERT_FULL | -0.898 | [-1.449, -0.435] |
| ENCODER | csedm_s19 | ALL | CodeBERT_FULL − CodeBERT_MATCHED_SINGLE | +3.961 | [+0.628, +7.719] |
| ENCODER | csedm_s19 | ALL | GraphCodeBERT_FULL − GraphCodeBERT_MATCHED_SINGLE | +0.703 | [+0.283, +1.153] |

HDS−matched-single bootstrap intervals remain above zero under CodeBERT on the three datasets, supporting that the observed architecture benefit is not exclusive to GraphCodeBERT. Some CodeBERT single-state runs are unstable and substantially affect the mean; all seeds remain in the tables. The joint bootstrap and seed t-tests need not agree. This is a controlled HDS/single-state encoder experiment, not a common-encoder rerun of every external baseline.

[metrics.csv](metrics.csv), [summary.csv](summary.csv), [paired.csv](paired.csv). [gain_difference.csv](gain_difference.csv) reports (CodeBERT Full−Single) − (GraphCodeBERT Full−Single) as a separate difference-of-differences analysis, not a two-model A/B row.


[Input/encoder inventory](input_features.csv) records the baseline-specific channels and prediction timing.
