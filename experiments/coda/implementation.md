# Necessary implementation choices for CODA-FULL

Based on [Coda](https://arxiv.org/html/2506.11107v1), with choices frozen before formal training. This is an independent HDS-interface adaptation, not exact author implementation or Table 1 reproduction.

| Component | Implemented choice |
|---|---|
| Graph / unrelated signals | Learnable dimension-weighted cosine; retain top 50% of similarity edges; exclude self-loops from isolation detection. An isolated code node is unwanted when its mean similarity to same-problem training Accepted code is below the median. With no training reference, it is not labelled unwanted. Other isolated nodes connect to their closest retained node. |
| Cluster-aware GCN | 768 dimensions; two layers and two-hop receptive field; sigmoid attention, weighted mean aggregation and residuals |
| Core / weak nodes | Three-cluster deterministic Lloyd K-means, at most 20 iterations; farthest-point initialization; earliest observed code in each cluster is core. Discrete clustering is recomputed but not differentiated. |
| Low-rank correction | 1536-dimensional prompt → rank 128 → 256-dimensional state residual, adapting the paper's dimensions to HDS |
| Prediction interface | Correct only the first 256 state dimensions of the existing 832-dimensional head input; retain the other 576 dimensions. Frozen backbone and original head. Do not feed the correction back into future recurrent state. The HDS prediction state already contains next-problem conditioning. |
| Denoising constraints | KL after state softmax, differentiating both current and reference states. Unwanted nodes reference the latest related node; weak nodes reference the earliest same-cluster core. Missing references contribute zero. |
| Navigation regularizer | Differentiable virtual SGD update; use the detached current prediction gradient as J proxy. Let s=sum(norm(g_pkt)×norm(delta_theta)); optimize s+s² with second-order gradients through the virtual update. Actual optimizer is Adam. |
| Constant-cluster control | All retained nodes use one cluster; same graph/noise identification, losses, initialization and 1,413,633 trainable adapter parameters |

Xavier initialization; three extra loss coefficients all 1; average over current prediction targets. Batch 32 visible prefixes, Adam learning rate 0.001, no weight decay, gradient clipping 1, maximum 10,000 updates, validation every 250 updates, patience 12 checks. Pair initialization and prefix order; select only by overall validation AUC. Seven mechanism checks and a real-backbone future-code/feedback perturbation check passed before final runs. They verify implementation behavior, not equivalence to unpublished author choices.

[Training records](training.csv) give stopping and selected steps. [Validation-only diagnostics](state_diagnostics.csv) report state entropy, concentration and correction magnitude. Numerical optimization behavior limits interpretation of the negative result.
