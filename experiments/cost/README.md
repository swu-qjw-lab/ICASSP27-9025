# Downstream parameter and computation costs — Common Q11

[parameter_counts.csv](parameter_counts.csv) counts downstream module parameters, including separate trainable and total counts. External frozen language/code encoders are excluded; buffers are not trainable parameters. Dataset-dependent embedding vocabularies mean some baseline counts vary substantially across datasets.

[timing.csv](timing.csv) separates forward-only inference from a complete optimization step. Both use an NVIDIA GeForce RTX 3090, float32, batch 8, sequence length 200 and the same cached-input fragments per dataset.

| Measurement | Warmup / repetitions | Included | Excluded |
|---|---|---|---|
| forward_only | 5 / 20 | Synchronized downstream model forward | Feature encoding, cache I/O, loss, backward, optimizer |
| forward_BCE_backward_Adam | 3 / 10 | Forward, BCE, backward and Adam update | External encoding, cache I/O and standalone prefix clustering preprocessing |

Coda optimization timing includes its frozen code-DKT backbone forward and updates the public adapter only; it is not a measured full-component Coda or frozen-HDS-adapter timing. Timing for `SPKT_TABLE2_REPRODUCTION` uses our Table 2 implementation with target-submission inputs. Parameter counts without a timing row do not imply that timing was measured.

Full/matched-single optimizer-step median-time ratios are approximately 1.93× (Java), 1.88× (BePKT) and 1.69× (S19), alongside overall AUC gains of approximately 1.240/0.957/0.703 pp in [SINGLE](../single_state/README.md). Dual-state organization has additional implementation cost; these ratios are not theoretical complexity, end-to-end preprocessing cost, or time-to-equal-accuracy estimates. No CPU diagnostic or figure is needed to interpret these GPU tables.
