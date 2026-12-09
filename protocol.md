# Training and evaluation protocol

## Prediction timing and target identity

The task is to predict whether submission t+1 is correct after observing submission t. Available history includes previously submitted code, feedback and attempted problems. The identity and static metadata of the next assigned/selected problem are known at prediction time; its text and skills come from the problem catalogue, not the student's future code. This is conditional prediction for a known next problem, not prediction of which problem the student will select.

The target submission's source code, correctness, diagnostic feedback and future timestamp are excluded from the pre-submission protocol. Our SPKT reproduction in Table 2 (`SPKT_TABLE2_REPRODUCTION`) had access to the target submission's code, proximity metric and timestamp. The retrained `SPKT_STRICT_NEXT` uses historical code and proximity and takes the last observed timestamp as its PKR query time.

`ALL` includes every eligible next-submission target. `WITHIN_PROBLEM` means the problem ID equals the preceding observed problem ID. `PROBLEM_TRANSITION` means it differs: the first target submission after a problem switch. A return to a previously attempted problem is still a transition. These scopes are defined after the documented filtering and chunking. Padding and the first submission in each independent chunk are not targets.

Saved predictions were aligned by interaction/target identity and labels, not array position alone. Each paired comparison uses the same target set, student grouping and corresponding random seeds. Sequence/reset experiments use their own common target intersection; their absolute AUCs must not be substituted for the main-table target set.

## Unified protocol

The three unified datasets use a fixed approximately 60/20/20 split by student (split seed 42), chronological order, and nonoverlapping chunks of at most 200 submissions; length-one chunks are discarded. The formal test set uses the shared train-supported problem scope, filters before rechunking, and then constructs targets. The population and both pre-filter and formal evaluation counts are in [datasets.csv](data/datasets.csv).

Supplementary experiments use five seeds: 42, 2023, 2024, 2025 and 3407. The fixed HDS structural-control recipes are Java (learning rate 0.001, batch 64, dropout 0.3), BePKT (0.005, 32, 0.5) and S19 (0.005, 64, 0.3), Adam with weight decay 1e-4, at most 200 epochs and patience 20. Experiment-specific exceptions are recorded in the experiment directories. Model inputs and frozen feature caches are held constant within each stated control, not necessarily across all external methods.

## Reconstructed source-data protocols

| Protocol group | Population and split | Seeds | Training rule |
|---|---|---|---|
| N_LGS_BUDGET | Reconstructed Aizu Java/Python; sequence split 64/16/20, seed 1025 | 1025, 42, 3407 | Both methods: batch 32, max 2600 Adam updates, validation every 13 updates, patience 20 checks; retain validation-best checkpoint within first 130 updates too |
| N_LGS_10E | Reconstructed Aizu C/JavaScript; same sequence split | 1025, 42, 3407 | Compare each method's validation-best within 10 epochs; HDS batch 64, LGS batch 32, so updates are not matched |
| N_CODA_PUBLIC / N_CODA_FULL | Reconstructed BePKT multilingual/C++; student split 70/10/20, seed 42, then chunk at 200 | 1025, 42, 3407 | Frozen HDS references; separate public-module adapters and independent full-component adapters |

LGS native sequence lengths are C 180, Java 230, Python 220 and JavaScript 90. Some students occur in multiple native LGS partitions, so these are not unseen-student experiments. Exact author samples and final splits were unavailable for both LGS-KT and Coda; source reconstruction does not imply author-equivalent reproduction. HDS retains its necessary static problem, skill and historical feedback channels. The LGS budget experiment matches updates and validation opportunities, not FLOPs or wall time.

## Selection and the role of the test set

For the formal HDS-PKT experiments, each candidate hyperparameter configuration was evaluated on all five seeds. We selected the configuration with the highest mean validation AUC across those seeds and the checkpoint with the highest validation AUC in each run. The Full model and ablations in the paper use the same hyperparameters. We used the test set only for final evaluation after model selection.

Supplementary runs used fixed settings or settings selected on validation data. The LGS-KT equal-budget and Coda full-component experiments selected checkpoints by validation AUC before final test evaluation. The supplementary analyses evaluate additional contrasts on the existing test splits, so their confidence intervals are exploratory.

## State organization and novelty (Common Q1)

| Method | State meaning and update timing | Information transferred at a problem switch |
|---|---|---|
| HDS-PKT | The intra-problem state tracks progress within the current episode. The inter-problem state aggregates completed episodes. | The state summary, final intra-problem state, problem, last response and episode length form the episode representation that updates the inter-problem state. This state and the next problem initialize the next intra-problem state. |
| PST | Coding ability persists across problems and updates per submission; programming knowledge updates at process completion | Two states and the next problem support the original process-level prediction |
| LGS-KT | Same-problem evolution and cross-problem similarity supply graph representations to a recurrent predictor | Graph-derived information flows into the recurrent prediction path |
| Generic hierarchical RNN | Lower-level events and higher-level segments | Final states or pooled segments are already established mechanisms |

The contribution claim is the particular organization and transfer of states for submission-level PKT, not invention of GRUs, attention, memory, or two timescales. [Parameter matching](experiments/single_state/README.md) tests this organization as a whole. The states remain predictive latent variables; no representation-probing experiment establishes a direct cognitive interpretation. Related sources: [PST](https://yxonic.github.io/pdfs/li2022pst.pdf), [LGS-KT](https://doi.org/10.1016/j.neunet.2025.107164).

## PST adaptation (Common Q8)

The original PST target is whether the next programming-exercise process contains at least one Accepted submission. Here, after observing submission t, the coding-ability and programming-knowledge states plus the next problem predict the binary label of submission t+1. Both within-problem attempts and the first attempt after a switch are scored.

The CIG/CTG code encoder, two-state updates and position mechanism are retained. The adapted training loss is 0.5 × BCE(main probability, next label) + 0.5 × MSE(auxiliary probability, next label); the auxiliary target is the same binary next-submission label rather than the original continuous score. The target code and feedback are unavailable, and initial/padded positions are masked. Report this baseline as **PST adapted to next-submission correctness**, not a reproduction of its original process-level task. [Author repository](https://github.com/rosen1998/PST).
