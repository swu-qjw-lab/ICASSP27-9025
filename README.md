# HDS-PKT rebuttal experiments

## Rebuttal and review index

| Rebuttal item | Original review concern | Evidence |
| --- | --- | --- |
| Common Q1 · Dual-state interaction | 1C66 comment 1, 222B weakness 1, 2B0F point 1, 04FF weakness 1 | [Architecture comparison](#q1-dual-state-interaction) |
| Common Q2 · LGS-KT and Coda | LGS-KT: 1C66 comment 3, 222B weakness 2, 2B0F point 1, 04FF weakness 4. Coda: 1C66 comment 3 and 222B weakness 2 | [LGS-KT](results/q2_lgs_kt.csv), [Coda](results/q2_coda.csv) |
| Common Q3 · SPKT on CSEDM S19 | 1C66 comment 2, 222B weakness 4, 2B0F point 4, 04FF weakness 2 | [SPKT](results/q3_spkt.csv) |
| Common Q4 · State summary | 1C66 comment 2, 222B weaknesses 3–4, 2B0F point 3, 04FF weakness 3. The mean-pooling control addresses 222B weakness 3 | [State summary and pooling](results/q4_state_summary.csv) |
| Common Q5 · Inputs and capacity | 1C66 comment 3, 222B weakness 3 and clarification 1 (input portion), 2B0F points 2 and 4 | [Matched inputs and capacity](results/q5_input_capacity.csv) |
| Common Q6 · Problem information in initialization | 222B clarification 2 | [Initialization](results/q6_initialization.csv) |
| 1C66 · Prediction difficulty after a problem change | Comment 4 (first-submission error analysis) | [Prior-episode attempt groups](results/1c66_transition_difficulty.csv) |
| 222B · External baselines at problem changes | Weakness 4 (Figure 3) | [Nine external baselines](results/222b_external_baselines.csv) |
| 04FF · Skill memory | Weakness 3 (skill-memory ablation) | [Skill memory](results/04ff_skill_memory.csv) |

## Evaluation and reporting

We predict correctness for the next submission given the student's observed history and the identity of the selected or assigned problem. Its text and skill vector are static problem information. A transition target is the first eligible submission following a change in problem ID, including a return to an earlier problem.

The unified protocol uses an approximately 60/20/20 split by student (split seed 42), a train-supported test problem set, and chronological chunks of at most 200 submissions. First submissions in independent chunks and padding are excluded as targets. The Aizu Java, BePKT, and CSEDM S19 test sets contain 86, 84, and 66 students, respectively. Paired runs use the same targets and seeds (42, 2023, 2024, 2025, 3407), except where the reconstructed Aizu protocol is specified below. Checkpoints are selected by validation AUC.

AUC is reported as a percentage. Differences and CI endpoints are in percentage points. Differences use the unrounded AUC means where available. The CSEDM S19 Table 3 row reproduces the paper's reported means. Confidence intervals are unadjusted 95% percentile intervals from joint resampling of students and paired seeds. The p-values are from two-sided paired t-tests over seed-level AUCs. Holm adjustments use the original test families. Blank fields indicate statistics not reported for that contrast.

## Q1 Dual-state interaction

PST updates a persistent coding-ability state per submission and updates programming knowledge at the end of an exercise process. HDS-PKT updates its intra-problem state per submission. At a problem change, an attention-weighted state summary, the last intra-problem state, the problem representation, the final outcome, and the number of attempts describe the completed episode for the inter-problem update. The resulting inter-problem state and the next problem representation initialize the next intra-problem state. LGS-KT supplies graph representations of within-problem revisions and cross-problem relationships to a recurrent predictor. The distinction from a generic hierarchical recurrent model is the problem-conditioned transfer between the two states at an episode boundary.

## Q2 LGS-KT and Coda

**LGS-KT.** The [released implementation](https://github.com/xinjiesun-ustc/LGS-KT) was adapted to the unified student splits, targets, and GraphCodeBERT code features. Missing grammatical features were replaced with proxies. Graph normalization used only the submission history available at prediction time. The four reconstructed Aizu subsets used a shared 64/16/20 sequence split (seed 1025) and three run seeds (1025, 42, 3407). Java and Python used batch size 32, up to 2,600 optimizer updates, validation every 13 updates, and a patience of 20 checks. C and JavaScript used a ten-epoch validation selection window with HDS-PKT batch size 64 and LGS-KT batch size 32. The reconstructed samples differ from the authors' exact samples. Sequence-level splitting can place the same student in multiple partitions.

**Coda.** The [released fusion module](https://github.com/bigdata-ustc/Coda-PKT) grouped previously observed submissions to the same problem. We evaluated it on frozen code-vector DKT and HDS-PKT backbones and trained a new fusion prediction head without access to target code or labels. The adapter used a learning rate of 0.001, batches of 3,200 cached targets, at most 100 epochs, and patience 15. The code-vector DKT backbone used here differs from the generic DKT baseline in Table 2.

## Q3 SPKT on CSEDM S19

Our Table 2 SPKT reproduction used the target submission's code, the resulting proximity score, and its timestamp. We retrained SPKT with historical code and proximity, using the last observed timestamp as the query time and retaining static next-problem information. Training used a learning rate of 0.001, batch size 128, dropout 0.2, and validation-based stopping with a maximum of 200 epochs and patience 20. The comparison uses the paper's Full HDS-PKT checkpoint for each seed on the same 10,704 targets. The pre-submission Holm family comprises two HDS-PKT references across three datasets for the overall scope.

## Q4 State summary and pooling

The removal ablation drops the attention-pooled trajectory while retaining the last intra-problem state, problem representation, final outcome, and attempt count. The pooling control instead assigns equal weight to every submission state and keeps the summary network and state updates. The CSEDM S19 overall row comes from Table 3, and the Aizu Java transition row comes from the separate paired summary-removal runs. Pooling tests are adjusted across three datasets within each scope.

## Q5 Input and capacity controls

The matched Single State uses one persistent 404-dimensional GRU with a projection to 256 dimensions. Both models use the same inputs, prediction head, and skill-memory interface. We replace the frozen code and problem-text encoders together, holding their 768-dimensional output size, data, training recipe, and targets fixed. The encoders process token sequences without explicit data-flow graphs. The fixed HDS-PKT control settings for Aizu Java, BePKT, and CSEDM S19 are (learning rate, batch size, dropout) of (0.001, 64, 0.3), (0.005, 32, 0.5), and (0.005, 64, 0.3), respectively. The models use Adam, weight decay 0.0001, at most 200 epochs, and patience 20. The overall Holm family covers the three GraphCodeBERT capacity contrasts and three initialization contrasts. The CodeBERT comparisons are reported without Holm adjustment.

## Q6 Initialization

Both models receive the next problem in the prediction head and its skill-memory readout. The control initializes the intra-problem state from the inter-problem state alone. The Full model additionally uses the next problem representation in this initialization, adding 65,536 parameters.

## Reviewer-specific experiments

- **1C66.** We group transition targets by 1, 2–3, or 4+ observed submissions in the immediately preceding episode. The table gives target counts and group AUCs for the same HDS-PKT model. The differences compare each group with the one-attempt group.
- **222B.** We evaluate nine Table 2 baselines on the same transition targets and use retrained pre-submission SPKT. PST retains its code encoder and state updates, with both training losses using the next-submission correctness label. HDS-PKT ranks second on Aizu Java and first on BePKT and CSEDM S19. The original external-baseline Holm family has 36 contrasts. Retrained SPKT uses its separate six-contrast transition family.
- **04FF.** We compare dual- and single-state models with memory removed from both, then measure the effect of adding it back to HDS-PKT in the same run cohort. The no-memory models were evaluated on the same prediction targets and seeds. The overall Holm family covers both contrasts across three datasets.
