# HDS-PKT rebuttal evidence

|Review question|Experiment ID / subject|Result tables|Settings and interpretation|
|-|-|-|-|
|Common Q1|State semantics, update timing and information flow|[Capacity control](experiments/single_state/paired.csv), [initialization](experiments/initialization/paired.csv)|[Architecture comparison](protocol.md#state-organization-and-novelty-common-q1)|
|Common Q2|LGS-U / LGS-B / LGS-10: LGS-KT on unified and reconstructed Aizu data|[Summary](experiments/lgs_kt/summary.csv), [paired](experiments/lgs_kt/paired.csv), [budget](experiments/lgs_kt/training_budget.csv)|[LGS-KT](experiments/lgs_kt/README.md)|
|Common Q3|SPKT-H / SPKT-PRE: our Table 2 reproduction and the pre-submission adaptation|[Summary](experiments/spkt/summary.csv), [paired](experiments/spkt/paired.csv)|[SPKT and dataset context](experiments/spkt/README.md)|
|Common Q4; R2 Q1|SUMMARY-REMOVE / POOL: trajectory removal and uniform pooling|[Summary](experiments/state_summary/summary.csv), [paired](experiments/state_summary/paired.csv)|[State summary](experiments/state_summary/README.md)|
|Common Q5|ENCODER: frozen encoder replacement and input fairness|[Summary](experiments/encoder/summary.csv), [paired](experiments/encoder/paired.csv), [config](experiments/encoder/config.csv)|[Encoder and inputs](experiments/encoder/README.md)|
|Common Q6|SINGLE: parameter-matched single GRU|[Summary](experiments/single_state/summary.csv), [paired](experiments/single_state/paired.csv), [config](experiments/single_state/config.csv)|[Single state](experiments/single_state/README.md)|
|Common Q7|INIT-Q / INIT-K-REMOVE: next-problem initialization and historical transfer ablation|[Summary](experiments/initialization/summary.csv), [paired](experiments/initialization/paired.csv)|[Initialization](experiments/initialization/README.md)|
|Common Q8|PST adapted to next-submission correctness|[Transition results](experiments/external_baselines/summary.csv)|[PST protocol](protocol.md#pst-adaptation-common-q8)|
|Common Q9|CODA-DKT / CODA-HDS / CODA-N-PUBLIC / CODA-FULL|[Summary](experiments/coda/summary.csv), [paired](experiments/coda/paired.csv), [training](experiments/coda/training.csv)|[Coda versions and backbones](experiments/coda/README.md)|
|Common Q10|RESET-INFER / RESET-TRAIN: fixed-checkpoint inference and retraining|[Inference](experiments/sequence_reset/inference_summary.csv), [retraining](experiments/sequence_reset/retraining_summary.csv), [paired](experiments/sequence_reset/paired.csv)|[Sequence/reset settings](experiments/sequence_reset/README.md)|
|Common Q11|Downstream parameters and computation|[Parameter counts](experiments/cost/parameter_counts.csv), [timing](experiments/cost/timing.csv)|[Cost measurement](experiments/cost/README.md)|
|R2 Q2|EXTERNAL, with SPKT-PRE cross-reference: transition baselines|[Summary](experiments/external_baselines/summary.csv), [paired](experiments/external_baselines/paired.csv), [SPKT reference](experiments/external_baselines/referenced_results.csv)|[External baselines](experiments/external_baselines/README.md)|
|R4 Q1|MEMORY-LEGACY / MEMORY-SUPPLEMENTARY: skill-memory increment and architecture without memory|[Summary](experiments/skill_memory/summary.csv), [paired](experiments/skill_memory/paired.csv)|[Skill memory](experiments/skill_memory/README.md)|
|R4 Q2|Dataset sizes and limits of generalization|[Dataset populations and splits](data/datasets.csv)|[Dataset notes](data/README.md)|

R3's overlapping concerns are covered by the common questions. Experiments specific only to R1 were outside the requested additional-experiment scope.

## Shared files

* [Protocol](protocol.md): prediction timing, partitions, validation selection, target alignment and PST adaptation.
* [Statistics](statistics.md): units, paired student/seed intervals, paired t-tests and explicit Holm families.
* [Datasets](data/datasets.csv): reference versus reconstructed populations, split sizes, transition fractions and episode-fragment P95.
* [Data dictionary](data/README.md): column meanings and interpretation of missing fields.
* [Source inventory](data/source_files.csv): relative source labels and hashes for provenance; source payloads remain in the original project.

