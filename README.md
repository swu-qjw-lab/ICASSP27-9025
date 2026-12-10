# HDS-PKT rebuttal experiments

## Rebuttal and review index

| Rebuttal item | Original review concern | Evidence |
| --- | --- | --- |
| Common Q1 · Dual-state interaction | 1C66 comment 1, 222B weakness 1, 2B0F point 1, 04FF weakness 1 | Architecture discussion in the rebuttal |
| Common Q2 · LGS-KT and Coda | LGS-KT: 1C66 comment 3, 222B weakness 2, 2B0F point 1, 04FF weakness 4. Coda: 1C66 comment 3 and 222B weakness 2 | [LGS-KT](experiments/q2_lgs_kt/results.csv) / [Code](experiments/q2_lgs_kt/experiment.py), [Coda](experiments/q2_coda/results.csv) / [Code](experiments/q2_coda/experiment.py) |
| Common Q3 · SPKT on CSEDM S19 | 1C66 comment 2, 222B weakness 4, 2B0F point 4, 04FF weakness 2 | [SPKT](experiments/q3_spkt/results.csv) / [Code](experiments/q3_spkt/experiment.py) |
| Common Q4 · State summary | 1C66 comment 2, 222B weaknesses 3–4, 2B0F point 3, 04FF weakness 3. The mean-pooling control addresses 222B weakness 3 | [State summary and pooling](experiments/q4_state_summary/results.csv) / [Code](experiments/q4_state_summary/experiment.py) |
| Common Q5 · Inputs and capacity | 1C66 comment 3, 222B weakness 3 and clarification 1 (input portion), 2B0F points 2 and 4 | [Matched inputs and capacity](experiments/q5_input_capacity/results.csv) / [Code](experiments/q5_input_capacity/experiment.py) |
| Common Q6 · Problem information in initialization | 222B clarification 2 | [Initialization](experiments/q6_initialization/results.csv) / [Code](experiments/q6_initialization/experiment.py) |
| 1C66 · Prediction difficulty after a problem change | Comment 4 (first-submission error analysis) | [Prior-episode attempt groups](experiments/1c66_transition_difficulty/results.csv) / [Code](experiments/1c66_transition_difficulty/experiment.py) |
| 222B · External baselines at problem changes | Weakness 4 (Figure 3) | [Nine external baselines](experiments/222b_external_baselines/results.csv) / [Code](experiments/222b_external_baselines/experiment.py) |
| 04FF · Skill memory | Weakness 3 (skill-memory ablation) | [Skill memory](experiments/04ff_skill_memory/results.csv) / [Code](experiments/04ff_skill_memory/experiment.py) |

## Supplementary experiments for original review concerns

Both supplementary experiments address comment 3 from reviewer 1C66.

| Original review concern | Supplementary experiment | Evidence |
| --- | --- | --- |
| 1C66 · Coverage of strong baselines | HDS-PKT under the reconstructed ECKT assignment-split protocol; comparison with published ECKT results | [Results](experiments/1c66_eckt_comparison/results.csv) / [Code](experiments/1c66_eckt_comparison/experiment.py) |
| 1C66 · Sensitivity to the student split | HDS-PKT sensitivity across four student splits | [Results](experiments/1c66_student_split_sensitivity/results.csv) / [Code](experiments/1c66_student_split_sensitivity/experiment.py) |
