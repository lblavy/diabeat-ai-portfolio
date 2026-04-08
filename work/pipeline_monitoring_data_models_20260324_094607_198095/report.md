# Pipeline Monitoring Data Models Report

- Generated at: `2026-03-24 09:46:55`
- Run directory: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_094607_198095`
- Raw NHANES CSV: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_094607_198095/nhanes_all_cycles.csv`
- Basic parquet: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_094607_198095/processed/nhanes_basic.parquet`
- Bio parquet: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_094607_198095/processed/nhanes_bio.parquet`

## Monitoring

- deviant_data_mode: `enabled`
- deviant_change: dataset=`basic` column=`bmi` strategy=`constant_high_value` fraction=`0.7500` replacement_value=`60.0` mean_before=`28.8008` mean_after=`52.2529`
- deviant_change: dataset=`bio` column=`hba1c` strategy=`constant_high_value` fraction=`0.7500` replacement_value=`14.0` mean_before=`5.7940` mean_after=`11.9536`

### nhanes_basic

- business_summary: Risque eleve de degradation du service d'aide a la decision.
- recommended_action: Bloquer la mise a disposition ou ouvrir une revue humaine avant tout usage operationnel.
- performance_status: `critical`
- performance_finding: metric=`accuracy` delta=`-0.368136` severity=`critical`
- performance_finding: metric=`precision` delta=`-0.102461` severity=`critical`
- performance_finding: metric=`f1` delta=`-0.124380` severity=`critical`
- performance_finding: metric=`roc_auc` delta=`-0.054272` severity=`critical`
- performance_finding: metric=`pr_auc` delta=`-0.053562` severity=`critical`
- performance_finding: metric=`positive_rate` delta=`0.405517` severity=`critical`
- drift_status: `critical`
- drift_max_psi: `2.336131`
- top_drift_feature: `bmi` psi=`2.336131`
- top_drift_feature: `age` psi=`0.000000`
- top_drift_feature: `gender` psi=`0.000000`
- top_drift_feature: `blood_pressure_systolic` psi=`0.000000`
- top_drift_feature: `blood_pressure_diastolic` psi=`0.000000`

### nhanes_bio

- business_summary: Risque eleve de degradation du service d'aide a la decision.
- recommended_action: Bloquer la mise a disposition ou ouvrir une revue humaine avant tout usage operationnel.
- performance_status: `critical`
- performance_finding: metric=`accuracy` delta=`-0.529303` severity=`critical`
- performance_finding: metric=`precision` delta=`-0.652723` severity=`critical`
- performance_finding: metric=`f1` delta=`-0.471290` severity=`critical`
- performance_finding: metric=`roc_auc` delta=`-0.110634` severity=`critical`
- performance_finding: metric=`pr_auc` delta=`-0.252174` severity=`critical`
- performance_finding: metric=`positive_rate` delta=`0.586582` severity=`critical`
- drift_status: `critical`
- drift_max_psi: `2.362168`
- top_drift_feature: `hba1c` psi=`2.362168`
- top_drift_feature: `age` psi=`0.000000`
- top_drift_feature: `gender` psi=`0.000000`
- top_drift_feature: `bmi` psi=`0.000000`
- top_drift_feature: `glucose_level` psi=`0.000000`

## nhanes_basic

- rows: 7758
- threshold: 0.4100000000000001
- accuracy: 0.29311678267594743
- precision: 0.15177593490846503
- recall: 0.9390125847047435
- f1: 0.2613146551724138
- roc_auc: 0.7135367806619476
- pr_auc: 0.2515157068470791
- positive_rate: 0.8237947924722867

```text
              precision    recall  f1-score   support

           0     0.9539    0.1939    0.3223      6725
           1     0.1518    0.9390    0.2613      1033

    accuracy                         0.2931      7758
   macro avg     0.5528    0.5665    0.2918      7758
weighted avg     0.8471    0.2931    0.3142      7758

```

- confusion_matrix: `[[1304, 5421], [63, 970]]`

### Reference Comparison - nhanes_basic

- reference_run_name: `basic_final_logreg`
- reference_run_id: `5c042d70762643349201da662728fad9`
- evaluation_scope: `test_split_notebook_seed_42`

| metric | reference | current | delta |
|--|--:|--:|--:|
| threshold | 0.410000 | 0.410000 | 0.000000 |
| accuracy | 0.661253 | 0.293117 | -0.368136 |
| precision | 0.254237 | 0.151776 | -0.102461 |
| recall | 0.798645 | 0.939013 | 0.140368 |
| f1 | 0.385694 | 0.261315 | -0.124380 |
| roc_auc | 0.767808 | 0.713537 | -0.054272 |
| pr_auc | 0.305078 | 0.251516 | -0.053562 |
| positive_rate | 0.418278 | 0.823795 | 0.405517 |

## nhanes_bio

- rows: 3771
- threshold: 0.5400000000000001
- accuracy: 0.4128878281622912
- precision: 0.1863330843913368
- recall: 0.9344569288389513
- f1: 0.3107098381070984
- roc_auc: 0.8490632075984723
- pr_auc: 0.5940305340511507
- positive_rate: 0.7101564571731637

```text
              precision    recall  f1-score   support

           0     0.9680    0.3268    0.4887      3237
           1     0.1863    0.9345    0.3107       534

    accuracy                         0.4129      3771
   macro avg     0.5772    0.6307    0.3997      3771
weighted avg     0.8573    0.4129    0.4635      3771

```

- confusion_matrix: `[[1058, 2179], [35, 499]]`

### Reference Comparison - nhanes_bio

- reference_run_name: `bio_final_rf`
- reference_run_id: `4a299bf34d934792a092d0dab0528271`
- evaluation_scope: `test_split_notebook_seed_42`

| metric | reference | current | delta |
|--|--:|--:|--:|
| threshold | 0.540000 | 0.540000 | 0.000000 |
| accuracy | 0.942190 | 0.412888 | -0.529303 |
| precision | 0.839056 | 0.186333 | -0.652723 |
| recall | 0.732210 | 0.934457 | 0.202247 |
| f1 | 0.782000 | 0.310710 | -0.471290 |
| roc_auc | 0.959698 | 0.849063 | -0.110634 |
| pr_auc | 0.846204 | 0.594031 | -0.252174 |
| positive_rate | 0.123575 | 0.710156 | 0.586582 |
