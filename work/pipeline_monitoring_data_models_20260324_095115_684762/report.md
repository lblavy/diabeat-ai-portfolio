# Pipeline Monitoring Data Models Report

- Generated at: `2026-03-24 09:52:33`
- Run directory: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_095115_684762`
- Raw NHANES CSV: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_095115_684762/nhanes_all_cycles.csv`
- Basic parquet: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_095115_684762/processed/nhanes_basic.parquet`
- Bio parquet: `C:/dev/dIAbeat-ai/work/pipeline_monitoring_data_models_20260324_095115_684762/processed/nhanes_bio.parquet`

## Monitoring

- deviant_data_mode: `disabled`

### nhanes_basic

- business_summary: Aucun signal de degradation notable n'a ete detecte sur ce run.
- recommended_action: Le pipeline peut etre conserve en l'etat tout en poursuivant la surveillance reguliere.
- performance_status: `ok`
- performance_finding: none
- drift_status: `ok`
- drift_max_psi: `0.000000`
- top_drift_feature: `age` psi=`0.000000`
- top_drift_feature: `gender` psi=`0.000000`
- top_drift_feature: `bmi` psi=`0.000000`
- top_drift_feature: `blood_pressure_systolic` psi=`0.000000`
- top_drift_feature: `blood_pressure_diastolic` psi=`0.000000`

### nhanes_bio

- business_summary: Aucun signal de degradation notable n'a ete detecte sur ce run.
- recommended_action: Le pipeline peut etre conserve en l'etat tout en poursuivant la surveillance reguliere.
- performance_status: `ok`
- performance_finding: none
- drift_status: `ok`
- drift_max_psi: `0.000000`
- top_drift_feature: `age` psi=`0.000000`
- top_drift_feature: `gender` psi=`0.000000`
- top_drift_feature: `bmi` psi=`0.000000`
- top_drift_feature: `glucose_level` psi=`0.000000`
- top_drift_feature: `hba1c` psi=`0.000000`

## nhanes_basic

- rows: 7758
- threshold: 0.4100000000000001
- accuracy: 0.6612529002320185
- precision: 0.2542372881355932
- recall: 0.7986447241045499
- f1: 0.3856942496493689
- roc_auc: 0.7678084188327929
- pr_auc: 0.3050776636102221
- positive_rate: 0.4182779066769786

```text
              precision    recall  f1-score   support

           0     0.9539    0.6401    0.7662      6725
           1     0.2542    0.7986    0.3857      1033

    accuracy                         0.6613      7758
   macro avg     0.6041    0.7194    0.5759      7758
weighted avg     0.8607    0.6613    0.7155      7758

```

- confusion_matrix: `[[4305, 2420], [208, 825]]`

### Reference Comparison - nhanes_basic

- reference_run_name: `basic_final_logreg`
- reference_run_id: `5c042d70762643349201da662728fad9`
- evaluation_scope: `test_split_notebook_seed_42`

| metric | reference | current | delta |
|--|--:|--:|--:|
| threshold | 0.410000 | 0.410000 | 0.000000 |
| accuracy | 0.661253 | 0.661253 | 0.000000 |
| precision | 0.254237 | 0.254237 | 0.000000 |
| recall | 0.798645 | 0.798645 | 0.000000 |
| f1 | 0.385694 | 0.385694 | 0.000000 |
| roc_auc | 0.767808 | 0.767808 | 0.000000 |
| pr_auc | 0.305078 | 0.305078 | 0.000000 |
| positive_rate | 0.418278 | 0.418278 | 0.000000 |

## nhanes_bio

- rows: 3771
- threshold: 0.5400000000000001
- accuracy: 0.9421904004242906
- precision: 0.8390557939914163
- recall: 0.7322097378277154
- f1: 0.782
- roc_auc: 0.9596976207914344
- pr_auc: 0.8462042245139474
- positive_rate: 0.1235746486343145

```text
              precision    recall  f1-score   support

           0     0.9567    0.9768    0.9667      3237
           1     0.8391    0.7322    0.7820       534

    accuracy                         0.9422      3771
   macro avg     0.8979    0.8545    0.8743      3771
weighted avg     0.9401    0.9422    0.9405      3771

```

- confusion_matrix: `[[3162, 75], [143, 391]]`

### Reference Comparison - nhanes_bio

- reference_run_name: `bio_final_rf`
- reference_run_id: `4a299bf34d934792a092d0dab0528271`
- evaluation_scope: `test_split_notebook_seed_42`

| metric | reference | current | delta |
|--|--:|--:|--:|
| threshold | 0.540000 | 0.540000 | 0.000000 |
| accuracy | 0.942190 | 0.942190 | 0.000000 |
| precision | 0.839056 | 0.839056 | 0.000000 |
| recall | 0.732210 | 0.732210 | 0.000000 |
| f1 | 0.782000 | 0.782000 | 0.000000 |
| roc_auc | 0.959698 | 0.959698 | 0.000000 |
| pr_auc | 0.846204 | 0.846204 | 0.000000 |
| positive_rate | 0.123575 | 0.123575 | 0.000000 |
