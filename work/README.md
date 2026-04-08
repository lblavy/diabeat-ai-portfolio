# work

Ce dossier conserve quelques sorties d'exemple du projet.

Le but n'est pas de garder un historique complet de tous les essais. Le but est de montrer, concrètement, à quoi ressemblent les traces produites par l'application et par le pipeline de monitoring.

Ce qui est conservé ici :

- [diabeat_ui_audit/](diabeat_ui_audit) : exemple de journal d'appels de l'application.
- [pipeline_monitoring_data_models_20260324_095115_684762/](pipeline_monitoring_data_models_20260324_095115_684762) : run de référence, sans dégradation notable.
- [pipeline_monitoring_data_models_20260324_094607_198095/](pipeline_monitoring_data_models_20260324_094607_198095) : run dégradé en mode `--deviant-data`, conservé pour montrer un cas de drift et de baisse de performance.

Les timestamps dans les noms de dossiers correspondent simplement à la date et à l'heure d'exécution.

Les fichiers les plus utiles à lire sont en général :

- `report.md`
- `summary.json`
- `preprocessing_preview.json`
- les parquets dans `processed/`

Le log [diabeat_ui_audit/predict_requests.jsonl](diabeat_ui_audit/predict_requests.jsonl) est conservé comme exemple de traçabilité applicative.

Ces sorties peuvent être régénérées localement avec :

```bash
python pipeline_monitoring_data_models.py
python pipeline_monitoring_data_models.py --deviant-data
```

Autrement dit : ce dossier ne sert pas à stocker du vrac. Il sert à garder quelques preuves de fonctionnement lisibles dans le repo.
