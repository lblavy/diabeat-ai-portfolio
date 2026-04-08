# data

Ce dossier contient les données d'entrée du projet ainsi que quelques artefacts de données générés et réutilisés par l'application ou par le pipeline.

Le projet repose principalement sur `NHANES`.

## Contenu

- [nhanes_all_cycles.csv](nhanes_all_cycles.csv) : dataset brut consolidé utilisé comme base principale du projet.
- [medical_diabetes_dataset.csv](medical_diabetes_dataset.csv) : dataset du cas d'usage initial, conservé pour l'analyse comparative et pour documenter pourquoi il n'a pas été retenu comme base principale.
- [processed/](processed) : datasets nettoyés et orientés métier, réutilisés par l'application locale.
- [generated/](generated) : fichiers intermédiaires générés par certaines étapes du pipeline.

## Logique générale

À partir des données brutes, j'ai construit deux jeux de données distincts :

- `nhanes_basic` pour une logique de dépistage et de repérage large ;
- `nhanes_bio` pour une logique plus ciblée, enrichie par biomarqueurs.

Les fichiers présents dans `processed/` correspondent à ces jeux de données préparés.

## Important

Les données sont conservées ici pour rendre le projet rejouable et lisible. Il ne s'agit pas d'une publication ouverte de datasets médicaux "produit fini", ni d'un dépôt pensé comme catalogue de données.

Les traitements, les choix de colonnes, les cibles, les arbitrages et les limites sont documentés dans le notebook principal [../diabeat-ai.ipynb](../diabeat-ai.ipynb).

Si besoin, le dataset `NHANES` consolidé peut être reconstruit via :

```bash
python tools/nhanes_dataset_retrieval.py
```

En pratique, ce dossier existe surtout pour que le notebook, l'application et le pipeline partent tous du même socle de données.
