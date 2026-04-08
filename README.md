# dIAbeat-ai

*Early detection powered by AI*  
*Anticiper le diabète, grâce aux données*

Ce dépôt présente un projet d'IA tabulaire centré sur le repérage précoce de profils à risque de diabète à partir de données de santé structurées.

Le livrable principal est le notebook [diabeat-ai.ipynb](diabeat-ai.ipynb). Autour de ce notebook, j'ai construit une application locale de démonstration, une API `FastAPI`, du tracking `MLflow`, du versioning `DVC` et un pipeline de monitoring rejouable.

![Interface de l'application](assets/appli_screenshot.png)

# 1. Présentation

Ce projet traite du repérage de patients à risque de diabète ou de prédiabète. En pratique, l'identification précoce de ce genre de profils repose sur des données cliniques, biologiques et comportementales dont l'interprétation peut être complexe.

Le but du projet a été de développer une application de démonstration, d'aide à la décision, capable d'analyser des données de santé tabulaires et de repérer des profils à risque de diabète, profils qui devront ensuite être revus par un professionnel de santé.

Le projet couvre l'ensemble de la chaîne :

- récupération et préparation des données ;
- construction des datasets ;
- entraînement et sélection des modèles ;
- intégration dans une application locale ;
- traçabilité, versioning et monitoring.

L'application a été pensée dans un cadre académique avec une posture de prudence et sans visée de déploiement clinique réel.

# 2. L'approche retenue

Mon approche a d'abord été de me concentrer sur les données.

J'ai sélectionné les données publiques `NHANES`, riches, documentées et défendables pour construire un projet sérieux de ML tabulaire.

À partir des données brutes, j'ai produit deux jeux de données :

- `nhanes_basic`, pour une logique de dépistage et de repérage large ;
- `nhanes_bio`, pour une logique plus ciblée, enrichie par biomarqueurs.

J'ai ensuite structuré mon analyse autour de deux approches complémentaires :

- un modèle basique orienté dépistage ;
- un modèle biomarqueurs orienté confirmation.

Une fois les modèles entraînés, j'ai mis en place une application locale avec des modules d'inférence et d'interprétabilité, une API et une interface graphique fonctionnelle. Le tout avec de la traçabilité et du monitoring.

Tout est documenté et versionné.

# 3. Les principaux résultats

À partir des données brutes issues de `NHANES`, j'ai produit un dataset brut consolidé puis deux datasets nettoyés et orientés métier.

Les datasets et les traitements associés sont documentés dans le notebook. Les artefacts de données utiles au projet sont versionnés avec `DVC`.

J'ai ensuite cherché les meilleurs modèles pour répondre aux deux problématiques retenues :

- dépistage large avec le dataset basique ;
- confirmation avec le dataset biomarqueurs.

Le résultat final est le suivant :

- un modèle `basic` pour le repérage clinique large de type LogisticRegression;
- un modèle `bio` pour une analyse enrichie par biomarqueurs de type RandomForestClassifier.

Pour sélectionner ces modèles, j'ai testé un certain nombre de types de modèles en cherchant les meilleurs hyperparamètres (GridSearchCV) puis j'ai optimisé les seuils des meilleurs.

Autour de ces modèles, j'ai construit :

- une application locale avec API et UI ;
- un suivi des runs et des artefacts dans `MLflow` ;
- un pipeline de monitoring rejouable, avec comparaison à une référence et mode `--deviant-data`.

Les métriques détaillées, les choix de modélisation, les seuils retenus et les arbitrages sont documentés dans le notebook.

![Performances du modèle biomarqueurs](assets/perfmodel.png)

# 4. Ce que montre ce projet

Ce projet montre surtout une démarche complète autour d'un cas d'usage de santé :

- cadrage métier et posture d'usage prudente ;
- travail sur les données, pas seulement sur le modèle ;
- construction de deux approches complémentaires ;
- explicabilité et restitution interprétée ;
- intégration dans une application locale fonctionnelle ;
- premiers éléments d'industrialisation locale avec `Git`, `DVC`, `MLflow` et monitoring.

Autrement dit, ce repo n'est pas seulement un notebook d'analyse, ni seulement une petite UI. C'est un projet de ML appliqué, documenté de bout en bout.

# 5. Comment parcourir le repo

Si je devais recommander un parcours de lecture simple :

1. commencer par le notebook [diabeat-ai.ipynb](diabeat-ai.ipynb) ;
2. regarder ensuite l'application dans [diabeat-ui/](diabeat-ui/) ;
3. consulter le pipeline de monitoring dans [pipeline_monitoring_data_models.py](pipeline_monitoring_data_models.py) ;
4. parcourir les exemples d'artefacts conservés dans [work/](work/) ;
5. si besoin, consulter le support de soutenance [présentation dIAbeat-ai.pdf](présentation%20dIAbeat-ai.pdf).

Le dossier [work/](work/) est conservé volontairement avec quelques sorties d'exemple. Le but est de montrer à quoi ressemblent concrètement les traces et livrables produits par l'application et par le pipeline.

![Flux applicatif](assets/fluxApplicatif.png)

# 6. Contenu principal du dépôt

- [diabeat-ai.ipynb](diabeat-ai.ipynb) : notebook principal, technique, narratif et documentaire.
- [diabeat-ui/](diabeat-ui/) : application locale de démonstration, avec backend `FastAPI`, logique d'inférence et UI statique.
- [pipeline_monitoring_data_models.py](pipeline_monitoring_data_models.py) : pipeline de monitoring et de comparaison aux références.
- [tools/](tools/) : scripts utilitaires, dont la récupération `NHANES`.
- [data/](data/) : données attendues par le notebook et par l'application.
- [work/](work/) : exemples de sorties, rapports et traces d'exécution conservés comme preuves de fonctionnement.
- `mlruns/` : non versionné dans cette version allégée du dépôt. Il est généré localement après exécution du notebook.
- [assets/](assets/) : images et schémas utilisés dans la documentation.
- [présentation dIAbeat-ai.pdf](présentation%20dIAbeat-ai.pdf) : support de présentation conservé comme complément de lecture.

# 7. Les limites identifiées

Les principales limites se trouvent au niveau des données, des modèles et du cadre d'exécution.

Les données `NHANES` sont riches, mais elles restent un sous-ensemble construit pour une enquête de santé publique, avec leurs propres contraintes de disponibilité et de représentativité.

Les deux modèles retenus n'ont pas le même rôle ni le même niveau de performance. Le modèle basique sert surtout au repérage large et reste limité en précision. Le modèle biomarqueurs est plus solide, mais lui aussi doit être utilisé avec prudence.

L'application développée ainsi que les éléments d'industrialisation sont suffisants pour une démonstration technique et académique, mais largement insuffisants pour envisager une mise en production. Son utilisation exige dans tous les cas une interprétation par un professionnel de santé.

Autrement dit :

- ce n'est pas un dispositif médical ;
- ce n'est pas une solution de production ;
- la démonstration est locale et non hébergée publiquement ;
- l'interface reste simple, parce que le cœur du projet est le travail ML et la documentation de la chaîne complète.

# 8. Rejouer le projet en local

## Environnement minimal

- `Python 3.13`

## Installation

### Variante générique

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p .dvc_storage
```

### Variante Windows

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (!(Test-Path .dvc_storage)) { New-Item -ItemType Directory .dvc_storage | Out-Null }
```

Si `Activate.ps1` est bloqué :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Données attendues

Pour rejouer le projet dans son état actuel, les fichiers suivants doivent être présents dans [data/](data/) :

- [data/nhanes_all_cycles.csv](data/nhanes_all_cycles.csv)
- [data/medical_diabetes_dataset.csv](data/medical_diabetes_dataset.csv)

`nhanes_all_cycles.csv` peut être reconstruit si nécessaire via [tools/nhanes_dataset_retrieval.py](tools/nhanes_dataset_retrieval.py).

## Lancer le notebook

```bash
jupyter notebook
```

Puis ouvrir [diabeat-ai.ipynb](diabeat-ai.ipynb) et lancer `Run All`.

Le notebook génère notamment les artefacts de `data/processed/` et les runs `mlruns/` relus ensuite par l'application et par `MLflow`.

## Lancer la démo locale

Cette étape suppose que le notebook a déjà été exécuté une première fois, car l'application recharge des artefacts produits dans `data/processed/` et dans `mlruns/`.

```bash
python -m uvicorn diabeat_ui.api:app --app-dir diabeat-ui
```

Puis ouvrir `http://127.0.0.1:8000`

## Lancer MLflow

Dans cette version du dépôt, le dossier `mlruns/` n'est pas fourni. Il est recréé localement par l'exécution du notebook. Si le notebook n'a pas encore été rejoué, il n'y aura donc rien à afficher dans `MLflow`.

```bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Puis ouvrir `http://127.0.0.1:5000`

Expériences principales utilisées dans le projet :

- `nhanes_basic_diabetes_risk`
- `nhanes_bio_diabetes_diagnosed`
- `pipeline_monitoring_data_models`

## Lancer le pipeline de monitoring

```bash
python pipeline_monitoring_data_models.py
```

Mode deviant :

```bash
python pipeline_monitoring_data_models.py --deviant-data
```

# 9. Note sur la démo locale

L'application locale a été pensée comme une démonstration technique.

Elle n'a pas vocation à être exposée publiquement telle quelle, et certains choix de simplification sont assumés comme tels dans le projet. L'intérêt principal de cette brique est de montrer l'intégration des modèles, la restitution, l'explicabilité et la traçabilité des appels.

# 10. Ce que je voulais montrer avec ce projet

Ce projet me sert surtout à montrer que je sais :

- partir d'un besoin imparfait et recadrer la source de données ;
- documenter les choix plutôt que les masquer ;
- construire une solution de ML tabulaire complète ;
- relier notebook, modèles, API, UI et monitoring dans un même fil logique ;
- assumer clairement les limites du projet au lieu de les maquiller.

En bref : ici, le cœur du sujet, c'est le notebook et tout le travail ML autour. Le reste existe pour rendre ce travail exploitable, lisible et démontrable.
