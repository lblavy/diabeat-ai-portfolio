# diabeat-ui

Ce dossier contient l'application locale de démonstration du projet.

Son rôle n'est pas de remplacer le notebook. Son rôle est de montrer que les modèles entraînés peuvent être réutilisés dans une petite application fonctionnelle, avec API, interface graphique, explicabilité et traçabilité minimale.

## Ce qu'on trouve ici

- [diabeat_ui/](diabeat_ui) : logique backend de l'application.
- [static/](static) : interface HTML / CSS / JS.
- [ressources/](ressources) : images utilisées par l'interface.
- [main.py](main.py) : point d'entrée simple pour l'application.
- [run_ui.ps1](run_ui.ps1) : helper PowerShell de lancement local.

## Ce que fait l'application

L'application recharge les artefacts produits par le notebook, lit les runs `MLflow`, exécute l'inférence et renvoie une restitution interprétée.

Elle expose :

- une API `FastAPI` ;
- une UI statique simple ;
- un audit des appels dans [../work/diabeat_ui_audit/](../work/diabeat_ui_audit/).

## Important

Cette brique a été pensée comme une démonstration technique locale.

Elle n'a pas vocation à être exposée telle quelle en production. Le but est surtout de montrer l'intégration des modèles, la restitution et la cohérence globale du projet entre notebook, API, UI et monitoring.

## Lancer l'application

Depuis la racine du projet :

```bash
python -m uvicorn diabeat_ui.api:app --app-dir diabeat-ui
```

Puis ouvrir :

```text
http://127.0.0.1:8000
```

Cette étape suppose que le notebook a déjà été exécuté une première fois, afin que les artefacts utiles aient bien été générés.
