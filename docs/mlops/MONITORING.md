# Monitoring

## Supervision technique

Prometheus interroge `/metrics` toutes les dix secondes. Les histogrammes séparent les latences HTTP et d’inférence. Les étiquettes utilisent des catégories de route, de statut et de modèle. Les règles évaluent l’indisponibilité, les erreurs 5xx, le p95 supérieur à 500 ms et la dérive. Les alertes sont consultables dans Prometheus. Les notifications externes restent à configurer si le projet les autorise.

## Dérive des variables

Le pipeline calcule sur le train des seuils quantiles pour 49 variables et les effectifs par classe. Monter une référence statistique correspondant à la population réellement surveillée. Le champ `DRIFT_REFERENCE` attend un chemin visible par le conteneur. Exemple pour une référence copiée explicitement dans le volume privé d’artefacts.

```dotenv
DRIFT_REFERENCE=/srv/artifacts/reference_derive_train.json
DRIFT_ORIGIN=mesures
```

Après 100 requêtes valides de l’origine configurée, le service calcule un indice de stabilité des populations (PSI) par variable. Le seuil 0,25 est un seuil d’alerte de démonstration. Les compteurs de la fenêtre cumulée repartent à zéro au redémarrage. L’interface identifie les exemples synthétiques dans le contrat. Pour tester une référence synthétique, configurer `DRIFT_ORIGIN=synthetique`. Les résultats de dérive déclenchent une revue de données.

## Retour de références

Une revue hors ligne peut calculer des erreurs si au moins 20 paires disposent de deux références appariées pour le même modèle et la même version. Le CSV, préparé dans un emplacement privé autorisé, contient exactement les colonnes suivantes.

```csv
modele,version,estimation_gauche_mm3,estimation_droit_mm3,reference_gauche_mm3,reference_droit_mm3
```

```powershell
.\.venv-mlops\Scripts\python.exe -m mlops.review retours --csv chemin-prive/retours.csv --out mlops-runtime/retours-agreges-01.json
```

Sans références complètes en nombre suffisant, le rapport donne les effectifs. Toute dégradation confirmée demande une revue du protocole et de la population avant un réentraînement expérimental. La promotion continue de dépendre de la règle de validation et d’une décision de revue.
