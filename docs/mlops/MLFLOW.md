# MLflow · Suivi et registre

MLflow Tracking fonctionne avec SQLite et le volume persistant Compose. Les courbes et mesures sont agrégées. Les exécutions synthétiques, expérimentales et historiques ont des expériences distinctes. Les résultats du benchmark importé conservent leur statut historique.

Le serveur vérifie les noms d’hôte et les ports déclarés. Compose autorise le nom interne `mlflow:5000` et les adresses locales configurées pour le navigateur et le client Windows. [Documentation MLflow](https://mlflow.org/docs/latest/self-hosting/)

```powershell
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Importer
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Synthetique
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Experimental -Out mlops-runtime/experience-locale-01
```

Le mode expérimental exige les deux tables sources dans `data/raw/` ou dans le chemin privé fourni avec `--raw`, et le fichier de partition historique ou son équivalent fourni avec `--historical-split`. Les poids issus des données privées restent locaux et leur copie dans MLflow exige l’option `--allow-private-models` vers l’instance autorisée. Sans suivi configuré, le pipeline produit les mêmes fichiers locaux et le verdict de validation.

## Réviser et mettre en service

Examiner les métriques des deux côtés et la stabilité de validation. Relever le numéro exact de version dans le registre. La commande de revue teste le chargement et matérialise les artefacts autorisés dans un nouveau dossier. L’alias `demo` est réservé au registre synthétique. Le registre expérimental utilise `valide`. La mise en service s’effectue ensuite dans Docker.

```powershell
.\.venv-mlops\Scripts\python.exe -m mlops.review promouvoir --mode synthetique --version 1 --out mlops-runtime/demo-v1
```

Utiliser le chemin validé dans `ALZ_MODEL_DIR` et suivre le guide Docker. Le numéro MLflow suit le registre. L’empreinte de service identifie les fichiers effectivement chargés.

## Déclenchement local sur un nouveau lot

Planifier, si nécessaire, une tâche Windows sous le compte autorisé. La tâche doit traiter un lot seulement après réception du manifeste et vérification des sommes de contrôle. Préparer dans son dossier les deux tables attendues par le chargeur V3 et renseigner un nouveau dossier d’expérience pour chaque empreinte de lot.

```powershell
.\.venv-mlops\Scripts\python.exe -m mlops.pipeline --mode experimental --raw D:\LotsPrives\lot-01 --out mlops-runtime/lot-01 --tracking-uri http://127.0.0.1:5000
```

Conserver localement l’empreinte acceptée et le résultat de la commande pour reprendre après une erreur. La tâche planifiée s’arrête au verdict de validation et à l’enregistrement autorisé. La revue du modèle et le passage en service se font ensuite selon la procédure ci-dessus.
