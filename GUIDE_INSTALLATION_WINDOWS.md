# Installation sous Windows

## Docker Desktop et préparation des artefacts

Démarrer Docker Desktop en mode Linux et ouvrir PowerShell à la racine du projet. Si la V3 fonctionne déjà dans `.venv`, son Python suffit à préparer les fichiers de service. Installer l’environnement V4 pour lancer les tests, les entraînements et le suivi depuis l’hôte.

```powershell
docker compose version
docker info --format '{{.OSType}}'
.\DEMARRER_MLOPS.bat
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/ready
```

Un premier build télécharge les images et les roues PyTorch CPU. En cas de port occupé, modifier le port concerné dans `.env` avant de redémarrer. Les liens Streamlit reprennent les ports MLflow et Grafana du fichier.

## Dépendances Python de la V4

```powershell
py -3.13 -m venv .venv-mlops
.\.venv-mlops\Scripts\python.exe -m pip install -r requirements-mlops.txt
.\.venv-mlops\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-mlops\Scripts\python.exe -m pip install -e .\alzheimer_gnn --no-deps
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Test
```

La suite privée se lance avec `-Action TestPrive`. Elle compare les artefacts locaux aux résultats historiques sans afficher les lignes ADNI. Le guide V3 reste applicable à l’environnement scientifique d’origine.

## FastAPI et Streamlit sans Docker

Utiliser deux terminaux. L’API prend les artefacts V3 de `results/` par défaut. Interrompre les services Compose sur les mêmes ports si nécessaire.

```powershell
.\.venv-mlops\Scripts\python.exe -m uvicorn mlops.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
.\.venv-mlops\Scripts\python.exe -m streamlit run mlops/ui.py --server.address=127.0.0.1 --server.port=8501
```

## Git, DVC et CI

La distribution est livrée sans métadonnées Git. Pour un futur dépôt privé, examiner la liste des fichiers indexables avec `git status --untracked-files=all` une fois le dépôt créé. Les notebooks existants peuvent contenir des sorties individuelles et sont exclus par défaut. Une copie publique éventuelle exige une revue des sources et une suppression des sorties dans des copies autorisées.

La configuration DVC utilise un cache local. Installer son CLI dans un environnement séparé et mettre l’environnement V4 en tête du PATH pour l’exécution du pipeline.

```powershell
py -3.13 -m venv .venv-dvc
.\.venv-dvc\Scripts\python.exe -m pip install dvc==3.67.1
$env:PATH = "$(Resolve-Path .venv-mlops\Scripts);$env:PATH"
.\.venv-dvc\Scripts\python.exe -m dvc repro
.\.venv-dvc\Scripts\python.exe -m dvc status
```

La seule sortie gérée par DVC est la démonstration synthétique sous `mlops-runtime/dvc-synthetic`. Une reproduction forcée peut la remplacer. Pour garder différentes exécutions, lancer la commande Python avec un nouveau dossier. Dans un futur dépôt Git, `python -m dvc config --unset core.no_scm` réactive l’intégration à Git.
