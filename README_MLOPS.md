# Alzheimer V4 · Industrialisation locale

L’axe 1 estime les variations hippocampiques entre deux visites FreeSurfer avec les modèles du benchmark V3. L’axe 2 exécute un prototype spatial sur des fantômes 3D. La validation sur IRM réelles reste en attente.

## Démarrer sous Windows

Avec Docker Desktop en mode conteneurs Linux et le Python du projet installé, exécuter depuis la racine.

```powershell
.\DEMARRER_MLOPS.bat
Invoke-RestMethod http://127.0.0.1:8000/ready
Start-Process http://127.0.0.1:8501
```

Le script prépare un répertoire local d’artefacts autorisés, puis démarre la pile Compose. Le service charge les artefacts en lecture seule. La disponibilité complète de l’axe 1 se vérifie avec un total de sept modèles sous **modeles_axe1**.

| Service | URL locale par défaut |
|---|---|
| Streamlit | http://127.0.0.1:8501 |
| FastAPI · Swagger | http://127.0.0.1:8000/docs |
| MLflow | http://127.0.0.1:5000 |
| Prometheus | http://127.0.0.1:9090 |
| Grafana · Tableau de bord | http://127.0.0.1:3000/d/alzheimer-v4 |

```powershell
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Test
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Importer
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Synthetique
.\ARRETER_MLOPS.bat
```

L’import historique enregistre les agrégats de la V3 et leurs paramètres documentés. Le mode synthétique génère ses propres mesures et réserve un test par participant. Le mode expérimental reconstruit localement les paires et conserve les affectations historiques. Tout lancement utilise un nouveau dossier.

## Guides

- [Installation Windows](GUIDE_INSTALLATION_WINDOWS.md) et [parcours de démonstration](GUIDE_DEMONSTRATION.md).
- [Audit V3](docs/mlops/AUDIT_V3.md), [architecture](docs/mlops/ARCHITECTURE.md) et [rapport de validation](docs/mlops/RAPPORT_TESTS.md).
- [FastAPI](docs/mlops/FASTAPI.md), [Streamlit](docs/mlops/STREAMLIT.md), [Docker](docs/mlops/DOCKER.md), [MLflow](docs/mlops/MLFLOW.md) et [monitoring](docs/mlops/MONITORING.md).
- [Limites et suite de l’axe 2](docs/mlops/LIMITES_ET_AXE2.md) et [chapitre LaTeX](docs/mlops/05_industrialisation_mlops.tex).
- [Arborescence et inventaire des fichiers](docs/mlops/LIVRAISON.md).

Le niveau 1 MLOps est opérationnel pour la démonstration locale. La CI, le registre et la supervision ajoutent des composants d’automatisation avancée. Les modèles et fichiers dérivés d’ADNI restent dans l’environnement privé autorisé.
