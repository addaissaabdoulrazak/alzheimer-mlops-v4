# Arborescence et inventaire V4

```text
projet_data/
├── mlops/                   Contrats, inférence, API, interface, pipeline et revue
├── monitoring/              Collecte, alertes et tableau de bord
├── tests/mlops/             Contrôles V4, synthétiques et privés
├── docs/mlops/              Audit, guides, résultats des tests et chapitre LaTeX
├── scripts/                 Entrées Windows et scripts scientifiques existants
├── .dvc/ et dvc.yaml        Reproduction du pipeline synthétique
├── .github/workflows/       CI pour les tests et les images Docker
├── alzheimer_gnn/           Package scientifique et tests des deux axes
├── data/ et results/        Distributions locales de la V3
├── notebooks/               Notebooks scientifiques existants
└── mlops-runtime/           Artefacts et sorties locales générées, exclus de Git
```

| Emplacement | Fichiers ajoutés |
|---|---|
| Racine | `README_MLOPS.md`, `GUIDE_INSTALLATION_WINDOWS.md`, `GUIDE_DEMONSTRATION.md`, `DEMARRER_MLOPS.bat`, `ARRETER_MLOPS.bat`, `Makefile`, `requirements-models.txt`, `requirements-api.txt`, `requirements-streamlit.txt`, `requirements-mlops.txt` |
| Docker | `Dockerfile.api`, `Dockerfile.streamlit`, `docker-compose.yml`, `.dockerignore`, `.env.example` |
| Versionnement | `.dvc/config`, `.dvc/.gitignore`, `.dvcignore`, `dvc.yaml`, `dvc.lock`, `.github/workflows/mlops.yml` |
| Couche logicielle | `mlops/__init__.py`, `contracts.py`, `inference.py`, `api.py`, `ui.py`, `drift.py`, `synthetic.py`, `pipeline.py`, `registered.py`, `review.py`, `stage.py`, `.streamlit/config.toml` |
| Monitoring | `monitoring/prometheus.yml`, `alerts.yml`, `grafana/provisioning/datasources/prometheus.yml`, `grafana/provisioning/dashboards/dashboard.yml`, `grafana/dashboards/alzheimer.json` |
| Tests et Windows | `tests/mlops/test_v4.py`, `scripts/mlops.ps1`, `scripts/verifier_mlops.ps1` |
| Documentation et journal | `docs/mlops/AUDIT_V3.md`, `ARCHITECTURE.md`, `FASTAPI.md`, `STREAMLIT.md`, `DOCKER.md`, `MLFLOW.md`, `MONITORING.md`, `RAPPORT_TESTS.md`, `LIMITES_ET_AXE2.md`, `05_industrialisation_mlops.tex`, `LIVRAISON.md`, `contexte/2026-12-11_mlops_v4.md` |

Fichiers existants modifiés.

- `alzheimer_gnn/alzheimer_gnn/data.py` accepte des répertoires d’entrée et de sortie pour isoler les reconstructions.
- `alzheimer_gnn/alzheimer_gnn/experiment.py` partage le chargeur de modèles et les paramètres d’entraînement entre V3 et V4.
- `alzheimer_gnn/tests/test_config.py`, `test_data.py`, `test_experiment.py`, `test_report.py` et `pytest.ini` distinguent les tests qui utilisent les artefacts ou données privés.
- `requirements-ml.txt` réutilise le socle commun de dépendances.
- `.gitignore` exclut les artefacts privés et les sorties locales.
- `README.md` et les instructions de reprise donnent accès aux documents V4.
