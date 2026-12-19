# Docker

La commande `docker compose up --build -d` construit et démarre les services. Préparer d’abord le répertoire d’artefacts avec `python -m mlops.stage` ou utiliser le script Windows. Le contexte de construction sélectionne les sources Python et les dépendances via une liste d’inclusion. Les poids, volumes cliniques, données individuelles, environnements et secrets restent hors des images.

Le réseau Compose relie les cinq services. Tous les ports hôte sont liés à `127.0.0.1`. Les volumes nommés conservent la base et les artefacts MLflow, les séries Prometheus et les réglages Grafana. Les deux montages d’artefacts de l’API sont en lecture seule.

```powershell
docker compose config --quiet
docker compose up --build -d --wait
docker compose ps
powershell -NoProfile -File .\scripts\verifier_mlops.ps1
docker compose logs --tail 30 api mlflow
docker compose down
```

Pour déployer un candidat local déjà revu, mettre `ALZ_MODEL_DIR` dans `.env` sur le nouveau répertoire de service puis exécuter `docker compose up -d --force-recreate api`. Vérifier `/models` et `/ready`. Pour revenir à la version précédente, remettre le chemin précédent et recréer l’API.
