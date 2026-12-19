# FastAPI

| Route | Contrat |
|---|---|
| GET /health | Processus démarré |
| GET /ready | Modèles réellement chargeables. HTTP 503 si aucun modèle axe 1 |
| GET /models | Modèles servis, versions, état des artefacts, codes et exemple synthétique |
| GET /metrics/experiment | Résultats agrégés par provenance et rapport synthétique 3D |
| GET /axes/status | Disponibilité du modèle tabulaire, du prototype 3D et statut IRM réelles |
| POST /predict/axe1 | Deux dictionnaires T0 et T1 de 16 mesures positives en mm³, intervalle positif en jours et nom de modèle |
| POST /predict/axe2/synthetic | Nom d’un modèle spatial, graine et index de coupe axiale |
| GET /metrics | Compteurs, histogrammes et jauges Prometheus |
| GET /monitoring | Résumé technique et agrégats de dérive |

L’exemple utilise la réponse du catalogue de modèles. Le champ `unite` vaut `mm3`. Les différences sont recalculées côté serveur. Les réponses indiquent le modèle, sa provenance, son empreinte et la durée de calcul.

```powershell
$catalogue = Invoke-RestMethod http://127.0.0.1:8000/models
$payload = $catalogue.exemple_synthetique | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/axe1 -ContentType application/json -Body $payload
```

Le code 422 signale une entrée incompatible. Le code 503 signale un artefact absent ou invalide. Les journaux d’accès Uvicorn sont désactivés et les journaux d’erreur restent limités aux catégories d’erreur. Swagger utilise des ressources distribuées dans l’image.
