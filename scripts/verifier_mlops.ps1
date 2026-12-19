param(
    [int]$ApiPort = 8000,
    [int]$StreamlitPort = 8501,
    [int]$MlflowPort = 5000,
    [int]$PrometheusPort = 9090,
    [int]$GrafanaPort = 3000
)
$ErrorActionPreference = 'Stop'
$api = "http://127.0.0.1:$ApiPort"
$ready = Invoke-RestMethod "$api/ready" -TimeoutSec 15
if ($ready.modeles_axe1 -ne 7 -or $ready.modeles_axe2_synthetique -ne 2) {
    throw 'Le lot historique complet et les deux modeles spatiaux sont requis pour ce controle.'
}
$catalogue = Invoke-RestMethod "$api/models"
$payload = $catalogue.exemple_synthetique | ConvertTo-Json -Depth 8
$axe1 = Invoke-RestMethod "$api/predict/axe1" -Method Post -ContentType 'application/json' -Body $payload
$axe2 = Invoke-RestMethod "$api/predict/axe2/synthetic" -Method Post -ContentType 'application/json' -Body '{"graine":3100}'
if ($axe1.modele -ne 'GNN' -or $axe1.version.Length -ne 16 -or $axe2.provenance -ne 'synthetique_uniquement') {
    throw 'Les contrats de calcul ne correspondent pas au lot attendu.'
}
$aggregate = Invoke-RestMethod "$api/metrics/experiment"
if (($aggregate.sources | Where-Object provenance -eq 'historique_v3').mesures.test_historique.Count -ne 14) {
    throw 'Les metriques historiques par modele et par cote sont incompletes.'
}
Invoke-RestMethod "http://127.0.0.1:$StreamlitPort/_stcore/health" -TimeoutSec 15 | Out-Null
Invoke-RestMethod "http://127.0.0.1:$MlflowPort/api/2.0/mlflow/experiments/search" -Method Post `
    -ContentType 'application/json' -Body '{"max_results":1}' -TimeoutSec 15 | Out-Null
$grafana = Invoke-RestMethod "http://127.0.0.1:$GrafanaPort/api/health" -TimeoutSec 15
if ($grafana.database -ne 'ok') {
    throw 'Base Grafana indisponible.'
}
$target = $null
for ($attempt = 0; ($attempt -lt 8) -and (-not $target); $attempt++) {
    if ($attempt -gt 0) { Start-Sleep -Seconds 3 }
    $status = Invoke-RestMethod "http://127.0.0.1:$PrometheusPort/api/v1/targets" -TimeoutSec 15
    $target = $status.data.activeTargets | Where-Object { $_.labels.job -eq 'alzheimer-api' -and $_.health -eq 'up' }
}
if (-not $target) {
    throw 'Prometheus ne collecte pas les metriques FastAPI.'
}
Write-Output 'OK : 7 modeles FreeSurfer, 2 modeles spatiaux, estimations synthetiques et 5 services locaux.'
