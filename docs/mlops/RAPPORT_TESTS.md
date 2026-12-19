# Rapport des tests V4

Les contrôles ont été réalisés localement sous Windows avec Python 3.13.5 et PyTorch 2.10.0 CPU. Docker Desktop utilise des conteneurs Linux. Les suites privées restent dans le workspace autorisé.

| Contrôle | Résultat observé |
|---|---|
| Référence V3 avant intégration | 23 tests réussis. |
| Suites V3 et V4 réunies | 51 tests réussis, dont 27 contrôles V4. Deux avertissements de bibliothèques dans la session Windows. |
| Simulation de la CI sans ADNI | 42 tests réussis dans une copie contenant uniquement le code et les configurations. 9 vérifications privées exclues. |
| Reconstruction isolée des tables autorisées | 3 570 enregistrements sources, 2 525 visites retenues, 578 participants et 1 867 paires. Le CSV reconstruit dans le nouveau dossier est identique au CSV V3 lu avec pandas. |
| Concordance historique | Les résultats FastAPI pour les sept modèles correspondent aux prédictions conservées, avec la tolérance du script 04. Les valeurs par cas restent privées. |
| Pipeline synthétique | 48 participants, 96 paires, 7 modèles et 3 plis. Le test reste réservé. Les artefacts du candidat synthétique sont inscrits dans SQLite. |
| MLflow SQLite | Import historique exécuté. Enregistrement, relecture du modèle Python et promotion de démonstration vérifiés dans la suite V4. |
| MLflow dans Docker | Import V3 et réentraînement synthétique exécutés par le script Windows. Candidat XGBoost version 1, relu et matérialisé en local avec l’alias `demo`. |
| DVC 3.67.1 | Reproduction du pipeline synthétique réussie. `dvc.lock` généré. `dvc status` indique que les données et le pipeline sont à jour. |
| Pile Docker | Les deux images Linux ont été construites. Les cinq services sont sains. `DEMARRER_MLOPS.bat` puis `scripts/verifier_mlops.ps1` ont confirmé 7 modèles FreeSurfer, 2 modèles spatiaux, les réponses des deux endpoints de prédiction et le scrape Prometheus. |
| Contenu de l’image API | PyTorch 2.10.0+cpu, XGBoost CPU 3.1.3, CUDA indisponible. Absence des répertoires de données et de résultats incorporés dans l’image. |
| Prometheus | Configuration et cinq règles validées avec `promtool check config`. |
| Grafana | Tableau provisionné accessible dans l’API locale. Huit panneaux détectés. |
| Streamlit | AppTest valide la navigation et de vraies requêtes vers FastAPI. La page d’accueil servie par Docker répond HTTP 200. L’outil de navigation et son accès natif étaient indisponibles pour une vérification visuelle. |

Les commandes de reproduction sous Windows figurent dans les [instructions d’installation](../../GUIDE_INSTALLATION_WINDOWS.md). Le contrôle complet de l’API, de l’interface, du registre et de la configuration Compose se lance avec les deux suites.

```powershell
powershell -NoProfile -File .\scripts\mlops.ps1 -Action TestPrive
powershell -NoProfile -File .\scripts\verifier_mlops.ps1
```

Les tests sont distincts d’une validation sur de vraies IRM. La CI distante nécessite un dépôt configuré. Le chapitre LaTeX est fourni sous forme de source. Aucun compilateur LaTeX n’était disponible dans l’environnement de vérification.
