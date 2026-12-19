# Démonstration devant la professeure

## Préparation

Démarrer la pile, contrôler les sept modèles et préparer les deux expériences de démonstration.

```powershell
.\DEMARRER_MLOPS.bat
Invoke-RestMethod http://127.0.0.1:8000/ready
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Importer
powershell -NoProfile -File .\scripts\mlops.ps1 -Action Synthetique
Start-Process http://127.0.0.1:8501
```

## Parcours en huit minutes

1. **Accueil.** Présenter les 578 participants, 1 867 paires, 16 régions et deux cibles. Expliquer pourquoi les deux visites sont nécessaires et montrer la séparation des participants.
2. **Axe 1.** Sélectionner GNN, utiliser l’exemple synthétique, puis lancer l’estimation. Montrer les sorties gauche et droite en mm³, l’intervalle et la version servie. Refaire le calcul avec Ridge. Dans Swagger, ouvrir le contrat de la requête.
3. **Comparaison.** Choisir Benchmark historique V3 et Test historique. Lire la MAE GNN, environ 76,36 à gauche et 70,37 à droite. Passer à la validation croisée. Expliquer que l’ablation et le MLP restent compétitifs.
4. **Axe 2.** Générer un fantôme. Comparer les coupes T0, T1 et T1 alignée. Choisir le modèle avec arêtes et l’ablation. Les chiffres de Dice et les volumes concernent le fantôme.
5. **Expériences MLOps.** Ouvrir MLflow. Comparer l’import historique et l’entraînement synthétique. Montrer les métriques par côté, les courbes et la version enregistrée du candidat.
6. **Monitoring.** Faire une nouvelle requête puis actualiser la page. Montrer Prometheus et Grafana après quelques scrapes. Distinguer erreurs HTTP, latence, dérive des variables et erreur de prédiction avec références.
7. **Conclusion.** Expliquer l’automatisation locale, le choix manuel d’une version et les travaux nécessaires pour l’axe 2 sur IRM réelles.

Grafana utilise `admin` et le mot de passe local défini dans `.env` lors du premier démarrage du volume.
