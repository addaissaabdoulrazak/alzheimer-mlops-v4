# Audit technique de la V3

| Composant | Vérification |
|---|---|
| Code | Package `alzheimer_gnn/alzheimer_gnn`, installé en éditable dans la V3. Les scripts 01 à 04 utilisent ses fonctions de préparation, de benchmark et d'inférence. |
| Modèles | `results/` contient `Mediane.joblib`, `Ridge.joblib`, `RandomForest.joblib`, `XGBoost.joblib`, `MLP.pt`, `GNN.pt`, `Sans_aretes.pt` et `normalisation.joblib`. Les fichiers joblib sont réservés aux sources de confiance. |
| Transformation | Ordre de `config.COLS`, triplets intercalés T0, T1, T1−T0, puis intervalle pour le tabulaire. Le réseau reçoit aussi l'identité des 16 régions. Les trois StandardScaler ont respectivement 48, 1 et 2 entrées. |
| Résultats | `results/experience.json`, `effectifs_split.json`, `metriques_test.csv`, les fichiers de validation croisée et les historiques neuronaux décrivent le benchmark livré. La MAE GNN du CSV historique est de 76,364 à gauche et 70,372 à droite. Les résultats des autres réexécutions ont leur propre provenance. |
| Tests | 23 tests V3 exécutés et réussis sous Windows avant modification. La suite historique utilise les données privées pour certains tests. |
| Axe 2 | `scripts/07_prototype_3d.py`, `irm3d/` et `results/axe2_prototype/` contiennent les fantômes, les poids et la configuration de normalisation synthétiques. Le catalogue ne garantit pas la disponibilité locale des voxels réels. |
| Environnement | Le Python du PATH est 3.14.3. La `.venv` du projet fonctionne avec Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, joblib 1.5.3 et pytest 9.0.2. |
| Git et Docker | Le dossier est issu d'une distribution sans dépôt Git reconnu. La branche conditionnelle `feature/mlops-v4` ne s'applique pas à cet état. Docker Compose v2.40.3 est détecté. L'accès initial au moteur Docker est refusé dans le bac à sable. |

La V3 écrit les sorties de préparation à des emplacements fixes par défaut. La V4 doit isoler chaque exécution, conserver les affectations historiques par participant et exclure les données individuelles, les rapports HTML incorporant des cas et les artefacts privés de la CI et des images. Le service doit partager le chemin d'inférence V3, filtrer les diagnostics d'entrée et dissocier les métriques du benchmark, de validation et d'exploitation.
