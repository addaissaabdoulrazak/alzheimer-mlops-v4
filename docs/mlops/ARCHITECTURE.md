# Architecture V4

## Composants

```mermaid
flowchart LR
    U[Utilisateur local] --> S[Streamlit]
    S --> A[FastAPI]
    A --> B[Artefacts montés en lecture seule]
    A --> F[Estimateurs FreeSurfer et prototype de fantômes]
    S --> M[MLflow Tracking et registre]
    M --> DB[(SQLite et artefacts locaux)]
    P[Prometheus] -->|Scrape de métriques| A
    G[Grafana] --> P
    T[Pipeline de réentraînement] --> M
    R[Revue et promotion manuelle] --> M
    R --> B
```

FastAPI charge les poids CPU une fois au démarrage. La préparation intercale les mesures T0, T1 et la différence par région. L’intervalle en jours porte le total à 49 variables. Les graphes neuronaux ajoutent une identité de région. La version d’inférence dépend des empreintes de l’estimateur et de son normaliseur.

## Pipeline

```mermaid
flowchart LR
    D[Tables locales ou générateur synthétique] --> Q[Contrôles et préparation V3]
    Q --> L[Paires consécutives]
    L --> S[Partition par participant]
    S --> E[Exploration du train]
    E --> F[Normalisation sur train et entraînement]
    F --> V[Évaluation de validation et CV sur développement]
    V --> M[MLflow et agrégats]
    V --> G{MAE de validation par côté}
    G -->|Critère satisfait| R[Version candidate du registre]
    R --> P[Revue puis déploiement local]
    S --> H[Test réservé]
```

La V4 compare la MAE de validation à la médiane des deux côtés et exige une amélioration stricte d’au moins un côté. Parmi les modèles admissibles, elle choisit la plus faible MAE moyenne des deux côtés. L’arrêt anticipé utilise la validation. Le score de validation reste un indicateur interne. La validation croisée du développement exclut le test et emploie une validation interne pour les réseaux.

DVC versionne la reconstruction synthétique avec un cache local. La CI teste les deux axes sans dépendre d’ADNI. Pour une nouvelle livraison de données autorisées, une tâche locale pourrait vérifier l’intégrité du lot et déclencher la commande expérimentale vers un dossier unique. La revue d’un candidat garde la même étape manuelle. L’automatisation de production de bout en bout reste hors du niveau démontré.
