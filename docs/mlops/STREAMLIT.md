# Streamlit

Les six pages consomment les réponses de l’API et de MLflow sur le réseau local.

| Page | Usage |
|---|---|
| Accueil | Contexte scientifique, chiffres agrégés et état des services |
| Axe 1 | Choix d’un modèle disponible et inférence sur un exemple synthétique ou un CSV |
| Comparaison | Test historique, validation croisée et résultats de l’expérience montée, selon la provenance |
| Axe 2 | Visualisation de trois coupes de fantômes et inférence avec le modèle spatial sélectionné |
| Expériences MLOps | Exécutions, hyperparamètres, métriques et versions inscrites dans MLflow |
| Monitoring | Requêtes suivies, taux d’erreur, latence et état de dérive |

Pour l’import, télécharger le modèle CSV dans la page Axe 1. Chaque ligne représente l’un des codes attendus avec les valeurs T0 et T1 en mm³. Renseigner l’intervalle dans l’interface. Les mesures sont envoyées uniquement à l’API privée locale. Supprimer d’un export les colonnes d’identité avant de l’utiliser.
