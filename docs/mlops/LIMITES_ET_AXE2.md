# Limites scientifiques et prochaines étapes

Les entrées de l’axe 1 contiennent les mesures acquises à T1. Il s’agit d’une régression rétrospective sur volumes FreeSurfer. Les résultats n’établissent ni pronostic à T0 ni conclusion diagnostique. Le test V3 a déjà été consulté lors de versions antérieures. L’avantage du GNN sur le test V3 n’est pas confirmé par les cinq plis de développement. Une cohorte indépendante et une analyse tenant compte de la dépendance des paires intra-participant sont nécessaires.

L’axe 2 utilise des masques générés et un recalage par translation sur des fantômes. Les poids synthétiques servent à tester l’enchaînement géométrie, caractéristiques et graphe. Les métriques des fantômes ne sont pas des estimations des performances sur IRM. Le statut des acquisitions et la validation des véritables voxels restent à confirmer.

1. Inventorier et vérifier les archives reçues dans le stockage autorisé. Confirmer l’association entre image, participant, visite et ensemble historique.
2. Tester la conversion DICOM/NIfTI ou l’ingestion NIfTI sur un lot pilote. Vérifier les affines, espacements, orientations, la couverture et le contrôle visuel.
3. Choisir un recalage longitudinal adapté à la géométrie physique. Valider les segmentations régionales et estimer les volumes dans leur grille native.
4. Construire les graphes sur les régions validées, isoler les cibles hippocampiques et réentraîner avec un protocole groupé.
5. Comparer aux modèles FreeSurfer sur des paires et références communes et réserver une cohorte indépendante.

La V4 atteint le niveau 1 sur le périmètre de démonstration locale. Le niveau 2 demanderait notamment une exécution déclenchée et vérifiée sur de nouvelles données, des contrôles automatisés de mise en service et de retour arrière, ainsi qu’une supervision reliée à une exploitation durable.
