# Notes et expériences du 4 au 6 décembre 2026

| Date | Question | Résultat et matériel |
|---|---|---|
| 4 et 5 décembre | Peut-on modifier une règle d'écriture dans un petit modèle et préserver les règles voisines ? | [Quatre expériences sur Pythia-14M et inventaire de Qwen3.8-27B](pythia/README.md). Deux éditions réussies isolément interfèrent à la génération. |
| 5 décembre | Choisir le mode de décodage à chaque demande raccourcit-il le temps nécessaire pour obtenir une réponse correcte ? | [Comparaison par tâche, sélecteur et 60 requêtes de calibration et d'évaluation](selecteur/README.md). Sur les 11 tâches du test BF16, DFlash2 termine en premier dans tous les cas. |
| 6 décembre | Le dernier token et les experts déjà actifs permettent-ils de prévoir les prochains experts de la première couche ? | Sur les mêmes 14 774 positions, le rappel passe de 22,28 % pour les experts fréquents à 45,63 % un token à l'avance. À seize tokens, les deux méthodes arrivent à 22,33 % et 22,41 %. [Mesures et simulation du cache](../studies/routage.md). |
| 6 décembre | Comment choisir les sept propositions de DFlash2 ? | [Comparaison sur 768 treillis et contrôle exhaustif](chemins/README.md). Le chemin le plus probable peut raccourcir le préfixe attendu. |
| 6 décembre | Qu'affiche un diagnostic UEFI quand le firmware autorise son lancement ? | [Source C, résultats et deux essais Q35 rejouables](ovmf/README.md). Le corrigé distingue les variables lues du refus de chargement. |
