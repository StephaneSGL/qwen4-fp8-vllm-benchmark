# Décodage spéculatif et experts : six expériences complémentaires

## 1. Jusqu'où Qwen4 accepte-t-il le brouillon de DFlash2 ?

Sur trois fenêtres entières de dix secondes après chauffe, DFlash2 a présenté sept propositions à chacun des 1 914 tours. Qwen4 en a accepté 5 151. La première proposition est acceptée dans 74,50 % des tours, les sept dans 14,94 %. Les rangs sont imbriqués : le septième compte uniquement si les six premiers passent. [Comptes par rang et par fenêtre](data/dflash2-rangs.json)

| Rang atteint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tours | 1 426 | 1 106 | 829 | 634 | 492 | 378 | 286 |

À départs de tours identiques, vérifier six propositions au lieu de sept aurait supprimé 286 tokens acceptés. Pour les compenser, il aurait fallu gagner plus de **4,05 % sur le temps complet du tour**. À cinq propositions, le seuil atteint 9,40 %. Modifier la largeur en situation réelle déplace les tours ultérieurs. Sur le build du banc, le contrôle CPU retrouve bien les descripteurs de largeur cible 7 et 6 aux plafonds 6 et 5. La compatibilité des longueurs entre hôte et GPU limite l'adaptation en cours de requête avec le backend PLE. [Contrôles de largeur](data/dflash2-largeurs.json)

Les trois moyennes consécutives sont 2,395, 2,844 et 2,832 tokens acceptés par tour. Pour les deux prévisions possibles dans l'ordre temporel, le report de la dernière moyenne se trompe de **0,231 token** en moyenne. Un modèle séparant la probabilité du premier succès et celle de poursuivre se trompe de **0,333**. Le report a été ajouté après la première lecture. Ces deux transitions proviennent de la même exécution. [Prévisions et scores pour les cinq règles](data/previsions-acceptation.json)

## 2. Choisir un chemin de sept propositions

Le sélecteur glouton prend le meilleur token à chaque position. Le prototype de Viterbi maximise la probabilité du chemin entier. Un troisième sélecteur maximise la somme des probabilités de ses sept préfixes : un premier désaccord arrête le gain. L'essai CPU utilise les tables gelées de la tête DFlash2, 16 candidats par position et 256 jeux de vecteurs cachés synthétiques. Les probabilités sont conditionnelles à ces 16 candidats et renormalisées à température 1.

| Séparation des scores | Longueur moyenne estimée, glouton | Viterbi | Optimisation du préfixe |
|---|---:|---:|---:|
| Faible | 0,2830 | 0,2649 | 0,2848 |
| Moyenne | 0,4735 | 0,4584 | 0,4770 |
| Forte | 2,0799 | 2,0848 | 2,0889 |

Dans les trois régimes, Viterbi modifie le premier choix dans 99, 64 et 15 cas sur 256. L'énumération exhaustive de 24 petits treillis retrouve l'optimum de longueur prévu par le troisième sélecteur. La mesure devant un vrai vérificateur Qwen4 reste ouverte. [Viterbi](data/viterbi.json) · [Préfixes](data/prefixe.json) · [Sélecteur de chemin](code/selecteur.py) · [Sélecteur de préfixe](code/chemin_prefixe.py)

## 3. Savoir quand supprimer les trois propositions n-grammes

Sur des réponses Qwen4 déjà générées, trois politiques relisent les mêmes séquences de tokens. La première propose toujours trois tokens. La deuxième les propose seulement si le suffixe possède une continuation connue. La troisième répartit au hasard le même quota de propositions par blocs de 64 tours. Chaque politique avance selon ses propres acceptations. Les 24 tirages aléatoires par campagne conservent le taux d'abstention à peu près égal.

| 192 réponses par campagne | Tours, trois propositions fixes | Tours, motif | Tours, témoin aléatoire médian | Positions, motif | Positions, aléatoire médian |
|---|---:|---:|---:|---:|---:|
| Témoins | 15 906 | 15 916 | 18 037 | 27 568 | 31 240,5 |
| Matrice | 15 402 | 15 418 | 17 468,5 | 26 851 | 30 422,5 |

Les deux campagnes reprennent les mêmes 30 prompts distincts. Dans les 384 réponses enregistrées, 122 couples de prompt et de sortie sont uniques. Sur les tours fixes du témoin sans motif, la proposition fait avancer de plus d'un token dans 12 cas sur 12 032. Avec motif, elle y parvient dans 1 807 cas sur 3 874. [Données des décisions et des tirages placebo](data/ngram-placebos.json)

Sur les huit épisodes d'atelier des périodes 01 et 07, la même décision réduit de **28 900 à 17 298** le nombre de positions vérifiées des 50 couples prompt-sortie distincts. Le nombre de tours passe de 7 225 à 7 227. Une décision retardée d'un tour réduit l'économie de positions de 40,15 % à 31,51 % et ajoute 9,11 % de tours. Ce rejeu compte les positions logiques sur des tokens déjà produits. Les durées observées sur les serveurs ont leur propre protocole de mesure. [Comptes par groupe et par politique](data/ngram-episodes.json) · [Essais serveur](../studies/serveur.md)

## 4. Compter les experts distincts d'un bloc

Deux séquences synthétiques ont le même histogramme d'experts. Avec huit tokens par bloc et huit experts activés par token, l'une mobilise 8 experts distincts par bloc et l'autre 64. Après permutation des positions, les deux donnent la même espérance, 43,46. Le calcul se fait par couche. Le script accepte aussi des traces réelles en JSON. [Code du calcul](code/empreinte.py) · [Contrôle exhaustif](data/ordre-synthetique.json)

Sur la trace publique FreeToken de Qwen3.8-Flash-Next NVFP4, 1 479 blocs de huit tokens d'une même requête donnent 41,89 experts distincts par couche aux sept premières positions et 46,00 après la huitième. Ajouter cette mesure de recouvrement à un modèle de coût a apporté peu d'information sur les temps GPU observés. Pour 1 926 passes à 5 ou 6 requêtes concurrentes, l'erreur relative moyenne est de 7,376 % avec la largeur et le temps précédent, de 7,393 % en ajoutant l'union précédente, et de 7,408 % en fournissant la variation d'union effectivement observée au tour courant. Chaque exécution compte pour le même poids dans la moyenne. Ces traces concernent un autre checkpoint et le décodage ordinaire. [Géométrie](data/freetoken-blocs.json) · [Temps par lot et plis hors tâche](data/freetoken-temps.json) · [Traces originales d'aswinkumar99 / FreeToken, CC BY 4.0](https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces/tree/13969e686ba033c9222e2696c59b0cf091297ad9)

## 5. Faire la différence entre un calcul juste et une réponse au bon format

Qwen4 a traité trois exercices demandant une seule expression Python lors des neuf périodes sur RTX, avec deux passages par exercice et par période. Le verdict principal accepte **32 réponses sur 54**. Une lecture secondaire de la première ligne d'expression complète en valide **36 sur 54**. Les quatre réponses récupérées calculent correctement le recouvrement de deux intervalles. Elles atteignent ensuite la limite de 256 tokens avec du texte supplémentaire. Dans les 18 essais d'arrondi, la première ligne est une déclaration de fonction qui sort de la grammaire demandée. Les résultats conservent le verdict principal et le diagnostic par réponse. [54 observations](data/python-54.csv)

## 6. Ce que voient les sondes des huit modèles de RouteVerify

Le classement des étapes de raisonnement, les 138 résultats hors pli et la méthode de réajustement figurent dans [l'étude RouteVerify](routeverify.md). Les essais du proposeur C++ de llama.cpp, les mesures appariées et les deux correctifs sont regroupés dans [l'étude llama.cpp](llama-cpp/README.md).

Depuis la racine du dépôt, `python3 -B analyses/verifier.py` vérifie les comptes publiés avec la bibliothèque standard. La mesure synthétique se rejoue avec `python3 -B analyses/code/empreinte.py --controle`.
