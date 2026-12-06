# Jusqu'où peut-on prévoir les experts de Qwen4 ?

Sur quatre tâches d'agent, le dernier token et les experts actifs permettent de retrouver en moyenne **47,89 % des huit experts** du token suivant dans la première couche. Le dernier token seul en retrouve **46,07 %**. À huit tokens de distance, l'écart entre la méthode combinée et les simples fréquences tombe à **1,62 point**. Aucun temps d'inférence n'a été mesuré avec cette prédiction.

## 1. Prévoir les experts futurs

Le panel comprend deux tâches courtes d'instrumentation et deux tâches longues sur un convoyeur et un enrouleur. Qwen4 a généré les réponses sur RTX PRO 6000 en mode agent `xhigh`. Après déduplication des prompts et des sorties de trois périodes de référence, il reste 85 réponses et 19 445 transitions. Le premier routeur du checkpoint est rejoué sur CPU à partir du prompt complet. Pour chaque position, il choisit huit experts sur 256. Le rappel est la taille de l'intersection entre les huit experts prévus et les huit activés, divisée par huit. [Checkpoint évalué](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63)

Chaque tâche est réservée à tour de rôle et les trois autres servent à constituer les tables de fréquences et de transitions. Sur les 19 445 transitions à un token, le choix des huit experts les plus fréquents donne 20,57 %. Le dernier token seul atteint 46,07 %, la combinaison token et routes 47,89 %. Sur les 2 281 transitions dont le dernier identifiant était absent des trois tâches d'apprentissage, le rappel passe de 21,44 à 36,22 %.

Pour comparer les distances, les 14 774 mêmes positions de départ sont conservées dans les 58 réponses assez longues pour observer les sept horizons. Aucune prédiction n'accède aux tokens intermédiaires ou à la réponse suivante.

| Distance en tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Huit experts les plus fréquents (%) | 22,28 | 22,26 | 22,36 | 22,30 | 22,33 | 22,31 | 21,17 |
| Dernier token et routes (%) | 45,63 | 34,19 | 27,24 | 23,92 | 22,41 | 21,77 | 20,82 |

![Rappel de sélection des experts par distance sur les mêmes positions de départ](figures/horizons-experts.png)

L'archive NumPy contient le nombre d'experts retrouvés pour chacun des six prédicteurs, des sept horizons et des 14 774 départs. Le calcul du rappel se résume à la moyenne des nombres retrouvés divisée par huit. Les quatre tâches partagent des outils et le calcul porte sur la première des 40 couches. [Résultats et périmètre](data/resultats-routage.json) · [Comptages par position](data/horizons.npz)

## 2. Précharger des experts

Dans une simulation de cache LRU de 32 experts, sans préchargement, **90 580** lectures d'experts manquent le cache. La règle de préchargement s'appuie sur le dernier token et utilise les routes quand ce token est absent des tables. Elle propose au plus deux ou huit experts par transition. Les comptages incluent les chargements à la demande et ceux anticipés.

| Nombre maximal proposé | Défauts à la demande | Transferts anticipés | Transferts totaux |
|---|---:|---:|---:|
| 0 | 90 580 | 0 | 90 580 |
| 2 | 85 382 | 9 953 | 95 335 |
| 8 | 63 660 | 80 937 | 144 597 |

Avec deux propositions, les défauts à la demande diminuent de 5,74 % et le nombre total de transferts augmente de 5,25 %. La simulation compte les transferts. L'effet sur le temps de génération dépend du coût des transferts et de leur recouvrement avec le calcul sur le matériel visé.

## 3. Anticiper la première erreur de raisonnement

Sur ProcessBench, chaque paire associe deux solutions du même problème. L'une est entièrement correcte et l'autre contient une première erreur à l'étape j. Les préfixes s'arrêtent au même indice, avant j pour la prévision et après lecture de j pour le second test. Les 200 problèmes admissibles, dont 29 avec le même générateur, sont répartis en cinq plis par problème, stratifiés par corpus. Qwen4 lit sur CPU des solutions écrites par d'autres modèles. [Corpus ProcessBench et révision](https://huggingface.co/datasets/Qwen/ProcessBench/tree/3bdcd5371ed567559a78f559c01c13a6deee7604)

| Classement du chemin erroné parmi deux solutions | Avant la première erreur | Après lecture de l'étape |
|---|---:|---:|
| Générateur | 62,25 % | 62,25 % |
| Routes | 57 % | 67 % |
| Texte, longueurs et générateur | 66 % | 72 % |
| Texte, longueurs, générateur et routes | 64,5 % | 71 % |

Avant l'erreur, les routes seules classent correctement 114 des 200 paires. Leur ajout au témoin change la concordance de **-1,5 point**, avec un intervalle apparié à 95 % de **-6,5 à +3,5 points**. Chaque ligne du CSV contient les marges hors pli d'une paire. Une marge positive donne un point et une marge nulle un demi-point. Le score dépend de la disponibilité de deux solutions. [Marges des 200 paires](data/paires-maths.csv)

![Classement des paires avant et après lecture de la première erreur](figures/paires-maths.png)

Sur CHAINED, le test porte sur le risque d'erreur à la prochaine étape d'une trajectoire unique en logique. Les 88 questions de test contiennent 788 frontières d'étape, dont 84 précèdent une première erreur. L'AUROC du témoin texte, position et longueur passe de **0,725 à 0,722** avec les routes, soit -0,003 avec un intervalle apparié à 95 % de -0,032 à +0,028. La précision moyenne passe de 0,208 à 0,179. Dans les deux corpus, l'ajout de la première couche de routage n'améliore pas la prévision sur les données tenues à part. La prévision des erreurs de Qwen4 pendant sa propre génération reste à mesurer. [Corpus CHAINED et révision](https://huggingface.co/datasets/JlinZ/CHAINED/tree/9e0daaf961d7275836c8e85eaf4088311502fe96) · [Scores et intervalles](data/resultats-routage.json)
