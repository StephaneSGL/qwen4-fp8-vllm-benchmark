# Mesures et contrôles par étape

Les tableaux reprennent les valeurs des essais individuels. Les colonnes « origine » et « candidat » se rapportent à la version et à l'opération de l'étape. Les mesures de débit des backends proviennent de la matrice RTX. Les essais spécifiquement consacrés aux étapes 01, 31 et 34 figurent aussi dans l'[étude serveur](../studies/serveur.md).

## Etape 01

**Charger les poids.** Filtrer les noms des 62 462 poids texte économise 391,44 ms de CPU en médiane appariée au démarrage. Sur le lot local, le mappage mémoire devance la lecture intégrale dans les 24 comparaisons.

Les poids étaient déjà présents sur le disque de la RTX. Le temps de chargement complet passe de 27,466 à 26,913 s sur la première paire et de 27,279 à 27,080 s sur la seconde. Le débit à 64 tokens varie de -0,36 % puis +0,12 %.

**Ce que les chronomètres RTX établissent**

| Périmètre du chronomètre | Durée | Interprétation |
|---|---:|---|
| `GPUModelRunner.load_model` | 47,274 s | Ensemble du chargement. Le journal indique 36,51 Gio de mémoire consommée dans cette région. |
| Création du modèle | 20,321 s | Incluse dans les 47,274 s. |
| `model.load_weights` | 11,82 s | Consommation de l'itérateur, résolution des noms et chargement dans les paramètres. Les accès différés au fichier peuvent survenir pendant la copie. |
| Reste calculé par différence | ~15,13 s | Comprend notamment le post-traitement, la préparation des backends et la gestion mémoire. Le temps GPU de la seule conversion demeure inconnu. |

**Première lecture et recharge sur le SSD local**

| Médiane sur six passages par case | Première lecture | Cache système chaud |
|---|---:|---:|
| Lecture séquentielle brute, tampon de 8 Mio | 206,19 ms | 66,83 ms |
| vLLM d'origine, `mmap` et copie CPU | **229,69 ms** | **104,03 ms** |
| vLLM `eager` et copie CPU | 862,16 ms | 696,11 ms |

**Conversion des experts au chargement**

| Requantification d'une matrice d'expert, CPU | Origine | Correctif | Paires plus rapides |
|---|---:|---:|---:|
| `w13`, 1 024 × 2 048 | 72,46 ms | 52,07 ms | 34/40 |
| `w2`, 2 048 × 512 | 13,78 ms | 13,43 ms | 26/40 |

**Conversion des experts au chargement**

| Cache avant l'ouverture | Variante | Lecture et placement | Conversion | Total |
|---|---|---:|---:|---:|
| Froid | Origine | 141,44 ms | 929,22 ms | 1 114,44 ms |
| Froid | Correctif | 135,64 ms | 822,47 ms | 965,48 ms |
| Chaud | Origine | 63,41 ms | 910,40 ms | 973,81 ms |
| Chaud | Correctif | 53,00 ms | 789,38 ms | 856,12 ms |

**Résultat du second passage complet**

| Indicateur | Premier passage | Rejeu indépendant |
|---|---:|---:|
| `mmap` et copie, première lecture / cache chaud | 229,69 / 104,03 ms | 248,43 / 86,47 ms |
| `eager` et copie, première lecture / cache chaud | 862,16 / 696,11 ms | 1 460,21 / 1 290,55 ms |
| Gain CPU apparié du remappage, 62 462 clés | +391,44 ms (20/20) | +317,30 ms (20/20) |
| Gain de temps écoulé sur lecture et conversion, cache chaud | +125,73 ms (8/8) | +196,57 ms (6/8) |
| Gain de temps écoulé sur lecture et conversion, cache froid | +14,24 ms (5/8) | **-268,33 ms (2/8)** |

Diffs dans l'archive : `etape-01/conversion.patch`, `etape-01/remap-qsa.patch`.

## Etape 02

**Initialiser les noyaux et les pools.** Pour une requête à un token, le raccourci de sélection du graphe économise entre 0,317 et 0,435 µs de CPU par décision dans les deux séries.

**Avant le replay**

| Forme testée, une requête | Original → correctif, série 2 (µs) | Gain apparié, séries 1 / 2 (µs) | Paires favorables, séries 1 / 2 |
|---|---:|---:|---:|
| AR, 1 token, `FULL` | 1,035 → 0,707 | 0,435 / 0,317 | 24/24 et 24/24 |
| N-grammes, vérification de 4 tokens, `FULL` | 1,104 → 0,777 | 0,454 / 0,331 | 24/24 et 24/24 |
| DFlash2, vérification de 8 tokens, `FULL` | 1,328 → 0,911 | 0,463 / 0,427 | 24/24 et 24/24 |
| Lot mixte de 2 tokens, `PIECEWISE` | 0,725 → 0,670 | 0,040 / 0,051 | 17/24 et 24/24 |
| Préremplissage de 2 000 tokens, eager | 2,314 → 2,345 | 0,071 / 0,018 | 15/24 et 14/24 |
| Décodage de longueur variable, `FULL` (contrôle) | 0,835 → 0,830 | -0,018 / 0,041 | 11/24 et 20/24 |

**Formes de capture et limites des traces**

| Profil à une requête | Tailles mixtes `PIECEWISE` (tokens) | Graphe `FULL` du modèle cible | Graphe `FULL` du proposeur |
|---|---|---|---|
| AR historique | 1, 2 | 1 requête × 1 token | Sans proposeur |
| N-grammes GPU, 3 propositions | 1, 2, 4, 8 | 1 requête × 4 tokens | La méthode de capture du proposeur retourne immédiatement |
| DFlash2 historique, 7 propositions | 1, 2, 4, 8, 16 | 1 requête × 8 tokens | 1 requête × 8 tokens dans un graphe distinct |

Diffs dans l'archive : `etape-02/dispatch.patch`, `etape-02/qsa.patch`.

## Etape 03

**Recevoir la requête.** Sur 96 requêtes archivées, créer directement les deux listes par défaut économise 8,92 µs de CPU par requête en médiane appariée.

**Changement**

| SHA-256 | Empreinte |
|---|---|
| Couche `vllm-layer.tar.gz` | `bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825` |
| `vllm/entrypoints/openai/chat_completion/protocol.py` d'origine | `3a4fddca7c3c741d7f39dd95e99ba06948eaafcbd19a6362f6eb8eb0e1dd77a3` |
| Même fichier après application du diff | `bb83fb53fb1b135c88f9ece20f95691fae9aaf439d0b043e7cf96fbc3fa0e25e` |

**Mesures**

| Corps soumis à la validation | Requêtes par passage | Origine, µs CPU | Candidat, µs CPU | Économie appariée, µs | Paires favorables |
|---|---:|---:|---:|---:|---:|
| Sans déclaration d'outil | 54 | 71,76 | 64,49 | 6,34 | 33/40 |
| Avec déclaration d'outil | 42 | 187,61 | 172,09 | 12,40 | 31/40 |
| Panel complet | 96 | 131,45 | 122,56 | 8,92 | 31/40 |
| Panel avec les deux arrêts fournis explicitement | 96 | 120,80 | 120,89 | 0,83 | 25/40 |
| Référence comparée à elle-même | 96 | 126,26 | 128,96 | -0,42 | 19/40 |

Diffs dans l'archive : `etape-03/defauts-arret.patch`.

## Etape 04

**Rendre la conversation.** La copie spécialisée de l'historique économise 22,90 µs de CPU par requête sur les 14 tours avec outils, et les 32 requêtes reproduisent leurs 37 423 identifiants de tokens.

**Rendu seul sous Python 3.14.9**

| Charge de la matrice | Requêtes | Original, µs | Correctif, µs | Gain apparié, µs | Rapport apparié | Paires favorables |
|---|---:|---:|---:|---:|---:|---:|
| Quatre dialogues avec outils | 14 | 135,26 | 111,49 | 22,90 | 1,205× | 39/40 |
| Prompts courts sans outil | 12 | 31,53 | 25,09 | 6,82 | 1,267× | 40/40 |
| Prompts longs sans outil | 6 | 32,65 | 26,57 | 6,28 | 1,238× | 37/40 |

**Du rendu au tokenizer**

| Périmètre CPU | Original, µs/req. | Correctif, µs/req. | Gain apparié, µs | Paires favorables |
|---|---:|---:|---:|---:|
| Construction des segments seule | 361,11 | 211,63 | 149,61 | 40/40 |
| BPE et assemblage des IDs sur segments déjà rendus | 3 499,50 | 3 428,13 | 31,76 | 25/40 |
| `render_messages`, BPE native | 3 825,37 | 3 709,20 | 94,43 | 28/40 |
| `render_messages`, cache BPE historique de chaque côté | 862,80 | 742,35 | 123,90 | 31/32 |

Diffs dans l'archive : `etape-04/rendu.patch`.

## Etape 05

**Tokeniser.** Sur 32 requêtes, réutiliser des morceaux de texte dès le premier encodage économise 104 µs par requête en médiane appariée. Le gain vient surtout de longs segments numériques répétitifs.

**Mesures au point d'entrée**

| Charge | Natif (µs) | Cache antérieur (µs) | Candidat (µs) | Rapport apparié | Passes gagnées |
|---|---:|---:|---:|---:|---:|
| Matrice entière, 32 requêtes | 4 450 | 1 033 | 849 | 1,17× | 39/48 |
| Historique avec outils, 14 tours | 5 502 | 1 002 | 1 019 | 1,03× | 27/48 |
| Demandes courtes, 12 requêtes | 1 617 | 474 | 470 | 0,97× | 21/48 |
| Préfixe partagé, 4 requêtes | 3 350 | 980 | 543 | 1,84× | 45/48 |
| C-1, cache vide | 6 808 | 6 524 | 1 726 | 2,10× | 48/48 |
| C-1, segment déjà en cache | 4 239 | 224 | 197 | 1,15× | 38/48 |
| T-contexte, table courte | 1 902 | 1 709 | 1 673 | 1,02× | 27/48 |
| V-contexte, table longue | 6 061 | 6 093 | 3 705 | 1,41× | 44/48 |
| Texte Unicode répétitif, synthétique | 4 278 | 4 773 | 3 989 | 1,35× | 34/48 |
| Blocs numériques inédits, synthétique | 6 310 | 6 984 | 6 098 | 0,96× | 20/48 |
| Début répétitif, fin inédite | 2 817 | 2 897 | 3 220 | 0,93× | 11/48 |
| Extrémités répétitives, milieu inédit | 9 175 | 9 275 | 10 222 | 0,74× | 7/48 |
| Texte sans chiffre, synthétique | 1 457 | 2 262 | 1 213 | 1,00× | 22/48 |

Diffs dans l'archive : `etape-05/etape-05.patch`.

## Etape 06

**Prétraiter un média éventuel.** Sur un PNG transparent de 1 024 × 768 pixels, lire directement le canal alpha réduit de 23,9 % le temps de composition sur CPU, avec des tenseurs identiques.

**Mesures CPU**

| Entrée PNG | Tokens visuels | Composition RGBA | Décodage vLLM `load_bytes` | PNG en RAM jusqu'aux tenseurs HF | Temps gagné sur ce trajet | Paires plus rapides |
|---|---:|---:|---:|---:|---:|---:|
| RGBA 256 × 256 | 64 | +16,6 % | +5,2 % | +7,5 % [-5,1 % à +18,9 %] | 0,63 ms | 62/96 |
| RGBA 713 × 471 | 330 | +19,6 % | +7,2 % | +0,8 % [-11,2 % à +18,2 %] | 0,30 ms | 52/96 |
| RGBA 1 024 × 768 | 768 | +23,9 % | +5,4 % | +6,3 % [-10,9 % à +22,7 %] | 4,25 ms | 57/96 |
| RGB 713 × 471, témoin | 330 | sans appel | -0,6 % | -0,8 % [-10,4 % à +8,7 %] | -0,18 ms | 45/96 |

Diffs dans l'archive : `etape-06/masque-rgba.patch`.

## Etape 07

**Admettre et planifier.** Pour une requête en décodage, lire directement la longueur de la file économise 1,78 puis 2,00 µs de CPU par appel à l'ordonnanceur dans les deux séries.

**Mesures du point d'entrée**

| Charge | Origine / corrigé (µs), essai 1 | Réduction, essai 1 | Origine / corrigé (µs), essai 2 | Réduction, essai 2 |
|---|---:|---:|---:|---:|
| Admission de 1 | 49,8 / 47,6 | 3,6 % [2,4 à 6,3] | 49,3 / 46,2 | 6,5 % [1,4 à 11,3] |
| Admission de 8 | 195,0 / 183,7 | 6,0 % [2,7 à 8,2] | 220,2 / 197,8 | 7,6 % [5,2 à 10,9] |
| Décodage de 1 | 29,1 / 27,7 | 6,2 % [5,0 à 7,5] | 29,4 / 27,3 | 6,9 % [5,8 à 7,9] |
| Décodage de 8 | 72,8 / 70,7 | 3,1 % [0,4 à 7,2] | 87,5 / 85,3 | 4,5 % [1,8 à 5,9] |
| Décodage de 32 | 259,2 / 244,3 | 0,4 % [-2,4 à 4,9] | 284,7 / 286,5 | 0,5 % [-1,6 à 1,8] |
| Décodage de 1, plus 1 en attente | 24,8 / 23,2 | 5,7 % [2,2 à 10,5] | 25,4 / 23,9 | 5,6 % [5,1 à 6,2] |
| Décodage de 8, plus 1 en attente | 92,0 / 86,9 | 4,2 % [0,6 à 6,9] | 86,0 / 85,4 | 1,2 % [-1,3 à 4,0] |
| Priorité, décodage de 1 (témoin) | 30,4 / 29,4 | 0,4 % [-2,4 à 7,6] | 24,4 / 24,5 | -0,4 % [-1,2 à 0,6] |

**Équivalence et limites de capacité**

| Situation | Comportement commun aux deux versions |
|---|---|
| 32 requêtes historiques isolées | Les 32 couples de longueurs d'entrée et de sortie du premier passage témoin ont été rejoués, de 99 à 7 305 tokens d'entrée et de 6 à 256 tokens de sortie. |
| Mêmes longueurs avec plusieurs requêtes simultanées | Le budget de 1 152 tokens par pas donne 1 928 pas à deux places et 602 pas à huit places, pas final de vidange compris. Les deux configurations planifient 41 140 tokens. Un pas B8 et un pas B2 peuvent coûter des temps GPU différents. |
| Plafond de 4 ou 8 places | À une requête sous le plafond, au plafond et une au-delà, les deux variantes admettent les mêmes identifiants. Avec neuf arrivées pour huit places, les huit premières passent et la neuvième attend. |
| Budget de 1 152 tokens | Avec des entrées de 1 151 et 32 tokens, le premier pas réserve un token à la seconde requête. À 1 152 ou 1 153 tokens pour la première, elle consomme seule tout le budget. Les modes synchrone et asynchrone concordent avec leurs références respectives. |
| Cache KV de deux blocs de 16 tokens | Deux requêtes de 16 tokens entrent ensemble. Lorsqu'il faut un bloc supplémentaire, la seconde est préemptée puis reprend après libération. Une première entrée de 17 tokens occupe les deux blocs et diffère la seconde admission. |
| Aucune requête, pause puis reprise | Le pas vide et la reprise conservent leurs plans et leurs états de file. |

Diffs dans l'archive : `etape-07/file-fcfs.patch`.

## Etape 08

**Retrouver un préfixe et réserver les blocs.** Avec des blocs de 1 152 tokens, le raccourci de recherche du préfixe économise 5,80 µs de CPU au premier passage et 6,11 µs au passage répété.

**Mesures aux points d'entrée publics**

| Appel | Maille | Charge | Original (µs) | Modifié (µs) | Gain apparié (µs) | Paires favorables |
|---|---:|---|---:|---:|---:|---:|
| Recherche | 1 152 | Premier passage | 8,62 | 2,78 | 5,80 | 10/10 |
| Recherche | 1 152 | Répétition | 9,68 | 3,40 | 6,11 | 10/10 |
| Recherche | 128 | Premier passage | 13,38 | 12,08 | 1,30 | 10/10 |
| Recherche | 128 | Répétition | 14,85 | 15,22 | 0,18 | 7/10 |
| Allocation | 1 152 | Pas de 1 token | 36,04 | 33,89 | 1,98 | 13/20 |
| Allocation | 1 152 | Pas de 3 tokens | 37,36 | 33,47 | 4,80 | 17/20 |
| Allocation | 128 | Pas de 1 token | 56,16 | 52,55 | 5,13 | 15/20 |
| Allocation | 128 | Pas de 3 tokens | 70,93 | 63,28 | 6,72 | 16/20 |

Diffs dans l'archive : `etape-08/alloc.patch`, `etape-08/prefixe.patch`.

## Etape 09

**Préparer les tenseurs du lot.** En décodage à une seule requête sans spéculation, réutiliser trois tableaux économise 8,66 puis 8,79 µs de CPU par appel au bloc de préparation.

**Coût mesuré**

| Série, une requête | Original | Corrigé | Gain apparié | Paires favorables |
|---|---:|---:|---:|---:|
| Mesure initiale | 9,753 | 0,406 | 9,338 | 32/32 |
| Rejeu 1 depuis l'archive | 9,002 | 0,353 | 8,662 | 32/32 |
| Rejeu 2 depuis l'archive | 9,167 | 0,337 | 8,790 | 32/32 |

Diffs dans l'archive : `etape-09/lot-unitaire.patch`.

## Etape 10

**Chercher l'embedding.** Conserver les identifiants en int32 produit les mêmes embeddings BF16 et ramène la médiane de l'appel au runner de 38,74 à 36,39 µs sur CPU.

**Chemin de lecture et portée du correctif**

| Source dans la couche d'origine | Ce que fait le chemin texte |
|---|---|
| `vllm/v1/worker/gpu/input_batch.py:29`, `gpu/model_runner.py:1683,2094-2125`, `gpu/model_states/default.py:160-174` | Le runner prend une vue des IDs int32 et passe les positions utiles au calcul des embeddings avant le rejeu du graphe du modèle. |
| `vllm/models/qwen4_exp/nvidia/model.py:1174-1187,897-898,608-609,528-530` | L'enveloppe multimodale transmet les IDs au modèle linguistique. L'embedding principal est une instance de `VocabParallelEmbedding`. |
| `vllm/model_executor/layers/vocab_parallel_embedding.py:527-530,90-91` | En TP=1, l'original appelle `input_.long()` puis `F.embedding(input_, layer.weight)`. Le correctif passe l'int32 directement à la même méthode native. |
| `vllm/v1/worker/gpu/mm/encoder_runner.py:320-325` et `model.py:636-642` du modèle Qwen | Le runner recopie les lignes dans un tampon à adresse fixe. Le modèle reçoit ce tenseur et l'utilise directement. Les IDs restent nécessaires aux n-grammes PLE. Le chemin texte fait une seule recherche principale par position. |

**Répétitions réellement observées**

| Préremplissage, 32 requêtes | N | Somme des U | Répétitions |
|---|---:|---:|---:|
| Prompts entiers, sans retrancher de préfixe | 37 423 | 4 351 | 33 072 |
| Profil 00s, premier passage, préfixes servis retranchés | 23 599 | 4 267 | 19 332 |
| Même profil, passage répété, préfixes servis retranchés | 10 927 | 4 114 | 6 813 |

**Temps mesurés et coût de la déduplication**

| Entrée | N / U | Original | Int32 direct | Déduplication | Tours gagnés par int32 / 18 |
|---|---:|---:|---:|---:|---:|
| Décodage ordinaire | 1 / 1 | 38,74 | 36,39 | 93,22 | 14 |
| Exemple de vérification à 4 IDs | 4 / 4 | 38,57 | 35,08 | 91,27 | 12 |
| T-raison/1 | 99 / 74 | 124,18 | 130,69 | 243,97 | 7 |
| T-agent/1 | 371 / 163 | 302,16 | 279,40 | 476,32 | 13 |
| C-2 après 4 608 positions en cache | 343 / 52 | 247,11 | 235,55 | 327,45 | 12 |
| C-1 entier | 4 948 / 87 | 4 638,83 | 4 724,15 | 5 013,66 | 8 |
| V-contexte/1 entier | 7 305 / 101 | 12 396,61 | 11 515,38 | 9 164,82 | 10 |

Diffs dans l'archive : `etape-10/embedding-int32.patch`.

## Etape 11

**Former les quatre flux résiduels.** Éviter la copie initiale de chaque embedding en quatre exemplaires supprime 16 Kio d'écritures logiques par position, avec parité bit à bit sur le banc BF16.

**Conditions et coût**

| Positions dans l'appel | Taille de la sortie du `cat` d'origine | Sortie du `cat` dans le chemin compact |
|---:|---:|---:|
| 1 | 16 Kio | 0 |
| 7 | 112 Kio | 0 |
| 128 | 2 Mio | 0 |
| 2 048 | 32 Mio | 0 |

**Vérifications exécutées**

| Contrôle | Résultat |
|---|---|
| Deux noyaux sur l'interpréteur Triton CPU | T = 0, 1, 2, 7, 16, 128. Sur 154 positions, 3 784 704 valeurs BF16 comparées entre compact et origine, différence binaire nulle. Même résultat pour le repli dense. |
| Adressage et aliasing | Poids distincts ou partagés, lignes à stride supérieur à H, offsets non nuls, ligne nulle, signes de zéro et injections divergentes. Les trois sorties sont contiguës, avec des stockages distincts de l'entrée et entre elles pour les lots non vides. Les valeurs de l'entrée sont préservées. |
| Repli sur quatre flux déjà distincts | Cinq lignes, strides (8201, 1), trois sorties. Les 122 880 valeurs BF16 concordent avec l'original. |
| Point d'entrée du modèle | Les corps de `Qwen4ExpModel.forward`, `Qwen4ExpDecoderLayer.forward` et les méthodes HC extraits des deux arbres tournent sur deux couches synthétiques. Cinq scénarios couvrent le décodage par ID, le préremplissage par embedding décalé, le stride interne 2, DeepStack et la PLE en première couche. Les 399 480 valeurs comparées aux frontières de l'attention, en sortie des couches et à la sortie du dernier mélange concordent bit à bit. Onze configurations vérifient l'expression d'aiguillage statique. |
| Compilation hors ligne | 24 compilations en cubin SM120 pour les deux noyaux, en version originale, dense et compacte, avec PDL actif ou inactif et poids de norme partagés ou distincts. Le contrôle vérifie la cible et la conversion BF16 dans le PTX. |

Diffs dans l'archive : `etape-11/entree-compacte.patch`.

## Etape 12

**Ajouter PLE à la deuxième couche.** Pour une ligne PLE FP8 de 128 octets, fixer sa largeur à la compilation réduit de 40 à 36 le nombre d'instructions du noyau de copie SM120.

**Ce que dit le code machine**

| Variante, adresses alignées sur 16 octets | Instructions SASS jusqu'à EXIT | Registres/thread | Lecture et écriture des valeurs par voie |
|---|---:|---:|---|
| Origine, 4 warps | 40 | 10 | 8 bits |
| Largeur constante, 4 warps, candidat livré | 36 | 10 | 8 bits |
| Origine, lancement à 1 warp | 41 | 10 | 32 bits |
| Largeur constante et 1 warp | 37 | 10 | 32 bits |

**Localité observée sur la trace**

| Phase | Positions | Lectures logiques de ligne | Lectures répétées au minimum |
|---|---:|---:|---:|
| Première sortie naturelle | 3 653 | 58 448 | 12 248 (20,96 %) |
| Sortie naturelle répétée | 3 686 | 58 976 | 12 496 (21,19 %) |
| Sortie forcée à 64 tokens | 1 952 | 31 232 | 7 272 (23,28 %) |

Diffs dans l'archive : `etape-12/largeur-ligne-ple.patch`.

## Etape 13

**Préparer le sous-bloc d'attention.** Le noyau de mélange compilé pour SM120 perd quatre à cinq instructions sur huit spécialisations, et les 137 216 valeurs BF16 testées sur CPU restent identiques.

**Contrôle des arrondis**

| Tenseur observé | Valeurs BF16 comparées | Écarts entre origine et candidat |
|---|---:|---:|
| Résidu conservé pour la suite de la couche | 548 864 | 0 |
| Sortie de la normalisation | 548 864 | 0 |
| Faible rang après SiLU | 17 152 | 0 |
| Entrée de GDN ou QSA | 137 216 | 0 |
| Logits d'injection suivants | 268 | 0 |

**Code compilé pour la RTX PRO 6000**

| Expert partagé | PDL | Instructions d'origine | Avec le correctif |
|---|---|---:|---:|
| Non | Inactif | 359 | 355 |
| Non | Actif | 361 | 357 |
| Oui | Inactif | 432 | 427 |
| Oui | Actif | 434 | 429 |

Diffs dans l'archive : `etape-13/injection-scalaire.patch`.

## Etape 14

**GDN, projeter et convoluer.** Pour le cache SD, réutiliser l'historique de convolution ramène de 22 à 13 les instructions de lecture globale sur SM120, avec deux écritures supplémentaires et la parité BF16 sur les cas testés.

**Vérification des sorties et du cache**

| Essai local | Résultat |
|---|---|
| Entrée de la couche, préremplissage de 9 tokens puis 4 pas unitaires | Les méthodes archivées `forward_cuda`, `_forward_core` et `_forward_core_decode_non_spec` sont exercées. Deux projections linéaires BF16 sur CPU, avec poids synthétiques à résultat connu, donnent **160 576 composantes QKVZ/BA vérifiées par version**. Les **106 496 sorties** de convolution coïncident bit à bit entre les deux chemins. Les portes Z sont intactes et le contenu du cache est vérifié après chaque appel. Résultats d'entrée |
| Cinq séquences de longueurs 1, 2, 1, 2 et 9, puis quatre pas avec permutation des slots | Deux séquences démarrent à froid et trois reprennent un historique. Le dernier prompt traverse une frontière de bloc de huit tokens. Pour chaque version et chaque disposition SD/DS, les **122 880 sorties de préremplissage** et les **163 840 sorties de décodage** BF16 coïncident avec la référence séquentielle indépendante à poids dyadiques. Le cache complet correspond à chaque étape. Le contrôle complémentaire FP32 présente au plus 4,77 × 10⁻⁷ d'écart absolu avec cette référence. Mesures et listes de slots |
| Décodage avec poids aléatoires BF16, slots permutés, slot nul, sortie sur place ou séparée | En SD, les **73 728 sorties actives** sont bit à bit identiques entre témoin et candidat. Les cinq comparaisons du cache complet couvrent 737 280 valeurs. Même résultat en DS. Sept cas supplémentaires exercent une autre largeur de filtre, un autre nombre de canaux, le biais, l'absence de SiLU, la spéculation, les longueurs variables et le multi-token. Résultats de décodage |

**Code machine et portée de la mesure**

| Disposition SD | Lectures globales LDG | Écritures globales STG | Barrières de bloc | Registres par thread | Taille du code |
|---|---:|---:|---:|---:|---:|
| Origine, PDL actif | 22 | 2 | 1 | 36 | 3 072 octets |
| Correctif, PDL actif | 13 | 4 | 0 | 24 | 2 176 octets |
| Origine, PDL inactif | 22 | 2 | 1 | 38 | 2 944 octets |
| Correctif, PDL inactif | 13 | 4 | 0 | 24 | 2 176 octets |

Diffs dans l'archive : `etape-14/conv-historique.patch`.

## Etape 15

**GDN, mettre à jour l'état.** Réutiliser l'adresse de l'état GDN en décodage retire 12 instructions statiques hors NOP et deux registres par thread sur les deux dispositions SM120 compilées.

**Coût du candidat**

| Pas d'état, en FP32 | Instructions SASS hors NOP, origine / candidat | Registres par thread, origine / candidat |
|---:|---:|---:|
| 524 288, état contigu | 1 695 / 1 683 | 213 / 211 |
| 536 576, espacement testé | 1 693 / 1 681 | 213 / 211 |

**Précision de softplus à -18**

| Échelle nominale exp(A_log) | α de la formule d'origine, FP32 | α de référence arrondi en FP32 |
|---:|---:|---:|
| 1 | 1 | 1 |
| 16 | 1 | 0,9999997615814209 |

Diffs dans l'archive : `etape-15/adresse-etat.patch`.

## Etape 16

**GDN, normaliser, appliquer Z et projeter.** Pour une seule ligne, le noyau de normalisation GDN compilé pour SM120 passe de 146 à 121 instructions, avec parité BF16 jusqu'à la sortie de projection sur CPU.

**Comparaison des noyaux compilés**

| Lignes physiques | Lignes par tuile | Grille | Instructions avec Z stridé | Avec spécialisation | Corps SASS multi-lignes |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 × 32 | 146 | 121 | Cas spécialisé |
| 2 | 1 | 2 × 32 | 146 | 146 | Identique |
| 377 | 2 | 189 × 32 | 254 | 254 | Identique |
| 753 | 4 | 189 × 32 | 455 | 455 | Identique |

Diffs dans l'archive : `etape-16/etape-16.incremental.patch`.

## Etape 17

**QSA, projeter.** vLLM regroupe déjà les projections QSA en une multiplication matricielle BF16, et le découpage Python proposé produit le même opérateur après capture du graphe.

La multiplication matricielle et les communications tiennent au backend, au placement et à la précision. Les chronométrages du découpage s'effectuent sur les tenseurs déjà calculés.

**Projection effectivement chargée**

| Par token et par couche, TP = 1 | Colonnes de sortie | Position dans la ligne |
|---|---:|---|
| Q et porte | 8 192 | 16 paires de 256 valeurs Q suivies de 256 valeurs de porte, colonnes 0 à 8 191 |
| K, V | 512 + 512 | 8 192 à 8 703 et 8 704 à 9 215 |
| Q, K de l'indexeur | 512 + 128 | 9 216 à 9 727 et 9 728 à 9 855 |

**Mesure du candidat**

| Lignes de la sortie | Original, µs | Candidat, µs | Économie appariée, µs |
|---:|---:|---:|---:|
| 1 | 8,09 | 4,30 | 3,70 |
| 27 | 8,38 | 4,60 | 3,81 |
| 512 | 7,22 | 3,82 | 3,22 |
| 8 192 | 8,12 | 4,37 | 3,78 |

Diffs dans l'archive : `etape-17/dispatch-split.patch`.

## Etape 18

**QSA, normaliser, tourner et écrire K/V.** Pour un token BF16, réutiliser les canaux normalisés évite 4 608 octets de lectures logiques par couche QSA. Le binaire SM120 demande davantage d'échanges de registres entre voies du warp.

Le noyau d'origine reste la référence de déploiement. L'essai compare les octets demandés dans l'interpréteur et les instructions compilées.

**Lectures et écritures**

| Par couche QSA | Origine | Candidat |
|---|---:|---:|
| Lecture de la projection principale Q, porte, K et V | 20 736 o | 18 432 o |
| Lecture des poids de norme Q | 10 240 o | 8 192 o |
| Lecture des poids de norme K | 1 280 o | 1 024 o |
| Écriture du cache principal K + V | 2 048 o | 2 048 o |

**Compilation pour Blackwell**

| Variante | LDG | STG | SHFL | LDS / STS | Registres par thread | Taille du code |
|---|---:|---:|---:|---:|---:|---:|
| Origine | 60 | 17 | 17 | 29 / 32 | 62 | 21 248 o |
| Deux extractions sur le vecteur normalisé | 56 | 17 | 33 | 29 / 32 | 62 | 21 632 o |
| Extraction du préfixe par segments | 56 | 17 | 25 | 36 / 43 | 62 | 22 912 o |

Diffs dans l'archive : `etape-18/reutiliser-norme.patch`, `etape-18/variante-segments.patch`.

## Etape 19

**QSA, construire l'index comprimé.** Sur le profil SM120 à un token avec PDL, la spécialisation des bornes retire 62 instructions statiques, avec des sorties et des caches bit à bit identiques sur les 54 appels du rejeu local.

**Code compilé pour la RTX PRO 6000**

| Mesure statique | Original | Candidat |
|---|---:|---:|
| Instructions SASS | 1 321 | 1 259 |
| Instructions de lecture globale `LDG` | 60 | 58 |
| Branchements `BRA` | 6 | 5 |
| Registres par thread | 62 | 53 |
| Mémoire partagée par bloc | 1 024 octets | 1 024 octets |
| Blocs de travail lancés | 21 | 21 |

**Portée dans les traces historiques**

| Clés du prompt dans un groupe fermé pendant le décodage | Requêtes témoins |
|---:|---:|
| 1 | 24 |
| 2 | 48 |
| 3 | 78 |

Diffs dans l'archive : `etape-19/mono-token.patch`.

## Etape 20

**QSA, sélectionner les blocs.** Entre 2 048 et 2 051 tokens visibles, le sélecteur top-k évite 512 écritures FP32 par couche, soit 20 Kio d'écritures logiques sur dix couches QSA pour un pas à une requête.

**Frontière et ex aequo**

| Tokens visibles | Blocs fermés | Blocs retenus | Tokens de queue | Écritures FP32 évitées par ligne et couche, contre V2 dynamique |
|---:|---:|---:|---:|---:|
| 2047 | 511 | 511 | 3 | 511 |
| 2048 | 512 | 512 | 0 | 512 |
| 2049 | 512 | 512 | 1 | 512 |
| 2050 | 512 | 512 | 2 | 512 |
| 2051 | 512 | 512 | 3 | 512 |
| 2052 | 513 | 512 | 0 | 0 |
| 8192 | 2048 | 512 | 0 | 0 |

Diffs dans l'archive : `etape-20/etape-20-sur-v2.patch`.

## Etape 21

**QSA, calculer l'attention.** Avec une tuile au plus par partition, le noyau QSA BF16 compilé pour SM120 passe de trois à deux exponentielles, avec 78 registres par thread dans les deux versions.

**Ce que contient le binaire SM120**

| Instruction ou ressource | Original | Candidat |
|---|---:|---:|
| Exponentielles `MUFU.EX2` | 3 | 2 |
| Multiplications `FMUL` | 18 | 17 |
| Multiplications-additions `FFMA` | 1 | 0 |
| Variante `FFMA.FTZ` | 12 | 12 |
| Produits matriciels `HMMA.16816.F32.BF16` | 32 | 32 |
| Registres par thread | 78 | 78 |
| Mémoire partagée annoncée par Triton (octets) | 71 168 | 71 168 |
| Instructions, remplissage `NOP` inclus | 1 360 | 1 360 |

Diffs dans l'archive : `etape-21/tuile-unique.patch`.

## Etape 22

**QSA, fusionner les partitions.** À 8 191 tokens, la fusion des 33 partitions réduit de 2 112 à 528 le nombre de poids FP32 lus par couche, soit 63 360 octets de lectures logiques évitées sur dix couches par pas.

**Vérification numérique et trafic**

| Essai | Partitions utiles | Vecteurs lus, original / précédent / candidat, éléments FP32 par couche | LSE lues, original / précédent / candidat |
|---|---:|---:|---:|
| Longueur visible 64 | 1 | 135 168 / 4 096 / 4 096 | 528 / 2 112 / 528 |
| Longueur visible 777 | 13 | 135 168 / 53 248 / 53 248 | 528 / 2 112 / 528 |
| Longueur visible 8 191 | 33 | 135 168 / 135 168 / 135 168 | 528 / 2 112 / 528 |
| Longueur visible 8 192 | 32 | 135 168 / 131 072 / 131 072 | 528 / 2 112 / 528 |

**Compilation et limite de performance**

| Fusion avec 33 partitions | Blocs par tête | Warps par bloc | Registres par thread | Pile, octets | Mémoire partagée dynamique par bloc, octets | Sites PTX de lecture LSE par bloc |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1 | 2 | 156 | 0 | 256 | 1 |
| Correctif précédent | 4 | 2 | 80 | 0 | 512 | 1 |
| Candidat retenu | 1 | 2 | 138 | 0 | 512 | 1 |
| Essai d'une seule tuile de 256 | 1 | 8 | 60 | 0 | 4 096 | 17 |

Diffs dans l'archive : `etape-22/apres-partitions-vides.patch`, `etape-22/qsa-fusion.patch`.

## Etape 23

**Projeter la sortie et réinjecter.** Le noyau de réinjection compilé pour SM120 perd 17 instructions et le rejeu CPU préserve bit à bit 4 465 512 valeurs BF16 sur 218 positions synthétiques.

**Ce que change le code machine**

| Entrées | Positions | Lancement dépendant PDL | Instructions SASS jusqu'à EXIT, origine → candidat | Registres par thread, origine → candidat |
|---|---:|---|---:|---:|
| Alignées | 1 et 17 | Désactivé | 359 → 342 | 40 → 40 |
| Alignées | 1 et 17 | Activé | 361 → 344 | 40 → 38 |
| Vues décalées | 17 | Désactivé | 375 → 358 | 40 → 40 |
| Vues décalées | 17 | Activé | 377 → 360 | 40 → 40 |

**Équivalence et alias**

| Tenseur | Valeurs BF16 comparées | Écarts bit à bit |
|---|---:|---:|
| Sortie de la projection | 446 464 | 0 |
| Résidu à quatre flux | 1 785 856 | 0 |
| Sortie normalisée | 1 785 856 | 0 |
| Entrée du MoE | 446 464 | 0 |
| Prochains logits d'injection | 872 | 0 |

Diffs dans l'archive : `etape-23/dispatch.patch`, `etape-23/strides.patch`.

## Etape 24

**Router vers les experts.** Quand le masque a déjà la bonne longueur, le routeur évite une vue PyTorch par appel et économise 1,63 µs de CPU en médiane appariée dans la première série.

Le résultat porte sur la préparation à l'entrée de select_experts lorsque le masque a déjà la bonne longueur.

**Vérification et chronométrage**

| Chemin à un token | Médiane origine | Médiane patch | Médiane du gain par paire | Tranches sur 40 appels, origine / patch |
|---|---:|---:|---:|---:|
| Utilitaire seul, longueur exacte | 2,69 µs | 0,69 µs | 2,01 µs | voir le profil du routeur |
| Entrée du routeur, longueur exacte | 12,25 µs | 10,38 µs | 1,63 µs | 40 / 0 |
| Entrée du routeur, masque plus long | 12,09 µs | 12,12 µs | 0,10 µs | 40 / 40 |
| Entrée du routeur, masque absent | 9,67 µs | 9,80 µs | 0,01 µs | 0 / 0 |

Diffs dans l'archive : `etape-24/masque-routage.patch`.

## Etape 25

**Exécuter les experts et agréger.** Pour un pas à un token avec les experts Triton FP8, le correctif évite 40 remplissages d'un scalaire int32 sur les 40 couches et supprime la lecture du compteur par les deux noyaux de projection.

Le tableau RTX compare deux backends sur les traces historiques. Le correctif qui évite le remplissage scalaire a été étudié séparément.

**Quand le changement s'applique**

| Opération | Mode automatique de la campagne | Triton forcé |
|---|---|---|
| Préparer | Le chemin sans DP/EP quantifie les états, puis DeepGEMM regroupe les lignes par expert et conserve la permutation inverse. | Après quantification, pour un petit lot admissible, une vue aplatie des IDs associe une tuile M à chaque route. Les lots plus grands passent par l'alignement. |
| Projeter et activer | Un premier GEMM groupé produit les 1 024 valeurs gate/up. L'activation calcule SiLU(gate) × up et prépare les 512 valeurs quantifiées pour le second GEMM. | Un même lancement gate/up calcule les deux projections de 2 048 vers 512. Avec E8M0 actif, cette révision emprunte la branche activation puis requantification. Le second GEMM ramène 512 composantes à 2 048. |
| Agréger | Après le second GEMM groupé, `deepgemm_unpermute_and_reduce` rétablit les routes et combine les contributions avec leurs poids. | Le second GEMM multiplie chaque contribution par son poids en FP32 avant conversion BF16. En mode ordinaire, `moe_sum` additionne les huit lignes. |

**Ce que montre la RTX PRO 6000**

| Passage | Auto (tok/s) | Triton forcé (tok/s) | Écart | Réponses aux IDs identiques, Triton face aux témoins 1 / 16 |
|---|---:|---:|---:|---:|
| Premier passage, arrêt naturel | 130,87 | 123,59 | −5,56 % | 13/32 et 13/32 |
| Répétition, arrêt naturel | 135,83 | 144,61 | +6,47 % | 13/32 et 13/32 |
| 64 tokens imposés | 123,22 | 131,12 | +6,41 % | 12/32 et 13/32 |

Diffs dans l'archive : `etape-25/etape-25.patch`.

## Etape 26

**Finir la pile.** Lorsque l'écriture directe dans le tampon MTP est possible, le correctif évite une copie par appel et 32 Kio de trafic logique par position, avec parité bit à bit dans le rejeu.

| Mode | Référence avec `hc-sortie.patch` | Avec le nouveau correctif | Économie supplémentaire |
|---|---|---|---|
| Ordinaire, sans consommateur auxiliaire | Le noyau omet la sortie résiduelle | Même chemin | 0 octet. Les 16 Kio d'écriture déjà évités appartiennent au correctif précédent. |
| MTP, écriture directe admissible | Le noyau écrit un temporaire puis `copy_` le transfère vers le tampon MTP | Le noyau écrit dans le préfixe actif du tampon MTP | Par position, 16 Kio de lecture et 16 Kio d'écriture. Par appel de N positions, une demande de temporaire de N × 16 Kio disparaît. |

Diffs dans l'archive : `etape-26/mtp-direct.patch`.

## Etape 27

**Choisir les positions à évaluer.** À une requête sur une carte, le correctif évite la copie des lignes vers la tête de vocabulaire, avec 48 cas contrôlés sur CPU et 1 489 920 logits BF16 identiques avec des poids synthétiques.

**Quelles lignes la tête reçoit**

| Appel | T | L | Lignes sélectionnées, indices à partir de zéro |
|---|---:|---:|---|
| Préremplissage d'une tranche de 128, tampon de 160 | 128 | 1 | 127 |
| Décodage avec un token, même si le tampon contient huit lignes | 1 | 1 | 0 |
| Vérification de trois brouillons | 4 | 4 | 0, 1, 2, 3 |
| Fin de préremplissage et trois brouillons, tampon de 32 | 15 | 4 | 11, 12, 13, 14 |

**Vérification et mesures**

| Sélection | Original (µs) | Candidat (µs) | Opération de sélection du candidat |
|---|---:|---:|---|
| Préremplissage de 128 tokens, tampon de 160 | 14,37 | 4,29 | Vue par tranche |
| Décodage, tampon d'une ligne | 12,06 | 1,30 | Tenseur transmis directement |
| Décodage, tampon de huit lignes | 9,66 | 3,45 | Vue par tranche |
| Trois brouillons, tampon de quatre lignes | 23,74 | 1,94 | Tenseur transmis directement |
| Trois brouillons, tampon de huit lignes | 25,53 | 4,15 | Vue par tranche |
| Deux requêtes, témoin de repli | 25,26 | 24,07 | Indexation avancée des deux côtés |

Diffs dans l'archive : `etape-27/selection-lignes.patch`.

## Etape 28

**Calculer les logits.** Supprimer une vue économise 3,00 µs sur CPU avec les logits précalculés. L'essai qui comprend la projection dense favorise chaque version dans quatre des huit paires.

Lorsque le produit matriciel complet fait partie du chronomètre, chacune des deux versions est plus rapide dans quatre paires sur huit.

**Vérification**

| Contrôle | Résultat observé |
|---|---|
| Projection dense, lots de 1, 4 et 8 positions, entrées décalées, lignes ex aequo, puis lot vide | **3 228 160 logits BF16** et **3 228 160 logprobs FP32** calculées par `torch.log_softmax` identiques bit à bit entre les deux chemins. Même argmax et mêmes indices du top-5. Forme vide (0, 248320) préservée. |
| Largeur exacte, padding de 64 colonnes, largeur inférieure à la limite | Stockage partagé avec la sortie de tête. Troncature vérifiée pour le padding. |
| Demande de sortie locale, rassemblement simulé avec padding, rassemblement simulé renvoyant `None` | Même nombre d'appels et mêmes résultats. Le contrôle utilise une doublure locale pour la communication TP. |
| Fonction archivée `compute_topk_scores`, lots de 1 et 4 positions | Pour chaque mode, 30 scores FP32 et 30 IDs identiques, ainsi que 5 rangs identiques. Chaque ligne inclut le top-5 et un ID distinct hors de ce top-5. Écart absolu maximal de logprob face à l'oracle PyTorch de 0,00000573 (arrondi par excès). |

**Temps mesurés**

| Mesure locale | Référence, médiane | Candidat, médiane | Lecture des paires |
|---|---:|---:|---|
| Entrée `compute_logits`, projection remplacée par une sortie déjà calculée. 20 blocs de 5 000 appels par variante | 13,23 µs | 8,65 µs | 16 blocs sur 20 favorisent le candidat. Médiane des différences appariées de 3,00 µs. |
| Entrée identique avec projection dense BF16, une position. 8 blocs d'un appel par variante | 144,42 ms | 151,17 ms | 4 blocs sur 8 favorisent le candidat. Différences référence moins candidat de -93,98 à +51,02 ms. |

Diffs dans l'archive : `etape-28/vue-vocabulaire.patch`.

## Etape 29

**Appliquer les contraintes.** Pour une requête sans traitement actif, le raccourci ajouté au correctif top-k/top-p économise 5,94 puis 4,38 µs de CPU par appel au sampler dans deux processus indépendants.

**Chronométrage local**

| Cas | Vocabulaire | Original | Top-k/p seul | Nouveau seul | Cumul | Gain suppl. | Quartiles du gain | Paires favorables |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 requête, tout neutre | 248320 | 7,25 | 7,23 | 1,27 | 1,27 | 5,94 | 5,56 à 6,28 | 16/16 |
| 8 requêtes, tout neutre | 248320 | 7,25 | 6,86 | 4,61 | 5,16 | 1,68 | 1,06 à 2,32 | 16/16 |
| 1 requête, top-k différé | 248320 | 157,11 | 161,39 | 134,94 | 134,23 | 28,25 | 18,74 à 35,64 | 15/16 |
| 8 requêtes, un top-k différé | 257 | 82,55 | 80,39 | 71,41 | 71,71 | 6,89 | -1,97 à 16,69 | 10/16 |
| 1 requête, top-k appliqué sur CPU | 257 | 256,39 | 236,93 | 223,16 | 190,93 | 48,95 | 24,35 à 64,64 | 15/16 |
| 1 requête, biais et pénalités, appels aux noyaux remplacés | 257 | 84,61 | 80,14 | 48,49 | 51,16 | 29,85 | 27,34 à 35,81 | 15/16 |

Diffs dans l'archive : `etape-29/gardes-hote.patch`.

## Etape 30

**Choisir le prochain ID.** Pour une requête sans logprobs, lire directement les paramètres économise 9,10 µs de CPU par appel à get_logprobs_dims, avec les mêmes sorties sur 120 appels au sampler par version.

**Temps mesurés sur l'hôte**

| Requêtes et scores demandés | Original, µs CPU | Candidat, µs CPU | Gain apparié, µs CPU | Paires favorables |
|---|---:|---:|---:|---:|
| 1, sans logprobs | 11,85 | 2,57 | 9,10 | 24/24 |
| 1, score du token tiré | 12,74 | 3,29 | 9,85 | 24/24 |
| 1, top-5 | 12,88 | 3,09 | 10,05 | 24/24 |
| 1, 256 IDs personnalisés | 13,35 | 3,16 | 10,49 | 24/24 |
| 2, demandes mixtes | 12,54 | 13,16 | -0,14 | 11/24 |
| 8, demandes mixtes | 12,42 | 13,57 | -0,45 | 8/24 |

Diffs dans l'archive : `etape-30/metadata.patch`.

## Etape 31

**Éventuellement proposer et vérifier.** Sur 7 941 tours spéculatifs reconstitués, le proposant n-grammes effectue 74,97 % de comparaisons de tokens actives sous masque en moins tout en conservant les trois identifiants proposés.

Sur la RTX, le noyau d'origine est plus rapide sur cinq des six distributions de l'essai CUDA. Sur le serveur à 64 tokens, le débit varie de +0,41 % et +0,84 % sur les deux paires.

**Vérifications d'équivalence**

| Contrôle exécuté | Résultat |
|---|---|
| Point d'entrée original et corrigé `NgramGPUSpeculator.propose` sous l'interpréteur Triton | 1 348 lignes comparées à un oracle indépendant. Aucun écart sur les IDs, le score global ou l'état fourni. |
| Couverture du point d'entrée | 1 020 lignes pour toutes les suites binaires de 0 à 7 tokens sous quatre configurations, 232 lignes pour les longueurs limites, strides et permutations, puis un préfixe réel de chacune des 96 requêtes en lot de 1. Les appels à blanc conservent leurs tampons. |
| Rejeu exhaustif des entrées de la période 5 | Sur 9 957 positions, un oracle par tuples, la recherche par début et la recherche par fin obtiennent le même score global. Les 96 positions sur le prompt seul sont des contrôles supplémentaires. Les masques de travail ont été comptés sur les 7 941 vrais tours reconstitués. |
| Vérificateur et état vLLM | Sur 15 lignes avec logits synthétiques, `GPUModelRunner.sample` appelle le vérificateur ou le sampler ordinaire. `post_update` produit les IDs, longueurs, compteurs de tokens calculés, derniers IDs, historiques et histogrammes attendus. Deux emplacements inactifs dans chaque lot ont aussi été contrôlés. |

**Ce que montrent les traces RTX PRO 6000**

| Phase | Débit 10s (tok/s) | Débit 11s (tok/s) | Tours 11s reconstitués / serveur | Brouillons vérifiés | Acceptés serveur | Acceptés visibles au rejeu |
|---|---:|---:|---:|---:|---:|---:|
| Naturel, premier passage | 128,16 | 124,92 | 3 306 / 3 306 | 9 918 | 729 | 725 |
| Naturel, répétition | 147,12 | 139,90 | 3 175 / 3 175 | 9 525 | 656 | 651 |
| 64 tokens imposés | 136,00 | 144,97 | 1 460 / 1 460 | 4 380 | 579 | 567 |

**Code compilé pour SM120**

| Noyau de recherche, spécialisation du profil 11s | Original | Corrigé |
|---|---:|---:|
| Sites d'instruction de chargement global SASS (`LDG`) | 32 | 14 |
| Instructions SASS hors NOP | 294 | 229 |
| Taille de la section de code machine | 4 864 octets | 3 840 octets |
| Registres par thread | 36 | 34 |
| Mémoire partagée par bloc | 32 octets | 32 octets |
| Spills en lecture / écriture | 0 / 0 octet | 0 / 0 octet |

Diffs dans l'archive : `etape-31/scan-ngram.patch`.

## Etape 32

**Mettre à jour la requête.** Au dernier rejeu à une requête, le raccourci de restitution des identifiants économise 0,495 µs de CPU par appel en AR et 0,252 µs avec trois propositions n-grammes.

**Restitution des IDs sur le CPU**

| Requêtes × colonnes | Origine, µs | Candidat, µs | Économie appariée, µs | Paires favorables sur 24 |
|---|---:|---:|---:|---:|
| 1 × 1 | 2,566 | 2,068 | 0,495 | 21 |
| 1 × 4 | 2,078 | 1,852 | 0,252 | 18 |
| 1 × 8 | 1,792 | 1,639 | 0,218 | 17 |
| 2 × 1 | 1,637 | 1,764 | -0,236 | 8 |
| 8 × 4 | 4,169 | 4,268 | -0,043 | 9 |
| 32 × 4 | 12,339 | 12,639 | -0,206 | 8 |
| 128 × 8 | 111,688 | 109,101 | -2,337 | 10 |

**Historique et compteurs dans le noyau Triton**

| Colonnes | Instructions SASS hors NOP, origine / candidat | Lectures globales LDG | Branchements BRA | Registres |
|---:|---:|---:|---:|---:|
| 1 | 170 / 85 | 24 / 9 | 8 / 2 | 30 / 28 |
| 2 | 174 / 100 | 24 / 11 | 8 / 4 | 30 / 28 |
| 3 | 174 / 109 | 24 / 13 | 8 / 5 | 30 / 28 |
| 4 | 174 / 118 | 24 / 15 | 8 / 6 | 30 / 26 |
| 8 | 174 / 174 | 24 / 24 | 8 / 8 | 30 / 30 |
| 17 | 174 / 174 | 24 / 24 | 8 / 8 | 30 / 30 |

Diffs dans l'archive : `etape-32/historique.patch`, `etape-32/sortie-lot-un.patch`.

## Etape 33

**Détokeniser au fil de l'eau.** Les 139 150 fragments sont identiques et le gain CPU atteint 8,6 à 9,5 % sur les groupes appariés de huit requêtes, tandis que les rejeux complets donnent un gain de 8,7 % puis une perte de 1,2 %.

**Mesure sur les identifiants historiques**

| Lot | vLLM original | Lecture unique | Étape 33 | Réduction appariée face à la lecture unique | Blocs favorables face à la lecture unique |
|---|---:|---:|---:|---:|---:|
| Position 01, 96 réponses | 222,38 ms | 146,44 ms | 153,36 ms | -3,0 % | 11/24 |
| Matrice, 16 positions et 1 536 réponses | 2 275,37 ms | 1 716,63 ms | 1 602,84 ms | 8,7 % | 10/12 |

**Mesure sur les identifiants historiques**

| Contre-mesure, processeur logique 12 | Original | Lecture unique | Étape 33 | Réduction appariée face à la lecture unique | Blocs favorables |
|---|---:|---:|---:|---:|---:|
| 96 réponses, six rejeux par passage | 114,82 ms | 92,06 ms | 84,16 ms | 8,0 % | 11/18 |
| 1 536 réponses, un rejeu par passage | 2 134,94 ms | 1 711,73 ms | 1 778,57 ms | -1,2 % | 5/12 |

**Mesure sur les identifiants historiques**

| Processeur logique | Lecture unique | Candidat | Réduction du temps CPU | Groupes favorables | Positions favorables |
|---|---:|---:|---:|---:|---:|
| 6 | 1 507,06 ms | 1 377,21 ms | 8,6 % | 160/192 | 16/16 |
| 12 | 1 649,97 ms | 1 492,52 ms | 9,5 % | 170/192 | 16/16 |

Diffs dans l'archive : `etape-33/depuis-lecture-unique.patch`, `etape-33/etape-33.patch`.

## Etape 34

**Séparer contenu, raisonnement et outils.** Le parseur restitue les mêmes deltas aux mêmes trames sur 1 536 réponses et économise en médiane appariée 2,048 s de CPU sur le panel, soit 1,33 ms par réponse en moyenne.

Sur la RTX, le débit à 64 tokens varie de +0,34 % et +0,72 % sur les deux paires. Pour les répétitions à longueur libre, il varie de +1,46 % puis -0,55 %.

**Rejeu des trames archivées**

| Graphie présente dans les fragments de texte | Occurrences | À cheval sur plusieurs trames |
|---|---:|---:|
| `<function=` | 994 | 525 |
| `</function>` | 850 | 755 |
| `<parameter=` | 1 030 | 962 |
| `</parameter>` | 944 | 804 |
| `<tool_call>` | 1 029 | 0 |
| `</tool_call>` | 834 | 0 |
| `</think>` | 12 | 0 |

**Mesure locale**

| Temps cumulé pour le panel, en s | Original, médiane | Corrigé, médiane | Économie appariée, médiane |
|---|---:|---:|---:|
| CPU total | 6,335 | 4,643 | 2,048 |
| Création des instances | 1,742 | 0,427 | 1,284 |
| Traitement des trames et boucle | 3,014 | 3,247 | -0,027 |
| Comptage final du raisonnement | 1,579 | 0,969 | 0,660 |
| Temps mural du rejeu local | 12,671 | 9,288 | 3,975 |

Diffs dans l'archive : `etape-34/lexeur.patch`.

## Etape 35

**Sérialiser, transmettre, libérer.** Sur 96 réponses, les deux changements de sérialisation et de construction des objets économisent ensemble 30,35 ms de CPU (6,62 %) sur le trajet ASGI, en complément du correctif de journalisation.

**Temps CPU**

| Référence et variante comparées | Économie par 96 réponses | Baisse relative | Intervalle de signes à 95 % | Blocs favorables |
|---|---:|---:|---:|---:|
| Origine → sérialiseur direct | 20,64 ms | 4,14 % | 15,24 à 26,34 ms | 24/24 |
| Journal → journal + sérialiseur direct | 16,77 ms | 3,55 % | 11,83 à 20,68 ms | 23/24 |
| Journal → journal + champs connus | 10,91 ms | 2,89 % | 3,64 à 14,08 ms | 20/24 |
| Journal → journal + les deux changements | 30,35 ms | 6,62 % | 25,15 à 35,63 ms | 24/24 |
| Origine → journal + les deux changements | 38,88 ms | 7,81 % | 30,81 à 44,32 ms | 24/24 |

Diffs dans l'archive : `etape-35/champs-connus.patch`, `etape-35/serialiseur-direct.patch`.
