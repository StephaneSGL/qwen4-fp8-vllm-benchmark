# Corpus français de requêtes vérifiables

Le corpus contient 24 requêtes de calibration et 36 requêtes finales. Chaque jeu comprend autant de code que de traitement de données. Le programme construit les énoncés en mémoire avec la bibliothèque standard de Python 3.11 ou ultérieur. Deux exercices SQL exploitent des mesures publiques. Les autres énoncés et leurs jeux de données ont été écrits pour cette étude.

## Contenu des deux jeux

| Travail demandé | Calibration | Évaluation finale |
|---|---|---|
| Réparer une requête d'analyste | Corriger le débit agrégé du pilote Qwen4, en tokens/s | Corriger le décompte et la durée cumulée des fins par limite de longueur de la paire BF16 |
| Programmer une agrégation SQLite | Totaliser des interventions par équipe, avec plafonnement par jour dans deux variantes | Calculer des amplitudes de températures par site, par jour puis par site dans trois variantes |
| Écrire une expression Python entière | Facturer des tranches entamées, appliquer une franchise et un avoir | Calculer le nombre minimal de caisses à ouvrir avec une réserve et un stock limités |
| Écrire un motif glob | Sélectionner des archives CSV suivant le numéro de lot et la classe | Sélectionner des fichiers de configuration suivant la série et la version |
| Consolider un registre | Calculer les soldes de stock par article | Calculer le maximum fiable par sonde et conserver les sondes sans lecture fiable |
| Rapprocher des événements | Reconstruire l'état courant de tickets à partir de séquences désordonnées | Rapprocher des commandes et des livraisons partielles, avec un écart signé par référence |
| Classer des options admissibles | Choisir des créneaux compatibles et minimiser l'attente | Classer des offres par prix du transport, sous contrainte de capacité |

Une sous-famille de chaque registre utilise des intervalles compacts. Le destinataire attend une valeur pour chacun des 82 identifiants. Une autre variante cumule 462 observations sur seulement neuf identifiants. Les longues requêtes SQL contiennent un extrait de table sans réponse calculée et doivent fonctionner sur d'autres tables du même schéma.

Chaque jeu emploie ses propres scénarios, identifiants et données. Le générateur initialise son aléa avec le nom du jeu, le scénario, la variante et l'usage des données. Les méthodes communes aux deux jeux permettent de comparer des opérations semblables. Les 60 énoncés partagent sept types de travail. Leurs variantes corrélées limitent la précision d'une estimation répartie sur des sous-groupes aussi petits. La difficulté relative pour Qwen reste à mesurer.

## Longueurs mesurées sur CPU

Les comptages utilisent le tokenizer Qwen4 archivé, dont les empreintes ont été vérifiées. L'entrée comprend le système, le tour utilisateur et l'amorce de génération avec le raisonnement désactivé. Les réponses de référence sont du texte seul. Pour les données, le JSON compact retire les espaces facultatifs. Les chiffres ci-dessous correspondent à la première tentative de chaque requête.

| Mesure en tokens | Calibration | Évaluation finale |
|---|---:|---:|
| Entrée minimale à maximale | 127 à 4 885 | 130 à 4 877 |
| Entrées de moins de 512 tokens | 19 | 27 |
| Entrées de 512 à 2 999 tokens | 2 | 5 |
| Entrées d'au moins 3 000 tokens | 3 | 4 |
| Sortie de référence, JSON compact | 10 à 680 | 12 à 705 |
| Sortie de référence, JSON avec espaces | 10 à 863 | 12 à 887 |
| Plus grand total entrée de reprise + plafond de sortie | 6 342 | 6 437 |

Toutes les références tiennent sous leur plafond avec un token supplémentaire de fin. Les caps vont de 32 à 1 536 tokens. L'exercice de stock compact demande 341 tokens d'entrée et 575 de sortie. L'historique de stock sur neuf identifiants en demande 4 885 et 74. Pour les mêmes profils de longueur en évaluation finale, on mesure 322 et 608, puis 4 876 et 72. Le plus grand dossier de sondes demande 4 877 tokens d'entrée et 705 de sortie compacte.

Le sélecteur observe la longueur des messages en caractères et le plafond demandé. Avec les coupures de 3 000 caractères et de 384 tokens, la calibration compte 18 requêtes sous les deux seuils, 2 courtes à plafond élevé, 2 longues à plafond bas et 2 au-dessus des deux seuils. L'évaluation finale en compte respectivement 26, 5, 1 et 4. Les groupes peu représentés déclenchent le repli statistique du sélecteur. Les longueurs des réponses de référence servent uniquement à vérifier le corpus.

## Correction automatique

- **SQL.** Le correcteur exécute une requête de lecture sur des bases SQLite en mémoire et compare les lignes, leur ordre et le nombre de colonnes à un résultat calculé en Python. Les agrégations synthétiques couvrent cinq bases, dont une vide et une avec égalités, valeurs limites et enregistrements à exclure. Les réparations couvrent leur extrait réel, une base vide et un contre-exemple synthétique. Un authorizer restreint les lectures à la table déclarée et à certaines fonctions numériques et d'agrégation. Les tailles, le nombre d'instructions et la profondeur des expressions sont bornés. Une requête correcte qui sort du sous-ensemble SQL admis peut être refusée.
- **Expressions entières.** Un interpréteur parcourt l'arbre syntaxique et évalue uniquement les entiers, les variables déclarées, les opérations annoncées et les appels à `min` ou `max`. Il borne le nombre de noeuds et la taille des valeurs intermédiaires. Le correcteur compare le résultat sur une grille finie, notamment au voisinage des tranches et des épuisements de stock.
- **Glob.** Le motif doit accepter tous les noms valides. Une série de substitutions, insertions et suppressions de caractères vérifie les faux positifs. Le test respecte la casse.
- **Données.** Le correcteur analyse un seul document JSON, exige toutes les clés et vérifie le type de chaque valeur. Il refuse les clés dupliquées et accepte un objet dont les clés sont réordonnées. L'ordre des éléments d'une liste compte.

Le moteur transmet uniquement les messages, le plafond et ses paramètres d'inférence au serveur. Les solutions et les cas de vérification sont locaux. Les modèles et politiques qui auraient consulté le code des correcteurs ou les solutions compromettraient l'indépendance du test. Les deux exercices historiques permettent au modèle de lire quelques mesures, sans lui révéler les lignes attendues ni les contre-exemples.

Le score porte sur le contenu reçu. Une réponse complète et correcte peut réussir si le serveur annonce `finish_reason=length`. Un fragment inutilisable échoue même si le serveur annonce `stop`. Les tests coupent chaque référence à mi-chaîne et vérifient son rejet. Ils contrôlent aussi les 60 réponses attendues, une faute plausible distincte par tâche, le format et la reproductibilité.

Depuis le dossier du prototype, la commande suivante lance les vérifications.

```bash
python3 -B -m unittest -v test_tasks
```

Le test utilise les contrats publics pour reconstruire les requêtes SQL, les expressions, les motifs et les réponses JSON. Les évaluations de code mesurent des tâches de programmation courtes et bornées. Toute extrapolation à l'édition d'un dépôt, au débogage en plusieurs tours ou aux constructions Python générales demanderait d'autres tâches.

## Provenance des exercices de correction SQL

Les lignes de `cal-debit_pilote-01` et `test-arrets_bf16-01` sont les quatre premières entrées de `profiles[profil].requests` de chaque profil du fichier correspondant. Le pilote utilise `usage.completion_tokens`. La paire utilise 1 si `finish_reason` vaut `length`, 0 si elle vaut `stop`. Dans les deux exercices, les millisecondes proviennent de `round(elapsed_s * 1000)`. La requête défectueuse, sa spécification et les cas additionnels ont été écrits pour le corpus. Le dépôt source et les transformations permettent de contrôler chaque ligne sans télécharger les poids.

| Export de StephaneSGL à la révision `603bf0c9bea6177678c7c403743b8c61df900d01` | SHA-256 du fichier JSON |
|---|---|
| [pilot-initial.json](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/results/pilot-initial.json) | `7e09fd301cef2b9761eca3fe9bb694e00043f70aeee5287c3e78936c7fdd05ad` |
| [dflash2-pair.json](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/results/dflash2-pair.json) | `02dcbfdcd1463489b1f0e96417a837a7ab3be8a9db966d440a1dd811e24a041e` |

StephaneSGL, *Qwen4 FP8 inference benchmark on RTX PRO 6000*, 2026. Les données originales du benchmark sont distribuées sous CC BY 4.0 dans la mesure des droits détenus par l'auteur. [Attribution du dépôt](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/LICENSES.md) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
