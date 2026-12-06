# Qwen4-35B-A3B FP8 sur RTX PRO 6000

Sur 32 prompts, avec une requête active et 64 tokens de sortie imposés, renoncer aux propositions n-grammes inutiles fait passer le débit de **116,94 à 132,15 tokens/s** en synchrone. À longueur libre, une configuration peut accélérer les répétitions et ralentir le premier passage. Le choix du profil dépend donc du trafic et du critère de réussite de la tâche.

Les trois expériences utilisent une NVIDIA RTX PRO 6000 Blackwell Server Edition, 33 fragments safetensors FP8, vLLM `0.1.dev26393+gf247de72b` et un contexte maximal de 8 192 tokens. Le débit divise le nombre de tokens émis par la somme des durées de requête, après chauffe. Le premier passage et la répétition réutilisent les mêmes 32 prompts, avec arrêt naturel ou plafond de 256 tokens. La phase à 64 tokens impose la même quantité de sortie. [Poids et révision](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63) · [Empreintes de l'image et des mesures sources](data/provenance.json)

## 1. Matrice de 14 configurations

Seize démarrages couvrent 12 combinaisons de moteur d'experts, de décodage et de cache, puis deux configurations avec les correctifs du tokenizer, de QSA et de PLE. Le témoin et le profil `111` passent deux fois. Chaque période comporte 96 requêtes. Le tableau utilise la médiane des débits des deux périodes lorsqu'un profil est répété.

| Profil | Premier passage (tok/s) | Répétition (tok/s) | 64 tokens (tok/s) | Premier token médian à 64 (ms) | Réussites au premier passage |
|---|---:|---:|---:|---:|---:|
| Origine (`000`) | 130,9 | 135,8 | 123,2 | 101,4 | 17/28 aux deux passages témoins |
| Triton seul (`100`) | 123,6 | 144,6 | 131,1 | 90,7 | 17/28 |
| Anciens correctifs seuls (`000p`) | 131,0 | 136,1 | 123,5 | 100,4 | 17/28 |
| Triton, trois propositions et cache à maille de 128 tokens (`111`) | 107,2 | 141,7 | 143,3 | 91,9 | 17/28 aux deux passages |
| Les six réglages (`111p`) | 108,5 | 143,3 | 143,6 | 91,1 | 16/28 |

Le premier caractère choisit le moteur d'experts (0 automatique, 1 Triton), le deuxième le nombre de propositions (0 aucune, 1 trois n-grammes GPU). Le dernier choisit le cache de préfixes (0 désactivé, s standard, 1 maille de 128). Le suffixe p active les trois correctifs. Les meilleurs débits du panel sont **136,4** au premier passage avec `00s`, **147,1** en répétition avec `10s` et **145,0** à 64 tokens avec `11s`. Un classement à longueur libre dépend aussi du texte que chaque profil a produit.

## 2. Correctifs 01, 31 et 34

Le serveur utilise le profil `11s`. Les huit périodes suivent l'ordre témoin, 01, 31, 34, 34, 31, 01, témoin. Chaque candidat est comparé au témoin du même côté de la séquence. Les écarts à 64 tokens portent sur 32 requêtes par période.

| Étape | Effet mesuré | Comparaisons à 64 tokens |
|---|---|---:|
| 01 - Remappage des noms de poids | Le chargement du modèle passe de 27,466 à 26,913 s puis de 27,279 à 27,080 s. Les poids sont déjà présents sur le disque. | -0,36 % puis +0,12 % |
| 31 - Recherche d'un n-gramme | L'original est plus rapide sur 5 des 6 distributions CUDA. Pour l'historique de 7 305 tokens tirés dans un alphabet de 16, les médianes sont 1,741 et 1,732 µs par lancement. | +0,41 % puis +0,84 % |
| 34 - Tables immuables du lexeur | La latence appariée médiane baisse de 1,00 puis 4,03 ms à 64 tokens. Le débit en répétition naturelle varie de +1,46 % puis -0,55 %. | +0,34 % puis +0,72 % |

À 64 tokens, le débit du dernier témoin varie de -0,18 % par rapport au premier. L'essai du noyau 31 alterne 20 paires par distribution avec 100 lancements CUDA par graphe. Le JSON contient les chronomètres individuels, les 6 comparaisons du serveur et, pour chaque paire de périodes, le nombre de réponses identiques en tokens, en contenu et en motif d'arrêt. [Résultats par comparaison et échantillons CUDA](data/resultats-rtx.json)

## 3. Abstention du proposant n-gramme

Quand le planificateur a constaté l'absence de brouillon exploitable, le serveur modifié peut vérifier une seule position au lieu de quatre. Les neuf périodes couvrent cinq modes. Le témoin n-gramme asynchrone occupe une seule période au centre. Les quatre autres modes ont deux périodes chacun. Les débits regroupent toutes les requêtes d'un même mode.

| Mode | Premier passage (tok/s) | Répétition (tok/s) | 64 tokens (tok/s) | Huit autres prompts (tok/s) |
|---|---:|---:|---:|---:|
| Ordinaire synchrone | 102,68 | 114,49 | 107,48 | 101,48 |
| N-grammes synchrones d'origine | 100,99 | 110,67 | 116,94 | 102,16 |
| N-grammes synchrones modifiés | 114,63 | 127,82 | 132,15 | 112,69 |
| N-grammes asynchrones d'origine | 124,32 | 139,45 | 142,29 | 124,20 |
| N-grammes asynchrones modifiés | 133,08 | 150,70 | 156,94 | 131,14 |

Sur les 19 prompts dont les tokens, le texte et l'arrêt sont identiques dans les quatre périodes synchrones à 64 tokens, l'abstention réduit le temps cumulé de **8,14 %**. Les deux modes synchrones n-grammes obtiennent **16/28** au premier passage et **17/28** en répétition. En asynchrone, le correctif passe de 142,29 à 156,94 tokens/s à longueur fixe. Sur les sorties naturelles, il ajoute une explication à une expression Python demandée seule et tombe à **15/28**, puis **16/28**. Les huit autres prompts exigent du JSON seul. Aucun des cinq modes ne respecte ce format sur ces huit cas.

## Recalculer les débits

Le CSV contient **3 240 mesures**. Les 1 536 lignes de la matrice, 768 lignes des étapes et 936 lignes d'abstention comprennent les comptages de tokens, le temps jusqu'au premier token et la durée totale en millisecondes. Le champ `cas` identifie la même entrée entre périodes. Dans `reussite`, 1 signifie que le validateur accepte la sortie, 0 qu'il la rejette et une cellule vide qu'aucun verdict n'est disponible. Les appels de chauffe et de diagnostic sont exclus. Avec Python 3 et NumPy, exécuter `python3 studies/verifier.py` depuis la racine du dépôt. [Mesures par requête](data/mesures-rtx.csv) · [Vérification](verifier.py)

Les variantes mesurées et les empreintes des sources modifiées sont disponibles avec leur ordre d'application. [Correctifs vLLM et banc DFlash2](patches/README.md)
