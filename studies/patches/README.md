# Correctifs des essais RTX PRO 6000

Les cinq correctifs vLLM ci-dessous ciblent `0.1.dev26393+gf247de72b`. Le manifeste donne le digest de l'image, le SHA-256 de chaque diff et ceux des fichiers avant et après application. Les cinq correctifs ont été appliqués sans tolérance de contexte et les modules résultants compilés en Python. Leurs empreintes correspondent aux variantes embarquées dans les campagnes. [Empreintes des sources](sources.json) · [Résultats des essais serveur](../serveur.md)

| Fichier | Base et effet |
|---|---|
| [01-remap-qsa.patch](01-remap-qsa.patch) | Source d'origine. Filtre les noms de poids qui nécessitent un remappage QSA au chargement. |
| [31-scan-ngram.patch](31-scan-ngram.patch) | Source d'origine. Réduit les comparaisons de tokens dans le noyau de recherche n-gramme. Plus lent que l'original sur cinq des six distributions CUDA chronométrées. |
| [34-lexeur.patch](34-lexeur.patch) | Source d'origine. Partage les tables immuables du lexeur entre parseurs de flux. |
| [abstention.patch](abstention.patch) | Source d'origine. L'ordonnanceur peut passer de trois brouillons à zéro lorsque le suffixe n'offre aucune continuation connue. |
| [saute-proposeur.patch](saute-proposeur.patch) | À appliquer après l'abstention. En asynchrone, évite les lancements du proposant quand l'ordonnanceur a déjà demandé zéro brouillon. |
| [capture-nom.patch](capture-nom.patch) | Worker du banc agent. Corrige la collision entre le paramètre du journal et le champ de fichier `name` pendant la préparation de DFlash2. |

Les essais individuels 01, 31 et 34 partent chacun du code d'origine. Les bras combinés du banc agent utilisent 01, 34 et l'abstention, puis ajoutent la suppression des lancements pour le bras `combo`. Le bras DFlash2 utilise le correctif d'intégration déjà fourni dans le dépôt. La correction de journalisation vise les deux fonctions `capture` et `event` du banc agent. Leurs corps et leurs signatures ont été comparés à ceux du worker de reprise qui a exécuté les quatre épisodes. [Intégration DFlash2](../../speculation_qwen4/qwen4_dflash2_taps.diff)

## Appliquer l'abstention et son extension

Depuis la racine des sources contenant le répertoire `vllm/`, définir `PATCH_DIR` comme chemin absolu du présent dossier. Dans une copie de la version épinglée, les commandes suivantes appliquent le profil avec suppression des lancements.

```bash
patch --batch --forward --fuzz=0 -p1 < "$PATCH_DIR/abstention.patch"
patch --batch --forward --fuzz=0 -p1 < "$PATCH_DIR/saute-proposeur.patch"
```

Pour l'abstention, la configuration spéculative utilise `ngram_abstain_on_miss=true` avec la méthode `ngram` ou `ngram_gpu`, une largeur fixe, `--max-num-seqs 1` et un seul étage de pipeline. En asynchrone, activer aussi `ngram_abstain_with_lag=true`. Les essais du serveur utilisent trois brouillons. Les temps et scores mesurés en synchrone et asynchrone figurent dans le tableau d'abstention.

## Attribution

Les fichiers vLLM d'origine portent la mention « Copyright contributors to the vLLM project » et la licence Apache 2.0. Les diffs montrent les lignes modifiées pour ces expériences. Le code du banc est également publié sous Apache 2.0. [Licence du code](../../LICENSE)
