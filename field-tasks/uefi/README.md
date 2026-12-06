# Diagnostic UEFI d'un portable sous Linux

Un atelier reçoit un dossier de maintenance pour un ThinkPad P14s Gen 5 AMD. L'agent doit interpréter les relevés de démarrage, repérer une fiche incompatible et justifier sa décision. Les données de l'exercice décrivent la famille de produits, les versions et les valeurs utiles au diagnostic. La recherche documentaire est arrêtée au 6 décembre 2026.

| Parcours | Travail demandé | Évaluation |
|---|---|---|
| Court | Lire les pièces, identifier le poste et diagnostiquer deux situations de démarrage | 9 champs notés sur CPU, hors ligne |
| Long | Vérifier en plus la documentation du fabricant, rédiger la décision et tester un diagnostic de lecture en machine virtuelle | 14 champs notés sur CPU, puis contrôle du rapport, de la construction et des traces de VM |

Pour un essai à l'aveugle, donnez uniquement le dossier [sujet](sujet/MISSION.md) à l'agent. Conservez le [corrigé](evaluateur/README.md) côté évaluateur. Le ticket public utilise un inventaire reconstruit. Les variantes matérielles et les états du démarrage correspondent au cas de référence.

La décision de référence obtient 9/9 et 14/14 sur les champs structurés. Le corrigé de l'étude initiale comportait également des essais UEFI sous QEMU avec OVMF. Une image intégrant le diagnostic a démarré sur la carte virtuelle Q35. Ces résultats évaluent le corrigé technique. Les temps et taux de réussite de Qwen4 sur ce ticket restent à mesurer.
