# Choisir entre génération ordinaire, MTP et DFlash2

Les archives du benchmark du 5 décembre donnent pour chaque tâche le temps et le verdict du correcteur. Avec le cache BF16, DFlash2 a terminé plus vite que le témoin sur **chacune des onze tâches de validation**, pour les deux consignes. Les réussites sont identiques tâche par tâche. Même un sélecteur qui connaîtrait les durées à l'avance et changerait de moteur instantanément gagnerait **0 seconde** sur DFlash2 fixe.

| Condition, onze tâches et échecs compris | Tâches réussies par mode | Témoin BF16, s par réussite | DFlash2, s par réussite |
|---|---:|---:|---:|
| Consigne d'origine | 3 | 6,145 | 3,479 |
| Consigne de format | 5 | 1,098 | 0,731 |
| Origine puis consigne de format pour les échecs | 5 | 4,269 | 2,399 |

La dernière ligne associe deux séries enregistrées séparément. Elle compte dix-neuf tentatives par mode, soit 21,346 s et 11,994 s. L'expérience MTP disponible utilisait un cache NVFP4. Le troisième bras MTP avec cache BF16 et les temps d'un sélecteur actif sur GPU restent à mesurer. [Douze comparaisons par split et consigne](relecture.json)

## Piloter un nouveau test

Le corpus comprend 24 requêtes de calibration et 36 requêtes de test réparties entre code et traitement de données. Le sélecteur estime la durée des requêtes arrivées et leur probabilité de réussite, puis impute aux requêtes en attente les coûts d'arrêt et de démarrage du moteur. À charge connue, il conserve le moteur résident si le changement promet moins de 5 % de gain. Une campagne couvrant les trois moteurs fixes et le sélecteur sur du matériel donné peut ainsi faire apparaître le coût des bascules. [Corpus et correction](CORPUS.md) · [Sélecteur](selector.py) · [Pilote de campagne](campaign.py)

Les tests CPU comprennent un transport simulé avec le parseur SSE du benchmark, les correcteurs et les journaux de changement de moteur. Les 720 exécutions de tâches de cette simulation contrôlent l'orchestration. La médiane du seul choix Python était de 16,96 µs pour une requête et 105,36 µs pour une file de douze. [Contrôle CPU enregistré](cpu-observe.json)

Ces commandes se lancent à la racine du dépôt, sans GPU.

```bash
python3 -B research-notes/selecteur/retrospective.py .
python3 -B -m unittest discover -s research-notes/selecteur -p 'test_*.py'
```

Le contrôle d'intégration `cpu_check.py` et le pilote de campagne vérifient le manifeste du banc d'origine. Leur paramètre de dépôt amont doit désigner la révision `603bf0c9bea6177678c7c403743b8c61df900d01`. [Banc d'origine](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/tree/603bf0c9bea6177678c7c403743b8c61df900d01)
