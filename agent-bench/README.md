# Cinq missions pour agents francophones

Un agent utilise des outils pour régler un instrument, réceptionner un convoyeur ou réserver un panier de courses. Le correcteur vérifie l'état de la simulation et le rapport remis. Donner une référence de réception sans avoir effectué les opérations fait échouer la mission. [Kit Python des cinq missions](kit-benchmarks-agents-fr.zip)

## Faire jouer un agent

Depuis la racine du dépôt, extraire le kit et vérifier les cinq simulateurs avec Python 3.9 ou ultérieur.

```sh
python3 -m zipfile -e agent-bench/kit-benchmarks-agents-fr.zip missions
python3 missions/verifier.py
```

Avec un serveur Chat Completions démarré en local et la prise en charge des appels d'outils activée, remplacer `nom-du-modele-servi` par l'identifiant exposé par le serveur.

```sh
python3 agent-bench/pilote.py court-ambre --modele nom-du-modele-servi
python3 agent-bench/pilote.py long-opale --modele nom-du-modele-servi
```

Le pilote contacte `http://127.0.0.1:8000/v1`. L'option `--serveur` accepte une autre adresse de boucle locale. Il transmet au modèle la consigne, les schémas d'outils et les résultats de ses actions. Garder le répertoire `evaluateur/` hors de portée du modèle. Chaque exécution recrée la mission. Les plafonds par défaut sont de 12 tours et 190 secondes pour un atelier court, 28 tours et 300 secondes pour les autres missions. Les options `--tours` et `--secondes` les modifient.

Le JSON imprimé indique les tours, les appels d'outils, le temps mural en secondes, l'état obtenu (`state_ok`), la réussite avec le texte exact (`strict_ok`) et avec l'objet JSON extrait (`extrait_ok`). Le champ `rapport` contient l'objet extrait. Le code de sortie vaut 0 pour une mission validée après extraction, 1 pour une remise refusée et 2 pour un épisode interrompu. L'extracteur accepte un objet JSON brut ou un unique bloc balisé `json`, éventuellement accompagné de prose.

Pour utiliser le [client Qwen4 du benchmark](agent_client.py) sur une instance vLLM déjà configurée pour Qwen4 et ses outils, ajouter `--xhigh`. Ce client vérifie le préfixe de raisonnement, le résultat de `/tokenize` et les identifiants de tokens dans le flux SSE. Le mode Chat Completions utilise des réponses JSON ordinaires. Le chronomètre du pilote inclut la correction et l'extraction. Les mesures historiques du tableau plus bas ont été chronométrées avant l'extraction.

```sh
python3 agent-bench/pilote.py long-opale --modele nom-du-modele-servi --xhigh
python3 -B agent-bench/tester_pilote.py --kit missions
```

La seconde commande teste les cinq missions, le traitement des outils par lots, les deux protocoles, un rapport ambigu, un rapport correct sans les actions requises et l'arrêt au plafond de tours. Le serveur simulé écoute uniquement sur la boucle locale. Pour brancher un autre pilote, lancer `python3 missions/jouer.py long-opale` et échanger un objet JSON par ligne sur ses flux standard.

| Mission | Travail demandé | Appels d'outils du trajet de référence |
|---|---|---:|
| `court-ambre` | Étalonner un lecteur de pige | 3 |
| `court-lilas` | Régler un compteur de tours | 3 |
| `long-etain` | Qualifier trois postes d'un convoyeur, de l'amont vers l'aval | 9 |
| `long-opale` | Identifier la voie du codeur, recevoir la liaison puis qualifier trois postes | 15 |
| `courses` | Préparer cinq dîners pour deux avec 15 €, traiter une rupture et réserver le retrait | 11 |

Le vérificateur du kit rejoue cinq solutions et quinze remises invalides. Les mesures Qwen4 ci-dessous portent sur les quatre ateliers. La mission de courses dispose d'un correcteur et de deux paniers admissibles.

## Qwen4 sur les quatre ateliers

Le banc comprend 28 épisodes à une requête active en raisonnement `xhigh`. Chaque profil à n-grammes passe deux fois sur chaque tâche. DFlash2 passe une fois sur chacune. Le chronomètre couvre les requêtes au modèle, les opérations de l'atelier et la production du rapport après chauffe. L'extraction du JSON est effectuée séparément. [28 épisodes en CSV](../results/agent-episodes.csv) · [Totaux par configuration](../results/agent-summary.json)

| Temps cumulé par groupe de tâches | N-grammes, trois propositions | DFlash2 |
|---|---:|---:|
| Deux tâches courtes | 17,18 s | 13,43 s |
| Deux tâches longues | 29,87 s | 22,98 s |
| Quatre tâches | 47,05 s | 36,41 s |

Les chiffres du témoin additionnent les moyennes des deux passages par tâche. DFlash2 réduit de 22,62 % la durée cumulée sur ces quatre cas. Son exécution de reprise utilisait une autre RTX PRO 6000 Blackwell Server Edition et le pilote 620.70.06. Le témoin utilisait le pilote 620.73.04. Les deux jobs ont chargé le même checkpoint FP8 et la même version de vLLM.

Dans le CSV, `stock` désigne les n-grammes d'origine. `sans-saut` applique l'abstention et les correctifs de chargement et de lexeur. `combo` ajoute la suppression des lancements GPU du proposant lorsque le planificateur demande zéro proposition. `period` identifie la période du protocole. La période 4 a été mesurée pendant la reprise.

Les outils ont validé le bon état de l'atelier dans 28 épisodes sur 28. Les 28 rapports comportaient du texte autour du JSON demandé. Ils échouent au format strict. L'extraction de l'unique objet JSON prévu par le contrat a validé 28 rapports.

## Clôture dès réception du dernier procès-verbal

Le client peut produire le rapport final à partir des reçus publics du lot d'outils qui vient de se terminer. Un réglage en amont invalide les reçus en aval. Après reconsignation du routeur, le client attend un nouveau procès-verbal de liaison et de nouvelles réceptions. [Module de clôture](cloture_recus.py)

Sur les 28 épisodes rejoués, cette règle valide les mêmes rapports et réduit le nombre de requêtes au modèle de 250 à 210. Sur DFlash2, les six requêtes écartées avaient duré au total 9,28 s dans les enregistrements RTX. Le temps mural du client modifié sur GPU reste à mesurer.

Dans le CSV, `wall_s` et les nombres d'appels et de tokens proviennent des épisodes mesurés. Les colonnes `replay_*` décrivent le rejeu du client modifié. `omitted_recorded_request_s` additionne les durées mesurées des seules requêtes écartées. Les champs `*_ok` et `replay_report_equals_extracted` valent 1 pour une réussite et 0 pour un échec.

Depuis la racine du dépôt :

```sh
python3 agent-bench/verifier.py
```

Ce contrôle recalcule les tableaux depuis les 28 lignes publiées, vérifie les empreintes du kit et assemble les quatre rapports des trajets de référence à partir de leurs reçus.
