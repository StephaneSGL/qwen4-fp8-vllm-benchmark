# Reading the recorded data

## RTX requests

Each row describes one request. For throughput over a group, divide the sum of output tokens by the sum of request durations in seconds. The matrix study reports the median of the resulting period rates. [3,240 request records](data/mesures-rtx.csv) · [Server study](serveur.md)

| Recorded field | Meaning |
|---|---|
| `experience` | Experiment. `matrice` is the configuration matrix, `etapes` compares individual stages and `abstention` compares drafting policies. |
| `periode`, `profil`, `phase` | Run period, configuration and request phase. `natural_first` and `natural_repeat` are the first and repeated natural requests. `fixed64` fixes the output at 64 tokens. `fresh` denotes a new prompt. |
| `cas`, `groupe` | Case ID and prompt group. |
| `tokens_entree`, `tokens_sortie`, `tokens_en_cache` | Input, output and cached token counts. |
| `premier_token_ms`, `duree_ms` | Time to the first token and total request duration, in milliseconds. |
| `raison_arret`, `reussite` | Stop reason and grader verdict. A verdict of 1 means pass, 0 means fail and an empty value means unscored. |

In the summary, `temoin` is the baseline period, `variante` is the variant, `chargement` records load time and `identiques` counts matching items. Within each phase, `debit_ecart_pct` is the percentage change in throughput and `temps_apparie_median_ms` is the median paired time difference. Kernel timings for stage 31 are under `noyau_31`. [RTX results](data/resultats-rtx.json)

## Expert routing and paired solutions

The ProcessBench CSV stores one row per problem pair. `paire` is the pair ID, `corpus` the source, `fold` the held-out fold and `meme_generateur` indicates whether the two solutions share a generator. For each margin, the prefix `avant_` means before the first incorrect step and `apres_` means after including that step. The suffix identifies the features. A positive margin ranks the incorrect solution higher. [Per-pair margins](data/paires-maths.csv) · [Routing study](routage.md)

| Suffix | Features |
|---|---|
| `generateur` | Solution generator |
| `temoin` | Text, lengths and generator |
| `routes` | Router features |
| `temoin_routes` | Text, lengths, generator and router features |

In the routing summary, `couche` is the layer index, `departs_communs` is the count of starts shared across horizons and `premier_horizon_toutes_transitions` reports next-token recall across all transitions. `tours_uniques` counts unique turns. `IC95` denotes a 95% confidence interval, `ajout_routes` the change after adding routing features, `n_gagnes` the number of wins and `n_ex_aequo` the number of ties. [Routing results](data/resultats-routage.json)

## Draft acceptance and width

| Field or group | Meaning |
|---|---|
| `fenetres`, `dossier` | Log windows and case ID. `trois_fenetres_internes` counts three windows entirely inside the episode boundaries. `quatre_fenetres_dont_une_chevauche_chauffe` includes a fourth window overlapping warmup. |
| `tours`, `proposes`, `acceptes`, `acceptes_par_rang` | Verification rounds, proposed tokens, accepted tokens and accepted prefixes reaching each rank. |
| `acceptes_par_tour`, `distribution_longueur_acceptee_0_a_7` | Mean accepted tokens per round and the histogram of exact accepted lengths from zero to seven. |
| `plafond_verifie`, `positions_cibles_nominales` | Draft cap and nominal number of target positions. |
| `seuils_sur_memes_departs`, `reduction_minimale_cout_tour_pour_equilibre_pct` | Thresholds at the observed round starts and the percentage reduction in per-round cost needed to break even. |
| `controle`, `descripteurs`, `controle_adaptatif_natif_gpu` | CPU check, graph descriptors and native adaptive-width constraints. |
| `rang_max`, `unite`, `chronologique`, `validation_croisee_une_fenetre_retenue` | Maximum rank, observation unit, chronological forecast and leave-one-window-out evaluation. |
| `apprentissage`, `tours_test`, `longueur_prevue`, `longueur_observee`, `synthese` | Training windows, test rounds, predicted length, observed length and summary. |
| `derniere_fenetre`, `deux_parametres`, `frequence_par_rang`, `geometrique_pool`, `geometrique_rang1` | Forecasts using the last window, a two-parameter continuation model, per-rank frequency, a pooled geometric model and a geometric model based on rank one. |
| `plat`, `intermediaire`, `separe` | Low, medium and high separation between synthetic scores. |
| `glouton`, `prefixe`, `longueur_proxy_moyenne` | Greedy selector, prefix selector and mean model-estimated accepted length. |

The acceptance records distinguish exact episode totals from counts within logger time windows. [Rank counts](../analyses/data/dflash2-rangs.json) · [Width descriptors](../analyses/data/dflash2-largeurs.json) · [Forecasts](../analyses/data/previsions-acceptation.json) · [Prefix optimization](../analyses/data/prefixe.json) · [Experiments](../analyses/README.md)

## N-gram, expert-count and Python controls

| Fields or values | Meaning |
|---|---|
| `fixe`, `motif`, `file1`, `file2` | Fixed width, draft on a suffix match, or act on the suffix decision one or two rounds late. |
| `court`, `long`, `ambre`, `lilas`, `etain`, `opale` | Short or long task and the four case IDs (Amber, Lilac, Tin and Opal). |
| `temoins`, `matrice`, `graines`, `mediane` | Baseline campaign, configuration matrix, random seeds and median. |
| `absence_tours`, `motif_tours`, `absence_utiles`, `motif_utiles` | Rounds without or with a suffix match, then the count in each group advancing by more than one token. |
| `groupes`, `alternes`, `largeur`, `experts_distincts_par_bloc` | Grouped order, alternating order, block width and distinct experts in each block. |
| `moyenne_observee`, `moyenne_si_ordre_aleatoire` | Observed mean and expected mean after randomly permuting tokens. |
| `arret`, `primaire`, `diagnostic` | Stop reason, primary Python grader verdict and first-line diagnostic. `correcte` denotes a correct expression and `ligne_hors_langage` means the line falls outside the permitted grammar. |
| `arrondi`, `recouvrement` | The rounding and interval-overlap exercises in the Python case IDs. |

The llama.cpp page maps the four majority-rule check names to their recorded strings. [N-gram episodes](../analyses/data/ngram-episodes.json) · [Random control](../analyses/data/ngram-placebos.json) · [Expert-count control](../analyses/data/ordre-synthetique.json) · [Python responses](../analyses/data/python-54.csv) · [llama.cpp results](../analyses/llama-cpp/README.md)
