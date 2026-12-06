# Quels sept tokens proposer à Qwen4 ?

Une fois DFlash2 chargé, son proposant dispose à chaque position de 16 candidats et de leurs scores conditionnels pour chacun des 16 prédécesseurs. Trois règles ont été comparées le 6 décembre 2026. La règle gloutonne choisit le meilleur candidat de la ligne courante. Viterbi maximise le produit des probabilités des sept tokens. La troisième règle maximise la somme des probabilités des sept préfixes, qui représente le nombre moyen de tokens conservés si ces probabilités décrivent fidèlement le vérificateur. Un désaccord dès le premier token mettrait fin à la vérification du préfixe. [Choix glouton et Viterbi](selecteur.py) · [Choix par longueur attendue](chemin_prefixe.py)

Les scores ont été calculés sur CPU à partir des trois tenseurs pertinents de la tête DFlash2 BF16. Pour chacun des 256 jeux d'entrées, les états cachés sont gaussiens et les rangs et scores unaires sont synthétiques. Les 16 candidats par position sont tirés parmi les 906 identifiants distincts rencontrés dans quatre sorties d'agent. Les trois régimes utilisent les mêmes entrées et font varier l'écart entre rangs. Les probabilités de comparaison sont renormalisées sur les 16 candidats à température 1. La proposition de référence est déterministe. [Tête DFlash2 épinglée](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [Conditions et résultats par régime](mesures.json)

| Écart entre rangs | Premiers tokens changés par Viterbi, sur 256 | Gain moyen de log-probabilité du chemin, en nats | Longueur estimée, glouton | Viterbi | Préfixe |
|---|---:|---:|---:|---:|---:|
| 0,05 | 99 | +0,798 | 0,2830 | 0,2649 | 0,2848 |
| 0,25 | 64 | +0,386 | 0,4735 | 0,4584 | 0,4770 |
| 1,25 | 15 | +0,048 | 2,0799 | 2,0848 | 2,0889 |

Pour les deux écarts les plus faibles, Viterbi améliore la probabilité de la séquence entière et diminue la longueur moyenne estimée avant le premier désaccord. La règle par préfixe optimise exactement la grandeur de la dernière colonne. Une énumération indépendante retrouve son optimum sur 24 petits cas, y compris avec une masse de probabilité hors des candidats. L'essai ne mesure ni l'acceptation par Qwen4 ni le temps GPU d'une politique modifiée. [Résultats des préfixes](resultats-prefixe.json)

L'interpréteur CPU Triton retrouve les 5 376 tokens de la marche gloutonne sur les 768 treillis. Le contrôle du calcul des arêtes en FP32 donne un écart absolu maximal de 0,00000114. Son produit matriciel BF16 échoue dans l'interpréteur testé. [Contrôles du noyau](controle-kernel.json)

Depuis ce dossier, Python avec NumPy et PyTorch suffit pour rejouer la comparaison sur les 768 treillis en mémoire. L'archive NPZ contient exclusivement les tableaux de scores float32. Les durées GPU de la campagne DFlash2 d'origine se trouvent dans les mesures des agents.

```bash
OMP_NUM_THREADS=1 python3 -B test_selecteur.py
OMP_NUM_THREADS=1 python3 -B eval_prefixe.py --treillis scores.npz
```
