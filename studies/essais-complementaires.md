# Trois essais complémentaires

**Qwen4 FP8 sur RTX PRO 6000.** Le banc a exécuté 384 requêtes de 64 tokens sur une seule carte, en alternant moteur d'origine, version corrigée, version corrigée et moteur d'origine. Les trois correctifs portaient sur la mémoire QSA, le tokenizer et la préparation PLE. Sur les 27 cas sur 32 qui donnent les mêmes sorties à chaque passage, le débit de bout en bout varie de +0,16 % et le débit de décodage de -0,11 %. Les cinq autres cas varient aussi entre passages du moteur d'origine. [Exécution des quatre passages](https://huggingface.co/jobs/StephaneGSL/6b1449d3dccc34da945443f5)

**Propositions par n-grammes dans llama.cpp b13004.** Sur CPU, avec 192 réponses Qwen4 enregistrées, `map-k` (motif de deux tokens, trois propositions au maximum) demande 25 944 positions en 16 429 tours, contre 27 568 en 15 916 tours pour le vLLM qui s'abstient quand le motif est absent. Stocker les clés courtes dans un tableau local réduit de 15,42 % le temps de la boucle du proposeur, à décisions identiques. Sur 384 réponses, corriger le choix de la continuation majoritaire de `map-k4v` économise 27 tours au seuil de 1 et en ajoute deux au seuil de 3. Ces rejeux chronomètrent ou comptent les décisions du proposeur CPU, sans charger les poids. [Source du proposeur](https://github.com/ggml-org/llama.cpp/blob/a105b192467c08611c1a00aec4f322bb947275ee/common/ngram-map.cpp)

**Première erreur de calcul de Granite.** Granite 3.1 1B-A400M Instruct a généré trois réponses pour chacun de 32 problèmes sur CPU. Sur les 16 problèmes réservés au test, une règle de lecture secondaire a permis de noter 68 assertions, dont 45 premières erreurs. Pour anticiper l'erreur, la sonde utilisant le texte, les longueurs et la confiance du modèle obtient une AUROC de 0,568. L'ajout des experts des 24 couches donne 0,509, soit un écart de -0,059 (intervalle à 95 % de -0,180 à +0,005). La règle principale, plus stricte, ne retenait que 14 assertions de test. [Poids IBM utilisés](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/tree/0da7a48b0276d500ce5922fd2b33944091fc6c09)

## Empreintes SHA-256 des relevés

```text
ed171e74fcc3394155b2ae6082bc498012c7d07029475e16f69e68bb16e49f8b  comparaison-mesuree.json
5109679f779bc9b1414bd6093b4b874a94f4d365fd22cf6669911a0633785998  comparaison-llama/mesures.json
937602053a902b1dc45356d60f23b44cdeb08eba71d1ce0b7b04290591f82c6b  llama-optim/mesures.json
407786299a1b1777bedc5f71ddb775dd788c7700c7f7b448c0cae539012abbf5  llama-majorite/comparaison.json
ae8be1e60425c68d3f339afdc64742a9919e880f85f99ff6b1fd484a9a7fc071  resultats-separees.json
```
