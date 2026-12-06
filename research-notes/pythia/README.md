# Modifier la casse d'un mot sans perdre son identité

Pythia-14M doit recopier un mot avec une majuscule en mode affichage, avec une minuscule en mode stockage. Les listes de mots et les cadres de phrases sont séparés entre construction, validation et test. Les calculs des 4 et 5 décembre 2026 ont utilisé les poids publics de Pythia sur CPU, en float32 et à deux threads. Les mesures portent sur le premier token. [Protocole et jeux de mots](prototype/design.json) · [Révision du modèle](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac)

| Intervention | Résultat sur les données réservées |
|---|---|
| Déplacer un biais du MLP à toutes les positions | La copie exacte en affichage passe de 0 à 74/100. En stockage, elle passe de 96 à 8/100. Sur 18 continuations usuelles, le premier choix correct passe de 6 à 1. L'objectif combiné sélectionne une intensité nulle en validation. |
| Déclencher l'intervention au dernier token selon le préfixe | Sur un nouveau test, 60/88 copies d'affichage et 86/88 de stockage réussissent. Un déclencheur lexical obtient exactement les mêmes logits sur les 200 préfixes. Le premier choix change sur 6 des 8 phrases pièges. |
| Composer une édition du biais et une édition de deux lignes de la tête de sortie | La seconde règle, qui demande de produire un marqueur, réussit 62/64 fois seule, 24/64 avec la première édition, 31/64 après réajustement. Les logits des 50 304 tokens sur 314 préfixes sont rigoureusement identiques à ceux d'origine après restauration. |
| Choisir un bloc par remplacement causal des activations | Le remplacement du résidu désigne le bloc 5 et celui de la sortie MLP le bloc 0. Leurs éditions de biais se classent 2e et 6e sur six en validation, à intensité fixée. L'édition non nulle du bloc 4 a la meilleure utilité. |

Les évaluations comparent la copie exacte du token, le choix forcé entre ses deux casses et la conservation des continuations. Un donneur portant un autre mot peut restaurer 78,7 % de la marge de casse tout en plaçant le mot attendu en tête 0 fois sur 96. [Édition globale](prototype/results/results.json) · [Déclenchement conditionnel](prototype/followup_results/results.json) · [Composition et restauration](composition/results/results.json) · [Remplacements par couche](causal/results.json)

## Inventaire Qwen3.8

Le relevé du checkpoint public Qwen3.8-27B identifie 48 blocs à attention linéaire et 16 à attention complète. L'index décrit 1 199 tenseurs et 27 781 427 952 paramètres BF16. Les 18 fragments sont identiques entre les deux révisions inventoriées. La fiche, le template de chat et la configuration du tokenizer diffèrent. L'étude sur Qwen porte sur l'architecture et les poids disponibles. Les mesures de modification du comportement du tableau portent sur Pythia. [Inventaire et empreintes des 18 fragments](inventaire-qwen38.json)

## Rejouer les quatre expériences

Le pilote a utilisé Python 3.12.3, PyTorch 2.11.0+cu130 en mode CPU et Transformers 5.7.0. Dans un environnement disposant de PyTorch, Transformers, NumPy, safetensors et de la CLI Hugging Face, exécuter depuis ce dossier :

```bash
hf download EleutherAI/pythia-14m --revision cf967c0a9a04383db6f7b1108d86b2962634b4ac --local-dir poids config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json
python3 -B reproduire.py poids
```

Les cinq fichiers d'entrée sont contrôlés avant le calcul. Le programme écrit ses sorties intermédiaires dans un dossier temporaire, vérifie douze empreintes de sorties et de deltas puis compare toutes les mesures causales hors chronométrage. [Empreintes attendues](empreintes.json)
