# GGUF, MTP et géométrie du bloc externe

## llama.cpp b13004 sur CPU

Sur une petite architecture Qwen4 à poids aléatoires (graine 42), le serveur officiel et une variante reconstruite ont chacun terminé huit requêtes dans chacun des quatre profils. Les profils étaient le moteur d'origine, le proposant par n-grammes, le cache K/V Q8 et la réutilisation du préfixe. Pour le profil n-grammes, chaque serveur a proposé 344 tokens et en a accepté 344. Un second GGUF à poids aléatoires incluait un bloc MTP. Le serveur officiel a terminé les huit requêtes et compté **5 118 propositions, zéro acceptation**. Ces comptages vérifient le passage dans le code de spéculation. Les poids synthétiques ne permettent pas de mesurer l'utilité de la tête du modèle réel. [Serveur officiel](smoke_qwen4_synthetic_official_result.json) · [Serveur reconstruit](smoke_qwen4_synthetic_patched_result.json) · [Bloc MTP synthétique](smoke_qwen4_mtp_synthetic_result.json)

Un test séparé sur un très petit modèle a terminé les huit requêtes dans les profils de référence, n-grammes et préfixe. Le profil Q8 n'a pas démarré sur cette géométrie. Avec SmolLM2-135M, le serveur a émis huit tokens en utilisant Q8 pour K et V. Le correctif expérimental de synchronisation remplace l'attente d'un événement par une synchronisation côté hôte. Ces essais CPU n'établissent ni sa sûreté sur CUDA ni le débit de Qwen4-35B. [Petit modèle](smoke_optimized_result.json) · [SmolLM2](smoke_kv_compatible_result.json) · [Diff llama.cpp](qwen4-mtp-host-sync-candidate.patch) · [Licence MIT du code modifié](../../analyses/llama-cpp/LICENSE)

## PolyStrata et GGUF de la révision FP8/GGUF communautaire

La lecture des premiers 16 Mio du modèle cible et de sa tête MTP séparée a contrôlé les descripteurs de 882 et 32 tenseurs. La géométrie du modèle comporte 40 couches et celle du fichier externe 41. Les 40 entrées communes coïncident. Le dernier bloc est non récurrent et son facteur de compression vaut **4**. La fonction C++ vérifie le préfixe commun et lit les deux paramètres du dernier bloc dans le fichier externe. Les empreintes publiées identifient les extraits d'en-tête. Le chargement des poids et l'inférence avec cette paire dans PolyStrata restent à vérifier. [Résultats](polystrata-geometry.json) · [Révision de PolyStrata](https://github.com/simplexai-labs/PolyStrata/tree/df2c3ff3002cd8af4c914c7fe4ee21379a5210d3) · [Révision du modèle](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63)

Test des géométries admissibles et des erreurs, depuis ce dossier :

```sh
c++ -std=c++17 -Wall -Wextra -Werror -pedantic test_external_mtp_geometry.cpp -o test_geometry
./test_geometry
```

Le diff llama.cpp conserve les conditions de la [licence MIT du projet](../../analyses/llama-cpp/LICENSE).
