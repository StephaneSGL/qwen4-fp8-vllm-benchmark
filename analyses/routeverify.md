# RouteVerify : classer deux solutions d'un même problème

L'essai reprend les huit modèles de la publication RouteVerify sur PRMBench. Pour chaque problème, une solution correcte est appariée à une solution erronée. Les activations sont lues à une position fixée par le protocole. Une sonde logistique apprend à distinguer les deux étiquettes à partir des logits du routeur, du flux résiduel après la couche MoE, ou des deux ensemble. Le test évalue l'identification d'étapes annotées. Une aide à la génération devrait aussi être évaluée sur les étapes que le modèle est en train de produire. [Dépôt des auteurs, révision évaluée](https://github.com/yucheng-du/RouteVerify/tree/2978b6edd123a33649dc821474467792aaed2b23) · [Origine et licences des données](https://github.com/yucheng-du/RouteVerify/blob/2978b6edd123a33649dc821474467792aaed2b23/LICENSES.md)

| Modèle | Couche médiane | AUROC, logits | AUROC, résiduel | AUROC, ensemble | Écart par rapport au résiduel [IC à 95 %] |
|---|---:|---:|---:|---:|---:|
| Gemma 4 26B-A4B | 15 | 0,8676 | 0,8933 | 0,8928 | -0,0005 [-0,0026 à +0,0017] |
| Nemotron-3 Nano 30B-A3B | 27 | 0,8309 | 0,8549 | 0,8580 | +0,0031 [-0,0004 à +0,0068] |
| Nemotron-3.5 Lightning 30B-A3B | 27 | 0,8258 | 0,8649 | 0,8639 | -0,0010 [-0,0037 à +0,0017] |
| Qwen3.6-35B-A3B | 20 | 0,8152 | 0,8710 | 0,8684 | -0,0026 [-0,0069 à +0,0012] |
| GPT-OSS-20B | 12 | 0,8006 | 0,8294 | 0,8293 | -0,0001 [-0,0012 à +0,0012] |
| Qwen3-30B-A3B | 24 | 0,8839 | 0,9074 | 0,9077 | +0,0003 [-0,0020 à +0,0026] |
| GLM-4.7-Flash | 24 | 0,8180 | 0,8646 | 0,8611 | -0,0035 [-0,0063 à -0,0008] |
| GPT-OSS-120B | 18 | 0,8599 | 0,8813 | 0,8816 | +0,0003 [-0,0015 à +0,0025] |

Sur les huit modèles, les logits seuls classent moins bien les solutions que le résiduel. Leur ajout au résiduel donne sept intervalles contenant zéro et un écart négatif sur GLM. Les intervalles sont calculés avec 1 000 tirages appariés de composantes entières, conditionnellement aux prédictions hors pli. Ils sont ponctuels et ne corrigent pas la multiplicité des huit comparaisons. Sur Qwen3-30B-A3B, l'indice d'étape diffère entre les deux côtés dans 210 paires sur 290. Les sept autres modèles utilisent des indices appariés. [Mesures par modèle et contrastes](data/routeverify-huit-modeles.json)

Les 290 paires et 235 composantes de problèmes sont réparties en cinq plis disjoints de 47 composantes chacun. Les 23 couples modèle/couche et six familles de caractéristiques donnent 138 cellules, 690 classifieurs et 80 040 scores hors pli. Les 138 AUROC sont retrouvées à mieux que 10⁻¹² à partir des scores recalculés. Par rapport à l'environnement des auteurs, 51 cellules sur 138 passent le contrôle strict de scores et l'écart maximal d'AUROC est de 0,004465. Les identifiants seuls à la dernière couche de Qwen3 sont la cellule la plus divergente. [138 cellules et intervalles](data/routeverify-138.csv)

## Relancer le calcul sur CPU

Depuis la racine de ce dépôt, avec Git, Python, NumPy, SciPy, scikit-learn et threadpoolctl :

```sh
git clone https://github.com/yucheng-du/RouteVerify.git routeverify-src
git -C routeverify-src checkout --detach 2978b6edd123a33649dc821474467792aaed2b23
python3 -B routeverify-src/secondary/probe/refit.py --output routeverify-refit
python3 -B analyses/code/audit_routeverify.py routeverify-src routeverify-refit routeverify-refit/audit.json
```

Le réajustement publié ici a utilisé Python 3.12.3, NumPy 2.4.4, SciPy 1.17.1 et scikit-learn 1.8.0, avec deux threads numériques. La couche médiane conserve la pénalisation L2 de la sonde simple pour la comparaison avec les logits ajoutés. [Code des auteurs](https://github.com/yucheng-du/RouteVerify/blob/2978b6edd123a33649dc821474467792aaed2b23/secondary/probe/refit.py) · [Audit des plis et des prédictions](code/audit_routeverify.py)
