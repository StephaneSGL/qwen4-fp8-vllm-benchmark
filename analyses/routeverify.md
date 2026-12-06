# RouteVerify probes on paired solutions

The experiment used the eight models from the RouteVerify study on PRMBench. Each problem contributed one correct solution paired with an incorrect solution. Activations were read at the position specified by the protocol. A logistic probe learned to distinguish the two labels from the router logits, the residual stream after the MoE layer, or both. This evaluates the identification of annotated steps. Using a probe during generation would require a separate evaluation on steps as the model produces them. [Authors' repository at the evaluated revision](https://github.com/yucheng-du/RouteVerify/tree/2978b6edd123a33649dc821474467792aaed2b23) · [Data sources and licenses](https://github.com/yucheng-du/RouteVerify/blob/2978b6edd123a33649dc821474467792aaed2b23/LICENSES.md)

| Model | Middle layer | AUROC, logits | AUROC, residual | AUROC, both | Difference from residual alone [95% CI] |
|---|---:|---:|---:|---:|---:|
| Gemma 4 26B-A4B | 15 | 0.8676 | 0.8933 | 0.8928 | -0.0005 [-0.0026 to +0.0017] |
| Nemotron-3 Nano 30B-A3B | 27 | 0.8309 | 0.8549 | 0.8580 | +0.0031 [-0.0004 to +0.0068] |
| Nemotron-3.5 Lightning 30B-A3B | 27 | 0.8258 | 0.8649 | 0.8639 | -0.0010 [-0.0037 to +0.0017] |
| Qwen3.6-35B-A3B | 20 | 0.8152 | 0.8710 | 0.8684 | -0.0026 [-0.0069 to +0.0012] |
| GPT-OSS-20B | 12 | 0.8006 | 0.8294 | 0.8293 | -0.0001 [-0.0012 to +0.0012] |
| Qwen3-30B-A3B | 24 | 0.8839 | 0.9074 | 0.9077 | +0.0003 [-0.0020 to +0.0026] |
| GLM-4.7-Flash | 24 | 0.8180 | 0.8646 | 0.8611 | -0.0035 [-0.0063 to -0.0008] |
| GPT-OSS-120B | 18 | 0.8599 | 0.8813 | 0.8816 | +0.0003 [-0.0015 to +0.0025] |

Across all eight models, logits alone ranked solutions less accurately than the residual stream. Adding logits to the residual yielded seven intervals containing zero and one entirely negative interval, for GLM. The paired intervals use 1,000 draws of whole problem components, conditional on the out-of-fold predictions. Each is a pointwise interval with no adjustment for the eight comparisons. For Qwen3-30B-A3B the two sides had different step indices in 210 of 290 pairs. The seven other models used matching step indices. [Per-model results and contrasts](data/routeverify-huit-modeles.json)

The 290 pairs and 235 connected components of problems were divided into five disjoint folds of 47 components each. The 23 model-layer combinations and six feature families gave 138 cells, 690 classifiers and 80,040 out-of-fold scores. AUROC values recomputed from the refitted scores agreed to within 10⁻¹² in all 138 cells. Against the authors' environment, 51 of 138 cells passed the strict score check and the largest absolute AUROC difference was 0.004465. The largest discrepancy occurred with expert IDs alone in Qwen3's final layer. [All 138 cells and intervals](data/routeverify-138.csv)

## Reproducing the calculation on CPU

Run the following commands from the repository root with Git, Python, NumPy, SciPy, scikit-learn and threadpoolctl installed.

```sh
git clone https://github.com/yucheng-du/RouteVerify.git routeverify-src
git -C routeverify-src checkout --detach 2978b6edd123a33649dc821474467792aaed2b23
python3 -B routeverify-src/secondary/probe/refit.py --output routeverify-refit
python3 -B analyses/code/audit_routeverify.py routeverify-src routeverify-refit routeverify-refit/audit.json
```

The published refit used Python 3.12.3, NumPy 2.4.4, SciPy 1.17.1 and scikit-learn 1.8.0, with two numerical threads. The middle-layer comparison kept the simple probe's L2 penalty fixed when logits were added. [Authors' refitting code](https://github.com/yucheng-du/RouteVerify/blob/2978b6edd123a33649dc821474467792aaed2b23/secondary/probe/refit.py) · [Fold and prediction audit](code/audit_routeverify.py)
