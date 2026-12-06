# Choosing seven draft tokens for Qwen4

At each position, the DFlash2 draft head scores 16 candidate tokens conditional on each of 16 predecessor candidates. On December 6, 2026, we compared three ways to choose a path. Greedy selection chooses the best candidate in the current row. Viterbi maximizes the product of the seven token probabilities. The third rule maximizes the sum of the seven prefix probabilities. If these probabilities describe the verifier accurately, their sum is the expected number of accepted tokens. A disagreement at the first token ends prefix verification immediately. [Greedy and Viterbi implementations](selecteur.py) · [Expected-prefix implementation](chemin_prefixe.py)

Scores were computed on CPU from the three relevant tensors of the BF16 DFlash2 head. Each of the 256 input sets used Gaussian hidden states and synthetic ranks and unary scores. Each position's 16 candidates were sampled from the 906 distinct token IDs seen in four agent outputs. The three conditions shared the same inputs and varied the score gap between ranks. For the comparison, each row's probabilities were normalized over the 16 candidates at temperature 1. The reference draft was deterministic. [Pinned DFlash2 head](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [Conditions and results](mesures.json)

| Gap between ranks | First tokens changed by Viterbi, out of 256 | Mean path log-probability gain (nats) | Greedy estimated length | Viterbi estimated length | Prefix-rule estimated length |
|---|---:|---:|---:|---:|---:|
| 0.05 | 99 | +0.798 | 0.2830 | 0.2649 | 0.2848 |
| 0.25 | 64 | +0.386 | 0.4735 | 0.4584 | 0.4770 |
| 1.25 | 15 | +0.048 | 2.0799 | 2.0848 | 2.0889 |

At the two smaller gaps, Viterbi increased the probability of the complete path and reduced the expected number of tokens before the first disagreement. The prefix rule directly optimizes the last column. Independent enumeration recovered its optimum on 24 small cases, including cases with probability mass outside the candidate set. Acceptance by Qwen4 and GPU time for a modified policy remain unmeasured. [Expected-prefix results](resultats-prefixe.json)

The JSON calls the three score gaps `plat` (0.05), `intermediaire` (0.25) and `separe` (1.25). Under `comparaison`, `glouton` is greedy selection and `prefixe` is the expected-prefix rule. Each entry gives the mean estimated prefix length (`longueur_proxy_moyenne`), how often the first token changed (`premier_token_different_du_glouton`) and how often the full block changed (`blocs_differents_du_glouton`), all relative to greedy selection.

The Triton CPU interpreter reproduced all 5,376 greedy tokens across the 768 lattices. The maximum absolute difference in FP32 edge scores was 0.00000114. The BF16 matrix multiplication failed in the version of the interpreter used. [Kernel checks](controle-kernel.json)

From this directory, Python with NumPy and PyTorch can replay the comparison on the 768 in-memory lattices. The NPZ archive contains the float32 score arrays. The [agent measurements](../../results/agent-episodes.csv) contain GPU times from the original DFlash2 campaign.

```bash
OMP_NUM_THREADS=1 python3 -B test_selecteur.py
OMP_NUM_THREADS=1 python3 -B eval_prefixe.py --lattice scores.npz
```
