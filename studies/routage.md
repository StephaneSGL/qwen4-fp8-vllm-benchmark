# How far ahead can we predict Qwen4's experts?

Across four agent tasks, the last token and the currently active experts recovered an average of **47.89% of the eight experts** for the next token in the first layer. The last token alone recovered **46.07%**. Eight tokens ahead, the combined predictor's lead over the frequency baseline fell to **1.62 percentage points**. Inference time with this predictor remains unmeasured.

## 1. Predicting future experts

The panel covered two short instrumentation tasks and two longer tasks on a conveyor and a winder. Qwen4 generated the responses on an RTX PRO 6000 in `xhigh` agent mode. Deduplicating prompts and outputs across three baseline periods left 85 responses and 19,445 transitions. We replayed the checkpoint's first router on CPU from the full prompt. At each position the router selects eight of 256 experts. Recall is the number of experts that appear in both the predicted and actual sets, divided by eight. [Checkpoint evaluated](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63)

Each task was held out in turn. The other three supplied the frequency and transition tables. Across all 19,445 one-token transitions, choosing the eight most frequent experts gave 20.57% recall. The last token alone reached 46.07% and the last token plus routing history reached 47.89%. For the 2,281 transitions whose last token ID was absent from the three training tasks, recall rose from 21.44% to 36.22%.

For a direct comparison across forecast horizons, we used the same 14,774 starting positions in the 58 responses long enough to observe all seven horizons. Each forecast uses information available at its starting position. Intervening tokens and the next response are hidden.

| Tokens ahead | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight most frequent experts (%) | 22.28 | 22.26 | 22.36 | 22.30 | 22.33 | 22.31 | 21.17 |
| Last token and routes (%) | 45.63 | 34.19 | 27.24 | 23.92 | 22.41 | 21.77 | 20.82 |

[![Recall for four expert predictors at seven horizons, evaluated at the same starting positions.](figures/horizons-experts.png)](figures/horizons-experts.png)

The NumPy archive contains the number of correct expert predictions for each of six predictors at seven horizons and 14,774 starting positions. Mean recall equals the mean correct count divided by eight. The four tasks share tools. The analysis covers the first of the model's 40 layers. [Results and experimental scope](data/resultats-routage.json) · [Counts by position](data/horizons.npz)

## 2. Prefetching experts

In a simulated least-recently-used cache holding 32 experts, **90,580** expert reads missed the cache without prefetching. The prefetcher used the last token and fell back to routing history when the token was absent from the tables. It proposed at most two or eight experts per transition. The counts include both on-demand and prefetched transfers.

| Maximum experts proposed | On-demand misses | Prefetched transfers | Total transfers |
|---|---:|---:|---:|
| 0 | 90,580 | 0 | 90,580 |
| 2 | 85,382 | 9,953 | 95,335 |
| 8 | 63,660 | 80,937 | 144,597 |

With two proposals, on-demand misses fell by 5.74% and total transfers rose by 5.25%. The simulation counted transfers. The effect on generation time depends on transfer cost and how much of each transfer overlaps with computation on the target hardware.

## 3. Anticipating the first reasoning error

Each ProcessBench pair contains two solutions to the same problem. One is entirely correct and the other has its first error at step *j*. We truncated both solutions at the same index, immediately before step *j* for the forecast and after reading step *j* for the second test. The 200 eligible problems included 29 pairs with the same generator. We split by problem into five folds stratified by source corpus. Qwen4 read solutions written by other models on CPU. [ProcessBench data and revision](https://huggingface.co/datasets/Qwen/ProcessBench/tree/3bdcd5371ed567559a78f559c01c13a6deee7604)

| Features used to rank the incorrect solution in each pair | Before the first incorrect step | After reading the step |
|---|---:|---:|
| Solution generator | 62.25% | 62.25% |
| Routes | 57% | 67% |
| Text, lengths and generator | 66% | 72% |
| Text, lengths, generator and routes | 64.5% | 71% |

Before the error, routing features alone ranked 114 of 200 pairs correctly. Adding them to the text baseline changed concordance by **-1.5 percentage points**, with a paired 95% interval of **-6.5 to +3.5 points**. Each CSV row gives the out-of-fold margins for one pair. A positive margin earns one point and a tie earns half a point. This score requires two solutions for each problem. [Margins for all 200 pairs](data/paires-maths.csv)

[![Pair-ranking concordance for four feature sets before and after reading the first incorrect step. Bars show confidence intervals.](figures/paires-maths.png)](figures/paires-maths.png)

CHAINED measures the risk of a first error at the next step of a single logical reasoning trajectory. The 88 held-out questions contained 788 step boundaries, of which 84 preceded a first error. Adding routes to the baseline of text, position and length changed AUROC from **0.725 to 0.722**, a difference of -0.003 with a paired 95% interval of -0.032 to +0.028. Average precision fell from 0.208 to 0.179. First-layer routing did not improve held-out forecasts on either dataset. Detecting Qwen4's errors during its own generation remains untested. [CHAINED data and revision](https://huggingface.co/datasets/JlinZ/CHAINED/tree/9e0daaf961d7275836c8e85eaf4088311502fe96) · [Scores and intervals](data/resultats-routage.json)

Both figures use the stored estimates and confidence intervals. [Plotting script](figures/plot_routing.py) · [Field definitions for the routing data](data-fields.md#expert-routing-and-paired-solutions)
