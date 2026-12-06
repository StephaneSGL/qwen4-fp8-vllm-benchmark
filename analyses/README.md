# Speculative decoding and expert routing: six experiments

## 1. How many DFlash2 draft tokens does Qwen4 accept?

Across three full ten-second windows after warmup, DFlash2 proposed seven tokens in each of 1,914 rounds. Qwen4 accepted 5,151 draft tokens. It accepted the first in 74.50% of rounds and all seven in 14.94%. The counts are cumulative. A round reaches the seventh rank only if the first six proposals also pass. [Counts by rank and time window](data/dflash2-rangs.json)

| Draft rank reached | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rounds | 1,426 | 1,106 | 829 | 634 | 492 | 378 | 286 |

If every round started at the same position as in the trace, verifying six proposals instead of seven would have lost 286 accepted tokens. Breaking even would have required reducing **total time per round by more than 4.05%**. The threshold rises to 9.40% with five proposals. In a live run, changing the width also shifts the starting positions of later rounds. The CPU check of the benchmark build found target-width descriptors of seven and six for proposal caps of six and five. Host and GPU lengths must remain compatible in the PLE backend, which limits changes during a request. [Width checks](data/dflash2-largeurs.json)

The three windows averaged 2.395, 2.844 and 2.832 accepted tokens per round. For the two forecasts that could be made in chronological order, carrying the last mean forward gave a mean absolute error of **0.231 token**. A model that estimated the probability of accepting the first token separately from the probability of continuing gave **0.333 token**. The carry-forward baseline was added after the initial analysis. Both transitions came from a single run. [Predictions and scores for all five rules](data/previsions-acceptation.json)

## 2. Choosing a seven-token draft

The greedy selector takes the highest-scoring token at each position. The Viterbi prototype maximizes the probability of the entire path. The third selector maximizes the sum of the probabilities of the seven prefixes, since credit stops at the first mismatch. The CPU experiment used frozen DFlash2 head tables, 16 candidates per position and 256 sets of synthetic hidden vectors. Probabilities were conditional on the 16 candidates and renormalized at temperature 1.

| Score separation | Estimated mean accepted length, greedy | Viterbi | Prefix optimization |
|---|---:|---:|---:|
| Low | 0.2830 | 0.2649 | 0.2848 |
| Medium | 0.4735 | 0.4584 | 0.4770 |
| High | 2.0799 | 2.0848 | 2.0889 |

Across the three regimes, Viterbi changed the first choice in 99, 64 and 15 of 256 cases, respectively. Exhaustive enumeration of 24 small lattices confirmed the optimum expected prefix length found by the third selector. Acceptance by a live Qwen4 verifier remains unmeasured. [Viterbi results](data/viterbi.json) · [Prefix results](data/prefixe.json) · [Path selector](code/selecteur.py) · [Prefix selector](code/chemin_prefixe.py)

## 3. When to skip all three n-gram proposals

Three policies replayed the same token sequences from recorded Qwen4 responses. The first always proposed three tokens. The second proposed them only when the suffix had a known continuation. The third randomly allocated the same quota of proposals within blocks of 64 rounds. Each policy advanced according to its own acceptances. The 24 random draws per campaign kept the abstention rate approximately constant.

| Campaign (192 responses each) | Rounds, fixed three | Rounds, suffix match | Median rounds, random | Target positions, suffix match | Median positions, random |
|---|---:|---:|---:|---:|---:|
| Baseline runs | 15,906 | 15,916 | 18,037 | 27,568 | 31,240.5 |
| Configuration matrix | 15,402 | 15,418 | 17,468.5 | 26,851 | 30,422.5 |

Both campaigns used the same 30 distinct prompts. Of the 384 recorded responses, 122 prompt-output pairs were unique. In fixed-width rounds from the baseline runs, the proposal advanced generation by more than one token in 12 of 12,032 rounds without a suffix match. With a match it did so in 1,807 of 3,874 rounds. [Decisions and random-control draws](data/ngram-placebos.json)

In the eight workshop episodes from periods 01 and 07, the suffix rule cut verified positions from **28,900 to 17,298** for the 50 distinct prompt-output pairs. The number of rounds rose from 7,225 to 7,227. Delaying the decision by one round reduced the position savings from 40.15% to 31.51% and added 9.11% more rounds relative to fixed-width drafting. The replay counts logical positions on tokens already generated. The server study separately reports elapsed time. [Counts by group and policy](data/ngram-episodes.json) · [Server experiments](../studies/serveur.md)

## 4. Counting distinct experts in a block

Two synthetic sequences have the same expert histogram. With eight tokens per block and eight active experts per token, one sequence uses eight distinct experts in each block and the other uses 64. Permuting the positions gives both the same expected count, 43.46. Counts are computed per layer. The script also accepts real traces in JSON format. [Counting code](code/empreinte.py) · [Exhaustive check](data/ordre-synthetique.json)

In the public FreeToken trace of Qwen3.8-Flash-Next NVFP4, 1,479 blocks of eight tokens from the same request averaged 41.89 distinct experts per layer over their first seven positions and 46.00 after the eighth. This overlap measure added little information about observed GPU time. For 1,926 passes at five or six concurrent requests, mean relative error was 7.376% using batch width and the preceding time, 7.393% after adding the previous distinct-expert count and 7.408% when supplying the observed change in that count for the current round. Each run had equal weight. These timings come from another checkpoint using ordinary decoding. [Expert counts](data/freetoken-blocs.json) · [Batch timings and held-out task folds](data/freetoken-temps.json) · [Original traces by aswinkumar99 / FreeToken, CC BY 4.0](https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces/tree/13969e686ba033c9222e2696c59b0cf091297ad9)

## 5. Correct Python expressions and the required output format

Qwen4 answered three exercises that required a single Python expression. Each exercise ran twice per period over nine periods on RTX. The primary grader accepted **32 of 54 responses**. A secondary check of the first complete expression line accepted **36 of 54**. The four additional responses correctly calculated the overlap of two intervals and then added text until they hit the 256-token cap. In all 18 rounding trials, the first line was a function definition outside the required grammar. The CSV retains both the primary verdict and the per-response diagnostic. [54 observations](data/python-54.csv)

## 6. What the probes can detect in eight RouteVerify models

The [RouteVerify study](routeverify.md) reports how the probes ranked reasoning steps, with 138 out-of-fold results and the refitting procedure. The [llama.cpp study](llama-cpp/README.md) covers the C++ proposer trials, paired timings and both patches.

From the repository root, `python3 -B analyses/verifier.py` checks the published counts using the standard library. To reproduce the synthetic expert-count calculation, use `python3 -B analyses/code/empreinte.py --check`.

[Field definitions for the archived JSON and CSV files](../studies/data-fields.md#draft-acceptance-and-width)
