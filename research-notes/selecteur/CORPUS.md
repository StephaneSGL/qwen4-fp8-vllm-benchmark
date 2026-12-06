# French-language corpus of automatically graded requests

The corpus contains 24 calibration requests and 36 final evaluation requests. Each split devotes half its requests to code and half to data processing. Python 3.11 or later generates the prompts in memory using the standard library. Two SQL exercises use public measurements. The other prompts and their data were written for this study.

## Tasks in each split

| Task | Calibration | Final evaluation |
|---|---|---|
| Repair an analyst's query | Correct aggregate throughput in tokens/s for the Qwen4 pilot | Correct the count and total duration of responses that ended at the length limit in the BF16 pair |
| Write a SQLite aggregation | Total service interventions by team, with a daily cap in two variants | Compute temperature ranges by site, by day, and by day and site in three variants |
| Write an integer-valued Python expression | Bill each started block, then apply an allowance and a credit | Find the fewest cases to open given a reserve requirement and limited stock |
| Write a glob pattern | Select CSV archives by lot number and class | Select configuration files by series and version |
| Consolidate a register | Calculate the inventory balance for each item | Find each sensor's highest reliable reading and retain sensors with no reliable reading |
| Reconcile events | Reconstruct current ticket states from out-of-order event sequences | Match orders to partial deliveries and give the signed difference for each reference |
| Rank eligible options | Select compatible slots and minimize waiting time | Rank shipping offers by price subject to a capacity limit |

One variant of each register uses compact intervals. The recipient expects one value for each of 82 identifiers. Another variant groups 462 observations under nine identifiers. The longer SQL prompts include a sample of the table with no computed answer. The queries must also work with other tables of the same schema.

Each split has its own scenarios, identifiers and data. The generator seeds its randomness with the split name, scenario, variant and intended use of the data. The shared methods make it possible to compare similar operations across splits. The 60 prompts cover seven task types. Their related variants limit the precision of estimates for these small subgroups. Relative difficulty for Qwen remains unmeasured.

## Token lengths measured on CPU

The archived Qwen4 tokenizer was checked against its recorded hashes. The input count includes the system message, user turn and generation prefix with reasoning disabled. Reference responses are plain text. Compact JSON omits optional whitespace. The table gives lengths for the first attempt on each request.

| Measure (tokens) | Calibration | Final evaluation |
|---|---:|---:|
| Minimum to maximum input length | 127 to 4,885 | 130 to 4,877 |
| Inputs under 512 tokens | 19 | 27 |
| Inputs from 512 to 2,999 tokens | 2 | 5 |
| Inputs of at least 3,000 tokens | 3 | 4 |
| Reference output, compact JSON | 10 to 680 | 12 to 705 |
| Reference output, spaced JSON | 10 to 863 | 12 to 887 |
| Largest retry input plus output cap | 6,342 | 6,437 |

Every reference fits its output cap with room for one end token. Caps range from 32 to 1,536 tokens. The compact stock exercise takes 341 input and 575 output tokens. The stock history over nine identifiers takes 4,885 and 74. The corresponding final-test profiles use 322 and 608, then 4,876 and 72. The largest sensor record takes 4,877 input tokens and 705 compact output tokens.

The selector sees message length in characters and the requested output cap. With thresholds of 3,000 characters and 384 tokens, the calibration counts are 18 below both thresholds, 2 short inputs with a high cap, 2 long inputs with a low cap and 2 above both thresholds. Final evaluation counts are 26, 5, 1 and 4. Thinly represented groups trigger the selector's statistical fallback. Reference output lengths are used only to validate the corpus.

## Automatic grading

- **SQL.** The grader runs a read-only query on in-memory SQLite databases and checks the rows, their order and the column count against a Python calculation. Synthetic aggregation tasks use five databases, including an empty one and one with ties, boundary values and records to exclude. Query repairs use the original data extract, an empty database and a synthetic counterexample. An SQLite authorizer limits reads to the declared table and allows selected numerical and aggregate functions. Size, instruction count and expression depth are bounded. A correct query outside this SQL subset can be rejected.
- **Integer expressions.** An interpreter walks the syntax tree and evaluates only integers, declared variables, listed operations and calls to `min` or `max`. It limits the number of nodes and the size of intermediate values. The grader checks a finite grid, including values near billing thresholds and stock exhaustion.
- **Glob patterns.** A pattern must match all valid names. Character substitutions, insertions and deletions probe false positives. Matching is case-sensitive.
- **Data tasks.** The grader parses one JSON document, requires every key and checks each value's type. It rejects duplicate keys, accepts reordered object keys and checks list order.

Only messages, the output cap and inference settings go to the model server. The solutions and test cases remain on the evaluator. A model or policy with access to the graders or solutions would compromise the independence of the test. The two historical tasks expose a few measurements without revealing the expected rows or counterexamples.

The grade applies to the content delivered. A complete, correct answer may pass with `finish_reason=length`. An unusable fragment fails even after `stop`. Tests truncate each reference at its midpoint and check that the grader rejects it. They also check the 60 expected answers, a distinct plausible wrong answer for each task, formatting and reproducibility.

From this directory, the task checks can be run with:

```bash
python3 -B -m unittest -v test_tasks
```

The checks use the public task contracts to reconstruct the SQL queries, expressions, patterns and JSON answers. The code tasks cover short, bounded programming problems. Repository editing, multi-turn debugging and general Python programming would require separate tasks.

## Source data for the SQL repairs

For each profile, tasks `cal-debit_pilote-01` and `test-arrets_bf16-01` use the first four entries in `profiles[profil].requests` of the corresponding source file. The pilot uses `usage.completion_tokens`. The BF16 pair uses 1 for `finish_reason=length` and 0 for `stop`. Both exercises compute milliseconds as `round(elapsed_s * 1000)`. The faulty query, its specification and the additional test cases were written for this corpus. The source repository and these transformations allow every row to be checked without downloading weights.

| StephaneSGL export at revision `603bf0c9bea6177678c7c403743b8c61df900d01` | JSON file SHA-256 |
|---|---|
| [pilot-initial.json](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/results/pilot-initial.json) | `7e09fd301cef2b9761eca3fe9bb694e00043f70aeee5287c3e78936c7fdd05ad` |
| [dflash2-pair.json](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/results/dflash2-pair.json) | `02dcbfdcd1463489b1f0e96417a837a7ab3be8a9db966d440a1dd811e24a041e` |

StephaneSGL, *Qwen4 FP8 inference benchmark on RTX PRO 6000*, 2026. The original benchmark data are distributed under CC BY 4.0 to the extent of the author's rights. [Repository attribution](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/603bf0c9bea6177678c7c403743b8c61df900d01/LICENSES.md) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)
