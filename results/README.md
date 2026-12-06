# Qwen4 benchmark results

The December 5 inference measurements come from three consecutive Hugging Face Jobs on one RTX PRO 6000 Blackwell. The JSON files contain request times, task scores and hashes of the original logs. The export leaves out the prompts, responses, raw logs and account details. The [main README](../README.md) identifies the abliterated FP8 checkpoint and the vLLM image.

## Tool-use episodes and routing studies

Across four workshop tasks, elapsed time totaled 47.05 s with n-gram drafting and 36.41 s with DFlash2. The two longer tasks took 29.87 s and 22.98 s respectively. All configurations reached the expected tool state in all 28 episodes. Every final response required JSON extraction. [Episode data](./agent-episodes.csv) · [Aggregate results](./agent-summary.json) · [Tasks, hardware and scoring](../agent-bench/README.md)

The server study compares the loader, n-gram proposer and streaming parser. The router study measures expert overlap at seven prediction horizons and reports paired error-detection scores on 200 math problems. [Server study](../studies/serveur.md) · [Router study](../studies/routage.md)

## Long prompts, MTP and prefix caching

Each setup ran four questions twice, one at a time. The prompts ranged from 4,945 to 4,952 tokens. Throughput is total output tokens divided by total request time, including prompt processing. Time to first text starts when the request is sent and ends when the first text becomes visible.

| Setup with NVFP4 KV cache | Output tokens/s | Median time to first text | Mean time to first text |
|---|---:|---:|---:|
| Baseline | 136.79 | 166.56 ms | 166.53 ms |
| MTP | 178.16 | 167.22 ms | 166.73 ms |
| Prefix caching | 136.33 | 110.16 ms | 255.05 ms |
| MTP and prefix caching | 184.14 | 112.46 ms | 121.79 ms |

On these prompts, MTP and prefix caching together raised throughput by 34.6% and cut median time to first text by 32.5% relative to the baseline. Prefix caching alone reused 29,568 of the 39,592 tokens checked. One request took 1.21 s to show text, which raised the mean. Six of eight responses reached the 256-token limit in each setup. [Long-prefix measurements](./long-prefix.json)

All four setups scored 5/7 on the tuning set with either instruction. On the 11 separate validation tasks, the original prompt scored 3/11 and the extra instruction to follow the requested format scored 5/11. This small text suite covers only a few of the model's capabilities.

## DFlash2 and its BF16 baseline

Both setups used the same target FP8 weights, prompts, BF16 KV cache and requested block size of 1,152 tokens. Use the baseline below to judge the DFlash2 speedup. The MTP runs above used a different KV cache.

| Setup | Output tokens/s | Median time to first text | Draft tokens accepted |
|---|---:|---:|---:|
| BF16 baseline | 134.05 | 192.55 ms | No drafting |
| DFlash2 BF16 | 213.47 | 195.87 ms | 1,298 / 4,011 (32.36%) |

Across eight requests, throughput rose by 59.25%. The median wait for the first text grew by 3.33 ms. The responses in each pair differed in wording. Four of eight responses hit the 256-token cap in each setup. Both scored 4/7 on tuning, 3/11 on validation with the original prompt and 5/11 on validation with the format instruction. Matching scores here leave room for differences on other tasks. [BF16 measurements](./dflash2-pair.json)

The initial pilot's prompts were too short to fill a cache block. The long-prefix run finished five setups before a logging bug stopped the DFlash2 head download. A third run completed the corrected BF16 pair. [Initial pilot](./pilot-initial.json) · [Long-prefix run](./long-prefix.json) · [BF16 pair](./dflash2-pair.json)

## Additional benchmarks from December 4-6

[Benchmarks and 35 inference stages](../README.md) · [Per-stage measurements](../stages/mesures.md) · [Engine experiments](../engine-notes/README.md) · [Drafting and expert-routing comparisons](../analyses/README.md) · [Model editing, agent tasks and offline experiments](../research-notes/README.md)

## Qwen3.8 historical evaluation

The coding panel was run in November and documented on December 5. The base passed 12 of 24 tasks and the V11 adapter passed 13. [Paired changes and later pilot evaluations](./QWEN38_FINETUNING.md) · [Aggregate counts](./qwen38-finetuning.json)
