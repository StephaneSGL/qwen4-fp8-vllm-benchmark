# Qwen4 FP8 on one RTX PRO 6000

We ran Qwen4 FP8 on one RTX PRO 6000. With DFlash2, it went from **134.05 to 213.47 output tokens/s**, but the first text appeared about **3 ms later**. In a separate run, native multi-token prediction (MTP) and prefix caching improved both throughput and time to first text. The tests used four long French prompts, one request at a time.

![Eight requests per profile. MTP with prefix caching gained 34.6% over its NVFP4 baseline. DFlash2 gained 59.3% over its BF16 baseline.](./assets/benchmark.png)

[Dataset on Hugging Face](https://huggingface.co/datasets/StephaneGSL/qwen4-fp8-vllm-benchmark) · [Per-request data](./data/benchmark.jsonl) · [Results by task](./results/README.md) · [Full protocol](./PROTOCOLE.md)

## French tool-use benchmark

Four workshop tasks require an agent to adjust simulated equipment, obtain acceptance records and return a JSON report. With DFlash2 the four tasks took **36.41 s** in total, compared with **47.05 s** for n-gram drafting. The two longer tasks accounted for 22.98 s and 29.87 s respectively. The n-gram times use the mean of two runs per task. DFlash2 ran once per task, on a second RTX PRO 6000 Blackwell with a different driver. All times start after warmup.

All 28 episodes across four configurations reached the correct equipment state. All 28 reports passed after extracting the JSON object, and all 28 failed a strict JSON parse of the full answer. In an offline replay, finishing the report from the tool receipts reduced model calls from 250 to 210 and preserved all 28 reports. [Episode data](./results/agent-episodes.csv) · [Results by configuration](./results/agent-summary.json)

The [five-mission Python kit](./agent-bench/README.md) includes the four workshops and a grocery task for two people on a €15 budget. A separate [UEFI maintenance task](./field-tasks/uefi/README.md) includes hardware evidence, manufacturer references and a scored answer key. Qwen4 timings cover the workshops.

[Server measurements](./studies/serveur.md) · [Expert routing and math errors](./studies/routage.md) · [llama.cpp replay and Granite results](./studies/essais-complementaires.md) · [French benchmark report (PDF)](./reports/bilan-2026-12-06.pdf)

## MTP and prefix caching

All four runs used the same FP8 weights and an NVFP4 KV cache. The four prompts shared their first 4,908 tokens. Each ran twice, after two warmup requests.

| Setup | Output tokens/s | Median time to first text |
|---|---:|---:|
| Baseline | 136.79 | 166.56 ms |
| MTP, three draft tokens | 178.16 | 167.22 ms |
| Prefix caching | 136.33 | 110.16 ms |
| MTP and prefix caching | 184.14 | 112.46 ms |

Prefix caching alone gave the shortest median wait. One request took 1.21 s to show text, which brought the mean up to 255.05 ms. Throughput in both tables is total output tokens divided by total request time, including prompt processing. [NVFP4 run data](./results/long-prefix.json)

## DFlash2 with a BF16 KV cache

Both runs used 1,152-token attention blocks and had prefix caching turned off. The RadixArk head drafted seven tokens per step. Qwen4 accepted 1,298 of 4,011 draft tokens (32.36%).

| Setup | Output tokens/s | Median time to first text |
|---|---:|---:|
| Baseline | 134.05 | 192.55 ms |
| DFlash2 | 213.47 | 195.87 ms |

DFlash2 gained 59.25% over its BF16 baseline. All eight responses differed in wording from their paired baseline responses. Four of eight hit the 256-token limit in each run. The two tables use different KV caches, so each speedup belongs with the baseline in its own table. [BF16 run data](./results/dflash2-pair.json)

## What passed

On the 11 held-out tasks, all six setups passed **3/11** with the original prompt and **5/11** with an extra instruction to follow the requested format. With NVFP4, the two extra passes were a SQL query and a tool-use task. With BF16, they were the SQL query and a Python task. On the separate seven-task tuning set, the NVFP4 setups scored 5/7 and the BF16 pair scored 4/7 with either instruction. These are small French text, code and tool-use tests. They say little about overall model quality, and they don't measure the effect of abliteration. [Tasks and scoring code](./quality_evaluation/suite.py)

## Reproduce the runs

The runs took place on December 5, 2026 on a single NVIDIA RTX PRO 6000 Blackwell Server Edition with vLLM `0.1.dev26393+gf247de72b`. The target was miaomiao1233's Qwen4-35B-A3B checkpoint, described by its author as abliterated. The source repo has GGUF in its name, but the worker loaded its **33 FP8 safetensors shards** at revision `47573dd0a42e3e771d6e204a77ec04cb1ccdbb63`. This repo holds the benchmark code and results. Model weights stay upstream. [Target checkpoint](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63) · [File hashes](./model_metadata.json)

With Python 3.12, these commands verify the files and rebuild the original launch commands offline. The protocol includes the Docker commands for running the tests on a GPU. [Full protocol](./PROTOCOLE.md)

```bash
sha256sum -c SHA256SUMS
python3 -B reproduce.py
python3 -B reproduce_dflash_pair.py
```

The first pilot used prompts too short to fill a cache block. The long-prefix run finished five setups before a logging bug stopped the DFlash2 head download. Both setups completed in the corrected BF16 run. There's also a separate Tencent DSpine bridge with CPU tests. Its throughput on the actual Qwen4 and Tencent weights hasn't been measured. [Tencent bridge notes](./speculation_qwen4/PONT_TENCENT.md)

## Credits and licenses

Qwen built the model and miaomiao1233 published the FP8 variant used here. vLLM served it, RadixArk provided the DFlash2 head, and tonyd2wild wrote the integration patch. The target checkpoint and the vLLM patch each declare Apache-2.0. The pinned RadixArk head card lists no license. The original code is under [Apache 2.0](./LICENSE); the original documentation, figures and benchmark data are under [CC BY 4.0](./LICENSE-DATA), with attribution to StephaneSGL. See [LICENSES.md](./LICENSES.md) for scope and [CITATION.cff](./CITATION.cff) for the suggested citation. To cite a result, give the setup, its baseline, the target revision and the command hash from the protocol. [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Target license](./licenses/Qwen4-model-LICENSE.txt) · [Patch attribution](./speculation_qwen4/qwen4_dflash2_taps.diff) · [Patch license](./speculation_qwen4/LICENSE-APACHE-2.0.txt) · [Pinned RadixArk card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/README.md)
