# Qwen4 FP8 on one RTX PRO 6000

We ran Qwen4 FP8 on one RTX PRO 6000. With DFlash2, it went from **134.05 to 213.47 output tokens/s**, but the first text appeared about **3 ms later**. In a separate run, native multi-token prediction (MTP) and prefix caching improved both throughput and time to first text. The tests used four long French prompts, one request at a time.

[![Eight requests per profile. MTP with prefix caching gained 34.6% over its NVFP4 baseline. DFlash2 gained 59.3% over its BF16 baseline.](./assets/benchmark.png)](./assets/benchmark.png)

[Dataset on Hugging Face](https://huggingface.co/datasets/StephaneGSL/qwen4-fp8-vllm-benchmark) · [Per-request data](./data/benchmark.jsonl) · [Results by task](./results/README.md) · [Full protocol](./PROTOCOLE.md)

## December 7 warehouse benchmark

On the same RTX PRO 6000 mission, Qwen4 submitted 576 journals and an order plan in 24 min 55 s. DavidAU submitted 436 journals in 65 minutes. The new collectoin includes the individual scores, GPU traces, replay kit and stage measurements. [Research paper and code](https://github.com/StephaneSGL/qwen4-agent-inference-benchmarks) · [Warehouse scores](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores)

## Benchmark results, December 4-6, 2026

| Experiment | What the measurements showed | Data and reproduction |
|---|---|---|
| French inference benchmark, 80 timed requests across three runs | On the paired BF16 run, DFlash2 increased throughput from 134.05 to 213.47 output tokens/s. The median first text arrived 3.33 ms later. In a separate NVFP4 run, native multi-token prediction with prefix caching reached 184.14 vs 136.79 tokens/s. | [Per-request data](./data/benchmark.jsonl) · [Protocol and hardware](./PROTOCOLE.md) |
| French quality panel | All six final configurations scored 3/11 with the original prompt and 5/11 with a format instruction. A CPU replay recovered three correct numerical answers hidden by surrounding prose. | [Scoring code](./quality_evaluation/suite.py) · [JSON replay by profile](./engine-notes/data/json-reader.json) |
| 14 server configurations, 1,536 requests | Each traffic pattern had a different fastest configuration. The best observed throughput was 136.4 tokens/s on the first pass, 147.1 on repeat and 145.0 at a fixed 64 output tokens. | [Matrix and conditions](./studies/serveur.md) · [Per-request data for the three server studies](./studies/data/mesures-rtx.csv) |
| Three serving changes combined, 384 server requests | On 27 of 32 cases with strict output parity, end-to-end throughput changed by +0.16% and decode throughput by -0.11%. Measured peak memory during requests fell by 12 MiB in both comparisons. | [Paired measurements](./engine-notes/data/comparaison-mesuree.json) · [Changes and limits](./engine-notes/README.md) |
| Individual server tests of stages 01, 31 and 34, 768 requests | Stage 01 saved 0.20-0.55 s at model load. The original stage 31 GPU kernel was faster on five of six input distributions. Stage 34 saved 1.00 and 4.03 ms median paired latency at fixed length. | [Two comparisons per stage](./studies/serveur.md) · [Patch files](./studies/patches/README.md) |
| N-gram abstention, 936 server requests | Skipping an unusable draft increased synchronous fixed-length throughput from 116.94 to 132.15 tokens/s. The faster asynchronous variant lost points on natural-length Python answers. | [Server study](./studies/serveur.md) · [54-response format audit](./analyses/README.md) |
| Four tool-use tasks, 28 agent episodes | DFlash2 finished the four tasks in 36.41 s vs 47.05 s for n-gram drafting. The longer pair took 22.98 vs 29.87 s. All 28 reached the correct state, and all 28 final answers required JSON extraction. | [Measurements](./results/agent-episodes.csv) · [Five-mission kit and driver](./agent-bench/README.md) |
| Agent completion from tool receipts | Replaying the 28 episodes with receipt-based completion reduced model calls from 250 to 210 and preserved every validated report. Live GPU time for this client remains unmeasured. | [Client and replay totals](./agent-bench/README.md) |
| Choosing between decoding modes | On each of 11 BF16 validation tasks, DFlash2 finished faster than ordinary decoding under either instruction. Even an oracle with free switching saved 0 s over fixed DFlash2 on that comparison. | [Per-task replay and 60-task evaluation kit](./research-notes/selecteur/README.md) |
| DFlash2 proposal depth and choice of path | Across 1,914 measured drafting rounds, 74.50% accepted at least the first proposal and 14.94% accepted all seven. In two chronological forecasts the last-window baseline beat the two-parameter model (0.231 vs 0.333 token mean absolute error). Greedy, Viterbi and expected-prefix selectors also have an offline test. | [Counts by rank](./analyses/README.md) · [Selection code and test inputs](./research-notes/chemins/README.md) |
| Cache, attention and FP8 details | The QSA selection boundary is 2,052 visible tokens. A separate replay found at least one empty attention partition in 15,668 of 18,902 steps. An estimated 6.58 MiB of logical traffic per step could be avoided. Requantizing one FP8 expert tensor produced 2.70% relative L2 error in its decoded weights. | [Counts, patches, startup and capacity](./engine-notes/README.md) |
| Expert routing ahead of generation | At 14,774 common starting positions in the first router, next-token expert recall reached 45.63% vs 22.28% for frequent experts. At a 16-token horizon it was 22.41% vs 22.33%. A cache simulation reduced on-demand misses by 5.74% while increasing total transfers by 5.25%. | [Seven horizons and cache simulation](./studies/routage.md) · [Expert overlap and cost on FreeToken](./analyses/README.md) |
| Detecting reasoning errors | On 200 ProcessBench pairs, adding routes to text, length and generator identity changed pre-error ranking from 66% to 64.5%. On CHAINED, AUROC changed from 0.725 to 0.722. A separate RouteVerify replay covers eight models and 138 comparisons after an annotated step is visible. | [Qwen4 measurements](./studies/routage.md) · [RouteVerify by model](./analyses/routeverify.md) |
| Granite and llama.cpp | On 96 native Granite generations, adding routes changed held-out AUROC from 0.568 to 0.509. In a separate CPU replay, a short-key llama.cpp patch saved 15.42% in the proposer loop at identical decisions. | [Granite evaluation](./studies/essais-complementaires.md) · [llama.cpp code and timings](./analyses/llama-cpp/README.md) |
| GGUF loading and MTP compatibility | Two llama.cpp b13004 builds each completed eight CPU requests in each of four profiles with synthetic weights. The extra MTP fixture completed eight requests and accepted 0 of 5,118 proposals. The PolyStrata weight-header check found a 40- versus 41-entry geometry difference. These experiments establish interface behavior; inference speed with production weights was not measured. | [Compatibility tests, versions and fixtures](./engine-notes/gguf/README.md) |
| Tencent DSpine draft bridge | The CPU tests exercise text drafted by a Qwen3-8B service and verified through the Qwen4 tokenizer, including UTF-8 boundaries. End-to-end throughput with both sets of weights remains unmeasured. | [Bridge, pinned targets and checks](./speculation_qwen4/PONT_TENCENT.md) |
| Other agent tasks | The grocery mission requires five dinners for two on €15, a stock substitution and a confirmed reservation. The UEFI case has a scored decision and a read-only diagnostic tested under QEMU. These tasks have reference solutions. Qwen4 elapsed time has been measured on the four workshops. | [Grocery mission](./agent-bench/README.md) · [UEFI ticket](./field-tasks/uefi/README.md) · [VM experiment](./research-notes/ovmf/README.md) |
| Editing a model's behavior | Two internal edits that worked individually on Pythia-14M interfered in combination. The original weights restored identical outputs across 314 prefixes. Qwen3.8-27B also has a separate architecture and checkpoint inventory. | [Interventions, controls and rollback](./research-notes/pythia/README.md) |
| Historical Qwen3.8 comparison documented December 5 | On 24 coding problems evaluated in November, the base solved 12 and the V11 Python adapter solved 13, with four gains and three losses. The later 1,464-step adapter has its own two pilots. | [Results and evaluation limits](./results/QWEN38_FINETUNING.md) · [Counts](./results/qwen38-finetuning.json) |

### From matching points on a torus to predicting expert use

Draw two sets of points on a torus and match each point in one set to a different point in the other at minimum total squared distance. A new draw changes the optimal pairs. Repeating the experiment at several sizes lets us study how the total cost varies with the number of points. That suggested a question for Qwen4: how far ahead can a pattern in recent tokens and active experts tell us which experts the first layer will use?

We held out one agent task at a time and compared predictions at the same 14,774 starting positions. One token ahead, the last token and recent routes recovered 45.63% of the eight active experts on average. Always choosing the eight most frequent experts recovered 22.28%. Sixteen tokens ahead, recall was 22.41% and 22.33%. The short-horizon signal suggests testing whether preloading experts saves time. In a cache simulation, preloading up to two experts reduced on-demand misses by 5.74% and increased total transfers by 5.25%. End-to-end latency with this policy remains unmeasured. [Routing measurements and data](./studies/routage.md)

[Two-page report on the server and agent benchmarks](./reports/bilan-2026-12-06.pdf)

### When is a new run worth doing?

The 3,240 server requests in the CSV are the 1,536 matrix requests, 768 individual stage requests and 936 abstention requests counted above. The 384-request A-B-B-A comparison has a separate dataset. For a deployment on the same hardware, check the row that matches the workload first. First-pass latency, repeated-prefix throughput and fixed-length decode select different winners. To test a different driver, concurrency level, model revision or prompt mix, keep the baseline, compare at the same output length and score the resulting answer. The 35 stage rows below identify CPU timings, compiled instruction counts, replayed traces and actual RTX timings separately.

## Results for all 35 inference stages

The checkpoint has 40 layers, including 30 Gated DeltaNet layers and 10 QSA layers. CPU times below cover the named operation. SM120 instruction counts come from compiled GPU code. Logical traffic counts the bytes the operation requests. The individual RTX tests used the same server setup for stages 01, 31 and 34. [Measurement conditions and patch archive](./stages/README.md) · [RTX comparison](./studies/serveur.md)

| Stage | Operation | Measurement | Result |
|---|---|---|---|
| [01](./stages/mesures.md#stage-01) | Load weights | CPU and RTX server | Filtering 62,462 weight names saved a paired median of 391.44 ms on CPU. On RTX, model load fell from 27.466 to 26.913 s and from 27.279 to 27.080 s. |
| [02](./stages/mesures.md#stage-02) | Select CUDA graph | CPU | For one autoregressive token, direct graph selection saved 0.317-0.435 µs per decision across two series. |
| [03](./stages/mesures.md#stage-03) | Validate request | CPU | Building the default lists directly saved a paired median of 8.92 µs per request on 96 HTTP requests. |
| [04](./stages/mesures.md#stage-04) | Render conversation | CPU | Copying the conversation history by field saved 22.90 µs per tool-use turn. All 37,423 prompt token IDs matched across 32 requests. |
| [05](./stages/mesures.md#stage-05) | Tokenize | CPU | Reusing text pieces on the first encoding saved a paired median of 104 µs per request on 32 prompts, mostly from repetitive numeric segments. |
| [06](./stages/mesures.md#stage-06) | Prepare image | CPU | Reading the alpha channel directly reduced composition time by 23.9% for a 1,024 × 768 transparent PNG. Output tensors matched bit for bit. |
| [07](./stages/mesures.md#stage-07) | Schedule | CPU | Using the queue's native length saved 1.78 and 2.00 µs per scheduler call across two single-request decode series. |
| [08](./stages/mesures.md#stage-08) | Find prefix and allocate pages | CPU | With 1,152-token blocks, prefix lookup saved 5.80 µs on the first passage and 6.11 µs on repetition. |
| [09](./stages/mesures.md#stage-09) | Prepare batch tensors | CPU | Reusing three arrays saved 8.66 and 8.79 µs per preparation call for one request without speculation. |
| [10](./stages/mesures.md#stage-10) | Look up embeddings | CPU | Keeping IDs in int32 lowered median runner time from 38.74 to 36.39 µs on the decode case. BF16 embeddings matched. |
| [11](./stages/mesures.md#stage-11) | Form four residual streams | Logical writes and CPU parity | Avoiding the initial four-way embedding copy saved 16 KiB of writes per position. Tested BF16 values matched bit for bit. |
| [12](./stages/mesures.md#stage-12) | Prefetch PLE row | SM120 compilation | Fixing the row width at compile time reduced the FP8 copy kernel from 40 to 36 instructions for a 128-byte row. |
| [13](./stages/mesures.md#stage-13) | Mix and normalize before attention | SM120 compilation and CPU parity | Eight kernel specializations used four to five fewer instructions. All 137,216 BF16 values checked on CPU matched. |
| [14](./stages/mesures.md#stage-14) | GDN convolution | SM120 compilation and CPU parity | With the SD cache layout, reusing convolution history cut global load instructions from 22 to 13 and added two stores. Tested BF16 outputs matched. |
| [15](./stages/mesures.md#stage-15) | Update GDN state | SM120 compilation | Reusing the state address removed 12 non-NOP instructions and two registers per thread in both compiled layouts. |
| [16](./stages/mesures.md#stage-16) | Normalize and gate GDN output | SM120 compilation and CPU parity | For one row, the normalization kernel used 121 instructions versus 146. BF16 parity held through the output projection on CPU. |
| [17](./stages/mesures.md#stage-17) | Project QSA inputs | Graph inspection and CPU | vLLM already performs the main projections in one BF16 matrix multiplication. The proposed Python split produced the same captured operator. |
| [18](./stages/mesures.md#stage-18) | Normalize Q/K, apply RoPE, write K/V | Logical reads and SM120 compilation | Reusing normalized channels saved 4,608 bytes of logical reads per QSA layer for one BF16 token. The compiled kernel required more warp-lane exchanges. |
| [19](./stages/mesures.md#stage-19) | Build compressed QSA index | SM120 compilation and local replay | Specializing bounds for one token with PDL removed 62 static instructions. Outputs and caches matched bit for bit across 54 replay calls. |
| [20](./stages/mesures.md#stage-20) | Select QSA blocks | Logical writes and compilation | At 2,048-2,051 visible tokens, the selector avoided 512 FP32 writes per QSA layer, or 20 KiB across ten layers for one request and one step. |
| [21](./stages/mesures.md#stage-21) | Compute QSA attention | SM120 compilation and local replay | With at most one tile per partition, the BF16 kernel used two exponentials instead of three. Both versions used 78 registers per thread. |
| [22](./stages/mesures.md#stage-22) | Merge QSA partitions | Logical reads and SM120 compilation | At 8,191 tokens, the 33-partition merge read 528 FP32 weights per layer versus 2,112, saving 63,360 bytes across ten layers per step. |
| [23](./stages/mesures.md#stage-23) | Reinject attention output | SM120 compilation and CPU parity | The kernel used 17 fewer instructions. All 4,465,512 BF16 values on 218 synthetic positions matched in CPU replay. |
| [24](./stages/mesures.md#stage-24) | Route to experts | CPU | When the mask already had the right length, avoiding one PyTorch view per call saved a paired median of 1.63 µs in the first series. |
| [25](./stages/mesures.md#stage-25) | Execute FP8 experts | Operation counts and SM120 compilation | With Triton experts and one token, the change avoided 40 int32 scalar fills across 40 layers and removed counter reads from both projection kernels. |
| [26](./stages/mesures.md#stage-26) | Write MTP residual | Logical traffic and local replay | Writing directly to the persistent MTP buffer saved one copy per eligible call and 32 KiB per position. Replay outputs matched bit for bit. |
| [27](./stages/mesures.md#stage-27) | Select vocabulary-head rows | CPU parity | For one request on one device, the change avoided copying the selected rows. Across 48 CPU cases, a synthetic-weight check matched 1,489,920 BF16 logits. |
| [28](./stages/mesures.md#stage-28) | Compute vocabulary logits | CPU | Removing a view saved 3.00 µs with logits already computed. When the benchmark included the dense projection, each version won four of eight pairs. |
| [29](./stages/mesures.md#stage-29) | Apply sampling constraints | CPU | For one request without an active constraint, an early return added to the top-k/top-p change saved 5.94 and 4.38 µs per call in two processes. |
| [30](./stages/mesures.md#stage-30) | Choose the next ID | CPU | Direct parameter access saved 9.10 µs per logprob-dimension lookup for a request without logprobs. Sampler outputs matched across 120 calls per version. |
| [31](./stages/mesures.md#stage-31) | Draft and verify tokens | Trace replay, CUDA and RTX server | The change made 74.97% fewer active comparisons on 7,941 draft rounds with matching draft IDs. The stock CUDA kernel was faster on five of six distributions. Fixed-length server throughput changed by +0.41% and +0.84%. |
| [32](./stages/mesures.md#stage-32) | Update the request | CPU and SM120 compilation | On the final single-request replay, returning IDs directly saved 0.495 µs per call for autoregression and 0.252 µs with three n-gram proposals. |
| [33](./stages/mesures.md#stage-33) | Detokenize incrementally | CPU | All 139,150 fragments matched. Paired groups of eight requests used 8.6-9.5% less CPU time. Whole-panel replays showed an 8.7% gain and a 1.2% regression. |
| [34](./stages/mesures.md#stage-34) | Parse text, reasoning and tools | CPU and RTX server | All 1,536 responses emitted matching deltas on the same frames. The paired CPU saving was 2.048 s per panel. Fixed-length RTX throughput changed by +0.34% and +0.72%. |
| [35](./stages/mesures.md#stage-35) | Serialize, stream and release | CPU, ASGI path | With the logging change already in place, the serialization and object-construction changes together saved 30.35 ms per 96 responses, or 6.62%. |

## French tool-use benchmark

Four workshop tasks require an agent to adjust simulated equipment, obtain acceptance records and return a JSON report. With DFlash2 the four tasks took **36.41 s** in total, compared with **47.05 s** for n-gram drafting. The two longer tasks accounted for 22.98 s and 29.87 s respectively. The n-gram times use the mean of two runs per task. DFlash2 ran once per task, on a second RTX PRO 6000 Blackwell with a different driver. All times start after warmup.

All 28 episodes across four configurations reached the correct equipment state. All 28 reports passed after extracting the JSON object, and all 28 failed a strict JSON parse of the full answer. In an offline replay, finishing the report from the tool receipts reduced model calls from 250 to 210 and preserved all 28 reports. [Episode data](./results/agent-episodes.csv) · [Results by configuration](./results/agent-summary.json)

The [five-mission Python kit](./agent-bench/README.md) includes the four workshops and a grocery task for two people on a €15 budget. A separate [UEFI maintenance task](./field-tasks/uefi/README.md) includes hardware evidence, manufacturer references and a scored answer key. Qwen4 timings cover the workshops.

[Server measurements](./studies/serveur.md) · [Expert routing and math errors](./studies/routage.md) · [llama.cpp replay and Granite results](./studies/essais-complementaires.md) · [Benchmark report (PDF)](./reports/bilan-2026-12-06.pdf)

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
