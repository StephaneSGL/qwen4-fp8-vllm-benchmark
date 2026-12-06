# Measurements and verification by stage

Each table reports data from the individual stage experiment. The original and candidate columns refer to the implementation of the operation named in that stage. Backend throughput comes from the RTX comparison matrix. The server study also reports the individual RTX runs for stages 01, 31 and 34. [Server study](../studies/serveur.md)

<a name="etape-01"></a>

## Stage 01

**Load the weights.** Filtering the names of 62,462 text-model weights saved a paired median of 391.44 ms of CPU time at startup. Memory mapping outperformed reading the entire file in all 24 local comparisons.

The weights were already on the RTX server's disk. Total model load time fell from 27.466 to 26.913 s in the first pair and from 27.279 to 27.080 s in the second. Throughput at 64 output tokens changed by -0.36% and +0.12%, respectively.

**RTX load timings**

| Timed operation | Duration | Interpretation |
|---|---:|---|
| `GPUModelRunner.load_model` | 47.274 s | Entire load. The log reports 36.51 GiB of memory consumption in this region. |
| Model creation | 20.321 s | Included in the 47.274 s total. |
| `model.load_weights` | 11.82 s | Iterating over weights, resolving names and loading values into parameters. Deferred file reads can occur during the copy. |
| Remainder, calculated by subtraction | ~15.13 s | Includes post-processing, backend preparation and memory management. GPU time for conversion alone remains unknown. |

**First read and reload from the local SSD**

| Median of six runs per cell | First read | Warm OS cache |
|---|---:|---:|
| Raw sequential read, 8 MiB buffer | 206.19 ms | 66.83 ms |
| Original vLLM, `mmap` and CPU copy | **229.69 ms** | **104.03 ms** |
| vLLM `eager` and CPU copy | 862.16 ms | 696.11 ms |

**Expert conversion during loading**

| Requantizing one expert matrix on CPU | Original | Patched | Pairs faster with patch |
|---|---:|---:|---:|
| `w13`, 1,024 × 2,048 | 72.46 ms | 52.07 ms | 34/40 |
| `w2`, 2,048 × 512 | 13.78 ms | 13.43 ms | 26/40 |

**Expert conversion during loading**

| Cache state before opening the file | Variant | Read and placement | Conversion | Total |
|---|---|---:|---:|---:|
| Cold | Original | 141.44 ms | 929.22 ms | 1,114.44 ms |
| Cold | Patched | 135.64 ms | 822.47 ms | 965.48 ms |
| Warm | Original | 63.41 ms | 910.40 ms | 973.81 ms |
| Warm | Patched | 53.00 ms | 789.38 ms | 856.12 ms |

**Second full pass**

| Metric | First pass | Independent replay |
|---|---:|---:|
| `mmap` and copy, first read / warm cache | 229.69 / 104.03 ms | 248.43 / 86.47 ms |
| `eager` and copy, first read / warm cache | 862.16 / 696.11 ms | 1,460.21 / 1,290.55 ms |
| Paired CPU time saved by remapping, 62,462 keys | +391.44 ms (20/20) | +317.30 ms (20/20) |
| Elapsed time saved on reading and conversion, warm cache | +125.73 ms (8/8) | +196.57 ms (6/8) |
| Elapsed time saved on reading and conversion, cold cache | +14.24 ms (5/8) | **-268.33 ms (2/8)** |

The [patch archive](correctifs.zip) contains `etape-01/conversion.patch`, `etape-01/remap-qsa.patch`.

<a name="etape-02"></a>

## Stage 02

**Initialize kernels and memory pools.** For a single-token request, the graph-selection shortcut saved 0.317 to 0.435 µs of CPU time per decision across the two series.

**Dispatch before graph replay**

| Shape tested, one request | Original → patched, series 2 (µs) | Paired time saved, series 1 / 2 (µs) | Pairs favoring the patch, series 1 / 2 |
|---|---:|---:|---:|
| AR, 1 token, `FULL` | 1.035 → 0.707 | 0.435 / 0.317 | 24/24 and 24/24 |
| N-gram, verifying 4 tokens, `FULL` | 1.104 → 0.777 | 0.454 / 0.331 | 24/24 and 24/24 |
| DFlash2, verifying 8 tokens, `FULL` | 1.328 → 0.911 | 0.463 / 0.427 | 24/24 and 24/24 |
| Mixed batch of 2 tokens, `PIECEWISE` | 0.725 → 0.670 | 0.040 / 0.051 | 17/24 and 24/24 |
| 2,000-token prefill, eager | 2.314 → 2.345 | 0.071 / 0.018 | 15/24 and 14/24 |
| Variable-length decode, `FULL` (control) | 0.835 → 0.830 | -0.018 / 0.041 | 11/24 and 20/24 |

**Graph capture shapes and trace coverage**

| Single-request profile | Mixed `PIECEWISE` sizes (tokens) | Target model's `FULL` graph | Proposer's `FULL` graph |
|---|---|---|---|
| Archived AR run | 1, 2 | 1 request × 1 token | No proposer |
| GPU n-gram, 3 draft tokens | 1, 2, 4, 8 | 1 request × 4 tokens | The proposer's capture method returns immediately |
| Archived DFlash2 run, 7 draft tokens | 1, 2, 4, 8, 16 | 1 request × 8 tokens | 1 request × 8 tokens in a separate graph |

The [patch archive](correctifs.zip) contains `etape-02/dispatch.patch`, `etape-02/qsa.patch`.

<a name="etape-03"></a>

## Stage 03

**Validate the incoming request.** Across 96 archived requests, constructing the two default lists directly saved a paired median of 8.92 µs of CPU time per request.

**Files compared**

| SHA-256 | Digest |
|---|---|
| `vllm-layer.tar.gz` layer | `bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825` |
| Original `vllm/entrypoints/openai/chat_completion/protocol.py` | `3a4fddca7c3c741d7f39dd95e99ba06948eaafcbd19a6362f6eb8eb0e1dd77a3` |
| Same file after applying the patch | `bb83fb53fb1b135c88f9ece20f95691fae9aaf439d0b043e7cf96fbc3fa0e25e` |

**Measurements**

| Request body submitted for validation | Requests per pass | Original, CPU µs | Candidate, CPU µs | Paired time saved, µs | Pairs favoring the candidate |
|---|---:|---:|---:|---:|---:|
| Without a tool declaration | 54 | 71.76 | 64.49 | 6.34 | 33/40 |
| With a tool declaration | 42 | 187.61 | 172.09 | 12.40 | 31/40 |
| Full panel | 96 | 131.45 | 122.56 | 8.92 | 31/40 |
| Panel with both stop settings supplied explicitly | 96 | 120.80 | 120.89 | 0.83 | 25/40 |
| Baseline compared against itself | 96 | 126.26 | 128.96 | -0.42 | 19/40 |

The [patch archive](correctifs.zip) contains `etape-03/defauts-arret.patch`.

<a name="etape-04"></a>

## Stage 04

**Render the conversation.** Copying conversation history by field saved 22.90 µs of CPU time per request over 14 tool-use turns. All 37,423 prompt token IDs matched across the 32 requests.

**Rendering only, Python 3.14.9**

| Matrix workload | Requests | Original, µs | Patched, µs | Paired time saved, µs | Paired ratio | Pairs favoring the candidate |
|---|---:|---:|---:|---:|---:|---:|
| Four tool-use conversations | 14 | 135.26 | 111.49 | 22.90 | 1.205× | 39/40 |
| Short prompts without tools | 12 | 31.53 | 25.09 | 6.82 | 1.267× | 40/40 |
| Long prompts without tools | 6 | 32.65 | 26.57 | 6.28 | 1.238× | 37/40 |

**From rendering to tokenization**

| CPU operation | Original, µs/request | Patched, µs/request | Paired time saved, µs | Pairs favoring the candidate |
|---|---:|---:|---:|---:|
| Segment construction only | 361.11 | 211.63 | 149.61 | 40/40 |
| BPE and ID assembly on previously rendered segments | 3,499.50 | 3,428.13 | 31.76 | 25/40 |
| `render_messages`, native BPE | 3,825.37 | 3,709.20 | 94.43 | 28/40 |
| `render_messages`, previous BPE cache on both sides | 862.80 | 742.35 | 123.90 | 31/32 |

The [patch archive](correctifs.zip) contains `etape-04/rendu.patch`.

<a name="etape-05"></a>

## Stage 05

**Tokenize the prompt.** Reusing text segments during the first encoding saved a paired median of 104 µs per request across 32 requests. Long, repetitive numeric segments accounted for most of the savings.

**Entry-point measurements**

| Workload | Native (µs) | Previous cache (µs) | Candidate (µs) | Paired ratio | Passes favoring the candidate |
|---|---:|---:|---:|---:|---:|
| Full matrix, 32 requests | 4,450 | 1,033 | 849 | 1.17× | 39/48 |
| Tool-use histories, 14 turns | 5,502 | 1,002 | 1,019 | 1.03× | 27/48 |
| Short requests, 12 requests | 1,617 | 474 | 470 | 0.97× | 21/48 |
| Shared prefix, 4 requests | 3,350 | 980 | 543 | 1.84× | 45/48 |
| C-1, empty cache | 6,808 | 6,524 | 1,726 | 2.10× | 48/48 |
| C-1, segment already cached | 4,239 | 224 | 197 | 1.15× | 38/48 |
| T-contexte, short table | 1,902 | 1,709 | 1,673 | 1.02× | 27/48 |
| V-contexte, long table | 6,061 | 6,093 | 3,705 | 1.41× | 44/48 |
| Synthetic repetitive Unicode text | 4,278 | 4,773 | 3,989 | 1.35× | 34/48 |
| Synthetic sequences of previously unseen digits | 6,310 | 6,984 | 6,098 | 0.96× | 20/48 |
| Repetitive prefix, unseen ending | 2,817 | 2,897 | 3,220 | 0.93× | 11/48 |
| Repetitive ends, unseen middle | 9,175 | 9,275 | 10,222 | 0.74× | 7/48 |
| Synthetic text without digits | 1,457 | 2,262 | 1,213 | 1.00× | 22/48 |

The [patch archive](correctifs.zip) contains `etape-05/etape-05.patch`.

<a name="etape-06"></a>

## Stage 06

**Prepare media inputs.** Reading the alpha channel directly reduced CPU compositing time by 23.9% for a transparent 1,024 × 768 PNG. The output tensors matched.

**CPU measurements**

| PNG input | Visual tokens | RGBA compositing | vLLM `load_bytes` decode | From in-memory PNG to Hugging Face tensors | Time saved on this path | Pairs faster with patch |
|---|---:|---:|---:|---:|---:|---:|
| RGBA 256 × 256 | 64 | +16.6% | +5.2% | +7.5% [-5.1% to +18.9%] | 0.63 ms | 62/96 |
| RGBA 713 × 471 | 330 | +19.6% | +7.2% | +0.8% [-11.2% to +18.2%] | 0.30 ms | 52/96 |
| RGBA 1,024 × 768 | 768 | +23.9% | +5.4% | +6.3% [-10.9% to +22.7%] | 4.25 ms | 57/96 |
| RGB 713 × 471, control | 330 | No call | -0.6% | -0.8% [-10.4% to +8.7%] | -0.18 ms | 45/96 |

The [patch archive](correctifs.zip) contains `etape-06/masque-rgba.patch`.

<a name="etape-07"></a>

## Stage 07

**Admit and schedule the request.** For a single request in decode, reading the queue length directly saved 1.78 and 2.00 µs of CPU time per scheduler call in the two series.

**Entry-point measurements**

| Workload | Original / patched (µs), run 1 | Reduction, run 1 | Original / patched (µs), run 2 | Reduction, run 2 |
|---|---:|---:|---:|---:|
| Admit 1 request | 49.8 / 47.6 | 3.6% [2.4 to 6.3] | 49.3 / 46.2 | 6.5% [1.4 to 11.3] |
| Admit 8 requests | 195.0 / 183.7 | 6.0% [2.7 to 8.2] | 220.2 / 197.8 | 7.6% [5.2 to 10.9] |
| Decode 1 request | 29.1 / 27.7 | 6.2% [5.0 to 7.5] | 29.4 / 27.3 | 6.9% [5.8 to 7.9] |
| Decode 8 requests | 72.8 / 70.7 | 3.1% [0.4 to 7.2] | 87.5 / 85.3 | 4.5% [1.8 to 5.9] |
| Decode 32 requests | 259.2 / 244.3 | 0.4% [-2.4 to 4.9] | 284.7 / 286.5 | 0.5% [-1.6 to 1.8] |
| Decode 1 request, 1 waiting | 24.8 / 23.2 | 5.7% [2.2 to 10.5] | 25.4 / 23.9 | 5.6% [5.1 to 6.2] |
| Decode 8 requests, 1 waiting | 92.0 / 86.9 | 4.2% [0.6 to 6.9] | 86.0 / 85.4 | 1.2% [-1.3 to 4.0] |
| Priority scheduling, decode 1 request (control) | 30.4 / 29.4 | 0.4% [-2.4 to 7.6] | 24.4 / 24.5 | -0.4% [-1.2 to 0.6] |

**Equivalence and capacity limits**

| Scenario | Behavior shared by both versions |
|---|---|
| 32 archived requests, run individually | The replay used all 32 input/output length pairs from the first baseline pass, ranging from 99 to 7,305 input tokens and 6 to 256 output tokens. |
| Same lengths with concurrent requests | With a budget of 1,152 tokens per step, two slots took 1,928 steps and eight slots took 602, including the final drain step. Both scheduled 41,140 tokens. The GPU time for a B8 step can differ from that for a B2 step. |
| 4- or 8-slot limit | At one request below the limit, at the limit and one above it, both variants admitted the same IDs. When nine requests arrived for eight slots, the first eight were admitted and the ninth waited. |
| 1,152-token budget | With inputs of 1,151 and 32 tokens, the first step reserved one token for the second request. With a first input of 1,152 or 1,153 tokens, the first request consumed the entire budget. Synchronous and asynchronous modes matched their respective baselines. |
| KV cache with two 16-token blocks | Two 16-token requests entered together. When another block was needed, the second request was preempted and resumed once a block was freed. A first input of 17 tokens occupied both blocks and delayed admission of the second request. |
| No requests, pause and resume | The empty step and resume preserved the schedules and queue states. |

The [patch archive](correctifs.zip) contains `etape-07/file-fcfs.patch`.

<a name="etape-08"></a>

## Stage 08

**Look up the prefix and reserve blocks.** With 1,152-token blocks, the prefix-lookup shortcut saved 5.80 µs of CPU time on the first pass and 6.11 µs on the repeat.

**Public entry-point measurements**

| Call | Block granularity | Workload | Original (µs) | Modified (µs) | Paired time saved (µs) | Pairs favoring the candidate |
|---|---:|---|---:|---:|---:|---:|
| Lookup | 1,152 | First pass | 8.62 | 2.78 | 5.80 | 10/10 |
| Lookup | 1,152 | Repeat | 9.68 | 3.40 | 6.11 | 10/10 |
| Lookup | 128 | First pass | 13.38 | 12.08 | 1.30 | 10/10 |
| Lookup | 128 | Repeat | 14.85 | 15.22 | 0.18 | 7/10 |
| Allocation | 1,152 | 1-token step | 36.04 | 33.89 | 1.98 | 13/20 |
| Allocation | 1,152 | 3-token step | 37.36 | 33.47 | 4.80 | 17/20 |
| Allocation | 128 | 1-token step | 56.16 | 52.55 | 5.13 | 15/20 |
| Allocation | 128 | 3-token step | 70.93 | 63.28 | 6.72 | 16/20 |

The [patch archive](correctifs.zip) contains `etape-08/alloc.patch`, `etape-08/prefixe.patch`.

<a name="etape-09"></a>

## Stage 09

**Prepare batch tensors.** When decoding a single request without speculation, reusing three arrays saved 8.66 and 8.79 µs of CPU time per preparation call in the two series.

**Measured cost**

| Series, one request | Original | Patched | Paired time saved | Pairs favoring the candidate |
|---|---:|---:|---:|---:|
| Initial measurement | 9.753 | 0.406 | 9.338 | 32/32 |
| Archive replay 1 | 9.002 | 0.353 | 8.662 | 32/32 |
| Archive replay 2 | 9.167 | 0.337 | 8.790 | 32/32 |

The [patch archive](correctifs.zip) contains `etape-09/lot-unitaire.patch`.

<a name="etape-10"></a>

## Stage 10

**Look up embeddings.** Keeping IDs in int32 produced the same BF16 embeddings and reduced median CPU time per runner call from 38.74 to 36.39 µs.

**Embedding lookup and patch scope**

| Source in the original layer | Text path |
|---|---|
| `vllm/v1/worker/gpu/input_batch.py:29`, `gpu/model_runner.py:1683,2094-2125`, `gpu/model_states/default.py:160-174` | The runner takes a view of the int32 IDs and passes the active positions to the embedding lookup before replaying the model graph. |
| `vllm/models/qwen4_exp/nvidia/model.py:1174-1187,897-898,608-609,528-530` | The multimodal wrapper forwards IDs to the language model. Its main embedding is a `VocabParallelEmbedding` instance. |
| `vllm/model_executor/layers/vocab_parallel_embedding.py:527-530,90-91` | With TP=1, the original calls `input_.long()`, then `F.embedding(input_, layer.weight)`. The patch passes int32 directly to the same native method. |
| `vllm/v1/worker/gpu/mm/encoder_runner.py:320-325` and the Qwen model's `model.py:636-642` | The runner copies the rows into a buffer at a fixed address. The model takes this tensor directly. PLE n-grams still need the IDs. The text path performs one main lookup per position. |

**Repetition in the recorded requests**

| Prefill, 32 requests | N | Sum of U | Repetitions |
|---|---:|---:|---:|
| Full prompts, without subtracting any prefix | 37,423 | 4,351 | 33,072 |
| Profile 00s, first pass, excluding prefixes served from cache | 23,599 | 4,267 | 19,332 |
| Same profile, repeated pass, excluding prefixes served from cache | 10,927 | 4,114 | 6,813 |

**Timings and the cost of deduplication**

| Input | N / U | Original | Direct int32 | Deduplication | Rounds favoring int32 / 18 |
|---|---:|---:|---:|---:|---:|
| Ordinary decoding | 1 / 1 | 38.74 | 36.39 | 93.22 | 14 |
| Example verification with 4 IDs | 4 / 4 | 38.57 | 35.08 | 91.27 | 12 |
| T-raison/1 | 99 / 74 | 124.18 | 130.69 | 243.97 | 7 |
| T-agent/1 | 371 / 163 | 302.16 | 279.40 | 476.32 | 13 |
| C-2 after 4,608 cached positions | 343 / 52 | 247.11 | 235.55 | 327.45 | 12 |
| Full C-1 | 4,948 / 87 | 4,638.83 | 4,724.15 | 5,013.66 | 8 |
| Full V-contexte/1 | 7,305 / 101 | 12,396.61 | 11,515.38 | 9,164.82 | 10 |

The [patch archive](correctifs.zip) contains `etape-10/embedding-int32.patch`.

<a name="etape-11"></a>

## Stage 11

**Form four residual streams.** Avoiding the initial four-way copy of each embedding saved 16 KiB of logical writes per position. The BF16 outputs matched bit for bit on the test panel.

**Conditions and cost**

| Positions per call | Original `cat` output size | `cat` output on the compact path |
|---:|---:|---:|
| 1 | 16 KiB | 0 |
| 7 | 112 KiB | 0 |
| 128 | 2 MiB | 0 |
| 2,048 | 32 MiB | 0 |

**Verification**

| Check | Result |
|---|---|
| Two kernels under the Triton CPU interpreter | T = 0, 1, 2, 7, 16 and 128. Across 154 positions, all 3,784,704 BF16 values from the compact path matched the original bit for bit. The dense fallback also matched. |
| Addressing and aliasing | Cases covered distinct or shared weights, row strides greater than H, nonzero offsets, a zero row, signed zeros and different injection values. All three outputs were contiguous. For nonempty batches they had distinct storage from each other and from the input. Input values were preserved. |
| Fallback with four already distinct streams | Five rows, strides (8201, 1), three outputs. All 122,880 BF16 values matched the original. |
| Model entry point | The test ran the bodies of `Qwen4ExpModel.forward`, `Qwen4ExpDecoderLayer.forward` and the HC methods from both source trees on two synthetic layers. Five scenarios covered decode by ID, prefill with an offset embedding, inner stride 2, DeepStack and first-layer PLE. All 399,480 values at the attention boundaries, layer outputs and final mixing output matched bit for bit. Eleven configurations checked the static dispatch condition. |
| Offline compilation | 24 compilations to SM120 cubin covered both kernels, original, dense and compact versions, PDL on and off, and shared and distinct normalization weights. The check inspected the target and BF16 conversion in PTX. |

The [patch archive](correctifs.zip) contains `etape-11/entree-compacte.patch`.

<a name="etape-12"></a>

## Stage 12

**Add PLE at the second layer.** For a 128-byte FP8 PLE row, fixing the row width at compile time reduced the SM120 copy kernel from 40 to 36 instructions.

**SM120 machine code**

| Variant with 16-byte-aligned addresses | SASS instructions through EXIT | Registers/thread | Read and write width per lane |
|---|---:|---:|---|
| Original, 4 warps | 40 | 10 | 8 bits |
| Constant width, 4 warps, published candidate | 36 | 10 | 8 bits |
| Original, 1-warp launch | 41 | 10 | 32 bits |
| Constant width, 1 warp | 37 | 10 | 32 bits |

**Locality in the recorded trace**

| Phase | Positions | Logical row reads | Minimum repeated reads |
|---|---:|---:|---:|
| First natural-length output | 3,653 | 58,448 | 12,248 (20.96%) |
| Repeated natural-length output | 3,686 | 58,976 | 12,496 (21.19%) |
| Output fixed at 64 tokens | 1,952 | 31,232 | 7,272 (23.28%) |

The [patch archive](correctifs.zip) contains `etape-12/largeur-ligne-ple.patch`.

<a name="etape-13"></a>

## Stage 13

**Prepare the attention sublayer.** The mixing kernel used four to five fewer instructions across eight SM120 specializations. All 137,216 BF16 values checked on CPU matched.

**Rounding checks**

| Tensor | BF16 values compared | Mismatches between original and candidate |
|---|---:|---:|
| Residual retained for the rest of the layer | 548,864 | 0 |
| Normalization output | 548,864 | 0 |
| Low-rank output after SiLU | 17,152 | 0 |
| Input to GDN or QSA | 137,216 | 0 |
| Next injection logits | 268 | 0 |

**Code compiled for RTX PRO 6000**

| Shared expert | PDL | Original instructions | Patched instructions |
|---|---|---:|---:|
| No | Off | 359 | 355 |
| No | On | 361 | 357 |
| Yes | Off | 432 | 427 |
| Yes | On | 434 | 429 |

The [patch archive](correctifs.zip) contains `etape-13/injection-scalaire.patch`.

<a name="etape-14"></a>

## Stage 14

**Project and convolve in GDN.** With the SD cache layout, reusing convolution history reduced SM120 global load instructions from 22 to 13 and added two stores. BF16 outputs matched in the cases tested.

**Output and cache checks**

| Local test | Result |
|---|---|
| Layer entry, 9-token prefill followed by 4 one-token steps | The test exercised the archived `forward_cuda`, `_forward_core` and `_forward_core_decode_non_spec` methods. Two BF16 linear projections on CPU, using synthetic weights with known outputs, verified **160,576 QKVZ/BA components per version**. All **106,496 convolution outputs** matched bit for bit. The Z gates were unchanged, and the cache was checked after every call. |
| Five sequences of lengths 1, 2, 1, 2 and 9, then four steps with permuted slots | Two sequences started cold and three resumed from history. The last prompt crossed an eight-token block boundary. For each version and both SD/DS layouts, the **122,880 prefill outputs** and **163,840 BF16 decode outputs** matched an independent sequential reference with dyadic weights. The entire cache matched after every step. The additional FP32 check differed from that reference by at most 4.77 × 10⁻⁷ in absolute value. |
| Decode with random BF16 weights, permuted slots, a null slot, and in-place or separate output | In SD, all **73,728 active outputs** matched bit for bit between baseline and candidate. The five full-cache comparisons covered 737,280 values. DS produced the same result. Seven additional cases exercised another filter width, another channel count, bias, no SiLU, speculation, variable lengths and multiple tokens. |

**Machine code and measurement scope**

| SD layout | Global loads (LDG) | Global stores (STG) | Block barriers | Registers per thread | Code size |
|---|---:|---:|---:|---:|---:|
| Original, PDL on | 22 | 2 | 1 | 36 | 3,072 bytes |
| Patched, PDL on | 13 | 4 | 0 | 24 | 2,176 bytes |
| Original, PDL off | 22 | 2 | 1 | 38 | 2,944 bytes |
| Patched, PDL off | 13 | 4 | 0 | 24 | 2,176 bytes |

The [patch archive](correctifs.zip) contains `etape-14/conv-historique.patch`.

<a name="etape-15"></a>

## Stage 15

**Update the GDN state.** Reusing the GDN state address during decode removed 12 static non-NOP instructions and two registers per thread in both layouts compiled for SM120.

**Candidate cost**

| State stride, in FP32 elements | SASS instructions excluding NOPs, original / candidate | Registers per thread, original / candidate |
|---:|---:|---:|
| 524,288, contiguous state | 1,695 / 1,683 | 213 / 211 |
| 536,576, tested spacing | 1,693 / 1,681 | 213 / 211 |

**Softplus precision at -18**

| Nominal scale exp(A_log) | α from the original formula, FP32 | Reference α rounded to FP32 |
|---:|---:|---:|
| 1 | 1 | 1 |
| 16 | 1 | 0.9999997615814209 |

The [patch archive](correctifs.zip) contains `etape-15/adresse-etat.patch`.

<a name="etape-16"></a>

## Stage 16

**Normalize, apply the Z gate and project in GDN.** For a single row, the GDN normalization kernel compiled for SM120 dropped from 146 to 121 instructions. BF16 outputs matched through the projection output on CPU.

**Compiled kernel comparison**

| Physical rows | Rows per tile | Grid | Instructions with strided Z | With specialization | Multi-row SASS body |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 × 32 | 146 | 121 | Specialized case |
| 2 | 1 | 2 × 32 | 146 | 146 | Identical |
| 377 | 2 | 189 × 32 | 254 | 254 | Identical |
| 753 | 4 | 189 × 32 | 455 | 455 | Identical |

The [patch archive](correctifs.zip) contains `etape-16/etape-16.incremental.patch`.

<a name="etape-17"></a>

## Stage 17

**Project QSA inputs.** vLLM already combines the QSA projections into one BF16 matrix multiplication. The proposed Python split produced the same operator after graph capture.

Matrix multiplication and communication depend on the backend, placement and precision. Split timings use tensors whose values have already been computed.

**Projection loaded by the model**

| Per token and layer, TP = 1 | Output columns | Position in the row |
|---|---:|---|
| Q and gate | 8,192 | 16 pairs of 256 Q values followed by 256 gate values, columns 0 through 8,191 |
| K, V | 512 + 512 | 8,192 to 8,703 and 8,704 to 9,215 |
| Indexer Q, K | 512 + 128 | 9,216 to 9,727 and 9,728 to 9,855 |

**Candidate timings**

| Output rows | Original, µs | Candidate, µs | Paired time saved, µs |
|---:|---:|---:|---:|
| 1 | 8.09 | 4.30 | 3.70 |
| 27 | 8.38 | 4.60 | 3.81 |
| 512 | 7.22 | 3.82 | 3.22 |
| 8,192 | 8.12 | 4.37 | 3.78 |

The [patch archive](correctifs.zip) contains `etape-17/dispatch-split.patch`.

<a name="etape-18"></a>

## Stage 18

**Normalize Q/K, apply rotary embeddings and write K/V.** For one BF16 token, reusing normalized channels saved 4,608 bytes of logical reads per QSA layer. The SM120 binary required more register exchanges between warp lanes.

The original kernel remains the deployment baseline. The test compares bytes requested in the interpreter and instructions in the compiled code.

**Reads and writes**

| Per QSA layer | Original | Candidate |
|---|---:|---:|
| Read main projection Q, gate, K and V | 20,736 B | 18,432 B |
| Read Q normalization weights | 10,240 B | 8,192 B |
| Read K normalization weights | 1,280 B | 1,024 B |
| Write main K + V cache | 2,048 B | 2,048 B |

**Blackwell compilation**

| Variant | LDG | STG | SHFL | LDS / STS | Registers per thread | Code size |
|---|---:|---:|---:|---:|---:|---:|
| Original | 60 | 17 | 17 | 29 / 32 | 62 | 21,248 B |
| Two extractions from the normalized vector | 56 | 17 | 33 | 29 / 32 | 62 | 21,632 B |
| Segmented prefix extraction | 56 | 17 | 25 | 36 / 43 | 62 | 22,912 B |

The [patch archive](correctifs.zip) contains `etape-18/reutiliser-norme.patch`, `etape-18/variante-segments.patch`.

<a name="etape-19"></a>

## Stage 19

**Build the compressed QSA index.** For the single-token SM120 profile with PDL, specializing the bounds removed 62 static instructions. Outputs and caches matched bit for bit across 54 local replay calls.

**Code compiled for RTX PRO 6000**

| Static metric | Original | Candidate |
|---|---:|---:|
| SASS instructions | 1,321 | 1,259 |
| Global load instructions (`LDG`) | 60 | 58 |
| Branches (`BRA`) | 6 | 5 |
| Registers per thread | 62 | 53 |
| Shared memory per block | 1,024 bytes | 1,024 bytes |
| Work blocks launched | 21 | 21 |

**Scope in archived traces**

| Prompt keys in a closed group during decode | Baseline requests |
|---:|---:|
| 1 | 24 |
| 2 | 48 |
| 3 | 78 |

The [patch archive](correctifs.zip) contains `etape-19/mono-token.patch`.

<a name="etape-20"></a>

## Stage 20

**Select QSA blocks.** At 2,048 to 2,051 visible tokens, the top-k selector avoided 512 FP32 writes per layer, saving 20 KiB of logical writes across ten QSA layers in a single-request step.

**Boundary cases and ties**

| Visible tokens | Closed blocks | Retained blocks | Tail tokens | FP32 writes avoided per row and layer vs dynamic V2 |
|---:|---:|---:|---:|---:|
| 2047 | 511 | 511 | 3 | 511 |
| 2048 | 512 | 512 | 0 | 512 |
| 2049 | 512 | 512 | 1 | 512 |
| 2050 | 512 | 512 | 2 | 512 |
| 2051 | 512 | 512 | 3 | 512 |
| 2052 | 513 | 512 | 0 | 0 |
| 8192 | 2048 | 512 | 0 | 0 |

The [patch archive](correctifs.zip) contains `etape-20/etape-20-sur-v2.patch`.

<a name="etape-21"></a>

## Stage 21

**Compute QSA attention.** With at most one tile per partition, the BF16 QSA kernel compiled for SM120 used two exponentials instead of three. Both versions used 78 registers per thread.

**SM120 binary**

| Instruction or resource | Original | Candidate |
|---|---:|---:|
| Exponentials (`MUFU.EX2`) | 3 | 2 |
| Multiplications (`FMUL`) | 18 | 17 |
| Fused multiply-adds (`FFMA`) | 1 | 0 |
| `FFMA.FTZ` variant | 12 | 12 |
| Matrix products (`HMMA.16816.F32.BF16`) | 32 | 32 |
| Registers per thread | 78 | 78 |
| Shared memory reported by Triton (bytes) | 71,168 | 71,168 |
| Instructions including `NOP` padding | 1,360 | 1,360 |

The [patch archive](correctifs.zip) contains `etape-21/tuile-unique.patch`.

<a name="etape-22"></a>

## Stage 22

**Merge QSA partitions.** At 8,191 tokens, merging 33 partitions read 528 FP32 weights per layer, down from 2,112. This saved 63,360 bytes of logical reads across ten layers per step.

**Numerical checks and traffic**

| Test | Useful partitions | Vector elements read, original / previous / candidate (FP32 elements per layer) | LSE values read, original / previous / candidate |
|---|---:|---:|---:|
| Visible length 64 | 1 | 135,168 / 4,096 / 4,096 | 528 / 2,112 / 528 |
| Visible length 777 | 13 | 135,168 / 53,248 / 53,248 | 528 / 2,112 / 528 |
| Visible length 8,191 | 33 | 135,168 / 135,168 / 135,168 | 528 / 2,112 / 528 |
| Visible length 8,192 | 32 | 135,168 / 131,072 / 131,072 | 528 / 2,112 / 528 |

**Compilation and performance limits**

| Merge with 33 partitions | Blocks per head | Warps per block | Registers per thread | Stack, bytes | Dynamic shared memory per block, bytes | PTX LSE load sites per block |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1 | 2 | 156 | 0 | 256 | 1 |
| Previous patch | 4 | 2 | 80 | 0 | 512 | 1 |
| Selected candidate | 1 | 2 | 138 | 0 | 512 | 1 |
| Single-tile experiment, width 256 | 1 | 8 | 60 | 0 | 4,096 | 17 |

The [patch archive](correctifs.zip) contains `etape-22/apres-partitions-vides.patch`, `etape-22/qsa-fusion.patch`.

<a name="etape-23"></a>

## Stage 23

**Project and reinject the output.** The reinjection kernel used 17 fewer SM120 instructions. All 4,465,512 BF16 values across 218 synthetic positions matched bit for bit in CPU replay.

**Machine-code differences**

| Inputs | Positions | Programmatic dependent launch (PDL) | SASS instructions through EXIT, original → candidate | Registers per thread, original → candidate |
|---|---:|---|---:|---:|
| Aligned | 1 and 17 | Off | 359 → 342 | 40 → 40 |
| Aligned | 1 and 17 | On | 361 → 344 | 40 → 38 |
| Offset views | 17 | Off | 375 → 358 | 40 → 40 |
| Offset views | 17 | On | 377 → 360 | 40 → 40 |

**Equivalence and aliasing**

| Tensor | BF16 values compared | Bitwise mismatches |
|---|---:|---:|
| Projection output | 446,464 | 0 |
| Four-stream residual | 1,785,856 | 0 |
| Normalized output | 1,785,856 | 0 |
| MoE input | 446,464 | 0 |
| Next injection logits | 872 | 0 |

The [patch archive](correctifs.zip) contains `etape-23/dispatch.patch`, `etape-23/strides.patch`.

<a name="etape-24"></a>

## Stage 24

**Route tokens to experts.** When the mask already had the required length, avoiding one PyTorch view per router call saved a paired median of 1.63 µs of CPU time in the first series.

These measurements cover preparation at the entry to `select_experts` when the mask already has the required length.

**Equivalence and timing**

| Single-token path | Original median | Patched median | Median paired time saved | Slices in 40 calls, original / patched |
|---|---:|---:|---:|---:|
| Utility only, exact length | 2.69 µs | 0.69 µs | 2.01 µs | See router profile |
| Router entry, exact length | 12.25 µs | 10.38 µs | 1.63 µs | 40 / 0 |
| Router entry, longer mask | 12.09 µs | 12.12 µs | 0.10 µs | 40 / 40 |
| Router entry, no mask | 9.67 µs | 9.80 µs | 0.01 µs | 0 / 0 |

The [patch archive](correctifs.zip) contains `etape-24/masque-routage.patch`.

<a name="etape-25"></a>

## Stage 25

**Run the experts and combine their outputs.** For a single-token step with Triton FP8 experts, the patch avoided 40 int32 scalar fills across 40 layers and removed the counter read from both projection kernels.

The RTX table compares two backends on historical traces. The experiment on skipping the scalar fill ran separately.

**Operations by backend**

| Operation | Automatic mode used in the campaign | Forced Triton |
|---|---|---|
| Prepare | With DP/EP disabled, the backend quantizes the states, then DeepGEMM groups rows by expert and saves the inverse permutation. | After quantization, eligible small batches use a flattened view of the IDs to assign one M tile to each route. Larger batches use the alignment path. |
| Project and activate | The first grouped GEMM produces 1,024 gate/up values. The activation computes SiLU(gate) × up and prepares 512 quantized values for the second GEMM. | One gate/up launch computes both projections from 2,048 to 512. With E8M0 active, this revision runs activation followed by requantization. The second GEMM maps 512 components back to 2,048. |
| Aggregate | After the second grouped GEMM, `deepgemm_unpermute_and_reduce` restores route order and combines contributions using their weights. | The second GEMM multiplies each contribution by its weight in FP32 before converting to BF16. In ordinary decoding, `moe_sum` adds the eight rows. |

**RTX PRO 6000 results**

| Pass | Auto (tok/s) | Forced Triton (tok/s) | Change | Responses with identical IDs, Triton vs baseline periods 1 / 16 |
|---|---:|---:|---:|---:|
| First pass, natural stopping | 130.87 | 123.59 | −5.56% | 13/32 and 13/32 |
| Repeat, natural stopping | 135.83 | 144.61 | +6.47% | 13/32 and 13/32 |
| 64 output tokens required | 123.22 | 131.12 | +6.41% | 12/32 and 13/32 |

The [patch archive](correctifs.zip) contains `etape-25/etape-25.patch`.

<a name="etape-26"></a>

## Stage 26

**Finish the decoder stack.** Writing directly to the MTP buffer saved one copy per eligible call and 32 KiB of logical traffic per position. Outputs matched bit for bit in replay.

| Mode | Baseline with `hc-sortie.patch` | With the new patch | Additional savings |
|---|---|---|---|
| Ordinary decoding, no auxiliary consumer | The kernel omits the residual output | Same path | 0 bytes. The previous patch already avoided the 16 KiB write. |
| MTP, direct write eligible | The kernel writes a temporary, then `copy_` transfers it to the MTP buffer | The kernel writes to the active prefix of the MTP buffer | 16 KiB of reads and 16 KiB of writes saved per position. A call with N positions also avoids requesting an N × 16 KiB temporary. |

The [patch archive](correctifs.zip) contains `etape-26/mtp-direct.patch`.

<a name="etape-27"></a>

## Stage 27

**Select positions for the vocabulary head.** For a single request on one device, the patch avoided copying rows into the vocabulary head. The CPU checks covered 48 cases, and all 1,489,920 BF16 logits from synthetic weights matched.

**Rows sent to the vocabulary head**

| Call | T | L | Selected rows, zero-based indices |
|---|---:|---:|---|
| Prefill of a 128-token chunk, buffer of 160 | 128 | 1 | 127 |
| Single-token decode, even with eight rows in the buffer | 1 | 1 | 0 |
| Verifying three draft tokens | 4 | 4 | 0, 1, 2, 3 |
| End of prefill plus three draft tokens, buffer of 32 | 15 | 4 | 11, 12, 13, 14 |

**Verification and timings**

| Selection | Original (µs) | Candidate (µs) | Candidate selection operation |
|---|---:|---:|---|
| 128-token prefill, buffer of 160 | 14.37 | 4.29 | Slice view |
| Decode, one-row buffer | 12.06 | 1.30 | Pass tensor directly |
| Decode, eight-row buffer | 9.66 | 3.45 | Slice view |
| Three draft tokens, four-row buffer | 23.74 | 1.94 | Pass tensor directly |
| Three draft tokens, eight-row buffer | 25.53 | 4.15 | Slice view |
| Two requests, fallback control | 25.26 | 24.07 | Advanced indexing in both versions |

The [patch archive](correctifs.zip) contains `etape-27/selection-lignes.patch`.

<a name="etape-28"></a>

## Stage 28

**Compute logits.** Removing a view saved 3.00 µs on CPU with precomputed logits. When the timing included the dense projection, each version won four of the eight pairs.

With the entire matrix product included in the timing, each version was faster in four of the eight pairs.

**Verification**

| Check | Observed result |
|---|---|
| Dense projection, batches of 1, 4 and 8 positions, offset inputs, tied rows, then an empty batch | All **3,228,160 BF16 logits** and **3,228,160 FP32 logprobs** computed with `torch.log_softmax` matched bit for bit. Both paths gave the same argmax and top-5 indices and preserved the empty shape (0, 248320). |
| Exact width, 64 columns of padding, width below the limit | Storage was shared with the head output. Truncation was verified on the padded output. |
| Local output requested, simulated gather with padding, simulated gather returning `None` | Both versions made the same number of calls and produced the same results. The check used a local stand-in for tensor-parallel communication. |
| Archived `compute_topk_scores`, batches of 1 and 4 positions | For each mode, 30 FP32 scores, 30 IDs and 5 ranks matched. Each row included the top 5 and a separate ID outside the top 5. Maximum absolute logprob difference against the PyTorch reference was 0.00000573, rounded up. |

**Timings**

| Local measurement | Baseline median | Candidate median | Paired results |
|---|---:|---:|---|
| `compute_logits` entry point with precomputed projection output. 20 blocks of 5,000 calls per variant | 13.23 µs | 8.65 µs | The candidate was faster in 16 of 20 blocks. The median paired difference was 3.00 µs. |
| Same entry point with a dense BF16 projection, one position. 8 blocks of one call per variant | 144.42 ms | 151.17 ms | The candidate was faster in 4 of 8 blocks. Baseline minus candidate ranged from -93.98 to +51.02 ms. |

The [patch archive](correctifs.zip) contains `etape-28/vue-vocabulaire.patch`.

<a name="etape-29"></a>

## Stage 29

**Apply sampling constraints.** For one request with no active processing, the shortcut added to the top-k/top-p patch saved 5.94 and 4.38 µs of CPU time per sampler call in two independent processes.

**Local timings**

| Case | Vocabulary | Original | Top-k/p only | New patch only | Combined | Additional time saved | Quartiles of time saved | Pairs favoring the candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 request, all settings neutral | 248320 | 7.25 | 7.23 | 1.27 | 1.27 | 5.94 | 5.56 to 6.28 | 16/16 |
| 8 requests, all settings neutral | 248320 | 7.25 | 6.86 | 4.61 | 5.16 | 1.68 | 1.06 to 2.32 | 16/16 |
| 1 request, deferred top-k | 248320 | 157.11 | 161.39 | 134.94 | 134.23 | 28.25 | 18.74 to 35.64 | 15/16 |
| 8 requests, one deferred top-k | 257 | 82.55 | 80.39 | 71.41 | 71.71 | 6.89 | -1.97 to 16.69 | 10/16 |
| 1 request, top-k applied on CPU | 257 | 256.39 | 236.93 | 223.16 | 190.93 | 48.95 | 24.35 to 64.64 | 15/16 |
| 1 request with bias and penalties, kernel calls stubbed | 257 | 84.61 | 80.14 | 48.49 | 51.16 | 29.85 | 27.34 to 35.81 | 15/16 |

The [patch archive](correctifs.zip) contains `etape-29/gardes-hote.patch`.

<a name="etape-30"></a>

## Stage 30

**Choose the next token ID.** For one request without logprobs, reading the parameters directly saved 9.10 µs of CPU time per call to get_logprobs_dims. Sampler outputs matched across 120 calls per version.

**Host timings**

| Requests and requested scores | Original, CPU µs | Candidate, CPU µs | Paired time saved, CPU µs | Pairs favoring the candidate |
|---|---:|---:|---:|---:|
| 1, no logprobs | 11.85 | 2.57 | 9.10 | 24/24 |
| 1, sampled-token score | 12.74 | 3.29 | 9.85 | 24/24 |
| 1, top 5 | 12.88 | 3.09 | 10.05 | 24/24 |
| 1, 256 custom IDs | 13.35 | 3.16 | 10.49 | 24/24 |
| 2, mixed requests | 12.54 | 13.16 | -0.14 | 11/24 |
| 8, mixed requests | 12.42 | 13.57 | -0.45 | 8/24 |

The [patch archive](correctifs.zip) contains `etape-30/metadata.patch`.

<a name="etape-31"></a>

## Stage 31

**Draft and verify tokens when speculation is enabled.** Across 7,941 reconstructed speculative rounds, the n-gram proposer made 74.97% fewer active token comparisons under the mask and returned the same three draft IDs.

On the RTX, the original kernel was faster on five of the six CUDA input distributions. Server throughput at 64 tokens changed by +0.41% and +0.84% in the two pairs.

**Equivalence checks**

| Check performed | Result |
|---|---|
| Original and patched `NgramGPUSpeculator.propose` entry points under the Triton interpreter | 1,348 rows compared with an independent reference. IDs, overall score and supplied state matched throughout. |
| Entry-point coverage | 1,020 rows covered all binary sequences of 0 to 7 tokens under four configurations. Another 232 rows covered boundary lengths, strides and permutations, followed by one real prefix from each of the 96 batch-of-one requests. Dry runs preserved their buffers. |
| Full replay of period 5 inputs | A tuple-based reference, a search from the beginning and a search from the end produced the same overall score on all 9,957 positions. The 96 prompt-only positions provided additional controls. Work masks were counted across all 7,941 reconstructed drafting rounds. |
| Verifier and vLLM state | On 15 rows with synthetic logits, `GPUModelRunner.sample` called either the verifier or the ordinary sampler. `post_update` produced the expected IDs, lengths, computed-token counts, last IDs, histories and histograms. Two inactive slots in each batch were also checked. |

**RTX PRO 6000 traces**

| Phase | Profile 10s throughput (tok/s) | Profile 11s throughput (tok/s) | Profile 11s rounds, replay / server | Draft tokens verified | Accepted by server | Accepted tokens visible in replay |
|---|---:|---:|---:|---:|---:|---:|
| Natural length, first pass | 128.16 | 124.92 | 3,306 / 3,306 | 9,918 | 729 | 725 |
| Natural length, repeat | 147.12 | 139.90 | 3,175 / 3,175 | 9,525 | 656 | 651 |
| 64 output tokens required | 136.00 | 144.97 | 1,460 / 1,460 | 4,380 | 579 | 567 |

**SM120 compilation**

| Search kernel, profile 11s specialization | Original | Patched |
|---|---:|---:|
| SASS global-load instruction sites (`LDG`) | 32 | 14 |
| SASS instructions excluding NOPs | 294 | 229 |
| Machine-code section size | 4,864 bytes | 3,840 bytes |
| Registers per thread | 36 | 34 |
| Shared memory per block | 32 bytes | 32 bytes |
| Read / write spills | 0 / 0 byte | 0 / 0 byte |

The [patch archive](correctifs.zip) contains `etape-31/scan-ngram.patch`.

<a name="etape-32"></a>

## Stage 32

**Update the request.** In the final single-request replay, returning IDs directly saved 0.495 µs of CPU time per call in autoregressive decoding and 0.252 µs with three n-gram proposals.

**Returning IDs to the CPU**

| Requests × columns | Original, µs | Candidate, µs | Paired time saved, µs | Pairs favoring the candidate out of 24 |
|---|---:|---:|---:|---:|
| 1 × 1 | 2.566 | 2.068 | 0.495 | 21 |
| 1 × 4 | 2.078 | 1.852 | 0.252 | 18 |
| 1 × 8 | 1.792 | 1.639 | 0.218 | 17 |
| 2 × 1 | 1.637 | 1.764 | -0.236 | 8 |
| 8 × 4 | 4.169 | 4.268 | -0.043 | 9 |
| 32 × 4 | 12.339 | 12.639 | -0.206 | 8 |
| 128 × 8 | 111.688 | 109.101 | -2.337 | 10 |

**History and counters in the Triton kernel**

| Columns | SASS instructions excluding NOPs, original / candidate | Global loads (LDG) | BRA branches | Registers |
|---:|---:|---:|---:|---:|
| 1 | 170 / 85 | 24 / 9 | 8 / 2 | 30 / 28 |
| 2 | 174 / 100 | 24 / 11 | 8 / 4 | 30 / 28 |
| 3 | 174 / 109 | 24 / 13 | 8 / 5 | 30 / 28 |
| 4 | 174 / 118 | 24 / 15 | 8 / 6 | 30 / 26 |
| 8 | 174 / 174 | 24 / 24 | 8 / 8 | 30 / 30 |
| 17 | 174 / 174 | 24 / 24 | 8 / 8 | 30 / 30 |

The [patch archive](correctifs.zip) contains `etape-32/historique.patch`, `etape-32/sortie-lot-un.patch`.

<a name="etape-33"></a>

## Stage 33

**Detokenize incrementally.** All 139,150 fragments matched. Paired groups of eight requests used 8.6% to 9.5% less CPU time. The two full replays showed an 8.7% gain and a 1.2% regression.

**Measurements on archived token IDs**

| Batch | Original vLLM | Single-read variant | Stage 33 | Paired reduction vs single-read variant | Blocks favoring candidate vs single-read variant |
|---|---:|---:|---:|---:|---:|
| Period 01, 96 responses | 222.38 ms | 146.44 ms | 153.36 ms | -3.0% | 11/24 |
| Matrix, 16 periods and 1,536 responses | 2,275.37 ms | 1,716.63 ms | 1,602.84 ms | 8.7% | 10/12 |

**Measurements on archived token IDs**

| Repeat measurement, logical CPU 12 | Original | Single-read variant | Stage 33 | Paired reduction vs single-read variant | Blocks favoring candidate |
|---|---:|---:|---:|---:|---:|
| 96 responses, six replays per pass | 114.82 ms | 92.06 ms | 84.16 ms | 8.0% | 11/18 |
| 1,536 responses, one replay per pass | 2,134.94 ms | 1,711.73 ms | 1,778.57 ms | -1.2% | 5/12 |

**Measurements on archived token IDs**

| Logical CPU | Single-read variant | Candidate | CPU time reduction | Groups favoring candidate | Periods favoring candidate |
|---|---:|---:|---:|---:|---:|
| 6 | 1,507.06 ms | 1,377.21 ms | 8.6% | 160/192 | 16/16 |
| 12 | 1,649.97 ms | 1,492.52 ms | 9.5% | 170/192 | 16/16 |

The [patch archive](correctifs.zip) contains `etape-33/depuis-lecture-unique.patch`, `etape-33/etape-33.patch`.

<a name="etape-34"></a>

## Stage 34

**Separate content, reasoning and tool calls.** Across 1,536 responses, the parser emitted matching deltas on the same frames. The paired median CPU saving was 2.048 s across the panel, or 1.33 ms per response on average.

On the RTX, throughput at 64 tokens changed by +0.34% and +0.72% in the two pairs. For repeated requests with unrestricted output length, the changes were +1.46% and -0.55%.

**Replay of archived frames**

| Literal string in text fragments | Occurrences | Occurrences spanning multiple frames |
|---|---:|---:|
| `<function=` | 994 | 525 |
| `</function>` | 850 | 755 |
| `<parameter=` | 1,030 | 962 |
| `</parameter>` | 944 | 804 |
| `<tool_call>` | 1,029 | 0 |
| `</tool_call>` | 834 | 0 |
| `</think>` | 12 | 0 |

**Local measurements**

| Cumulative time across the panel, s | Original median | Patched median | Median paired time saved |
|---|---:|---:|---:|
| Total CPU | 6.335 | 4.643 | 2.048 |
| Instance construction | 1.742 | 0.427 | 1.284 |
| Frame processing and loop | 3.014 | 3.247 | -0.027 |
| Final reasoning-token count | 1.579 | 0.969 | 0.660 |
| Local replay wall time | 12.671 | 9.288 | 3.975 |

The [patch archive](correctifs.zip) contains `etape-34/lexeur.patch`.

<a name="etape-35"></a>

## Stage 35

**Serialize, stream and release resources.** With the logging patch in place, the serialization and object-construction changes together saved 30.35 ms of CPU time (6.62%) over the ASGI path for 96 responses.

**CPU timings**

| Baseline → variant | Time saved per 96 responses | Relative reduction | 95% sign-test interval | Blocks favoring candidate |
|---|---:|---:|---:|---:|
| Original → direct serializer | 20.64 ms | 4.14% | 15.24 to 26.34 ms | 24/24 |
| Logging patch → logging + direct serializer | 16.77 ms | 3.55% | 11.83 to 20.68 ms | 23/24 |
| Logging patch → logging + known fields | 10.91 ms | 2.89% | 3.64 to 14.08 ms | 20/24 |
| Logging patch → logging + both changes | 30.35 ms | 6.62% | 25.15 to 35.63 ms | 24/24 |
| Original → logging + both changes | 38.88 ms | 7.81% | 30.81 to 44.32 ms | 24/24 |

The [patch archive](correctifs.zip) contains `etape-35/champs-connus.patch`, `etape-35/serialiseur-direct.patch`.
