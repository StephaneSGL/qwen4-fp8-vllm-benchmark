# From loading weights to streaming responses

The December 5, 2026 campaign followed 35 operations in vLLM inference with Qwen4-35B-A3B FP8. The model has 40 layers, including 30 Gated DeltaNet layers and ten QSA layers. The studies cover preprocessing, model execution, sampling and response delivery. CPU timings cover the operation named in each row. SM120 instruction counts come from kernels compiled for the RTX PRO 6000. Logical byte counts describe the reads and writes the program requests. Physical traffic also depends on the hardware caches.

The RTX server comparison tested stages 01, 31 and 34 individually over eight periods of 96 requests. In the two comparisons for each stage, throughput at 64 output tokens changed by -0.36% and +0.12% for stage 01, +0.41% and +0.84% for stage 31, and +0.34% and +0.72% for stage 34. The campaign did not measure the cumulative effect of all 35 changes on the GPU. [RTX comparisons](../studies/serveur.md) · [3,240 per-request measurements](../studies/data/mesures-rtx.csv)

| Stage | Operation | Measurement scope | Observed result |
|---|---|---|---|
| [01](mesures.md#stage-01) | Load the weights | CPU during loading and RTX server | Filtering the names of 62,462 text-model weights saved a paired median of 391.44 ms of CPU time at startup. Memory mapping outperformed reading the entire file in all 24 local comparisons. |
| [02](mesures.md#stage-02) | Initialize kernels and memory pools | CPU, graph selection | For a single-token request, the graph-selection shortcut saved 0.317 to 0.435 µs of CPU time per decision across the two series. |
| [03](mesures.md#stage-03) | Validate the incoming request | CPU, HTTP validation | Across 96 archived requests, constructing the two default lists directly saved a paired median of 8.92 µs of CPU time per request. |
| [04](mesures.md#stage-04) | Render the conversation | CPU, prompt rendering | Copying conversation history by field saved 22.90 µs of CPU time per request over 14 tool-use turns. All 37,423 prompt token IDs matched across the 32 requests. |
| [05](mesures.md#stage-05) | Tokenize the prompt | CPU, encoding | Reusing text segments during the first encoding saved a paired median of 104 µs per request across 32 requests. Long, repetitive numeric segments accounted for most of the savings. |
| [06](mesures.md#stage-06) | Prepare media inputs | CPU, image preparation | Reading the alpha channel directly reduced CPU compositing time by 23.9% for a transparent 1,024 × 768 PNG. The output tensors matched. |
| [07](mesures.md#stage-07) | Admit and schedule the request | CPU, scheduler | For a single request in decode, reading the queue length directly saved 1.78 and 2.00 µs of CPU time per scheduler call in the two series. |
| [08](mesures.md#stage-08) | Look up the prefix and reserve blocks | CPU, prefix cache | With 1,152-token blocks, the prefix-lookup shortcut saved 5.80 µs of CPU time on the first pass and 6.11 µs on the repeat. |
| [09](mesures.md#stage-09) | Prepare batch tensors | CPU, batch preparation | When decoding a single request without speculation, reusing three arrays saved 8.66 and 8.79 µs of CPU time per preparation call in the two series. |
| [10](mesures.md#stage-10) | Look up embeddings | CPU, BF16 embedding | Keeping IDs in int32 produced the same BF16 embeddings and reduced median CPU time per runner call from 38.74 to 36.39 µs. |
| [11](mesures.md#stage-11) | Form four residual streams | Logical traffic and CPU parity | Avoiding the initial four-way copy of each embedding saved 16 KiB of logical writes per position. The BF16 outputs matched bit for bit on the test panel. |
| [12](mesures.md#stage-12) | Add PLE at the second layer | SM120 compilation | For a 128-byte FP8 PLE row, fixing the row width at compile time reduced the SM120 copy kernel from 40 to 36 instructions. |
| [13](mesures.md#stage-13) | Prepare the attention sublayer | SM120 compilation and CPU parity | The mixing kernel used four to five fewer instructions across eight SM120 specializations. All 137,216 BF16 values checked on CPU matched. |
| [14](mesures.md#stage-14) | Project and convolve in GDN | SM120 compilation and CPU parity | With the SD cache layout, reusing convolution history reduced SM120 global load instructions from 22 to 13 and added two stores. BF16 outputs matched in the cases tested. |
| [15](mesures.md#stage-15) | Update the GDN state | SM120 compilation and CPU parity | Reusing the GDN state address during decode removed 12 static non-NOP instructions and two registers per thread in both layouts compiled for SM120. |
| [16](mesures.md#stage-16) | Normalize, apply the Z gate and project in GDN | SM120 compilation and CPU parity | For a single row, the GDN normalization kernel compiled for SM120 dropped from 146 to 121 instructions. BF16 outputs matched through the projection output on CPU. |
| [17](mesures.md#stage-17) | Project QSA inputs | CPU and graph capture | vLLM already combines the QSA projections into one BF16 matrix multiplication. The proposed Python split produced the same operator after graph capture. |
| [18](mesures.md#stage-18) | Normalize Q/K, apply rotary embeddings and write K/V | Logical traffic and SM120 compilation | For one BF16 token, reusing normalized channels saved 4,608 bytes of logical reads per QSA layer. The SM120 binary required more register exchanges between warp lanes. |
| [19](mesures.md#stage-19) | Build the compressed QSA index | SM120 compilation and local parity | For the single-token SM120 profile with PDL, specializing the bounds removed 62 static instructions. Outputs and caches matched bit for bit across 54 local replay calls. |
| [20](mesures.md#stage-20) | Select QSA blocks | Logical traffic and SM120 compilation | At 2,048 to 2,051 visible tokens, the top-k selector avoided 512 FP32 writes per layer, saving 20 KiB of logical writes across ten QSA layers in a single-request step. |
| [21](mesures.md#stage-21) | Compute QSA attention | SM120 compilation and local parity | With at most one tile per partition, the BF16 QSA kernel compiled for SM120 used two exponentials instead of three. Both versions used 78 registers per thread. |
| [22](mesures.md#stage-22) | Merge QSA partitions | Logical traffic and SM120 compilation | At 8,191 tokens, merging 33 partitions read 528 FP32 weights per layer, down from 2,112. This saved 63,360 bytes of logical reads across ten layers per step. |
| [23](mesures.md#stage-23) | Project and reinject the output | SM120 compilation and CPU parity | The reinjection kernel used 17 fewer SM120 instructions. All 4,465,512 BF16 values across 218 synthetic positions matched bit for bit in CPU replay. |
| [24](mesures.md#stage-24) | Route tokens to experts | CPU, router | When the mask already had the required length, avoiding one PyTorch view per router call saved a paired median of 1.63 µs of CPU time in the first series. |
| [25](mesures.md#stage-25) | Run the experts and combine their outputs | Operation counts and SM120 compilation | For a single-token step with Triton FP8 experts, the patch avoided 40 int32 scalar fills across 40 layers and removed the counter read from both projection kernels. |
| [26](mesures.md#stage-26) | Finish the decoder stack | Logical traffic and local parity | Writing directly to the MTP buffer saved one copy per eligible call and 32 KiB of logical traffic per position. Outputs matched bit for bit in replay. |
| [27](mesures.md#stage-27) | Select positions for the vocabulary head | CPU, row selection | For a single request on one device, the patch avoided copying rows into the vocabulary head. The CPU checks covered 48 cases, and all 1,489,920 BF16 logits from synthetic weights matched. |
| [28](mesures.md#stage-28) | Compute logits | CPU, projection and scores | Removing a view saved 3.00 µs on CPU with precomputed logits. When the timing included the dense projection, each version won four of the eight pairs. |
| [29](mesures.md#stage-29) | Apply sampling constraints | CPU, filtering and sampling | For one request with no active processing, the shortcut added to the top-k/top-p patch saved 5.94 and 4.38 µs of CPU time per sampler call in two independent processes. |
| [30](mesures.md#stage-30) | Choose the next token ID | CPU, sampler metadata | For one request without logprobs, reading the parameters directly saved 9.10 µs of CPU time per call to get_logprobs_dims. Sampler outputs matched across 120 calls per version. |
| [31](mesures.md#stage-31) | Draft and verify tokens when speculation is enabled | Draft replay, CUDA and RTX server | Across 7,941 reconstructed speculative rounds, the n-gram proposer made 74.97% fewer active token comparisons under the mask and returned the same three draft IDs. |
| [32](mesures.md#stage-32) | Update the request | CPU and SM120 compilation | In the final single-request replay, returning IDs directly saved 0.495 µs of CPU time per call in autoregressive decoding and 0.252 µs with three n-gram proposals. |
| [33](mesures.md#stage-33) | Detokenize incrementally | CPU, detokenization | All 139,150 fragments matched. Paired groups of eight requests used 8.6% to 9.5% less CPU time. The two full replays showed an 8.7% gain and a 1.2% regression. |
| [34](mesures.md#stage-34) | Separate content, reasoning and tool calls | CPU, parser and RTX server | Across 1,536 responses, the parser emitted matching deltas on the same frames. The paired median CPU saving was 2.048 s across the panel, or 1.33 ms per response on average. |
| [35](mesures.md#stage-35) | Serialize, stream and release resources | CPU, ASGI output path | With the logging patch in place, the serialization and object-construction changes together saved 30.35 ms of CPU time (6.62%) over the ASGI path for 96 responses. |

## Replaying the patches

The archive contains the 44 diffs from the 35 stages, including alternative implementations and the base files or patches required by incremental changes. All 44 diffs were applied individually using GNU patch with zero fuzz. The manifest lists each patch's dependencies and the SHA-256 digests of the resulting files. Some alternatives modify the same functions. To compare two variants, start each from its specified base. [Patch archive](correctifs.zip) · [Manifest](manifest.json) · [Measurement tables and checks](mesures.md)

From the repository root, the first command checks the package's integrity. The second reapplies the 44 diffs in temporary directories and verifies the resulting files. It requires GNU patch, the vLLM Python layer from the pinned image and the evaluated tokenizer's `encoding_qwen4.py`. The archive includes the segment-cache base for stage 05.

```sh
python3 stages/verifier.py
python3 stages/verifier.py --layer vllm-layer.tar.gz --encoder encoding_qwen4.py
```

The campaign's gzip-compressed layer has SHA-256 `bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825`. The verifier also accepts an extracted directory containing `vllm/` and checks the digests of the sources it uses. The inference protocol records the checkpoint format, its 33 shards and the image digest. The patches modify vLLM files copyrighted by the vLLM contributors or tokenizer code distributed with the checkpoint. [Inference protocol](../PROTOCOLE.md) · [Code license](../LICENSE) · [Checkpoint license](../licenses/Qwen4-model-LICENSE.txt)

## Cross-stage measurements

The 192 baseline request traces contained 18,902 steps after the first token. At least one of the 33 QSA partitions was empty in 15,668 steps. After accounting for extra reads during the merge, the avoidable reads and writes averaged 6.58 MiB of logical traffic per step across ten QSA layers. The effect on GPU latency depends on physical memory transfers and kernel execution time. The corresponding diff is `bases/qsa-empty-splits.patch`.
