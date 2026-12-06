# Qwen4-35B-A3B FP8 on the RTX PRO 6000

On 32 prompts with one active request and exactly 64 output tokens, skipping unusable n-gram drafts raised synchronous throughput from **116.94 to 132.15 tokens/s**. With natural stopping, the same configuration can speed up repeated requests and slow down the first pass. Both the traffic pattern and the task's acceptance criteria matter when choosing a profile.

All three experiments used an NVIDIA RTX PRO 6000 Blackwell Server Edition, 33 FP8 safetensors shards, vLLM `0.1.dev26393+gf247de72b` and an 8,192-token maximum context. Throughput is the number of output tokens divided by the sum of request durations after warmup. The first and repeat passes used the same 32 prompts, with natural stopping or a 256-token cap. The fixed-length phase required 64 output tokens per request. [Checkpoint and revision](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63) · [Image and source measurement hashes](data/provenance.json)

## 1. Fourteen server configurations

Sixteen server starts covered 12 combinations of expert backend, decoding and prefix cache, plus two configurations with the tokenizer, QSA and PLE patches. The baseline and profile `111` each ran twice. Each period contained 96 requests. For repeated profiles, the table reports the median of the two period throughputs.

| Profile | First pass (tok/s) | Repeat (tok/s) | Fixed 64 tokens (tok/s) | Median time to first token, fixed 64 (ms) | First-pass tasks accepted |
|---|---:|---:|---:|---:|---:|
| Baseline (`000`) | 130.9 | 135.8 | 123.2 | 101.4 | 17/28 in both baseline periods |
| Triton only (`100`) | 123.6 | 144.6 | 131.1 | 90.7 | 17/28 |
| Earlier patches only (`000p`) | 131.0 | 136.1 | 123.5 | 100.4 | 17/28 |
| Triton, three proposals and a 128-token prefix-cache grid (`111`) | 107.2 | 141.7 | 143.3 | 91.9 | 17/28 in both periods |
| All six settings (`111p`) | 108.5 | 143.3 | 143.6 | 91.1 | 16/28 |

The first character selects the expert backend (`0` automatic, `1` Triton). The second selects drafting (`0` off, `1` three GPU n-gram proposals). The third selects prefix caching (`0` off, `s` standard, `1` a 128-token grid). The suffix `p` enables all three patches. The fastest configurations observed were `00s` on the first pass (**136.4 tok/s**), `10s` on repeated prompts (**147.1 tok/s**) and `11s` at 64 tokens (**145.0 tok/s**). With natural stopping, the ranking also depends on what each configuration generated.

## 2. Patches for stages 01, 31 and 34

The server used profile `11s`. The eight periods ran in the order baseline, 01, 31, 34, 34, 31, 01, baseline. Each candidate was compared with the baseline on the same side of the sequence. Each fixed-length comparison included 32 requests per period.

| Stage | Measured effect | Throughput change at 64 tokens, by comparison |
|---|---|---:|
| 01 - Remap weight names | With the weights already on disk, model loading fell from 27.466 to 26.913 s and from 27.279 to 27.080 s. | -0.36%, +0.12% |
| 31 - Look up an n-gram | The original kernel was faster on five of six CUDA input distributions. For a 7,305-token history drawn from an alphabet of 16, median times were 1.741 µs per launch for the original and 1.732 µs for the patch. | +0.41%, +0.84% |
| 34 - Reuse immutable lexer tables | At 64 tokens, median paired latency fell by 1.00 and 4.03 ms. Repeat-pass throughput with natural stopping changed by +1.46% and -0.55%. | +0.34%, +0.72% |

At 64 tokens the final baseline's throughput was 0.18% below the first baseline's. The stage 31 kernel test alternated 20 pairs per distribution, with 100 CUDA launches per graph. The JSON contains the timing samples, all six server comparisons and counts of matching responses for each pair of periods. It records token identity, content and stop reason. [Paired results and CUDA samples](data/resultats-rtx.json)

## 3. Skipping n-gram proposals on a miss

When the scheduler found no usable draft, the patched server could verify one position instead of four. Nine periods covered five modes. The unmodified asynchronous n-gram baseline ran once, in the middle of the sequence. Each of the other four modes ran twice. Throughput pools all requests for a given mode.

| Mode | First pass (tok/s) | Repeat (tok/s) | Fixed 64 tokens (tok/s) | Eight additional prompts (tok/s) |
|---|---:|---:|---:|---:|
| Ordinary synchronous decoding | 102.68 | 114.49 | 107.48 | 101.48 |
| Original synchronous n-grams | 100.99 | 110.67 | 116.94 | 102.16 |
| Patched synchronous n-grams | 114.63 | 127.82 | 132.15 | 112.69 |
| Original asynchronous n-grams | 124.32 | 139.45 | 142.29 | 124.20 |
| Patched asynchronous n-grams | 133.08 | 150.70 | 156.94 | 131.14 |

For 19 prompts, tokens, text and stop reason matched across all four synchronous fixed-length periods. On those prompts, abstention cut total time by **8.14%**. Both synchronous n-gram modes passed **16/28** tasks on the first pass and **17/28** on repeat. In asynchronous mode, fixed-length throughput rose from 142.29 to 156.94 tokens/s. With natural stopping, the patch added an explanation where a single Python expression was required, and the scores fell to **15/28** and **16/28**. The eight additional prompts required JSON only. All five modes failed that format requirement on all eight prompts.

## Recalculating throughput

The **3,240 measurements** in the CSV include 1,536 from the configuration matrix, 768 from stage comparisons and 936 from the abstention experiment. Each row includes token counts, time to first token and total duration in milliseconds. The field `cas` identifies the same input across periods. In `reussite`, 1 means the validator accepted the output, 0 means it rejected it and a blank cell means no verdict was available. The CSV excludes warmup and diagnostic calls. With Python 3 and NumPy installed, run `python3 studies/verifier.py` from the repository root to check the recorded values. [Per-request measurements](data/mesures-rtx.csv) · [Verification code](verifier.py)

The patches include the order of application and hashes of the modified sources. [vLLM and DFlash2 benchmark patches](patches/README.md)

[Field definitions for the archived request data](data-fields.md#rtx-requests)
