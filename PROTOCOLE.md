# Benchmarking the abliterated FP8 Qwen4 on an RTX PRO 6000

I ran this text inference benchmark with vLLM on a 96 GB NVIDIA RTX PRO 6000 Blackwell. I compared decoding configurations by their throughput, time to first visible text, and number of tasks passed. The checkpoint's publisher describes it as "abliterated." The worker checks file hashes before inference so that each run can be traced to the same checkpoint. The tasks cover reasoning, code, use of context, and tool calls.

The results include measurements for individual requests and scores for individual tasks. [Results and limitations](results/README.md)

## Pinned versions

| Component | Version or identifier |
|---|---|
| Target with native FP8 weights | `miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF` at `47573dd0a42e3e771d6e204a77ec04cb1ccdbb63` |
| File inventory | 33 safetensors shards totaling 60,165,545,258 bytes, plus 12 configuration, tokenizer, index, and provenance files. `model_metadata.json` lists the size and SHA-256 of each file. |
| Linux amd64 image | `vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae` |
| vLLM version reported by the image | `0.1.dev26393+gf247de72b` |
| Experimental DFlash2 head | `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. The BF16 weight file is 790,326,352 bytes. |
| DFlash2 patch | `tonyd2wild/Qwen4-35B-A3B-RTX3090` at `f096eabd229052461170fb5c08299ec042713146`. The diff's SHA-256 starts with `1383a994073a`. |

The target repository also contains GGUF files. The worker selects the safetensors shards listed in the weight index. For the last profile, it downloads the DFlash2 head and applies the patch to a copy of the vLLM package. It verifies both source files before and after applying the patch. [Abliterated checkpoint](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63) · [Official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) · [vLLM recipe for this GPU](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000&frontend=python)

## Reproducing the benchmark

Run the following commands from this directory. The local checks need Python 3.12 and `sha256sum`. The final test starts a temporary HTTP server on the loopback interface. All four commands run locally.

```bash
sha256sum -c SHA256SUMS
python3 -B reproduce.py
python3 -B -m unittest -v test_vllm_worker_prefix_long
python3 -B quality_evaluation/smoke.py
```

`reproduce.py` reconstructs the argument vector, both ZIP archives, and the metadata sent to the worker. It stops if the rebuilt command differs from the expected SHA-256, `c6d30dfcaa6961f0d7c01adcf0cacb5f60abdc01a4c54f4b6edc304c23a86219`. The CPU tests use fixtures to check the protocol and its grading rules.

Run `python3 -B reproduce.py --print-job-spec` to print the portable arguments for `HfApi.run_job`. The Hugging Face Job specification requests one `rtx-pro-6000`, one attempt, and a provider timeout of 100 minutes. You choose the account, check the current rate, and submit the Job separately. The package contains no account credentials.

To run the benchmark on a machine with Docker and the NVIDIA driver installed, use the command below from this directory. It uses the GPU, downloads the image and weights, and writes the log to the current directory. Allow at least 80 GB of free space for temporary files, in addition to the image itself. The worker checks free space, GPU identity, CUDA availability, and a BF16 computation before it downloads the weights. Its time limit is 95 minutes.

```bash
IMAGE='vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae'
docker run --rm --gpus 'device=0' --ipc=host \
  --env HF_JOB_IMAGE="$IMAGE" --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$PWD,dst=/experiment,readonly" \
  --workdir /experiment --entrypoint python3 "$IMAGE" \
  -B reproduce.py --execute > benchmark.log 2>&1
```

The free space must be available to the container's temporary cache. Mount a separate volume at `/tmp` to use another disk. A run can return a nonzero exit code when a later profile fails after earlier profiles have finished. You can still analyze the observations in the log. Run `python3 -B reproduce.py --summarize benchmark.log > summary.json` to generate a local summary. The collector checks results against the recorded traces and reports coverage separately for the main measurements and the validation tasks. The `results/` directory holds the verified summaries for this release.

## Reproducing the DFlash2 comparison with a BF16 control

The six-profile run stopped while preparing the DFlash2 head. In `vllm_dflash_trial.py`, the call to `event` passes the argument `name` twice, once for the event type and once for the downloaded file. Python raises a `TypeError` before the DFlash2 server starts. That run produced measurements for five profiles.

For the paired run, I used `vllm_worker_dflash_pair.py` and the corrected module `vllm_dflash_trial_bf16.py`. The worker runs `reference_bf16` first, followed by `dflash2_bf16`. Both servers request **1,152-token attention blocks**, an `auto` KV cache, BF16 computation, the same FP8 indexer, and disabled prefix caching. The block size is divisible by 12, the QSA ring capacity with seven proposed tokens, and by 64. The BF16 reference in the earlier run used blocks of 1,088 tokens. Use the paired run's control for the throughput comparison. Both profiles use the same FP8 target, two warmups, eight timed requests, and two prompt conditions for the seven tuning tasks and eleven validation tasks.

These commands check the archives and run the CPU tests offline with the Python standard library. They require no account.

```bash
python3 -B reproduce_dflash_pair.py
python3 -B -m unittest -v test_vllm_worker_dflash_pair test_vllm_dflash_trial_bf16
python3 -B reproduce_dflash_pair.py --print-job-spec > pair-job-spec.json
```

| BF16 pair artifact | SHA-256 |
|---|---|
| Full argument vector | `81b9428c04aa55c917d6ad7ff3c6e078b8d6d455d698b6855e472a6b420c5dd9` |
| Worker | `c144df97607b69bd818ae174e3ebd8e08492317707515f0b6db24b0cd7ddcd88` |
| Corrected DFlash2 module | `0c7bf1f77c38d5cfda28f9a19457a04266d24b19feccb0f8fc2fd305cd2b1794` |
| ZIP archive of the module, patch, and patch license | `c6349802a908428e4f1352a12b03d3840fd0fe619ea5df8a4b8882399e0f2730` |

For a GPU run, use the Docker command above with `-B reproduce_dflash_pair.py --execute > pair.log 2>&1` on its last line. The public downloads require network access. The provider timeout is 40 minutes and the worker limit is 38 minutes. Within that shared budget, the worker allows up to 15 minutes to transfer and verify the target weights and up to 7 minutes for DFlash2 preparation. To check the log, run `python3 -B reproduce_dflash_pair.py --summarize pair.log > pair-summary.json`. The collector verifies the speculative decoding counters and flags any increase in attention block size reported by the engine. It reports separately which main measurements and validation arms finished.

## Protocol and interpretation

| Profile | Target KV cache | Decoding and prefix reuse |
|---|---|---|
| `reference` | NVFP4 | Standard decoding, prefix caching disabled |
| `mtp` | NVFP4 | Native MTP with three proposed tokens |
| `prefix` | NVFP4 | Prefix caching enabled |
| `mtp_prefix` | NVFP4 | Native MTP and prefix caching enabled |
| `reference_bf16` | `auto` with BF16 computation | Matched DFlash2 control |
| `dflash2_bf16` | `auto` with BF16 computation | Seven DFlash2 proposals, BF16 draft cache |

All six profiles use the same FP8 target weights, an FP8 indexer, and an 8,192-token context window. The last two request `--dtype bfloat16 --kv-cache-dtype auto`. Record the cache dtype the engine actually selected and the completion status of both profiles. To measure the effect of DFlash2, compare these two arms with each other.

The worker runs each of the four performance questions twice, in a fixed order. With the pinned tokenizer on CPU, the questions shared a prefix of 4,908 tokens. Their total input lengths were 4,948, 4,951, 4,945, and 4,952 tokens. The worker checks those prefixes with each server before timing requests. Two separate warmup requests use inputs of comparable length and generate exactly 256 tokens each. For every timed request, the worker records generated tokens, the reason generation stopped, and the time to first visible text. Use both elapsed time and output length when comparing whole requests. End-to-end throughput includes prefill. The counters for proposed and accepted tokens measure speculative decoding activity. The prefix counters measure cache reuse.

`quality_evaluation/` contains the original tasks and their grading rules. Each profile is scheduled to run seven tuning tasks followed by eleven separate validation tasks. I used the original prompt for one condition and added the same formatting instruction for the other. Both sets use seed 1701, temperature zero, and up to 512 output tokens per call. Each score belongs to a particular profile, prompt condition, and task set. Keep the validation set independent of profile selection. A time limit can interrupt validation. The task set is small and covers text, code, and tool use under the conditions of this run. The protocol did not test Tencent DSpine. [Tencent DSpine repository](https://github.com/Tencent/DSpine/tree/75cade7ab0307fc2daac8eda95337705226b217e)

I explored the Tencent bridge separately. Its CPU tests cover tokenizer conversion and a comparison using a small transformer. The two full engines have yet to run together with their actual weights, so there is no measured throughput for the bridge. It sits outside the six profiles above. [Tencent bridge prototype](speculation_qwen4/PONT_TENCENT.md)

## Licenses and citation

The included DFlash2 diff is published under Apache-2.0. The vLLM attribution header and the license in `speculation_qwen4/LICENSE-APACHE-2.0.txt` are included. The target weights repository declares Apache-2.0. The license text from the pinned revision is in `licenses/Qwen4-model-LICENSE.txt`. The RadixArk model card did not list a license for its draft head when I checked. Each GPU run downloads the weights from their source. The original code is licensed under Apache 2.0; the original documentation, figures and benchmark data are licensed under CC BY 4.0, with attribution to StephaneSGL. See [LICENSES.md](./LICENSES.md) and [CITATION.cff](./CITATION.cff). [Published diff](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090/blob/f096eabd229052461170fb5c08299ec042713146/patches/qwen4_dflash2_taps.diff) · [Target model license](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/blob/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63/LICENSE) · [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/README.md)

When citing a measurement, include the protocol title, command SHA-256, checkpoint revision, image manifest, GPU model, and profile. For a quality score, also give the prompt condition, task set, and number of tasks completed. Credit Qwen for the original model, miaomiao1233 for its abliterated FP8 variant, and vLLM for the inference engine. For the DFlash2 profile, credit RadixArk for the head and tonyd2wild for the patch. [Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [vLLM technical article](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html)
