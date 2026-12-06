# Patches used in the RTX PRO 6000 experiments

The five vLLM patches target `0.1.dev26393+gf247de72b`. The manifest records the image digest, the SHA-256 of each diff and each source file's hash before and after applying it. In the manifest, `correctifs` lists patches and `fichiers` lists source files. Each file has a hash before (`avant`) and after (`apres`) the patch. All five patches applied with fuzz disabled. The patched modules compiled as Python and their hashes matched the versions used in the experiments. [Source hashes](sources.json) · [Server measurements](../serveur.md)

| Patch | Starting point and effect |
|---|---|
| [Stage 01 - filter weight names](01-remap-qsa.patch) | Starts from the original source. Filters weight names that need QSA remapping at load time. |
| [Stage 31 - scan n-grams](31-scan-ngram.patch) | Starts from the original source. Reduces token comparisons in the n-gram lookup kernel. It ran slower than the original on five of six timed CUDA input distributions. |
| [Stage 34 - reuse lexer tables](34-lexeur.patch) | Starts from the original source. Shares immutable lexer tables across stream parsers. |
| [Abstain on an n-gram miss](abstention.patch) | Starts from the original source. The scheduler can switch from three proposals to zero when the suffix has no known continuation. |
| [Skip the proposer launch](saute-proposeur.patch) | Applies on top of the abstention patch. In asynchronous mode it skips proposer launches when the scheduler has already requested zero draft tokens. |
| [Fix the DFlash2 benchmark logger](capture-nom.patch) | Applies to the agent benchmark worker. Fixes a collision between a logging parameter and the file field `name` during DFlash2 setup. |

The individual stage 01, 31 and 34 experiments each started from the original source. In the combined agent benchmark, the base set of changes included stages 01 and 34 plus n-gram abstention. The `combo` arm added launch skipping. The DFlash2 arm used the integration patch in this repository. We checked the bodies and signatures of the patched `capture` and `event` logging functions against the recovery worker that ran the four DFlash2 episodes. [DFlash2 integration](../../speculation_qwen4/qwen4_dflash2_taps.diff)

## Applying abstention and launch skipping

Set `PATCH_DIR` to the absolute path of this directory. From the root of a copy of the pinned source containing `vllm/`, apply the two patches in this order.

```bash
patch --batch --forward --fuzz=0 -p1 < "$PATCH_DIR/abstention.patch"
patch --batch --forward --fuzz=0 -p1 < "$PATCH_DIR/saute-proposeur.patch"
```

The speculative-decoding configuration uses `ngram_abstain_on_miss=true` with the `ngram` or `ngram_gpu` method, a fixed width, `--max-num-seqs 1` and a single pipeline stage. Asynchronous mode also requires `ngram_abstain_with_lag=true`. The server trials used three draft tokens. The [server study](../serveur.md) lists separate timings and task scores for synchronous and asynchronous operation.

## Attribution

The upstream vLLM files carry the notice "Copyright contributors to the vLLM project" and the Apache 2.0 license. The diffs identify the changes made for these experiments. The benchmark code is also distributed under Apache 2.0. [Code license](../../LICENSE)
