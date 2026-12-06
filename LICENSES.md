# Licenses and attribution

Copyright 2026 StephaneSGL for the original contributions to this benchmark.

## Code

The original code in this repository is licensed under the [Apache License 2.0](./LICENSE). When redistributing the code, keep the applicable copyright and attribution notices, include the license, and mark modified files as required by its terms. See [NOTICE](./NOTICE).

## Documentation, figures and benchmark data

The original documentation, figures and benchmark data are licensed under [Creative Commons Attribution 4.0 International](./LICENSE-DATA), to the extent StephaneSGL holds the necessary rights. When sharing material covered by this license, give appropriate credit, link to the license, and indicate any changes, as required by its terms.

Suggested attribution: **StephaneSGL, Qwen4 FP8 on one RTX PRO 6000, 2026**, [github.com/StephaneSGL/qwen4-fp8-vllm-benchmark](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark), CC BY 4.0.

If you publish work based on these results, please also cite the benchmark using [CITATION.cff](./CITATION.cff). The citation file is a convenient reference; it does not add conditions to either license.

## Third-party materials

The included DFlash2 patch retains its own vLLM copyright notice and [Apache 2.0 license](./speculation_qwen4/LICENSE-APACHE-2.0.txt). The separate [Qwen model license](./licenses/Qwen4-model-LICENSE.txt) is included for reference. Model weights are not included; their terms, and any third-party rights, are unaffected by this repository's licenses. The pinned RadixArk DFlash2 head did not declare a license when checked.

The two llama.cpp diffs retain the upstream [MIT license and copyright notice](./analyses/llama-cpp/LICENSE). The FreeToken tables summarize measurements from the [attributed CC BY 4.0 dataset](./analyses/README.md). Source and license notes for the vLLM changes appear beside the [server patches](./studies/patches/README.md) and [stage archive](./stages/README.md).
