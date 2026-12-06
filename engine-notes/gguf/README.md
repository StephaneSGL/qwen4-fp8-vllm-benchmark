# GGUF compatibility and the external MTP block

## llama.cpp b13004 on CPU

We ran the official server and a rebuilt variant on a small Qwen4 architecture with random weights (seed 42). Both completed eight requests in each of four profiles: ordinary decoding, n-gram drafting, a Q8 key/value cache and prefix reuse. In the n-gram profile, each server proposed 344 tokens and accepted all 344. A second random-weight GGUF included a multi-token prediction (MTP) block. The official server completed eight requests and accepted **0 of 5,118 proposals**. These counts establish that the speculation code ran. The weights were synthetic, so the acceptance rate of the trained head remains unknown. [Official server](smoke_qwen4_synthetic_official_result.json) · [Rebuilt server](smoke_qwen4_synthetic_patched_result.json) · [Synthetic MTP block](smoke_qwen4_mtp_synthetic_result.json)

A separate tiny model completed eight requests in each of the baseline, n-gram and prefix profiles. The Q8 profile failed to start with that model geometry. With SmolLM2-135M, the server generated eight tokens using Q8 for both keys and values. The experimental patch replaces a backend event wait with host-side synchronization. The CPU runs leave its behavior under CUDA and its throughput on Qwen4-35B open. [Tiny-model results](smoke_optimized_result.json) · [SmolLM2 results](smoke_kv_compatible_result.json) · [llama.cpp patch](qwen4-mtp-host-sync-candidate.patch) · [MIT license](../../analyses/llama-cpp/LICENSE)

## PolyStrata and the community GGUF checkpoint

Reading the first 16 MiB of each file exposed the descriptors of 882 tensors in the target model and 32 in the separate MTP head. The target's geometry has 40 layer entries and the external file has 41. The first 40 match. The last block is non-recurrent and has a compression factor of **4**. The C++ helper checks the shared entries and reads the last block's two parameters from the external file. The published hashes identify the header excerpts. Loading the weights and running inference with this pair in PolyStrata remain unverified. [Header results](polystrata-geometry.json) · [PolyStrata revision](https://github.com/simplexai-labs/PolyStrata/tree/df2c3ff3002cd8af4c914c7fe4ee21379a5210d3) · [Model revision](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63)

To check supported geometries and error cases, run the following from this directory.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -pedantic test_external_mtp_geometry.cpp -o test_geometry
./test_geometry
```

The llama.cpp patch retains the project's [MIT license](../../analyses/llama-cpp/LICENSE).
