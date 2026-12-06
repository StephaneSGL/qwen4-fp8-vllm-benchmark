# Three additional experiments

**Qwen4 FP8 on an RTX PRO 6000.** The benchmark ran 384 requests of 64 output tokens on one card, in the order original, patched, patched, original. The three changes covered QSA memory, tokenization and PLE input preparation. On 27 of 32 cases with identical outputs on every pass, end-to-end throughput changed by +0.16% and decode throughput by -0.11%. The other five cases also varied between the two passes of the original engine. [Four-period run](https://huggingface.co/jobs/StephaneGSL/6b1449d3dccc34da945443f5)

**N-gram proposals in llama.cpp b13004.** In a CPU replay of 192 recorded Qwen4 responses, `map-k` used a two-token pattern with up to three proposals. It required 25,944 target positions in 16,429 rounds. The vLLM policy that skipped drafting on a miss required 27,568 positions in 15,916 rounds. Storing short keys in a local array cut proposer-loop time by 15.42% with identical decisions. In a 384-response replay, fixing majority-continuation selection in `map-k4v` saved 27 rounds at a threshold of one occurrence and added two at a threshold of three. These replays counted or timed CPU proposer decisions with no model weights loaded. [Proposer source at the tested revision](https://github.com/ggml-org/llama.cpp/blob/a105b192467c08611c1a00aec4f322bb947275ee/common/ngram-map.cpp)

**Granite's first arithmetic error.** Granite 3.1 1B-A400M Instruct generated three responses for each of 32 problems on CPU. Across the 16 held-out problems, a secondary parsing rule yielded 68 scorable assertions, including 45 first errors. The probe that used text, lengths and model confidence predicted the error with an AUROC of 0.568. Adding expert features from all 24 layers yielded 0.509, a change of -0.059 (95% interval -0.180 to +0.005). The stricter primary parsing rule retained only 14 test assertions. [IBM checkpoint used](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/tree/0da7a48b0276d500ce5922fd2b33944091fc6c09)

## SHA-256 hashes of the measurement files

```text
ed171e74fcc3394155b2ae6082bc498012c7d07029475e16f69e68bb16e49f8b  comparaison-mesuree.json
5109679f779bc9b1414bd6093b4b874a94f4d365fd22cf6669911a0633785998  comparaison-llama/mesures.json
937602053a902b1dc45356d60f23b44cdeb08eba71d1ce0b7b04290591f82c6b  llama-optim/mesures.json
407786299a1b1777bedc5f71ddb775dd788c7700c7f7b448c0cae539012abbf5  llama-majorite/comparaison.json
ae8be1e60425c68d3f339afdc64742a9919e880f85f99ff6b1fd484a9a7fc071  resultats-separees.json
```
