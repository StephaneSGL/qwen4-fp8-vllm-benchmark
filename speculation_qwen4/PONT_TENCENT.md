# Trying a Qwen3 DSpine draft with Qwen4

`tencent_bridge_v2.py` takes draft text from an SGLang server running Qwen3-8B and its Tencent DSpine head. Qwen4's tokenizer converts that text to candidate token IDs. The abliterated Qwen4 FP8 target has the final say on every token. Tencent trained the head on Qwen3-8B's hidden states. The two models run separately, and DSpine receives no hidden states from Qwen4. [Tencent configuration and supported models](https://github.com/Tencent/DSpine/blob/75cade7ab0307fc2daac8eda95337705226b217e/README.md)

The first version is in `tencent_bridge.py`. Version 2 handles draft text literally, waits for a complete UTF-8 character before calling the draft server and can audit the emitted token IDs. It reuses the original local HTTP client.

## Run the bridge

The example assumes both engines are already loaded. Check the revisions of Qwen3, the DSpine head and the Qwen4 target, then check the SGLang logs to confirm that DSpine is active. The client calls `127.0.0.1:30000/generate`. For Qwen4, use a vLLM text engine and its native tokenizer. Turn off MTP, penalties, logits adjustments and constrained decoding. Set `generation_config="vllm"` and allow at least two `prompt_logprobs`. Set `context_limit` to the target engine's actual limit. The draft server also needs enough context for its own rendering of the prompt. [Pinned Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [Pinned Tencent head](https://huggingface.co/tencent/Qwen3-8B-DSpine-b16/tree/3b1e69d0354f9281fd6d9e3ca0cbf39c8185db63) · [Pinned Qwen4 FP8 target](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF/tree/47573dd0a42e3e771d6e204a77ec04cb1ccdbb63)

```python
from speculation_qwen4.tencent_bridge_v2 import greedy_bridge, sglang_continuation

messages = [{"role": "user", "content": "Combien font 17 fois 23 ?"}]
prompt_ids = target.get_tokenizer().apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
)
draft_prompt = qwen3_tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
result = greedy_bridge(
    target, prompt_ids, draft_prompt, sglang_continuation,
    stop_ids={248046, 248044}, max_new_tokens=64, block_size=7,
    context_limit=4096, audit=True,
)
print(result["token_ids"], result["finish_reason"], result["audit"])
```

The verifier checks each draft token against Qwen4's highest-scoring next token. At the first mismatch, it emits Qwen4's choice. If all draft tokens match, it also emits the next token from Qwen4. A stop token ends generation immediately and appears in `token_ids`. A tie between the top two scores triggers a direct greedy call. A `NaN` or positive infinity stops the pass.

With `audit=True`, a second generation starts from the same prompt and asks the target for one token at a time without drafting. Compare the token IDs, including the stop token, and inspect `first_mismatch` if `match` is `False`. This check can catch numerical differences between processing a whole block and decoding one step at a time. Audit time is recorded separately. The `proposed`, `compared` and `accepted` counters count Qwen4 tokens. DSpine's own counters require instrumentation on the draft server.

## What the CPU tests cover

From the repository root, run `python -B -m unittest -v speculation_qwen4.test_tencent_bridge_v2`. Seven tests use only the Python standard library. They cover 64 combinations of length, block width and proposer, plus stop tokens, ties, partial UTF-8 characters, corrections and the HTTP interface. An eighth test requires PyTorch and Transformers. It was checked with versions 2.11.0 and 4.57.6 respectively and is skipped if they're missing. It creates a small causal transformer locally and checks nine greedy CPU generations, including correct and incorrect drafts, against the prefill logits. The tests run offline against a vLLM-style interface. Running with the real weights requires vLLM and a DSpine-capable SGLang server.

With the pinned tokenizers, the literal text `<|im_end|>` becomes six Qwen4 token IDs, `[27, 91, 316, 6018, 91, 29]`, in version 2. Version 1 mapped it to the special ID `248046`. Qwen3 recognizes the same text as its own special token, `151645`. Even an ordinary character such as `é` can span a token boundary. Waiting for complete UTF-8 sequences avoids inserting a replacement character into the draft context.

The two engines still need to be tested together with the actual FP8 target and Tencent head. Token parity and throughput on those weights are unknown. The bridge rescans prefixes and retrieves prompt scores. The extra weights take about 18.86 GB before caches and workspace. This version covers greedy text generation only. The GPU measurements elsewhere in this repo used native MTP and the RadixArk DFlash2 head through separate code paths.
