"""Experimental greedy text decoding across two independently loaded, frozen models."""

import http.client
import json
import time


def sglang_continuation(prefix, *, port=30000, max_tokens=8):
    """Request raw text from a local Qwen3-8B + Tencent DSpine SGLang server."""
    data = json.dumps({
        "text": prefix,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_tokens},
    }).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", "/generate", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read(1024 * 1024 + 1)
        if response.status != 200 or len(body) > 1024 * 1024:
            raise RuntimeError(f"SGLang HTTP {response.status}, {len(body)} bytes")
        continuation = json.loads(body)["text"]
        if not isinstance(continuation, str):
            raise TypeError("SGLang did not return text")
        return continuation
    finally:
        conn.close()


def greedy_bridge(target, prompt_ids, draft_prompt, propose, *, stop_ids,
                  max_new_tokens=64, block_size=7, context_limit=4096):
    """Use a prepared text-only Qwen4 vLLM instance with neutral greedy sampling.

    prompt_ids and draft_prompt are the same request rendered by each model's
    own template. stop_ids includes the target's EOS and chat terminators.
    No target token is copied from the text without target verification.
    """
    from vllm import SamplingParams

    prefix = list(prompt_ids)
    stop_ids = set(stop_ids)
    if not prefix or not stop_ids or max_new_tokens < 1 or block_size < 1:
        raise ValueError("Provide a nonempty prompt, stop IDs and positive limits")
    if len(prefix) + max_new_tokens > context_limit:
        raise ValueError("Requested continuation exceeds the target context limit")

    tokenizer = target.get_tokenizer()
    generated = []
    proposed = accepted = rounds = 0
    draft_seconds = target_seconds = 0.0
    greedy = SamplingParams(temperature=0, max_tokens=1, detokenize=False,
                            ignore_eos=True, repetition_penalty=1.0)
    score = SamplingParams(temperature=0, max_tokens=1, detokenize=False,
                           ignore_eos=True, repetition_penalty=1.0, prompt_logprobs=2)

    def target_pass(ids, params):
        nonlocal target_seconds
        begin = time.monotonic()
        batch = target.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        target_seconds += time.monotonic() - begin
        output = batch[0]
        if list(output.prompt_token_ids) != ids or len(output.outputs[0].token_ids) != 1:
            raise RuntimeError("Unexpected target prompt or output width")
        return output

    while len(generated) < max_new_tokens:
        rounds += 1
        available = max_new_tokens - len(generated)
        width = min(block_size, available - 1)
        candidates = []
        if width:
            begin = time.monotonic()
            suffix = tokenizer.decode(generated, skip_special_tokens=False)
            text = propose(draft_prompt + suffix)
            candidates = tokenizer.encode(text, add_special_tokens=False)[:width]
            draft_seconds += time.monotonic() - begin
        proposed += len(candidates)
        history = prefix + generated
        check = target_pass(history + candidates, score if candidates else greedy)
        chosen = []
        mismatch = False
        for index, candidate_id in enumerate(candidates):
            row = check.prompt_logprobs[len(history) + index]
            if not row:
                raise RuntimeError("Missing target prompt logprobs")
            top = sorted(row.items(), key=lambda item: item[1].logprob, reverse=True)
            if len(top) < 2:
                raise RuntimeError("Two target log probabilities are required")
            if top[0][1].logprob == top[1][1].logprob:
                direct = target_pass(history + chosen, greedy)
                winner = direct.outputs[0].token_ids[0]
            else:
                winner = top[0][0]
            chosen.append(winner)
            if candidate_id != winner:
                mismatch = True
                break
            accepted += 1
            if winner in stop_ids:
                break
        if not mismatch and (not chosen or chosen[-1] not in stop_ids):
            chosen.append(check.outputs[0].token_ids[0])
        generated.extend(chosen)
        if chosen[-1] in stop_ids:
            break
    return {
        "token_ids": generated, "proposed": proposed, "accepted": accepted,
        "rounds": rounds, "draft_seconds": draft_seconds, "target_seconds": target_seconds,
    }
