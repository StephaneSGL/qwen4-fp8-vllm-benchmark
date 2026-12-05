"""Experimental, text-only bridge from an external drafter to greedy Qwen4."""
import math
import time

from .tencent_bridge import sglang_continuation

__all__ = ["greedy_bridge", "sglang_continuation"]


def _literal_candidates(tokenizer, text):
    if not isinstance(text, str):
        raise TypeError("The proposer must return a text continuation")
    # Qwen4's native segment encoder treats role markers in content as text.
    # add_special_tokens=False alone only controls automatic special tokens.
    native = getattr(tokenizer, "tokenize_segment", None)
    if native is None:
        raise TypeError("The target tokenizer must expose the native Qwen4 tokenize_segment method")
    return native(text, allow_special=False)


def _draft_suffix(tokenizer, generated):
    # A Qwen4 token can end inside a UTF-8 character. Let the target finish
    # it before sharing text with a model that uses a different vocabulary.
    try:
        return tokenizer.model.decode_bytes(generated).decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def _ranked_winner(row):
    if not row or len(row) < 2:
        return None
    top = sorted(row, key=lambda token: row[token].logprob, reverse=True)
    if any(not math.isfinite(item.logprob) and item.logprob != -math.inf for item in row.values()):
        raise ValueError("Non-finite target score in prompt_logprobs")
    best, second = top[:2]
    if row[best].logprob == row[second].logprob or getattr(row[best], "rank", None) not in (1, None):
        return None
    return best


def greedy_bridge(target, prompt_ids, draft_prompt, propose, *, stop_ids, max_new_tokens=64,
                  block_size=7, context_limit=4096, audit=False):
    """Return target token IDs, including its terminating token if one is produced.

    With audit=True also run one ordinary one-token target pass per generated
    position, starting from the original prompt, then compare the two sequences.
    The audit's wall time is reported separately from the bridge.
    """
    from vllm import SamplingParams

    prefix, stops = list(prompt_ids), set(stop_ids)
    if not prefix or not stops or any(type(i) is not int or i < 0 for i in [*prefix, *stops]):
        raise ValueError("Provide a nonempty prompt and valid target stop IDs")
    if any(type(n) is not int or n < 1 for n in (max_new_tokens, block_size, context_limit)):
        raise ValueError("Token budgets must be positive integers")
    if len(prefix) + max_new_tokens > context_limit:
        raise ValueError("Requested continuation exceeds the target context limit")
    if not isinstance(draft_prompt, str):
        raise TypeError("The draft prompt must be the Qwen3 template rendered as text")

    tokenizer = target.get_tokenizer()
    options = dict(temperature=0, max_tokens=1, detokenize=False, ignore_eos=True, repetition_penalty=1.0)
    greedy = SamplingParams(**options)
    scoring = SamplingParams(**options, prompt_logprobs=2)

    def run_target(ids, params):
        outputs = target.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        if len(outputs) != 1 or len(outputs[0].outputs) != 1 or list(outputs[0].prompt_token_ids) != ids:
            raise RuntimeError("vLLM returned an unexpected prompt or number of outputs")
        tokens = outputs[0].outputs[0].token_ids
        if len(tokens) != 1 or type(tokens[0]) is not int or tokens[0] < 0:
            raise RuntimeError("Expected one generated target token")
        return outputs[0], tokens[0]

    generated = []
    rounds = proposed = accepted = compared = rechecks = partial_utf8 = 0
    target_seconds = draft_seconds = 0.0
    started = time.monotonic()
    while len(generated) < max_new_tokens:
        rounds += 1
        width = min(block_size, max_new_tokens - len(generated) - 1)
        candidates = []
        if width:
            t = time.monotonic()
            suffix = _draft_suffix(tokenizer, generated)
            if suffix is None:
                partial_utf8 += 1
            else:
                candidates = _literal_candidates(tokenizer, propose(draft_prompt + suffix))[:width]
            draft_seconds += time.monotonic() - t
        proposed += len(candidates)
        history = prefix + generated
        t = time.monotonic()
        scored_ids = history + candidates
        output, bonus = run_target(scored_ids, scoring if candidates else greedy)
        if candidates and (output.prompt_logprobs is None or len(output.prompt_logprobs) != len(scored_ids)):
            raise RuntimeError("vLLM returned misaligned prompt log probabilities")
        chosen = []
        for i, candidate in enumerate(candidates):
            winner = _ranked_winner(output.prompt_logprobs[len(history) + i])
            if winner is None:
                rechecks += 1
                _, winner = run_target(history + chosen, greedy)
            compared += 1
            chosen.append(winner)
            if winner != candidate:
                break
            accepted += 1
            if winner in stops:
                break
        else:
            # All candidates matched. A stop inside the block exits via break.
            chosen.append(bonus)
        target_seconds += time.monotonic() - t
        generated.extend(chosen)
        if generated[-1] in stops:
            break
    result = {
        "token_ids": generated, "finish_reason": "stop" if generated[-1] in stops else "length",
        "rounds": rounds, "proposed": proposed, "compared": compared, "accepted": accepted,
        "direct_rechecks": rechecks, "utf8_draft_skips": partial_utf8, "target_calls": rounds + rechecks,
        "draft_seconds": draft_seconds, "target_seconds": target_seconds, "elapsed_s": time.monotonic() - started,
    }
    if audit:
        t = time.monotonic()
        baseline = []
        while len(baseline) < max_new_tokens:
            _, token = run_target(prefix + baseline, greedy)
            baseline.append(token)
            if token in stops:
                break
        shared = next((i for i, pair in enumerate(zip(generated, baseline)) if pair[0] != pair[1]),
                      min(len(generated), len(baseline)))
        result["audit"] = {"match": baseline == generated, "baseline_token_ids": baseline,
                           "first_mismatch": None if baseline == generated else shared,
                           "target_calls": len(baseline), "elapsed_s": time.monotonic() - t}
    return result
