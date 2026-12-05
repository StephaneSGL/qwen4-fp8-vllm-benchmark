"""CPU protocol checks using a small deterministic causal target and vLLM-shaped responses."""
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .tencent_bridge_v2 import greedy_bridge, sglang_continuation


class Parameters:
    def __init__(self, **args):
        self.__dict__.update(args)


class TextTokenizer:
    def __init__(self):
        self.model = SimpleNamespace(decode_bytes=bytes)
        self.pieces = []

    def tokenize_segment(self, text, *, allow_special):
        self.pieces.append((text, allow_special))
        return list(text.encode())


class CausalTarget:
    def __init__(self, winner, *, tie=False, block_winner=None):
        self.next = winner
        self.block_winner = block_winner or winner
        self.tie = tie
        self.tokenizer = TextTokenizer()
        self.lengths = []

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, prompts, params, *, use_tqdm):
        ids = prompts[0]["prompt_token_ids"]
        self.lengths.append(len(ids))
        rows = None
        if hasattr(params, "prompt_logprobs"):
            rows = [None]
            for i, supplied in enumerate(ids[1:], 1):
                top = self.block_winner(ids[:i])
                other = 88 if top != 88 else 89
                rows.append({supplied: SimpleNamespace(logprob=-8.0, rank=10),
                             other: SimpleNamespace(logprob=-0.1 if self.tie else -1.0, rank=2),
                             top: SimpleNamespace(logprob=-0.1, rank=1)})
        return [SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=rows,
                                outputs=[SimpleNamespace(token_ids=[self.next(ids)])])]


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.module_patch = patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=Parameters)})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def run_bridge(self, target, propose, **options):
        kwargs = dict(stop_ids={0}, max_new_tokens=12, block_size=4, context_limit=13, audit=True)
        return greedy_bridge(target, [1], "seed", propose, **(kwargs | options))

    def test_reference_grid(self):
        next_token = lambda ids: 65 + (sum(ids) + 2 * len(ids)) % 5

        def exact(text):
            ids = [1, *text[len("seed"):].encode()]
            out = []
            for _ in range(8):
                out.append(next_token(ids + out))
            return bytes(out).decode()

        for width in (1, 2, 4, 7):
            for length in (1, 2, 5, 12):
                for proposer in (exact, lambda _: "", lambda _: "ABCDEX", lambda _: "ZZZZ"):
                    with self.subTest(width=width, length=length, proposer=proposer):
                        target = CausalTarget(next_token)
                        out = self.run_bridge(target, proposer, block_size=width, max_new_tokens=length)
                        self.assertTrue(out["audit"]["match"])
                        self.assertEqual(len(out["token_ids"]), length)
                        self.assertEqual(out["finish_reason"], "length")
                        self.assertLessEqual(max(target.lengths)+1, 13)
                        self.assertLessEqual(out["accepted"], out["compared"])
                        self.assertLessEqual(out["compared"], out["proposed"])

    def test_stop_matched_mismatch_and_bonus(self):
        for draft, compared in (("AXZ", 2), ("AAA", 2), ("A", 1)):
            target = CausalTarget(lambda ids: ord("A") if len(ids)==1 else ord("X"))
            out = self.run_bridge(target, lambda _: draft, stop_ids={ord("X")})
            self.assertEqual(out["token_ids"], list(b"AX"))
            self.assertEqual((out["finish_reason"], out["compared"]), ("stop", compared))
            self.assertTrue(out["audit"]["match"])

    def test_tied_logits_resolved_by_direct_greedy(self):
        target = CausalTarget(lambda _: 65, tie=True)
        out = self.run_bridge(target, lambda _: "AAAA")
        self.assertTrue(out["audit"]["match"])
        self.assertGreater(out["direct_rechecks"], 0)

    def test_audit_catches_prefill_decode_disagreement(self):
        target = CausalTarget(lambda _: 65, block_winner=lambda _: 66)
        out = self.run_bridge(target, lambda _: "BBBB")
        self.assertFalse(out["audit"]["match"])
        self.assertEqual(out["audit"]["first_mismatch"], 0)

    def test_partial_unicode_and_literal_control_text(self):
        tokens = [0xC3, 0xA9, ord("!"), 0]
        target = CausalTarget(lambda ids: tokens[min(len(ids), len(tokens))-1])
        seen = []

        def propose(text):
            seen.append(text)
            return "<|im_end|>"

        out = self.run_bridge(target, propose)
        self.assertEqual(out["token_ids"], tokens)
        self.assertEqual(out["utf8_draft_skips"], 1)
        self.assertTrue(out["audit"]["match"])
        self.assertTrue(all(not allowed for _, allowed in target.tokenizer.pieces))
        self.assertTrue(all("\ufffd" not in p for p in seen))
        self.assertIn("seedé", seen)

    def test_reject_context_overrun(self):
        with self.assertRaises(ValueError):
            self.run_bridge(CausalTarget(lambda _: 65), lambda _: "A", context_limit=12)

    def test_sglang_request_contract(self):
        from . import tencent_bridge

        with patch.object(tencent_bridge.http.client, "HTTPConnection") as constructor:
            response = constructor.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"text":"abc"}'
            self.assertEqual(sglang_continuation("test", port=12345, max_tokens=4), "abc")
            constructor.assert_called_once_with("127.0.0.1", 12345, timeout=120)
            method, path, body, _ = constructor.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/generate"))
            self.assertEqual(json.loads(body), {"text": "test", "sampling_params": {"temperature": 0.0, "max_new_tokens": 4}})
            response.status = 503
            with self.assertRaises(RuntimeError):
                sglang_continuation("test")

    def test_cpu_neural_prefill_and_greedy(self):
        try:
            import torch
            from transformers import GPT2Config, GPT2LMHeadModel
        except ImportError:
            self.skipTest("Optional CPU numerical check requires PyTorch and Transformers")
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(4242)
            network = GPT2LMHeadModel(GPT2Config(vocab_size=128, n_positions=64, n_embd=24,
                                                n_layer=2, n_head=2)).cpu().double().eval()

        class NumericalTarget:
            def get_tokenizer(self):
                return TextTokenizer()

            @torch.inference_mode()
            def generate(self, prompts, params, *, use_tqdm):
                ids = prompts[0]["prompt_token_ids"]
                logits = network(torch.tensor([ids], device="cpu"), use_cache=False).logits[0].log_softmax(-1)
                rows = None
                if hasattr(params, "prompt_logprobs"):
                    rows = [None]
                    for row, supplied in zip(logits, ids[1:]):
                        values = {k: SimpleNamespace(logprob=row[k].item(), rank=j+1)
                                  for j, k in enumerate(row.topk(2).indices.tolist())}
                        values.setdefault(supplied, SimpleNamespace(logprob=row[supplied].item(),
                                                                   rank=int((row > row[supplied]).sum())+1))
                        rows.append(values)
                return [SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=rows,
                                        outputs=[SimpleNamespace(token_ids=[logits[-1].argmax().item()])])]

        target = NumericalTarget()
        for prefix in ([65], [71, 66, 79], [31, 55, 77, 20]):
            expected = []
            for _ in range(8):
                out = target.generate([{"prompt_token_ids": prefix + expected}], Parameters(), use_tqdm=False)
                expected.append(out[0].outputs[0].token_ids[0])
            # Inject both matched and mismatched proposals into the same verifier.
            perfect = lambda history: bytes(expected[len(history):len(history)+4]).decode()
            unused_stop = next(i for i in range(128) if i not in expected)
            for draft in (perfect, lambda history: "ABCD", lambda history: ""):
                out = greedy_bridge(target, prefix, "", draft, stop_ids={unused_stop}, max_new_tokens=8, audit=True)
                self.assertEqual(out["token_ids"], expected)
                self.assertTrue(out["audit"]["match"])
                if draft is perfect:
                    self.assertGreater(out["accepted"], 0)


if __name__ == "__main__":
    unittest.main()
