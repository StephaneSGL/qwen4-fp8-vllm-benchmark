import io
import json
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

import vllm_worker_prefix_long as worker


class PrefixProtocol(unittest.TestCase):
    def prepare(self, profile='reference', reference=None, shared=4908, extra=0):
        def tokenize(req, timeout):
            chat = json.loads(req.data)
            self.assertEqual(req.full_url, worker.BASE + '/tokenize')
            self.assertEqual(chat['chat_template_kwargs'], {'enable_thinking': False, 'reasoning_effort': 'off'})
            index = [question for _, question in worker.QUESTIONS].index(chat['messages'][1]['content'])
            ids = [12] * shared + [index + extra]
            return io.BytesIO(json.dumps({'tokens': ids, 'count': len(ids), 'max_model_len': 8192}).encode())
        with patch.object(worker.LOCAL_HTTP, 'open', side_effect=tokenize), patch.object(worker, 'emit'):
            return worker.prepare_inputs(profile, reference if reference is not None else {})

    def test_counts_the_common_token_ids_and_allows_only_matched_inputs(self):
        reference = {}
        _, signature, common = self.prepare(reference=reference)
        self.assertEqual(len(common), 4908)
        self.assertEqual(signature, reference)
        self.prepare('prefix', reference)
        with self.assertRaisesRegex(RuntimeError, 'diverge'):
            self.prepare('mtp', reference, extra=10)
        with self.assertRaisesRegex(RuntimeError, 'common prefix'):
            self.prepare(shared=4224)
        with self.assertRaisesRegex(RuntimeError, 'insufficient room'):
            self.prepare(shared=7936)

    def test_equal_counts_but_different_tokens_change_signature(self):
        reference = {}
        self.prepare(reference=reference)
        with self.assertRaisesRegex(RuntimeError, 'diverge'):
            self.prepare('dflash2_bf16', reference, extra=1)

    def test_warmups_must_not_prime_any_full_block(self):
        cases = {'C-1': {'count': 4950}}
        measured = [1] * 4908
        bench = Mock()
        bench.client.return_value.return_value = {'usage': {'prompt_tokens': 4950, 'completion_tokens': 256},
                                                   'elapsed_s': 1.0, 'first_visible_text_s': 0.1}
        separate = [({}, [2] * 4950), ({}, [3] * 4950)]
        with patch.object(worker, 'workload_request', side_effect=separate), patch.object(worker, 'emit') as emit:
            worker.warmup('reference', bench, time.monotonic() + 10, measured, cases)
            self.assertEqual(bench.client.return_value.call_count, 2)
            self.assertTrue(all(call.args[0]['min_tokens'] == 256 for call in bench.client.return_value.call_args_list))
            self.assertEqual([call.kwargs['shared_tokens'] for call in emit.call_args_list], [0, 0])
        with patch.object(worker, 'workload_request', return_value=({}, [1] * 4950)):
            with self.assertRaisesRegex(RuntimeError, 'prime'):
                worker.warmup('mtp', bench, time.monotonic() + 10, measured, cases)

    def test_each_measured_response_must_match_tokenizer_count(self):
        requests, signature, _ = self.prepare()
        bench = Mock()
        bench.client.return_value.return_value = {'usage': {'prompt_tokens': 1, 'completion_tokens': 5},
            'message': {'content': 'answer'}, 'finish_reason': 'stop', 'first_payload_s': .1,
            'first_visible_text_s': .1, 'elapsed_s': .2}
        with self.assertRaisesRegex(RuntimeError, 'token usage'):
            worker.performance('reference', bench, time.monotonic()+10, [], requests, signature)

    def test_isolated_and_combined_flags_and_paired_dflash_control(self):
        for profile in worker.PROFILES:
            with self.subTest(profile=profile):
                args = worker.server_argv('/target', profile, Path('/pinned-draft'))
                self.assertEqual('--enable-prefix-caching' in args, profile in {'prefix','mtp_prefix'})
                self.assertEqual('--speculative-config' in args, profile in {'mtp','mtp_prefix','dflash2_bf16'})
                kv = args[args.index('--kv-cache-dtype')+1]
                self.assertEqual(kv, 'auto' if profile in worker.BF16_PROFILES else 'nvfp4')
        reference = worker.server_argv('/target', 'reference_bf16')
        dflash = worker.server_argv('/target', 'dflash2_bf16', Path('/pinned-draft'))
        self.assertEqual(dflash[:-2], reference)
        self.assertEqual(json.loads(dflash[-1])['model'], '/pinned-draft')
        with self.assertRaisesRegex(ValueError, 'draft directory'):
            worker.server_argv('/target', 'dflash2_bf16')

    def test_separate_prompt_arm_keeps_the_same_tasks_and_oracle(self):
        bench = Mock()
        bench.suite.return_value = [{'id': f'case-{i}'} for i in range(7)]
        bench.utc.return_value = 'timestamp'
        bench.fingerprint.return_value = 'sha'
        original = {'role': 'system', 'content': 'Consigne originale'}
        captured = []
        def send(request, deadline):
            captured.append(request['messages'][0]['content'])
            return {}
        bench.client.return_value = send
        def run_task(case, repeat, opts, send, deadline, trace):
            send({'messages': [original, {'role':'user','content':'question'}]}, deadline)
            return {'id': case['id'], 'status': 'finished', 'ok': False}
        bench.run_task.side_effect = run_task
        with patch.object(worker, 'emit') as emit:
            first, second = [], []
            worker.quality('mtp', bench, time.monotonic()+30, first)
            worker.quality('mtp', bench, time.monotonic()+30, second, format_only=True)
        self.assertEqual(first, second)
        self.assertEqual(captured[:7], ['Consigne originale']*7)
        self.assertEqual(captured[7:], ['Consigne originale\n'+worker.FORMAT_INSTRUCTION]*7)
        self.assertEqual(original['content'], 'Consigne originale')
        self.assertEqual({call.args[0] for call in emit.call_args_list}, {'quality_record','format_quality_record'})

    def test_validation_retains_partial_observations_and_attempts_other_condition(self):
        counts = {}
        def partial_then_complete(profile, bench, deadline, rows, *, split, format_only):
            self.assertEqual(split, 'validation')
            rows.extend([{'ok': True}] * (11 if format_only else 2))
            if not format_only:
                raise worker.DeadlineReached('expired validation condition')
        with patch.object(worker, 'quality', side_effect=partial_then_complete), patch.object(worker, 'emit') as emit:
            worker.validation_arms('reference', None, time.monotonic() + 2000, counts)
        self.assertEqual(counts['original'], {'status': 'incomplete', 'completed': 2, 'passed': 2})
        self.assertEqual(counts['format'], {'status': 'complete', 'completed': 11, 'passed': 11})
        self.assertEqual(emit.call_args.args[0], 'validation_error')

    def test_validation_preserves_time_for_remaining_profiles(self):
        with patch.object(worker, 'quality') as quality, patch.object(worker, 'emit') as emit:
            worker.validation_arms('reference', None, time.monotonic() + 600, {})
        quality.assert_not_called()
        self.assertEqual([call.args[0] for call in emit.call_args_list], ['validation_skipped']*2)


if __name__ == '__main__':
    unittest.main()
