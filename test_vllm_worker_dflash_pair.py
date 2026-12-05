import base64
import contextlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import vllm_worker_dflash_pair as pair
import vllm_worker_prefix_long as previous


class DFlashPair(unittest.TestCase):
    def test_both_server_commands_pin_the_same_qsa_compatible_block(self):
        self.assertEqual(pair.PROFILES, ('reference_bf16', 'dflash2_bf16'))
        for profile in pair.PROFILES:
            with self.subTest(profile=profile):
                command = pair.server_argv('/target', profile, '/dflash/draft')
                self.assertEqual(command.count('--block-size'), 1)
                index = command.index('--block-size')
                block = int(command[index + 1])
                self.assertEqual(block, 1152)
                self.assertEqual((block % 12, block % 64), (0, 0))
                del command[index:index + 2]
                self.assertEqual(command, previous.server_argv('/target', profile, '/dflash/draft'))
        for profile in ('reference', 'mtp', 'prefix', 'mtp_prefix'):
            with self.assertRaisesRegex(ValueError, 'unknown profile'):
                pair.server_argv('/target', profile)

    def test_perf_quality_and_heldout_protocols_are_identical_to_the_second_job(self):
        self.assertEqual(pair.PREFIX, previous.PREFIX)
        self.assertEqual(pair.QUESTIONS, previous.QUESTIONS)
        self.assertEqual(pair.QUALITY_SHA, previous.QUALITY_SHA)
        self.assertEqual(pair.FORMAT_INSTRUCTION, previous.FORMAT_INSTRUCTION)
        for name in ('workload_request', 'warmup', 'performance', 'quality', 'validation_arms', 'trace_record'):
            self.assertEqual(inspect.getsource(getattr(pair, name)), inspect.getsource(getattr(previous, name)))

    def test_stores_reference_bf16_and_rejects_different_draft_tokens(self):
        reference = {}
        def tokenize(system, question):
            idx = [q for _, q in pair.QUESTIONS].index(question)
            return {'case': idx}, [3]*4908 + [idx]
        with patch.object(pair, 'workload_request', side_effect=tokenize), patch.object(pair, 'emit'):
            pair.prepare_inputs(pair.REFERENCE_PROFILE, reference)
            self.assertEqual(set(reference), {c for c, _ in pair.QUESTIONS})
            pair.prepare_inputs(pair.DRAFT_PROFILE, reference)
            reference['C-1']['tokens_sha256'] = 'mismatch'
            with self.assertRaisesRegex(RuntimeError, 'diverge'):
                pair.prepare_inputs(pair.DRAFT_PROFILE, reference)

    def simulate(self, base_status):
        args = SimpleNamespace(metadata_b64=base64.b64encode(json.dumps({}).encode()).decode())
        observed, prepared = [], []
        states = dict.fromkeys(pair.PROFILES, 'not_started')
        def prepare(args, work, env):
            prepared.append(work)
            return Path('/dflash/draft'), {**env, 'PATCHED_TEST_MARKER': 'yes'}
        def profile(name, model, bench, env, deadline, reference, draft):
            observed.append((name, 'PATCHED_TEST_MARKER' in env, draft))
            if name == pair.REFERENCE_PROFILE:
                reference['case'] = 'reference_signature'
                return base_status
            self.assertEqual(reference['case'], 'reference_signature')
            return 'complete'
        with contextlib.ExitStack() as stack:
            for name in ('admitted_inventory', 'quality_suite', 'gpu_preflight', 'model_snapshot', 'emit'):
                stack.enter_context(patch.object(pair, name))
            stack.enter_context(patch.object(pair.shutil, 'which', return_value='/mock/vllm'))
            stack.enter_context(patch.object(pair, 'run_profile', side_effect=profile))
            stack.enter_context(patch.object(pair, 'prepare_draft', side_effect=prepare))
            status = pair.run(args, states)
        return status, states, observed, prepared

    def test_successful_reference_precedes_and_isolates_the_corrected_draft(self):
        status, states, observed, prepared = self.simulate('complete')
        self.assertEqual(status, 'complete')
        self.assertEqual(states, dict.fromkeys(pair.PROFILES, 'complete'))
        self.assertEqual(observed, [('reference_bf16', False, None), ('dflash2_bf16', True, Path('/dflash/draft'))])
        self.assertEqual(len(prepared), 1)

    def test_failed_reference_stops_before_draft_preparation(self):
        status, states, observed, prepared = self.simulate('incomplete')
        self.assertEqual(status, 'incomplete')
        self.assertEqual(states, {'reference_bf16': 'incomplete', 'dflash2_bf16': 'not_started'})
        self.assertEqual(len(observed), 1)
        self.assertEqual(prepared, [])


if __name__ == '__main__':
    unittest.main()
