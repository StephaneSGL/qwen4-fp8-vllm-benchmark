"""CPU-only integrity tests using the real campaign event producer and a fixture client."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import campaign
from bench_run import body
from selector import MODES
from summarize import analyze, calibration_oracle, pilot_rule, read_events
from tasks import _data_case, grade, tasks


class FixtureLifecycle:
    """Only for CPU integration tests. All reported engine identity and counters here are fixtures."""

    def __init__(self, write):
        self.write = write
        self.mode = None
        self.startup, self.shutdown = {}, {}

    def use(self, mode):
        if self.mode == mode:
            return
        self.close()
        start = time.monotonic()
        argv = ["vllm", "serve", "/fixture/target", "--no-enable-prefix-caching", "--dtype", "bfloat16",
                "--kv-cache-dtype", "auto", "--block-size", "1152", "--load-format", "safetensors",
                "--tensor-parallel-size", "1", "--max-num-seqs", "4", "--max-model-len", "8192",
                "--attention-config.indexer_kv_dtype", "fp8"]
        log_lines = ["Resolved architecture: Qwen4MoeForConditionalGeneration"]
        method, count = {"base": (None, 0), "mtp": ("mtp", 3), "dflash2": ("dflash", 7)}[mode]
        config = "speculative_config=None"
        if method:
            config = f"method='{method}',num_spec_tokens={count})"
            argv += ["--speculative-config", json.dumps({"method": method, "num_speculative_tokens": count})]
            log_lines.append("Resolved architecture: " + ("Qwen4ExpMTP" if mode == "mtp" else "DFlash2DraftModel"))
        self.write("launch", {"mode": mode, "argv": argv})
        log_lines.append(f"Initializing a V1 LLM engine {campaign.VERSION} {config} dtype=torch.bfloat16, "
                         "kv_cache_dtype=auto, quantization=fp8, max_seq_len=8192, tensor_parallel_size=1")
        evidence = campaign.startup_evidence("\n".join(log_lines), mode)
        self.startup[mode] = time.monotonic() - start
        self.write("ready", {"mode": mode, "engine": evidence, "ready_s": self.startup[mode], "startup_s": self.startup[mode],
                             "counters_before": {"spec_decode_num_draft_tokens_total": 0},
                             "counters_after": {"spec_decode_num_draft_tokens_total": count}})
        self.mode = mode

    def close(self):
        if self.mode is not None:
            self.shutdown[self.mode] = 0.
            self.write("shutdown", {"mode": self.mode, "seconds": 0.})
        self.mode = None


class FixtureEngine(FixtureLifecycle):
    def __init__(self, write):
        super().__init__(write)
        cases = tasks("cal") + tasks("test")
        self.answers = {t["messages"][-1]["content"]: json.dumps(_data_case(t["split"], t["family"], int(t["id"][-2:]) - 1)[1])
                        for t in cases if t["kind"] == "data"}
        lengths = json.loads(Path(__file__).with_name("lengths.json").read_bytes())
        self.counts = {body(t, bool(i))["messages"][-1]["content"]: lengths[t["id"]][i]["count"] for t in cases for i in (0, 1)}

    def send(self, payload, _):
        content = payload["messages"][-1]["content"]
        prompt = content.split("\nReprends la tâche")[0]
        text = self.answers.get(prompt, "wrong")
        return {"finish_reason": "length", "message": {"content": text}, "usage": {"prompt_tokens": self.counts[content], "completion_tokens": payload["max_tokens"]},
                "elapsed_s": 0.0000001, "first_visible_text_s": 0.0000001}


@contextmanager
def memory_stub(path, write):
    yield
    write("memory", {"tag": path.stem, "samples": 3, "interval_ms": 250, "min_mib": 8, "max_mib": 12})


class CampaignSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = []
        with tempfile.TemporaryDirectory() as d, patch.object(campaign, "memory_trace", memory_stub), patch.object(campaign, "check_template"):
            def write(kind, data):
                cls.events.append({"event": kind, "unix_s": time.time(), **data})
            campaign.experiment(FixtureEngine(write), tasks, grade, write, Path(d), ["base", "mtp"])
            cls.seal = json.loads((Path(d) / "frozen.json").read_bytes())

    def test_complete_real_shape(self):
        out = analyze(self.events, slo=60)
        pooled = [r for r in out["arms"] if r["arm"] == "selector" and r["load"] == 4 and r["rep"] == "pooled"][0]
        self.assertEqual((pooled["tasks"], pooled["solved"], pooled["attempts"]), (72, 36, 108))
        self.assertEqual(pooled["sampled_max_gpu_mib"], 12)
        self.assertEqual((pooled["decision_per_batch_s"]["n"], pooled["cold_starts"]), (28, 2))
        self.assertEqual([(x["pending"], x["admissions"], x["tasks"]) for x in pooled["by_queue_size"]], [(1, 24, 24), (12, 4, 48)])
        self.assertEqual((pooled["length_capped_attempts_failed"], pooled["length_capped_attempts_passed"]), (72, 36))
        self.assertAlmostEqual(pooled["reported_output_tokens_per_wall_s"], pooled["reported_output_tokens"] / pooled["timed_batches_wall_s"])
        self.assertEqual(pooled["solved_within_slo"], 36)
        self.assertEqual(len(out["selector_vs_fixed"]), 12)
        self.assertTrue(all(x["status"] == "exploratory_reduced_modes" for x in out["pilot_by_load"]))
        for load in out["drop_one_family_observed_latencies"]:
            scenarios = load["scenarios"]
            self.assertEqual({x["omitted_family"] for x in scenarios}, {t["family"] for t in tasks("test")})
            self.assertEqual(len(scenarios), 7)
            for x in scenarios:
                original = x["omitted_family_outcomes"]["selector"]
                remaining = x["remaining_observations"]["comparisons"][-1]["primary_by_arm"]["selector"]
                self.assertEqual(original["tasks"] + remaining["tasks"], 72)
                self.assertEqual(original["solved"] + remaining["solved"], 36)

    def test_predeclared_rule_and_undefined_ratio(self):
        fixture = {m: [{"id": str(i), "rep": rep, "ok": True, "total_s": cost}
                       for rep in (0, 1) for i in range(2)]
                   for m, cost in (("base", 10), ("mtp", 11), ("dflash2", 12), ("selector", 9))}
        verdict = pilot_rule(fixture, MODES)
        self.assertIs(verdict["confirmatory_rule_met"], True)
        self.assertEqual(verdict["comparisons"][-1]["selector_over_best_fixed"], .9)
        for row in fixture["selector"]:
            row["total_s"] = 10 if row["rep"] == 0 else 8
        self.assertEqual(pilot_rule(fixture, MODES)["status"], "not_met")  # one repetition exactly tied
        for row in fixture["selector"]:
            row["total_s"] = 0.1
        fixture["selector"][0]["ok"] = False
        self.assertEqual(pilot_rule(fixture, MODES)["status"], "not_met")  # fast, fewer successes
        for row in fixture["base"]:
            row["ok"] = False
        verdict = pilot_rule(fixture, MODES)
        self.assertIsNone(verdict["confirmatory_rule_met"])
        self.assertEqual(verdict["status"], "inconclusive_undefined_ratio")

    def test_calibration_oracle_requires_equal_per_task_success(self):
        records = {("cal", 0, 1, m): [{"id": str(i), "ok": i == 0, "service_s": seconds}
                                      for i, seconds in enumerate(values)]
                   for m, values in (("base", (1, 3)), ("mtp", (4, 1)))}
        oracle = calibration_oracle(records, 1, ("base", "mtp"))
        self.assertEqual(oracle["oracle_over_best_fixed"], 0.5)
        records["cal", 0, 1, "mtp"][0]["ok"] = False
        records["cal", 0, 1, "mtp"][1]["ok"] = True  # same aggregate, different tasks
        oracle = calibration_oracle(records, 1, ("base", "mtp"))
        self.assertEqual(oracle["different_outcome_tasks"], 2)
        self.assertIsNone(oracle["oracle_over_best_fixed"])

    def test_partial_and_forged_records_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "terminal seal"):
            analyze(self.events[:-1])
        for field in ("request", "grade", "order", "memory", "decision", "seal", "coverage", "served_length", "length_manifest", "engine"):
            with self.subTest(field=field):
                events = copy.deepcopy(self.events)
                idx = next(i for i, e in enumerate(events) if e["event"] == "task" and e["split"] == "test")
                if field == "request":
                    events[idx]["attempts"][0]["request_sha256"] = "0" * 64
                elif field == "grade":
                    events[idx]["attempts"][0]["ok"] = not events[idx]["attempts"][0]["ok"]
                elif field == "order":
                    second = next(i for i in range(idx + 1, len(events)) if events[i]["event"] == "task")
                    events[idx], events[second] = events[second], events[idx]
                elif field == "memory":
                    del events[next(i for i, e in enumerate(events) if e["event"] == "memory")]
                elif field == "decision":
                    next(e for e in events if e["event"] == "batch" and e["arm"] == "selector")["scores"] = {}
                elif field == "seal":
                    events[-1]["seal_sha256"] = "0" * 64
                elif field == "served_length":
                    next(e for e in events if e["event"] == "task" and e["split"] == "test" and len(e["attempts"]) == 2)["attempts"][1]["usage"]["prompt_tokens"] += 1
                elif field == "length_manifest":
                    next(e for e in events if e["event"] == "manifest")["sources"]["lengths.json"] = "0" * 64
                elif field == "engine":
                    next(e for e in events if e["event"] == "ready" and e["mode"] == "mtp")["counters_after"]["spec_decode_num_draft_tokens_total"] = 0
                else:
                    del events[idx]
                with self.assertRaises(ValueError):
                    analyze(events)

    def test_provider_markers_and_external_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "provider.log"
            path.write_text('vLLM startup\nQ4ROUTE {"event":"manifest"}\n')
            self.assertEqual(read_events(path), [{"event": "manifest"}])
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "frozen.json"):
                analyze(self.events, frozen_file=path)

    def test_transport_in_final_is_preserved(self):
        events = copy.deepcopy(self.events)
        row = next(e for e in events if e["event"] == "task" and e["split"] == "test" and not e["ok"])
        attempt = row["attempts"][0]
        row["attempts"][0] = {"finish": "transport", "error": "timeout", "ok": False,
                              "wall_s": attempt["wall_s"], "request_sha256": attempt["request_sha256"]}
        grouped = [x for x in analyze(events)["arms"] if x["rep"] == 0 and x["arm"] == row["arm"] and x["load"] == row["load"]][0]
        self.assertEqual((grouped["transport_attempts"], grouped["tasks_with_transport"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
