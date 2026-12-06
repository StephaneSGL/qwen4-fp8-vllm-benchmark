import http.client
import unittest
from dataclasses import asdict
from time import monotonic

from bench_run import body, ordered, run_stream, serve_task
from selector import Features, Policy, features


def examples(kind="code", count=4):
    return [{"id": f"{kind}{i}", "split": "cal", "kind": kind, "max_tokens": 64,
             "messages": [{"role": "user", "content": "bonjour"}]} for i in range(count)]


def policy(start=0, stop=0):
    rows = []
    for mode in ("base", "mtp", "dflash2"):
        for kind in ("code", "data"):
            for t in examples(kind):
                speed = {"base": 3, "mtp": 1 if kind == "code" else 4,
                         "dflash2": 1 if kind == "data" else 4}[mode]
                rows.append(dict(mode=mode, features=asdict(features(t)), id=t["id"], split="cal",
                                 load=1, service_s=speed, ok=True))
    return rows, {m: start for m in ("base", "mtp", "dflash2")}, {m: stop for m in ("base", "mtp", "dflash2")}


def response(text, finish="stop"):
    return {"message": {"content": text}, "finish_reason": finish,
            "usage": {"prompt_tokens": 20, "completion_tokens": 3}, "elapsed_s": .001,
            "first_visible_text_s": .0001 if text else None}


class TestPolicy(unittest.TestCase):
    def test_selects_type_only_when_supported(self):
        p = Policy(*policy())
        self.assertEqual(p.decide([features(examples("code")[0])], 1)[0], "mtp")
        self.assertEqual(p.decide([features(examples("data")[0])], 1)[0], "dflash2")
        # No fully matched cell, backs off to kind.
        self.assertEqual(p.decide([Features("code", True, True)], 1)[0], "mtp")

    def test_switch_cost_depends_on_actual_queue(self):
        p = Policy(*policy(10, 4))
        x = features(examples("data")[0])
        self.assertEqual(p.decide([x], 1, "mtp")[0], "mtp")
        self.assertEqual(p.decide([x] * 16, 1, "mtp")[0], "dflash2")

    def test_missing_and_leaky_calibrations(self):
        rows, up, down = policy()
        with self.assertRaises(ValueError):
            Policy(rows[:-1], up, down)
        with self.assertRaises(ValueError):
            Policy(rows + rows[:1], up, down)
        with self.assertRaises(ValueError):
            Policy([dict(r, split="test") for r in rows], up, down)
        p = Policy(rows, up, down)
        with self.assertRaises(ValueError):
            p.decide([features(examples()[0])], 4)
        with self.assertRaises(ValueError):
            p.decide([], 1)
        with self.assertRaises(ValueError):
            p.decide([features(examples()[0])], 1, "missing")
        keep = ("mtp", "base")
        p = Policy([r for r in rows if r["mode"] in keep], {m: 0 for m in keep}, {m: 0 for m in keep})
        self.assertNotIn("dflash2", p.decide([features(examples()[0])], 1)[1])

    def test_failures_count_and_zero_success(self):
        rows, up, down = policy()
        x = features(examples("code")[0])
        for r in rows:
            r["ok"] = r["mode"] == "base"
        self.assertEqual(Policy(rows, up, down).decide([x], 1, "mtp")[0], "base")
        for r in rows:
            r["ok"] = False
        self.assertEqual(Policy(rows, up, down).decide([x], 1, "mtp")[0], "mtp")

    def test_outputs_are_invisible_before_decision(self):
        t = examples()[0]
        self.assertEqual(features(t), features(dict(t, id="a secret", outcome=False, output_tokens=231)))


class TestClient(unittest.TestCase):
    def test_correct_after_retry_including_truncation(self):
        task = examples()[0]
        replies = iter([response("bad", "length"), response("good", "length")])
        r = serve_task(task, lambda *_: next(replies), lambda t, text: text == "good", monotonic()-2)
        self.assertTrue(r["ok"])
        self.assertEqual([a["ok"] for a in r["attempts"]], [False, True])
        self.assertGreaterEqual(r["total_s"] - r["service_s"], 1.99)
        self.assertGreater(r["first_visible_s"], 1.99)
        self.assertNotEqual(*[a["request_sha256"] for a in r["attempts"]])
        self.assertEqual(body(task)["max_tokens"], body(task, True)["max_tokens"])
        self.assertEqual(task["messages"][-1]["content"], "bonjour")

    def test_errors_are_retained(self):
        def fail(*unused):
            raise TimeoutError("fixture")
        r = serve_task(examples()[0], fail, lambda *_: True, monotonic())
        self.assertFalse(r["ok"])
        self.assertEqual([a["finish"] for a in r["attempts"]], ["transport"] * 2)
        self.assertIsNone(r["first_visible_s"])

    def test_incomplete_stream_is_counted_and_retried(self):
        def cut(*_):
            raise http.client.IncompleteRead(b"partial")
        r = serve_task(examples()[0], cut, lambda *_: True, monotonic())
        self.assertEqual(len(r["attempts"]), 2)
        self.assertTrue(all(a["finish"] == "transport" for a in r["attempts"]))

    def test_end_to_end_admission_with_mock_engine(self):
        class FixtureEngine:
            mode = None
            def use(self, mode):
                self.mode = mode
            def send(self, *_):
                return response("good")
        events = []
        cs = examples(count=12)
        eng = FixtureEngine()
        rows = run_stream(cs, 1, "selector", Policy(*policy()), eng, lambda *_: True,
                          lambda kind,data: events.append((kind,data)), batch_size=6)
        self.assertEqual([r["id"] for r in rows], [t["id"] for t in ordered(cs, 0)])
        self.assertTrue(all(r["ok"] and r["mode"] == "mtp" for r in rows))
        self.assertEqual(sum(event == "batch" for event, _ in events), 2)
        self.assertTrue(all(r["total_s"] >= r["service_s"] for r in rows))


if __name__ == "__main__":
    unittest.main()
