"""Tests du pilote CPU. Le serveur HTTP de test répond exclusivement avec des oracles écrits à la main."""
import argparse
from contextlib import contextmanager, redirect_stdout
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import time
import unittest

import bench
from suite import exact_json, grade, grade_tests, query_tests, suite

SAMPLES = [{"n":0,"k":5,"attendu":0},{"n":4,"k":2,"attendu":2},{"n":5,"k":2,"attendu":3}]


def native_call(name, args):
    raw = json.dumps(args)
    mid = len(raw)//2
    return [{"tool_calls":[{"index":0,"id":"demo","type":"function","function":{"name":name,"arguments":raw[:mid]}}]},
            {"tool_calls":[{"index":0,"function":{"arguments":raw[mid:]}}]}]


def scripted_reply(body, items, faulty):
    msgs = body["messages"]
    item = next(c for c in items if msgs[1]["content"].startswith(c["prompt"]))
    replies = [m for m in msgs if m["role"]=="tool"]
    family = item["family"]
    if family == "outils" and not replies:
        return native_call("lire_serie",item["arguments"]), "tool_calls"
    if family == "agent":
        actions = [("read_file",{"path":"contract.md"}),("replace_sql",{"sql":item["reference"]}),("run_tests",{})]
        if len(replies) < len(actions):
            return native_call(*actions[len(replies)]),"tool_calls"
        text = '{"done":true}'
    elif family == "generation_tests":
        samples = [dict(r) for r in SAMPLES]
        if item["mode"]=="blocks":
            samples[-1]["attendu"]=2
        text = json.dumps(samples)
    elif family.startswith("code_"):
        text = item["reference"]
    else:
        text = json.dumps(item["answer"])
    if faulty and item["id"]=="T-raison":
        text = '{"cycle":1}'
    return [{"reasoning_content":"vérification"}, {"content":text}],"stop"


@contextmanager
def server(items, faulty=False):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            deltas,finish = scripted_reply(body,items,faulty)
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.end_headers()
            def emit(payload):
                self.wfile.write(("data: "+json.dumps(payload)+"\n\n").encode())
            for delta in deltas:
                emit({"choices":[{"index":0,"delta":delta}]})
            emit({"choices":[{"index":0,"delta":{},"finish_reason":finish}]})
            emit({"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":7}})
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, fmt,*args):
            pass
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as httpd:
        thread = Thread(target=httpd.serve_forever,daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:"+str(httpd.server_address[1])+"/v1"
        finally:
            httpd.shutdown()
            thread.join(2)


class Smoke(unittest.TestCase):
    def test_oracles_and_splits(self):
        ids = set()
        for split in ["calibration","tuning","validation"]:
            for item in suite(split):
                self.assertNotIn(item["id"],ids)
                ids.add(item["id"])
                family = item.get("family")
                if family in {"code_sql","agent"}:
                    self.assertTrue(query_tests(item,item["reference"])[0],item["id"])
                    self.assertFalse(query_tests(item,"SELECT 0")[0],item["id"])
                if family=="code_python":
                    self.assertTrue(grade(item,item["reference"],{}))
                    self.assertFalse(grade(item,"0",{}))
                    self.assertFalse(grade(item,"__import__('sys')",{}))

    def test_grade_rejects_unsafe_sql_and_invalid_tests(self):
        item = suite("tuning")[0]
        for sql in ["SELECT load_extension('x')","DROP TABLE seats","SELECT randomblob(1000000)","ATTACH DATABASE 'x' AS y"]:
            self.assertFalse(query_tests(item,sql)[0])
        self.assertFalse(grade_tests([{"n":1,"k":1,"attendu":True}],"chunks"))
        self.assertFalse(grade_tests([{"n":6,"k":2,"attendu":3}],"blocks"))
        self.assertFalse(exact_json({"a":1},{"a":True}))

    def test_incomplete_sse(self):
        now = time.monotonic()
        with self.assertRaises(ValueError):
            bench.aggregate([b'data: {"choices":[]}\n'],now,now+5)
        for base in ["https://example.org/v1","http://127.0.0.1@example.org/v1","http://127.0.0.1:8080/api"]:
            with self.assertRaises(ValueError):
                bench.client(base)

    def test_loopback_protocol_and_pairing(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-harness-test-") as path:
            root = Path(path)
            for name,split,faulty,ctx in [("a","tuning",False,"on-demand"),("b","tuning",True,"preload"),("c","validation",False,"on-demand")]:
                with server(suite(split),faulty) as base:
                    opts = argparse.Namespace(base_url=base,model="fixture",target="fixture/target",revision="0"*40,profile=name,
                        output=root/(name+".jsonl"),split=split,agent_context=ctx,repeats=1,seed=1701,max_tokens=512,budget_seconds=15)
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(bench.run(opts),0)
                    _,records = bench.read_run(opts.output)
                    self.assertEqual(len(records),len(suite(split)))
                    self.assertEqual(sum(r["ok"] for r in records.values()),len(records)-int(faulty))
                    for r in records.values():
                        self.assertEqual(r["prompt_tokens"],31*r["model_calls"])
                        self.assertEqual(r["completion_tokens"],7*r["model_calls"])
                    with self.assertRaises(ValueError):
                        bench.run(opts)
            diff = bench.compare(root/"a.jsonl",root/"b.jsonl")
            self.assertEqual(diff["regressions"],[{"id":"T-raison","repeat":0}])
            self.assertEqual(diff["gains"],[])
            with self.assertRaises(ValueError):
                bench.compare(root/"a.jsonl",root/"c.jsonl")
            lines = (root/"a.jsonl").read_text().splitlines()
            for broken in [lines[:-1],lines[:-2]+lines[-1:],lines[:2]+lines[1:]]:
                (root/"partial.jsonl").write_text("\n".join(broken))
                with self.assertRaises(ValueError):
                    bench.read_run(root/"partial.jsonl")


if __name__ == "__main__":
    unittest.main(verbosity=2)
