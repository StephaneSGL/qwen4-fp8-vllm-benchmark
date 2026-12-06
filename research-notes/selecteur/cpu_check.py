"""Integration check with actual upstream SSE parser, real graders and a fixture transport on CPU."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import campaign
from bench_run import body
from selector import MODES, Policy, features
from tasks import tasks, grade


def upstream(repo):
    if hashlib.sha256((repo / "SHA256SUMS").read_bytes()).hexdigest() != campaign.MANIFEST_SHA:
        raise ValueError("unmatched upstream revision")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=repo, check=True)
    sys.path[:0] = [str(repo), str(repo / "quality_evaluation")]
    import vllm_worker_dflash_pair as worker
    from bench import aggregate
    for mode in MODES:
        argv = campaign.args_for(worker, "/example/target", mode, "/example/head")
        assert argv[argv.index("--block-size")+1] == "1152"
        assert argv[argv.index("--max-num-seqs")+1] == "4"
        assert argv[argv.index("--kv-cache-dtype")+1] == "auto"
        if mode == "base":
            assert "--speculative-config" not in argv
        else:
            conf = json.loads(argv[argv.index("--speculative-config")+1])
            assert (conf["method"], conf["num_speculative_tokens"]) == (
                ("mtp", 3) if mode == "mtp" else ("dflash", 7))
    return aggregate


def check(repo):
    from test_tasks import _reference  # CPU fixtures only. GPU runner never imports the references.
    from test_summary import FixtureLifecycle
    from summarize import analyze, read_events
    aggregate = upstream(repo)
    templates = json.loads(Path(__file__).with_name("lengths.json").read_bytes())
    known = {}
    for split in ("cal", "test"):
        for t in tasks(split):
            for i in (0, 1):
                req = body(t, bool(i))
                key = json.dumps(req, sort_keys=True)
                # Synthetic transport exercises correct, failed, retried and length-capped results.
                ref = _reference(t)
                suffix = int(t["id"].rsplit("-", 1)[1])
                answer = "?" if suffix % 3 == 0 or (suffix % 2 == 0 and not i) else ref
                known[key] = answer, ("length" if suffix % 3 == 0 or suffix == 2 else "stop"), templates[t["id"]][i]["count"]

    class Fixture(FixtureLifecycle):
        def send(self, req, deadline):
            text, stop, n = known[json.dumps(req, sort_keys=True)]
            chunk = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": stop}],
                     "usage": {"prompt_tokens": n, "completion_tokens": 3}}
            return aggregate([b"data: " + json.dumps(chunk).encode(), b"data: [DONE]"], time.monotonic(), deadline)

    @contextmanager
    def memory(path, write):
        yield
        write("memory", {"tag": path.stem, "samples": 1, "interval_ms": 250, "min_mib": 0, "max_mib": 0})

    with tempfile.TemporaryDirectory() as output:
        out = Path(output)
        all_events = []
        def write(event, data):
            all_events.append({"event": event, "unix_s": time.time(), **data})
        with patch.object(campaign, "memory_trace", memory), patch.object(campaign, "check_template",
                                                                         lambda *_: None):
            campaign.experiment(Fixture(write), tasks, grade, write, out, list(MODES))
        journal = out / "events.jsonl"
        journal.write_text("".join(json.dumps(e) + "\n" for e in all_events))
        analyze(read_events(journal), out / "frozen.json")
    rows = [{k:v for k,v in e.items() if k not in ("event","unix_s")} for e in all_events
            if e["event"] == "task" and e["split"] == "cal"]
    policy = Policy(rows, dict.fromkeys(MODES, 100.), dict.fromkeys(MODES, 1.))
    test = tasks("test")
    timings = {}
    for size, load in [(1, 1), (12, 4)]:
        times = []
        for j in range(5100):
            batch = [test[(j+i) % len(test)] for i in range(size)]
            start = time.perf_counter_ns()
            policy.decide([features(t) for t in batch], load, MODES[j % 3])
            if j >= 100:
                times.append((time.perf_counter_ns()-start)/1000)
        timings[str(size)] = {"calls": len(times), "median_us": statistics.median(times),
                              "p95_us": sorted(times)[4749]}
    return {"scope": "CPU fixture, no inference; latency below is Python decision time only",
            "python": platform.python_version(), "arch": platform.machine(),
            "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), platform.processor()),
            "upstream_commit": campaign.COMMIT, "task_executions": sum(e["event"]=="task" for e in all_events),
            "http_backend": "upstream SSE parser on in-memory bytes", "decision_by_queue_size": timings}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    print(json.dumps(check(p.parse_args().upstream.resolve()), indent=2))
