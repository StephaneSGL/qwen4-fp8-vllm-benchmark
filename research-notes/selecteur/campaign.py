"""Run inside an already allocated, pinned Linux container. No provider submission API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from bench_run import LOADS, body, run_stream
from selector import MODES, Policy

COMMIT = "603bf0c9bea6177678c7c403743b8c61df900d01"
IMAGE = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
VERSION = "0.1.dev26393+gf247de72b"


def args_for(worker, model, mode, draft):
    if mode not in MODES:
        raise ValueError(mode)
    profile = worker.DRAFT_PROFILE if mode == "dflash2" else worker.REFERENCE_PROFILE
    argv = worker.server_argv(model, profile, draft)
    argv[argv.index("--max-num-seqs") + 1] = "4"
    if mode == "mtp":
        argv += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3,
                                                     "index_share_for_mtp_iteration": True})]
    return argv


def startup_evidence(text, mode):
    architectures = sorted(set(re.findall(r"Resolved architecture: (\w+)", text)))
    required = {"Qwen4MoeForConditionalGeneration"}
    if mode != "base":
        required.add({"mtp": "Qwen4ExpMTP", "dflash2": "DFlash2DraftModel"}[mode])
    configs = [line for line in text.splitlines() if "Initializing a V1 LLM engine" in line]
    spec = {"base": "speculative_config=None", "mtp": "method='mtp'", "dflash2": "method='dflash'"}[mode]
    expected = [VERSION, spec, "dtype=torch.bfloat16", "kv_cache_dtype=auto", "quantization=fp8",
                "max_seq_len=8192", "tensor_parallel_size=1"]
    if mode != "base":
        expected.append("num_spec_tokens=" + ("3)" if mode == "mtp" else "7)"))
    if set(architectures) != required or len(configs) != 1 or any(v not in configs[0] for v in expected):
        raise RuntimeError(f"server architecture or dtype differs from the matched protocol: {architectures}")
    overrides = [int(n) for n in re.findall(r"Setting attention block size to (\d+)", text)]
    if any(n != 1152 for n in overrides):
        raise RuntimeError(f"server changed the requested common block size: {overrides}")
    return {"architectures": architectures, "config_line": configs[0].strip(),
            "requested_block": 1152, "logged_block_overrides": overrides}


# The upstream context manager owns the child process group, including vLLM workers.
# Redirect in the child, then replace it with vLLM, preserving its PID/process group.
LOG_EXEC = ("import os,sys; f=open(sys.argv[1],'xb',buffering=0); "
            "os.dup2(f.fileno(),1); os.dup2(f.fileno(),2); os.execvp(sys.argv[2],sys.argv[2:])")


class Engine:
    def __init__(self, worker, model, draft, envs, send, log, out):
        self.worker, self.model, self.draft = worker, model, draft
        self.envs, self.send, self.log = envs, send, log
        self.mode = None
        self.out, self.launch_count = out, 0
        self.process = ExitStack()
        self.startup, self.shutdown = {}, {}

    def close(self):
        if self.mode is not None:
            start = time.monotonic()
            self.process.close()
            seconds = time.monotonic() - start
            self.shutdown[self.mode] = seconds
            self.log("shutdown", {"mode": self.mode, "seconds": seconds})
            self.mode = None
        else:
            self.process.close()

    def use(self, mode):
        if self.mode == mode:
            return
        self.close()
        start = time.monotonic()
        argv = args_for(self.worker, self.model, mode, self.draft)
        self.log("launch", {"mode": mode, "argv": argv})
        with self.worker.until(start + 480):
            self.launch_count += 1
            path = self.out / f"server-{self.launch_count:03d}-{mode}.log"
            command = [sys.executable, "-c", LOG_EXEC, str(path), *argv]
            proc = self.process.enter_context(self.worker.child(command, self.envs[mode]))
            try:
                self.worker.wait_ready(proc, self.model)
                evidence = startup_evidence(path.read_text(errors="replace"), mode)
            except BaseException:
                if path.is_file():
                    self.log("server_diagnostic", {"mode": mode, "tail": path.read_text(errors="replace")[-2000:]})
                raise
            ready = time.monotonic() - start
            before = self.worker.metrics()
            # Same warmup, with output long enough to exercise the proposer in all arms.
            req = body({"messages": [{"role": "user", "content": "Décris le cycle de l'eau en détail."}],
                        "max_tokens": 64})
            req.update(ignore_eos=True, min_tokens=64)
            response = self.send(req, time.monotonic()+90)
            if response["usage"]["completion_tokens"] != 64:
                raise RuntimeError("warmup incomplete")
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(self.send, req, time.monotonic()+90) for _ in range(4)]
                if any(f.result()["usage"]["completion_tokens"] != 64 for f in futures):
                    raise RuntimeError("load-4 warmup incomplete")
            time.sleep(6)  # metrics propagation, identical for all modes
            after = self.worker.metrics()
            counter = "spec_decode_num_draft_tokens_total"
            with self.worker.LOCAL_HTTP.open(self.worker.BASE + "/metrics", timeout=5) as response:
                if b"vllm:" not in response.read(4 * 1024**2):
                    raise RuntimeError("no vLLM metrics")
            old, new = before[counter], after[counter]
            proposed = (new or 0.) - (old or 0.)
            if (mode == "base" and proposed != 0) or (mode != "base" and proposed <= 0):
                raise RuntimeError("observed draft activity does not match the selected engine")
        self.mode = mode
        self.startup[mode] = time.monotonic()-start
        self.log("ready", {"mode": mode, "ready_s": ready, "startup_s": self.startup[mode],
                           "counters_before": before, "counters_after": after, "engine": evidence})


@contextmanager
def memory_trace(path, write):
    command = ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits", "--loop-ms=250"]
    with path.open("x") as f, subprocess.Popen(command, stdout=f) as proc:
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    samples = [int(line.split(",")[1].strip()) for line in path.read_text().splitlines() if line.strip()]
    if not samples:
        raise RuntimeError("empty GPU telemetry")
    write("memory", {"tag": path.stem, "samples": len(samples), "interval_ms": 250,
                     "min_mib": min(samples), "max_mib": max(samples)})


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def check_template(engine, cases):
    from token_lengths import token_sha
    expected = json.loads(Path(__file__).with_name("lengths.json").read_bytes())
    for t in cases:
        for i in (0, 1):
            payload = body(t, bool(i))
            query = {"model": "qwen4", "messages": payload["messages"], "add_generation_prompt": True,
                     "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
            req = urllib.request.Request(engine.worker.BASE + "/tokenize", data=json.dumps(query).encode(),
                                         headers={"Content-Type": "application/json"})
            with engine.worker.LOCAL_HTTP.open(req, timeout=15) as response:
                out = json.load(response)
            if (out["max_model_len"] != 8192 or out["count"] + t["max_tokens"] > 8192
                    or {"count": out["count"], "token_sha256": token_sha(out["tokens"])} != expected[t["id"]][i]):
                raise RuntimeError(f"tokenizer or context mismatch: {t['id']}, attempt {i + 1}")


def experiment(engine, all_tasks, grade, write, out, modes):
    cal = []
    lengths = Path(__file__).with_name("lengths.json")
    engine.token_counts = json.loads(lengths.read_bytes())
    cal_cases, final_cases = all_tasks("cal"), all_tasks("test")
    write("manifest", {"cal": digest(cal_cases), "test": digest(final_cases),
                       "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [lengths, *sorted(Path(__file__).parent.glob("*.py"))]},
                       "modes": modes, "loads": LOADS})
    for mode in modes:
        with memory_trace(out / ("cal-" + mode + ".csv"), write):
            engine.use(mode)
            check_template(engine, cal_cases + final_cases)
            for load in LOADS:
                cal.extend(run_stream(cal_cases, load, mode, None, engine, grade, write))
            engine.close()
    if any(any(a["finish"] == "transport" for a in r["attempts"]) for r in cal):
        raise RuntimeError("transport or context errors during calibration; inspect before final")
    startup, shutdown = dict(engine.startup), dict(engine.shutdown)
    policy = Policy(cal, startup, shutdown)
    seal = {"startup": startup, "shutdown": shutdown, "calibration_sha256": digest(cal),
            "modes": modes, "test_manifest": digest(final_cases)}
    (out / "frozen.json").write_text(json.dumps(seal, indent=2))
    write("frozen", seal)
    arms = [*modes, "selector"]
    # Each arm sees both orders and the same two task permutations. Fresh process per stream.
    for rep in range(2):
        for load in (LOADS if rep == 0 else LOADS[::-1]):
            order = arms if (rep == 0) == (load == 1) else arms[::-1]
            for arm in order:
                tag = f"test-{rep}-{load}-{arm}"
                write("stream_start", {"tag": tag})
                with memory_trace(out / (tag + ".csv"), write):
                    run_stream(final_cases, load, arm, policy, engine, grade, write, rep)
                    engine.close()
                write("stream_end", {"tag": tag})
    write("complete", {"seal_sha256": digest(seal)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--modes", choices=("all", "base-mtp"), required=True)
    opt = parser.parse_args()
    repo = opt.upstream.resolve()
    # Read-only checkout. Verify tracked bytes even if a mounted checkout has no .git.
    manifest_bytes = (repo / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
        raise RuntimeError("unexpected upstream manifest")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=repo, check=True)
    if os.environ.get("HF_JOB_IMAGE") != IMAGE or importlib.metadata.version("vllm") != VERSION:
        raise RuntimeError("unexpected image identity / vLLM build")
    sys.path[:0] = [str(repo), str(repo / "quality_evaluation")]
    import vllm_worker_dflash_pair as worker
    import vllm_dflash_trial_bf16 as draft_module
    from bench import client
    from tasks import grade, tasks

    out, scratch = opt.out.resolve(), opt.scratch.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    modes = list(MODES if opt.modes == "all" else MODES[:2])
    with (out / "events.jsonl").open("x", buffering=1) as events:
        def write(event, data):
            line = json.dumps({"event": event, "unix_s": time.time(), **data}, ensure_ascii=False, allow_nan=False)
            events.write(line + "\n")
            print("Q4ROUTE " + line, flush=True)  # recoverable from the provider log
        with worker.until(time.monotonic() + 135 * 60):
            worker.gpu_preflight()
            if len(tasks("cal")) != 24 or len(tasks("test")) != 36:
                raise RuntimeError("unexpected corpus size")
            env = {k: v for k,v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            env.update(HF_HOME=str(scratch / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                       VLLM_NO_USAGE_STATS="1", VLLM_USE_RUST_FRONTEND="0", TOKENIZERS_PARALLELISM="false")
            model = scratch / "target"
            inv = worker.admitted_inventory(json.loads((repo / "model_metadata.json").read_bytes()))
            with worker.until(time.monotonic()+15*60):
                worker.model_snapshot(model, inv, env)
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            draft, envs = None, {m: env for m in modes}
            if "dflash2" in modes:
                with worker.until(time.monotonic()+7*60):
                    draft, envs["dflash2"] = draft_module.prepare(repo, scratch / "dflash2", env)
            engine = Engine(worker, model, draft, envs, client(worker.BASE + "/v1"), write, out)
            try:
                experiment(engine, tasks, grade, write, out, modes)
            finally:
                engine.close()


MANIFEST_SHA = "da01b17228ce3e23c474ae070c271be2de52794e1d42fff65adb9879678b4ca1"

if __name__ == "__main__":
    main()
