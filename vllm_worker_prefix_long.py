#!/usr/bin/env python3
"""Long-prefix variant of the bounded vLLM inference campaign."""
import argparse
import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

REPO = "miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF"
REVISION = "47573dd0a42e3e771d6e204a77ec04cb1ccdbb63"
INVENTORY_SHA = "fd9f47359be59a728cbcdbe1c1676bc9813c07f6e7e9b925bb08dcdccda98d11"
QUALITY_SHA = "06a2246057306f5d848dd404946053b7df7c4b00f0152d125f5cf7f3366eabdd"
QUALITY_FILES = {"bench.py", "calibration.jsonl", "expression.py", "smoke.py", "sql_runner.py", "suite.py"}
SHARDS = [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)]
SHARD_BYTES = 60_165_545_258
PROFILES = ("reference", "mtp", "prefix", "mtp_prefix", "reference_bf16", "dflash2_bf16")
MTP_PROFILES = {"mtp", "mtp_prefix"}
CACHE_PROFILES = {"prefix", "mtp_prefix"}
BF16_PROFILES = {"reference_bf16", "dflash2_bf16"}
DRAFT_PROFILE = "dflash2_bf16"
WORKER_MINUTES = 95
FORMAT_INSTRUCTION = ("Donne directement la réponse dans le format exact demandé. Pour un résultat structuré, "
                      "écris uniquement cette structure, sans introduction, commentaire ni balises Markdown. "
                      "Si la tâche demande un outil, effectue les appels nécessaires avant la réponse finale.")
COUNTERS = ("spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total",
            "prefix_cache_hits_total", "prefix_cache_queries_total")
QUESTIONS = (
    ("C-1", "Dans une table achats(produit, prix, date), écris une requête qui calcule la moyenne des prix pour chaque produit vendu au mois de mars."),
    ("C-2", "Une chaîne de mesure comporte un filtre qui retarde le signal de 3 ms, puis une file de 4 ms. Donne un exemple de vérification de cette latence."),
    ("C-3", "Le dépôt contient lib/format.py et tests/test_format.py. Repère les cas limites à examiner quand un champ texte est vide ou contient des espaces."),
    ("C-4", "Le service de météo accepte une ville et un jour au format ISO. Prépare les arguments nécessaires pour obtenir la prévision à Tours le 11 avril 2027."),
)
CONTEXT_TOKENS = 8192
PERFORMANCE_OUTPUT_TOKENS = 256
HISTORICAL_PREFIX_BLOCK = 2112
# Keep the profiles paired. Each server must tokenize these fixed messages
# before timed traffic, verify the common *token IDs*, and agree with the baseline.
PREFIX = ("Réponds en français à la question finale. Les relevés ci-dessous sont du contexte d'essai.\n" +
          "\n".join(f"Relevé de contrôle {i:03d} : mesure disponible, horloge vérifiée." for i in range(256)))
BASE = "http://127.0.0.1:18080"
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(event, **fields):
    print(json.dumps({"schema": "qwen4-vllm/1", "event": event, **fields},
                     ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)


class DeadlineReached(Exception):
    """Distinct from OSError/TimeoutError, which HTTP clients can swallow."""


class WorkerStopped(BaseException):
    pass


@contextlib.contextmanager
def until(end):
    # Only called in the main thread. Each scope has an absolute deadline and
    # restores its parent's remaining time, including elapsed nested work.
    old = signal.getsignal(signal.SIGALRM)
    old_left, _ = signal.getitimer(signal.ITIMER_REAL)
    start = time.monotonic()
    target = min(end, start + old_left) if old_left > 0 else end
    if target <= start:
        raise DeadlineReached("active-work deadline reached")

    def expired(_sig, _frame):
        raise DeadlineReached("active-work deadline reached")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, target - start)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        parent_left = old_left - (time.monotonic() - start)
        if parent_left > 0:
            signal.setitimer(signal.ITIMER_REAL, parent_left)


@contextlib.contextmanager
def child(command, env):
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        yield proc
    finally:
        # vLLM launches engine and GPU worker descendants. Kill the group even
        # when the frontend itself has already exited.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def admitted_inventory(metadata):
    if metadata.get("repo") != REPO or metadata.get("revision") != REVISION:
        raise ValueError("unexpected model or revision")
    shards = metadata["shards"]
    if sorted(row["name"] for row in shards) != SHARDS or sum(row["bytes"] for row in shards) != SHARD_BYTES:
        raise ValueError("the 33 FP8 shards differ from the frozen inventory")
    inventory = {row["name"]: [row["bytes"], row["sha256"]] for row in shards}
    inventory.update({name: [row["bytes"], row["sha256"]] for name, row in metadata["small_files"].items()})
    if len(inventory) != 45 or sha(encoded(inventory)) != INVENTORY_SHA:
        raise ValueError("file inventory does not match the reviewed 45 paths, sizes and digests")
    return inventory


def quality_suite(args, folder):
    if len(args.quality_bundle_b64) > 400_000 or args.quality_bundle_sha256 != QUALITY_SHA:
        raise ValueError("unexpected quality bundle")
    data = base64.b64decode(args.quality_bundle_b64, validate=True)
    if sha(data) != QUALITY_SHA:
        raise ValueError("quality ZIP digest mismatch")
    folder.mkdir(mode=0o700)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if len(archive.infolist()) != 6 or set(archive.namelist()) != QUALITY_FILES:
            raise ValueError("unexpected quality files")
        for name in sorted(QUALITY_FILES):
            (folder / name).write_bytes(archive.read(name))
    sys.path.insert(0, str(folder))
    import bench
    if Path(bench.__file__).resolve().parent != folder:
        raise RuntimeError("imported quality harness is not the verified copy")
    return bench


def gpu_preflight():
    import torch
    if platform.machine() not in {"x86_64", "amd64"} or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one accessible CUDA GPU on linux/amd64")
    props = torch.cuda.get_device_properties(0)
    capability = list(torch.cuda.get_device_capability(0))
    if ("RTX PRO 6000" not in props.name.upper() or capability != [12, 0]
            or not 85 * 1024**3 <= props.total_memory <= 100 * 1024**3):
        raise RuntimeError(f"unexpected GPU {props.name} {capability} {props.total_memory} bytes")
    with torch.inference_mode():
        probe = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
        if (probe @ probe).mean().item() != 16:
            raise RuntimeError("CUDA bfloat16 matmul failed")
        del probe
    torch.cuda.empty_cache()
    emit("hardware", name=props.name, compute_capability=capability, memory_bytes=props.total_memory,
         device_count=1, cuda_build=torch.version.cuda, torch_version=str(torch.__version__),
         vllm_version=importlib.metadata.version("vllm"), machine=platform.machine(),
         nvidia_smi=subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version,memory.total",
                                            "--format=csv,noheader"], text=True, timeout=6).strip())


DOWNLOAD = """from huggingface_hub import snapshot_download
import json, sys
repo, revision, path, names = sys.argv[1:]
snapshot_download(repo_id=repo, revision=revision, local_dir=path, allow_patterns=json.loads(names),
                  token=False, max_workers=4)
"""


def fetch(model, names, inventory, env):
    with child([sys.executable, "-c", DOWNLOAD, REPO, REVISION, str(model), json.dumps(names)], env) as proc:
        if proc.wait() != 0:
            raise RuntimeError("snapshot download failed")
    for name in names:
        size, expected = inventory[name]
        path = model / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"{name}: missing or wrong size")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while block := source.read(8 * 1024**2):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name}: SHA-256 mismatch")
        emit("verified_file", name=name, bytes=size, sha256=expected)


def model_snapshot(model, inventory, env):
    free = shutil.disk_usage(model.parent).free
    if free < sum(row[0] for row in inventory.values()) + 8 * 1024**3:
        raise RuntimeError(f"insufficient scratch space ({free} available bytes)")
    small = sorted(inventory.keys() - set(SHARDS))
    fetch(model, small, inventory, env)
    config = json.loads((model / "config.json").read_bytes())
    quant = config["quantization_config"]
    if (config["architectures"] != ["Qwen4MoeForConditionalGeneration"] or config["model_type"] != "qwen4_moe"
            or quant["quant_method"] != "fp8" or quant["activation_scheme"] != "dynamic"
            or quant["weight_block_size"] != [128, 128] or config["text_config"]["mtp_num_hidden_layers"] != 1):
        raise ValueError("unexpected architecture, FP8 configuration, or MTP layer count")
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    if set(index.values()) != set(SHARDS) or not any(name.startswith("mtp.layers.") for name in index):
        raise ValueError("incomplete safetensors or MTP tensor index")
    report = json.loads((model / "fp8_abliteration_report.json").read_bytes())
    modified = report["modified_shard_sha256"]
    if len(modified) != 17 or any(inventory[name][1] != digest for name, digest in modified.items()):
        raise ValueError("publisher's FP8 ablation report disagrees with the frozen shard hashes")
    fetch(model, SHARDS, inventory, env)
    if {p.name for p in model.iterdir() if p.is_file()} != set(inventory):
        raise ValueError("unexpected contents in the local model directory")
    emit("model_verified", repo=REPO, revision=REVISION, shard_count=33, shard_bytes=SHARD_BYTES,
         inventory_sha256=INVENTORY_SHA, publisher_report_modified_shards=17)


def server_argv(model, profile, draft_path=None):
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    args = ["vllm", "serve", str(model), "--host", "127.0.0.1", "--port", "18080", "--served-model-name", "qwen4",
            "--trust-remote-code", "--load-format", "safetensors", "--tensor-parallel-size", "1",
            "--max-model-len", str(CONTEXT_TOKENS), "--max-num-seqs", "1", "--gpu-memory-utilization", "0.88",
            "--disable-flashinfer-autotune", "--kv-cache-dtype", "auto" if profile in BF16_PROFILES else "nvfp4",
            "--attention-config.indexer_kv_dtype", "fp8",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4",
            "--seed", "42", "--enable-prefix-caching" if profile in CACHE_PROFILES else "--no-enable-prefix-caching"]
    if profile in BF16_PROFILES:
        args.extend(["--dtype", "bfloat16"])
    if profile in MTP_PROFILES:
        args.extend(["--speculative-config", '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'])
    if profile == DRAFT_PROFILE:
        if not draft_path or not Path(draft_path).is_absolute():
            raise ValueError("DFlash2 requires a verified local draft directory")
        args.extend(["--speculative-config", json.dumps({"method": "dflash", "model": str(draft_path),
                                                         "num_speculative_tokens": 7, "kv_cache_dtype": "bfloat16"})])
    return args


def wait_ready(proc, model):
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited on startup with code {proc.returncode}")
        try:
            with LOCAL_HTTP.open(BASE + "/v1/models", timeout=3) as response:
                rows = json.load(response)["data"]
        except (OSError, ValueError):
            time.sleep(2)
            continue
        if len(rows) != 1 or rows[0]["id"] != "qwen4" or rows[0].get("root") != str(model):
            raise RuntimeError("wrong identity returned by /v1/models")
        return


def metrics():
    totals = {}
    try:
        with LOCAL_HTTP.open(BASE + "/metrics", timeout=3) as response:
            for line in response.read(4 * 1024**2).decode().splitlines():
                match = re.fullmatch(r'vllm:([a-z_]+)(?:\{.*\})?\s+([-+.eE\d]+)(?:\s+\d+)?', line)
                if match and match[1] in COUNTERS:
                    value = float(match[2])
                    if math.isfinite(value) and value >= 0:
                        totals[match[1]] = totals.get(match[1], 0) + value
    except (OSError, ValueError):
        pass
    return {name: totals.get(name) for name in COUNTERS}


def counter_delta(before, after):
    return {name: after[name] - before[name] if before[name] is not None and after[name] is not None
            and after[name] >= before[name] else None for name in COUNTERS}


def fraction(num, den):
    return num / den if num is not None and den is not None and 0 <= num <= den and den > 0 else None


def workload_request(system, question):
    # Use the same native Qwen4 template arguments for tokenization and inference.
    chat = {"model": "qwen4", "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    req = urllib.request.Request(BASE + "/tokenize", data=encoded(chat), headers={"Content-Type": "application/json"})
    with LOCAL_HTTP.open(req, timeout=15) as response:
        answer = json.load(response)
    ids = answer["tokens"]
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
            or answer["count"] != len(ids) or answer["max_model_len"] != CONTEXT_TOKENS
            or len(ids) + PERFORMANCE_OUTPUT_TOKENS > CONTEXT_TOKENS):
        raise RuntimeError("invalid tokenization or insufficient room for generation")
    request = {**chat, "temperature": 0, "top_p": 1, "seed": 42, "max_tokens": PERFORMANCE_OUTPUT_TOKENS,
               "stream": True, "stream_options": {"include_usage": True}}
    return request, ids


def prepare_inputs(profile, reference):
    requests, sequences = {}, {}
    for case, question in QUESTIONS:
        requests[case], ids = workload_request(PREFIX, question)
        sequences[case] = ids
    common = os.path.commonprefix(list(sequences.values()))
    if len(common) <= 2 * HISTORICAL_PREFIX_BLOCK:
        raise RuntimeError(f"common prefix is only {len(common)} tokens; need more than two 2112-token blocks")
    signature = {case: {"count": len(ids), "tokens_sha256": sha(encoded(ids)), "request_sha256": sha(encoded(requests[case]))}
                 for case, ids in sequences.items()}
    if profile == "reference":
        reference.update(signature)
    elif signature != reference:
        raise RuntimeError("performance requests or rendered token IDs diverge from the reference")
    emit("prefix_inputs_verified", profile=profile, cases=signature, shared_tokens=len(common),
         shared_tokens_sha256=sha(encoded(common)), historical_block_tokens=HISTORICAL_PREFIX_BLOCK,
         context_limit=CONTEXT_TOKENS, reserved_output=PERFORMANCE_OUTPUT_TOKENS)
    return requests, signature, common


def warmup(profile, bench, deadline, measured_common, signature):
    # Separate long inputs exercise the same prefill and decode shapes. No APC
    # block can carry over from a warmup to a measured request or another warmup.
    send = bench.client(BASE + "/v1")
    previous = [measured_common]
    target_length = statistics.median(row["count"] for row in signature.values())
    for repeat, label in enumerate(("Atelier azur.", "Archive mauve."), 1):
        system = label + "\n" + PREFIX
        req, ids = workload_request(system, "Décris le déroulement d'un inventaire et ses contrôles.")
        shared = max(len(os.path.commonprefix([prior, ids])) for prior in previous)
        if shared >= HISTORICAL_PREFIX_BLOCK or not 0.9*target_length <= len(ids) <= 1.1*target_length:
            raise RuntimeError("warmup would prime the measured prefix or uses the wrong prompt size")
        previous.append(ids)
        req.update(min_tokens=PERFORMANCE_OUTPUT_TOKENS, ignore_eos=True)
        end = min(deadline, time.monotonic()+120)
        with until(end):
            res = send(req, end)
        usage = res["usage"]
        if usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != PERFORMANCE_OUTPUT_TOKENS:
            raise RuntimeError("warmup token counts differ from the requested workload")
        emit("warmup", profile=profile, repeat=repeat, usage=usage, shared_tokens=shared,
             input_sha256=sha(encoded(req)), elapsed_s=res["elapsed_s"], first_visible_text_s=res["first_visible_text_s"])


def performance(profile, bench, deadline, rows, requests, signature):
    send = bench.client(BASE + "/v1")
    for case, request in requests.items():
        for repeat in (1, 2):
            end = min(deadline, time.monotonic() + 120)
            with until(end):
                res = send(request, end)
            content = res["message"]["content"]
            usage = res["usage"]
            tokens = usage.get("completion_tokens")
            visible = res["first_visible_text_s"]
            elapsed = res["elapsed_s"]
            if (not content or not content.strip() or res["finish_reason"] not in {"stop", "length"}
                    or type(tokens) is not int or tokens <= 0 or type(usage.get("prompt_tokens")) is not int
                    or usage["prompt_tokens"] != signature[case]["count"]
                    or visible is None or not 0 <= visible <= elapsed or elapsed <= 0):
                raise RuntimeError("incomplete performance response or token usage")
            row = {"case": case, "repeat": repeat, "content": content, "finish_reason": res["finish_reason"],
                   "usage": usage, "elapsed_s": elapsed, "end_to_end_tokens_per_s": tokens / elapsed,
                   "first_payload_s": res["first_payload_s"], "first_visible_text_s": visible,
                   "prefix_exposure": ("identical_repeat" if repeat == 2 else
                                       "cold" if case == QUESTIONS[0][0] else "shared_new_suffix"),
                   "input_sha256": sha(encoded(request))}
            rows.append(row)
            emit("performance", profile=profile, **row)


def trace_record(profile, record, event_prefix):
    raw = encoded(record)
    checksum = sha(raw)
    key = {name: record[name] for name in ("id", "repeat", "turn")}
    blocks = [raw[i:i+1800] for i in range(0, len(raw), 1800)]
    for i, block in enumerate(blocks):
        emit(event_prefix + "trace_payload_chunk", profile=profile, **key, index=i, count=len(blocks), sha256=checksum,
             data=base64.b64encode(block).decode("ascii"))
    summary = {**key, "start": record["start"], "trace_sha256": checksum}
    if "error" in record:
        summary["error"] = record["error"]
    else:
        summary["response"] = {key: record["response"][key] for key in ("usage", "finish_reason")}
    emit(event_prefix + "quality_record", profile=profile, stream="traces", record=summary)


def quality(profile, bench, deadline, rows, *, format_only=False, split="tuning"):
    expected = {"tuning": 7, "validation": 11}[split]
    cases = {item["id"]: item for item in bench.suite(split)}
    if len(cases) != expected:
        raise ValueError("unexpected quality suite coverage")
    opts = SimpleNamespace(model="qwen4", seed=1701, max_tokens=512, agent_context="on-demand")
    coverage = sorted((name, 0) for name in cases)
    order = coverage.copy()
    random.Random(opts.seed).shuffle(order)
    raw_send = bench.client(BASE + "/v1")
    event_prefix = ("validation_" if split == "validation" else "") + ("format_" if format_only else "")

    def send(request, end):
        # run_task retains the same request object in its trace. Record exactly
        # what the vLLM client transmits, using its public API spelling.
        request.pop("chat_template_kwargs", None)
        request["reasoning_effort"] = "none"
        if format_only:
            system, *other = request["messages"]
            if system["role"] != "system" or not isinstance(system["content"], str):
                raise ValueError("the format arm requires the original system message")
            request["messages"] = [{**system, "content": system["content"] + "\n" + FORMAT_INSTRUCTION}, *other]
        return raw_send(request, end)

    def log(record):
        emit(event_prefix + "quality_record", profile=profile, stream="results", record=record)

    log({"record": "meta", "schema": 1, "start": bench.utc(), "profile": profile, "model": opts.model,
         "target": REPO, "revision": REVISION, "suite_sha256": bench.fingerprint(), "split": split,
         "repeats": 1, "seed": opts.seed, "coverage": coverage, "order": order,
         "max_tokens": opts.max_tokens, "agent_context": opts.agent_context,
         "prompt_condition": "format_instruction" if format_only else "original",
         "extra_system_instruction": FORMAT_INSTRUCTION if format_only else None})
    status = "interrupted"
    try:
        with until(deadline):
            for name, repeat in order:
                row = bench.run_task(cases[name], repeat, opts, send, deadline, lambda rec: trace_record(profile, rec, event_prefix))
                log(row)
                if row["status"] == "transport_error":
                    raise RuntimeError(f"quality transport error {name}: {row.get('error', '')}")
                rows.append(row)
        status = "complete"
    finally:
        log({"record": "end", "status": status, "end": bench.utc(), "completed": len(rows), "expected": expected})


def validation_arms(profile, bench, deadline, results):
    remaining_profiles = len(PROFILES) - PROFILES.index(profile) - 1
    validation_end = deadline - remaining_profiles * 4*60
    for arm in ("original", "format"):
        rows = []
        if validation_end - time.monotonic() < 60:
            emit("validation_skipped", profile=profile, arm=arm, reason="insufficient remaining time")
            continue
        try:
            quality(profile, bench, min(validation_end, time.monotonic()+240), rows,
                    split="validation", format_only=(arm == "format"))
            state = "complete"
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, DeadlineReached) as exc:
            state = "incomplete"
            emit("validation_error", profile=profile, arm=arm, reason=str(exc)[:1000])
        results[arm] = {"status": state, "completed": len(rows), "passed": sum(row["ok"] for row in rows)}


def gpu_sample(profile, phase):
    fields = "memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        row = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                                      text=True, timeout=4).strip().split(", ")
        emit("gpu_sample", profile=profile, phase=phase, fields=dict(zip(fields.split(","), row, strict=True)))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        emit("gpu_sample_unavailable", profile=profile, phase=phase, reason=str(exc)[:300])


def run_profile(profile, model, bench, env, deadline, input_reference, draft_path=None):
    argv = server_argv(model, profile, draft_path)
    emit("profile_start", profile=profile, argv=argv)
    perf_rows, quality_rows, format_rows = [], [], []
    validation = {arm: {"status": "skipped", "completed": 0, "passed": 0} for arm in ("original", "format")}
    delta = dict.fromkeys(COUNTERS)
    accepted = cache_hit = None
    status = "failed"
    start = time.monotonic()
    try:
        with child(argv, env) as proc:
            with until(min(deadline, start + 18*60)):
                wait_ready(proc, model)
            emit("profile_ready", profile=profile, seconds=time.monotonic()-start)
            gpu_sample(profile, "ready")
            requests, signature, common = prepare_inputs(profile, input_reference)
            warmup(profile, bench, deadline, common, signature)
            # Some engine statistics reach the exporter on its periodic tick.
            time.sleep(6)
            before = metrics()
            performance(profile, bench, deadline, perf_rows, requests, signature)
            time.sleep(6)
            after = metrics()
            delta = counter_delta(before, after)
            accepted = fraction(delta[COUNTERS[1]], delta[COUNTERS[0]])
            cache_hit = fraction(delta[COUNTERS[2]], delta[COUNTERS[3]])
            emit("profile_metrics", profile=profile, before=before, after=after, delta=delta)
            gpu_sample(profile, "after_performance")
            quality(profile, bench, min(deadline, time.monotonic() + 360), quality_rows)
            quality(profile, bench, min(deadline, time.monotonic() + 360), format_rows, format_only=True)
            if proc.poll() is not None:
                raise RuntimeError("vLLM terminated before completing the profile")
            missing_metrics = ((profile in MTP_PROFILES | {DRAFT_PROFILE} and accepted is None) or
                               (profile in CACHE_PROFILES and (cache_hit is None or cache_hit <= 0)))
            status = "incomplete" if missing_metrics else "complete"
            if missing_metrics:
                emit("profile_error", profile=profile, reason="effective optimizer activity could not be established")
            validation_arms(profile, bench, deadline, validation)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError, DeadlineReached) as exc:
        emit("profile_error", profile=profile, error_type=type(exc).__name__, reason=str(exc)[:1000])
        status = "incomplete" if perf_rows or quality_rows else "failed"
    finally:
        emit("profile_end", profile=profile, status=status, metrics_delta=delta, accepted_fraction=accepted,
             prefix_hit_fraction=cache_hit, performance_completed=len(perf_rows), quality_completed=len(quality_rows),
             quality_passed=sum(row["ok"] for row in quality_rows), elapsed_s=time.monotonic()-start,
             format_quality_completed=len(format_rows), format_quality_passed=sum(row["ok"] for row in format_rows),
             validation=validation,
             median_first_visible_s=statistics.median(r["first_visible_text_s"] for r in perf_rows) if perf_rows else None)
    return status


def prepare_draft(args, work, env):
    files = {"vllm_dflash_trial.py", "speculation_qwen4/prepare_overlay.py",
             "speculation_qwen4/qwen4_dflash2_taps.diff", "speculation_qwen4/LICENSE-APACHE-2.0.txt"}
    if not args.dflash_bundle_b64 or len(args.dflash_bundle_b64) > 400_000:
        raise ValueError("missing or oversized DFlash2 trial bundle")
    data = base64.b64decode(args.dflash_bundle_b64, validate=True)
    if sha(data) != args.dflash_bundle_sha256:
        raise ValueError("DFlash2 trial bundle hash mismatch")
    bundle = work / "dflash-bundle"
    bundle.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if len(archive.infolist()) != len(files) or set(archive.namelist()) != files:
            raise ValueError("unexpected files in DFlash2 trial bundle")
        for item in archive.infolist():
            path = bundle / item.filename
            if item.file_size > 256_000:
                raise ValueError("oversized DFlash2 trial bundle entry")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read(item))
    sys.path.insert(0, str(bundle))
    import vllm_dflash_trial
    if Path(vllm_dflash_trial.__file__).resolve().parent != bundle:
        raise RuntimeError("incorrect DFlash2 preparer module")
    folder = work / "dflash"
    folder.mkdir()
    return vllm_dflash_trial.prepare(bundle, folder, env.copy())


def run(args, states):
    end = time.monotonic() + WORKER_MINUTES*60
    with until(end), tempfile.TemporaryDirectory(prefix="qwen4-vllm-") as temp:
        work = Path(temp).resolve()
        model = work / "model"
        if len(args.metadata_b64) > 128_000:
            raise ValueError("metadata too large")
        inventory = admitted_inventory(json.loads(base64.b64decode(args.metadata_b64, validate=True)))
        bench = quality_suite(args, work / "quality")
        if not shutil.which("vllm"):
            raise RuntimeError("vllm executable absent from the job image")
        gpu_preflight()
        # The launcher supplies no account secrets. The public downloader is
        # explicitly anonymous and the serving process sees a fresh offline cache.
        env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "QWEN_RESULT_TOKEN"}}
        env.update(HF_HOME=str(work / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", HF_XET_CHUNK_CACHE_SIZE_BYTES="0", VLLM_NO_USAGE_STATS="1")
        t0 = time.monotonic()
        with until(min(end, t0 + 45*60)):
            model_snapshot(model, inventory, env)
        emit("snapshot_ready", elapsed_s=time.monotonic()-t0)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_RUST_FRONTEND="0",
                   TOKENIZERS_PARALLELISM="false", HF_MODULES_CACHE=str(work / "trusted-modules"))
        input_reference = {}
        for profile in PROFILES:
            if end - time.monotonic() < 60:
                break
            profile_env, draft = env, None
            if profile == DRAFT_PROFILE:
                if states["reference_bf16"] != "complete":
                    emit("profile_skipped", profile=profile, reason="BF16 comparison profile unavailable")
                    continue
                states[profile] = "running"
                try:
                    with until(min(end, time.monotonic() + 7*60)):
                        draft, profile_env = prepare_draft(args, work, env)
                except Exception as exc:
                    emit("profile_error", profile=profile, error_type=type(exc).__name__, reason=str(exc)[:1000])
                    states[profile] = "failed"
                    continue
            states[profile] = "running"
            states[profile] = run_profile(profile, model, bench, profile_env, end, input_reference, draft)
            if profile == "reference" and states[profile] != "complete":
                break
    return "complete" if all(value == "complete" for value in states.values()) else "incomplete"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--metadata-b64")
    parser.add_argument("--quality-bundle-b64")
    parser.add_argument("--quality-bundle-sha256")
    parser.add_argument("--dflash-bundle-b64")
    parser.add_argument("--dflash-bundle-sha256")
    args = parser.parse_args()
    if not args.execute:
        emit("plan", repo=REPO, revision=REVISION, profiles=PROFILES, total_minutes=WORKER_MINUTES, download_minutes=45)
        return 0
    states = dict.fromkeys(PROFILES, "not_started")
    status = "failed"

    def stopped(signum, _frame):
        raise WorkerStopped(f"received signal {signum}")

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    try:
        status = run(args, states)
    except (Exception, WorkerStopped) as exc:
        emit("campaign_error", error_type=type(exc).__name__, reason=str(exc)[:1000])
        for profile in PROFILES:
            if states[profile] == "running":
                states[profile] = "incomplete"
        if any(value != "not_started" for value in states.values()):
            status = "incomplete"
    finally:
        emit("campaign_end", status=status, profiles=states, repo=REPO, revision=REVISION)
    return int(status != "complete")


if __name__ == "__main__":
    sys.exit(main())
