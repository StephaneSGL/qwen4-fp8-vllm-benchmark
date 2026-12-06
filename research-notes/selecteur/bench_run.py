"""Common client for fixed engines and the one-GPU admission controller."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import http.client
import json
import random
from time import monotonic

from selector import features

REPAIR = "Reprends la tâche et vérifie ta réponse. Respecte exactement le format demandé. Donne la réponse complète."
LOADS = (1, 4)
SEED = 1701


def body(task, retry=False):
    messages = [dict(message) for message in task["messages"]]
    if retry:
        messages[-1]["content"] += "\n" + REPAIR
    return {"model": "qwen4", "messages": messages, "max_tokens": task["max_tokens"],
            "temperature": 0.0, "top_p": 1.0, "seed": SEED, "reasoning_effort": "none",
            "stream": True, "stream_options": {"include_usage": True}}


def serve_task(task, send, grade, arrival, expected_counts=None):
    start = monotonic()
    attempts, ok = [], False
    first = None
    for attempt in range(2):
        payload = body(task, attempt > 0)
        sent = monotonic()
        record = {"request_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}
        try:
            r = send(payload, min(start + 180., sent + 90.))
            text = r["message"]["content"] or ""
            reason = r["finish_reason"]
            usage = {k: r["usage"][k] for k in ("prompt_tokens", "completion_tokens")}
            if any(type(n) is not int or n < 0 for n in usage.values()):
                raise ValueError("unusable token accounting")
            if expected_counts is not None and usage["prompt_tokens"] != expected_counts[attempt]["count"]:
                raise RuntimeError(f"actual prompt length differs from pinned template: {task['id']}, attempt {attempt+1}")
            visible = r["first_visible_text_s"]
            if first is None and visible is not None:
                first = sent - arrival + visible
            record.update(text=text, finish=reason, usage=usage, visible_s=visible,
                          engine_http_s=r["elapsed_s"])
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", finish="transport")
        else:
            # Even a length-capped response may satisfy the requested contract.
            ok = reason in ("stop", "length") and grade(task, text)
        record.update(ok=ok, wall_s=monotonic() - sent)
        attempts.append(record)
        if ok:
            break
    end = monotonic()
    return {"id": task["id"], "split": task["split"], "ok": ok, "attempts": attempts,
            "service_s": end - start, "total_s": end - arrival, "first_visible_s": first}


def ordered(cases, rep):
    cases = sorted(cases, key=lambda x: x["id"])
    random.Random(9173 + rep).shuffle(cases)
    return cases


def admissions(cases, rep, batch_size=None):
    """Same arrivals for both concurrency limits: six singles, then a pending FIFO of 12."""
    cases = ordered(cases, rep)
    pattern = (batch_size,) if batch_size is not None else (1, 1, 1, 1, 1, 1, 12)
    start, group = 0, 0
    while start < len(cases):
        n = pattern[group % len(pattern)]
        if n < 1:
            raise ValueError("empty admission")
        yield cases[start:start+n]
        start += n
        group += 1


def run_stream(cases, load, arm, policy, engine, grade, write, rep=0, batch_size=None):
    """Closed batches. All requests in a batch arrive before selection, FIFO waves of 'load'."""
    rows = []
    with ThreadPoolExecutor(max_workers=load) as pool:
        for index, batch in enumerate(admissions(cases, rep, batch_size)):
            arrival = monotonic()
            resident = engine.mode
            scores = {}
            if arm == "selector":
                mode, scores = policy.decide([features(t) for t in batch], load, resident)
            else:
                mode = arm
            decision_s = monotonic() - arrival
            engine.use(mode)
            for i in range(0, len(batch), load):
                wave = batch[i:i + load]
                counts = getattr(engine, "token_counts", {})
                futures = [pool.submit(serve_task, task, engine.send, grade, arrival, counts.get(task["id"]))
                           for task in wave]
                for task, future in zip(wave, futures, strict=True):
                    row = future.result()
                    row.update(mode=mode, arm=arm, load=load, rep=rep, batch=index,
                               features=asdict(features(task)), decision_s=decision_s)
                    rows.append(row)
                    write("task", row)
            write("batch", {"load": load, "rep": rep, "arm": arm, "batch": index,
                            "n": len(batch), "wall_s": monotonic()-arrival, "decision_s": decision_s,
                            "resident_before": resident, "mode": mode,
                            "scores": {m: v if v != float("inf") else None for m, v in scores.items()}})
    return rows
