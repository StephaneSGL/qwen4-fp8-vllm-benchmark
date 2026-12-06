"""Validate one closed campaign before reporting paired, client-side results (CPU only).

Usage: python3 summarize.py RUN_DIRECTORY [--slo-seconds SECONDS]
Also accepts events.jsonl or a provider log containing Q4ROUTE records. The test corpus,
request hashes, grader and policy are replayed from the matching campaign source files.

Times are seconds. Queue latency starts when a closed batch arrives, before routing and
possible engine replacement. Reported tokens/s = all accounted output tokens, including
unsuccessful attempts, divided by summed batch wall time. An interrupted attempt can
have unreported tokens. Final process teardown is in the stream duration, outside batch
wall time. A gain in latency is fixed minus selector, positive when the selector is faster.
Percentiles are empirical (median and nearest-rank p95). Repetitions reuse the same tasks.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from bench_run import LOADS, admissions, body
from campaign import digest, startup_evidence
from selector import MODES, Policy, features
from tasks import grade, tasks


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, zero=False):
    return type(value) in (float, int) and math.isfinite(value) and (value >= 0 if zero else value > 0)


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.mean(values), "p50": statistics.median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1], "min": values[0], "max": values[-1]}


def read_events(path):
    lines = path.read_text().splitlines()
    # The canonical event journal contains only structured records. In provider output,
    # restrict ourselves to marker lines, never to a Q4ROUTE substring in a model's text.
    raw_records = [line.removeprefix("Q4ROUTE ") for line in lines if line.startswith("Q4ROUTE ")]
    return [json.loads(line) for line in (raw_records or lines) if line.strip()]


def validate_task(row, case, token_lengths):
    task_id = case["id"]
    require(row["features"] == asdict(features(case)), f"features: {task_id}")
    attempts = row["attempts"]
    require(len(attempts) in (1, 2) and type(row["ok"]) is bool, f"attempt count/status: {task_id}")
    visible_count = 0
    for number, attempt in enumerate(attempts):
        payload = body(case, retry=number > 0)
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        require(attempt["request_sha256"] == fingerprint, f"request hash: {task_id}/{number + 1}")
        require(positive(attempt["wall_s"], zero=True), f"attempt wall time: {task_id}")
        finish = attempt["finish"]
        if finish == "transport":
            require(row["split"] != "cal" and bool(attempt.get("error")), f"transport: {task_id}")
            ok = False
        else:
            usage = attempt["usage"]
            require(all(type(usage[k]) is int and usage[k] >= 0 for k in ("completion_tokens", "prompt_tokens")),
                    f"token usage: {task_id}")
            require(usage["prompt_tokens"] == token_lengths[number]["count"], f"served prompt length: {task_id}/{number + 1}")
            require(usage["completion_tokens"] <= case["max_tokens"], f"token cap: {task_id}")
            http, visible = attempt["engine_http_s"], attempt["visible_s"]
            require(positive(http, zero=True) and http <= attempt["wall_s"] + 1e-5, f"HTTP time: {task_id}")
            if visible is not None:
                require(positive(visible, zero=True) and visible <= http + 1e-5, f"first text: {task_id}")
                visible_count += 1
            ok = finish in ("stop", "length") and grade(case, attempt["text"])
        require(attempt["ok"] is ok, f"replayed grade: {task_id}/{number + 1}")
        if ok:
            require(number == len(attempts) - 1, f"attempt after success: {task_id}")
    require(row["ok"] is attempts[-1]["ok"] and (row["ok"] or len(attempts) == 2), f"final grade: {task_id}")
    total, service, first = row["total_s"], row["service_s"], row["first_visible_s"]
    require(positive(total) and positive(service) and service <= total + 1e-5 and
            sum(a["wall_s"] for a in attempts) <= service + 1e-5, f"client times: {task_id}")
    require((first is None) == (visible_count == 0) and
            (first is None or (positive(first, zero=True) and first <= total + 1e-5)), f"first visible: {task_id}")


def validate_stream(rows, batches, cases, key, modes, policy, lengths):
    split, rep, load, arm = key
    planned_batches = list(admissions(cases, rep))
    planned = [case for group in planned_batches for case in group]
    require([r["id"] for r in rows] == [t["id"] for t in planned], f"missing, repeated or out-of-order task: {key}")
    require(len(batches) == len(planned_batches), f"missing batch: {key}")
    resident = arm if split == "cal" else None
    start = 0
    for index, (chunk, batch) in enumerate(zip(planned_batches, batches, strict=True)):
        group = rows[start:start + len(chunk)]
        start += len(chunk)
        if arm == "selector":
            mode, scores = policy.decide([features(t) for t in chunk], load, resident)
            logged = {m: None if not math.isfinite(v) else v for m, v in scores.items()}
            require(batch["scores"] == logged, f"replayed scores: {key}/{index}")
        else:
            mode = arm
        require(batch["mode"] == mode and mode in modes and batch["resident_before"] == resident,
                f"decision/resident: {key}/{index}")
        require(batch["batch"] == index and batch["n"] == len(chunk) and positive(batch["wall_s"])
                and positive(batch["decision_s"], zero=True) and batch["decision_s"] <= batch["wall_s"], f"batch: {key}/{index}")
        for row, case in zip(group, chunk, strict=True):
            require(row["batch"] == index and row["mode"] == mode and row["decision_s"] == batch["decision_s"]
                    and row["total_s"] <= batch["wall_s"] + 1e-5 and row["total_s"] + 1e-5 >= batch["decision_s"],
                    f"batch/request mismatch: {key}/{index}")
            validate_task(row, case, lengths[case["id"]])
        resident = mode


def check_launch(mode, argv):
    flags = {"--dtype": "bfloat16", "--kv-cache-dtype": "auto", "--block-size": "1152",
             "--load-format": "safetensors", "--tensor-parallel-size": "1", "--max-num-seqs": "4",
             "--max-model-len": "8192", "--attention-config.indexer_kv_dtype": "fp8"}
    require(argv[:2] == ["vllm", "serve"] and "--no-enable-prefix-caching" in argv, "unexpected serving command")
    for flag, value in flags.items():
        require(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value, f"engine argument: {flag}")
    require(argv.count("--speculative-config") == int(mode != "base"), "unexpected speculative configuration")
    if mode != "base":
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        expected = ("mtp", 3) if mode == "mtp" else ("dflash", 7)
        require((spec["method"], spec["num_speculative_tokens"]) == expected, "draft configuration mismatch")


def check_ready(data):
    mode, evidence = data["mode"], data["engine"]
    lines = [f"Resolved architecture: {arch}" for arch in evidence["architectures"]]
    lines.extend(f"Setting attention block size to {n}" for n in evidence["logged_block_overrides"])
    lines.append(evidence["config_line"])
    require(startup_evidence("\n".join(lines), mode) == evidence, "runtime engine evidence differs")
    key = "spec_decode_num_draft_tokens_total"
    delta = (data["counters_after"][key] or 0.) - (data["counters_before"][key] or 0.)
    require((delta == 0 if mode == "base" else delta > 0) and positive(data["ready_s"]) and
            positive(data["startup_s"]) and data["ready_s"] <= data["startup_s"], "engine readiness/counters")


def validate(events, frozen_file=None):
    require(bool(events) and events[-1]["event"] == "complete", "incomplete campaign: missing terminal seal")
    require(all(sum(e["event"] == name for e in events) == 1 for name in ("manifest", "frozen", "complete")),
            "missing or duplicate manifest/seal")
    manifest = next(e for e in events if e["event"] == "manifest")
    modes = tuple(manifest["modes"])
    require(modes in (MODES[:2], MODES) and tuple(manifest["loads"]) == LOADS, "unexpected modes or loads")
    for name in ("tasks.py", "bench_run.py", "campaign.py", "selector.py", "lengths.json"):
        require(manifest["sources"][name] == hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest(),
                f"campaign source diverged: {name}")
    cases = {split: tasks(split) for split in ("cal", "test")}
    lengths = json.loads(Path(__file__).with_name("lengths.json").read_bytes())
    require(set(lengths) == {case["id"] for split in cases.values() for case in split}, "token length manifest coverage")
    for split_cases in cases.values():
        for case in split_cases:
            attempts = lengths[case["id"]]
            require(len(attempts) == 2 and all(type(a["count"]) is int and 0 < a["count"] <= 8192 - case["max_tokens"]
                                                for a in attempts), f"token length manifest: {case['id']}")
    for split, expected in (("cal", 24), ("test", 36)):
        require(len(cases[split]) == expected and digest(cases[split]) == manifest[split], f"corpus mismatch: {split}")
    rows, batches = defaultdict(list), defaultdict(list)
    memory, spans, starts, cal = {}, {}, [], []
    lifecycle = defaultdict(lambda: {"startup": [], "shutdown": []})
    resident = launching = None
    arms = [*modes, "selector"]
    tags = [f"test-{rep}-{load}-{arm}" for rep in range(2) for load in (LOADS if rep == 0 else LOADS[::-1])
            for arm in (arms if (rep == 0) == (load == 1) else arms[::-1])]
    active = policy = seal = None
    phase = "init"
    for event in events:
        typ = event["event"]
        data = {k: v for k, v in event.items() if k not in ("event", "unix_s")}
        if typ == "manifest":
            require(phase == "init", "manifest order")
            phase = "cal"
        elif typ == "frozen":
            require(phase == "cal" and data["test_manifest"] == manifest["test"] and tuple(data["modes"]) == modes and
                    digest(cal) == data["calibration_sha256"], "invalid calibration seal")
            require(set(data["startup"]) == set(modes) == set(data["shutdown"]), "unmatched mode lifecycle cost")
            for mode in modes:
                for action in ("startup", "shutdown"):
                    require(lifecycle[f"cal-{mode}"][action] == [data[action][mode]], "unverified calibration lifecycle")
                for load in LOADS:
                    key = ("cal", 0, load, mode)
                    validate_stream(rows[key], batches[key], cases["cal"], key, modes, None, lengths)
            policy = Policy(cal, data["startup"], data["shutdown"])
            seal, phase = data, "test"
        elif typ == "stream_start":
            require(phase == "test" and active is None and len(starts) < len(tags) and data["tag"] == tags[len(starts)],
                    "final stream starts out of order or before freeze")
            active = data["tag"]
            starts.append(active)
            spans[active] = event["unix_s"]
        elif typ == "stream_end":
            require(active is not None and data["tag"] == active and resident is None and launching is None, "unmatched stream end/teardown")
            spans[active] = event["unix_s"] - spans[active]
            require(positive(spans[active]), "nonpositive stream duration")
            active = None
        elif typ in ("launch", "ready", "shutdown"):
            mode = data["mode"]
            require(mode in modes and (phase == "cal" or active is not None), "engine event outside campaign")
            tag = active or f"cal-{mode}"
            if typ == "launch":
                require(resident is None and launching is None, "overlapping engine launch")
                check_launch(mode, data["argv"])
                launching = mode
            elif typ == "ready":
                require(mode == launching, "readiness without corresponding launch")
                check_ready(data)
                resident, launching = mode, None
                lifecycle[tag]["startup"].append(data["startup_s"])
            else:
                require(mode == resident and positive(data["seconds"], zero=True), "shutdown mode/time")
                resident = None
                lifecycle[tag]["shutdown"].append(data["seconds"])
        elif typ in ("task", "batch"):
            rep, load, arm = (data[k] for k in ("rep", "load", "arm"))
            split = data.get("split", phase)
            require(phase == split and load in LOADS, "task phase/load mismatch")
            require(resident == data["mode"] and launching is None, "request logged against an unavailable mode")
            if phase == "cal":
                require(arm in modes and rep == 0, "unexpected calibration arm/repetition")
                if typ == "task":
                    cal.append(data)
            else:
                require(phase == "test" and active == f"test-{rep}-{load}-{arm}", "test task outside its stream")
            key = (split, rep, load, arm)
            (rows if typ == "task" else batches)[key].append(data)
        elif typ == "memory":
            tag = data["tag"]
            require(tag not in memory and data["samples"] > 0 and 0 <= data["min_mib"] <= data["max_mib"] and
                    ((phase == "cal" and tag in {f"cal-{m}" for m in modes}) or (phase == "test" and tag == active)), "memory trace mismatch")
            memory[tag] = data["max_mib"]
    require(phase == "test" and active is None and starts == tags and digest(seal) == events[-1]["seal_sha256"],
            "incomplete streams or terminal seal mismatch")
    if frozen_file is not None:
        require(json.loads(frozen_file.read_bytes()) == seal, "frozen.json differs from event seal")
    require(set(memory) == set(tags) | {f"cal-{m}" for m in modes}, "missing GPU memory observations")
    for rep in range(2):
        for load in LOADS:
            for arm in arms:
                key = ("test", rep, load, arm)
                validate_stream(rows[key], batches[key], cases["test"], key, modes, policy, lengths)
    return modes, rows, batches, memory, spans, lifecycle


def metrics(rows, batches, spans, memory, slo):
    attempts = [a for r in rows for a in r["attempts"]]
    measured = [a for a in attempts if a["finish"] != "transport"]
    good = [r for r in rows if r["ok"]]
    wall = sum(b["wall_s"] for b in batches)
    output_tokens = sum(a["usage"]["completion_tokens"] for a in measured)
    cap = [a for a in measured if a["finish"] == "length"]
    final_cap = [r for r in rows if r["attempts"][-1]["finish"] == "length"]
    by_queue_size = []
    for size in sorted({b["n"] for b in batches}):
        selected = [b for b in batches if b["n"] == size]
        batch_ids = {(b["rep"], b["batch"]) for b in selected}
        group = [r for r in rows if (r["rep"], r["batch"]) in batch_ids]
        seconds = sum(b["wall_s"] for b in selected)
        tokens = sum(a["usage"]["completion_tokens"] for r in group for a in r["attempts"] if a["finish"] != "transport")
        solved = sum(r["ok"] for r in group)
        by_queue_size.append({"pending": size, "admissions": len(selected), "tasks": len(group), "solved": solved,
                              "sum_final_latency_s_per_solved": sum(r["total_s"] for r in group) / solved if solved else None,
                              "final_s": distribution(r["total_s"] for r in group),
                              "first_visible_s": distribution(r["first_visible_s"] for r in group if r["first_visible_s"] is not None),
                              "batch_wall_s": seconds, "reported_output_tokens_per_wall_s": tokens / seconds,
                              "decision_per_batch_s": distribution(b["decision_s"] for b in selected),
                              "batches_by_mode": dict(Counter(b["mode"] for b in selected))})
    return {"tasks": len(rows), "solved": len(good), "failed": len(rows) - len(good),
            "by_queue_size": by_queue_size,
            "attempts": len(attempts), "retried_tasks": sum(len(r["attempts"]) > 1 for r in rows),
            "first_pass_solved": sum(r["attempts"][0]["ok"] for r in rows),
            "recovered_on_second_attempt": sum(len(r["attempts"]) == 2 for r in good),
            "transport_attempts": len(attempts) - len(measured),
            "tasks_with_transport": sum(any(a["finish"] == "transport" for a in r["attempts"]) for r in rows),
            "length_capped_attempts_passed": sum(a["ok"] for a in cap), "length_capped_attempts_failed": sum(not a["ok"] for a in cap),
            "length_capped_final_passed": sum(r["ok"] for r in final_cap), "length_capped_final_failed": sum(not r["ok"] for r in final_cap),
            "reported_output_tokens": output_tokens, "timed_batches_wall_s": wall, "whole_streams_s": sum(spans),
            "reported_output_tokens_per_wall_s": output_tokens / wall, "solved_per_wall_s": len(good) / wall,
            "wall_s_per_solved": wall / len(good) if good else None,
            "sum_final_latency_s_per_solved": sum(r["total_s"] for r in rows) / len(good) if good else None,
            "task_final_s": distribution(r["total_s"] for r in rows), "successful_final_s": distribution(r["total_s"] for r in good),
            "failed_final_s": distribution(r["total_s"] for r in rows if not r["ok"]),
            "first_visible_s": distribution(r["first_visible_s"] for r in rows if r["first_visible_s"] is not None),
            "tasks_without_visible": sum(r["first_visible_s"] is None for r in rows),
            "task_service_s": distribution(r["service_s"] for r in rows),
            "pre_service_queue_and_switch_s": distribution(r["total_s"] - r["service_s"] for r in rows),
            "attempt_wall_s": distribution(a["wall_s"] for a in attempts), "attempt_http_s": distribution(a["engine_http_s"] for a in measured),
            "attempts_wall_per_task_s": distribution(sum(a["wall_s"] for a in r["attempts"]) for r in rows),
            "decision_per_batch_s": distribution(b["decision_s"] for b in batches), "decision_total_s": sum(b["decision_s"] for b in batches),
            "cold_starts": sum(b["resident_before"] is None for b in batches),
            "mode_switches": sum(b["resident_before"] not in (b["mode"], None) for b in batches),
            "batches_by_mode": dict(Counter(b["mode"] for b in batches)), "sampled_max_gpu_mib": max(memory),
            "solved_within_slo": None if slo is None else sum(r["total_s"] <= slo for r in good)}


def primary(rows):
    """All arrival-to-final latencies (failures included) divided by successes."""
    solved = sum(r["ok"] for r in rows)
    return {"tasks": len(rows), "solved": solved, "success_rate": solved / len(rows) if rows else None,
            "s_per_solved": sum(r["total_s"] for r in rows) / solved if solved else None}


def pilot_rule(records, modes):
    """Predeclared descriptive rule. A zero-success comparator makes its ratio undefined."""
    comparisons = []
    for rep in (0, 1, "pooled"):
        counts = {arm: primary([r for r in rows if rep == "pooled" or r["rep"] == rep])
                  for arm, rows in records.items()}
        route = counts["selector"]
        ratios = {m: route["s_per_solved"] / counts[m]["s_per_solved"]
                  if route["s_per_solved"] is not None and counts[m]["s_per_solved"] else None for m in modes}
        best, ratio = None, None
        if all(r is not None for r in ratios.values()):
            best = min(modes, key=lambda m: counts[m]["s_per_solved"])
            ratio = ratios[best]
        comparisons.append({"rep": rep, "primary_by_arm": counts, "selector_over_fixed": ratios,
                            "best_fixed": best, "selector_over_best_fixed": ratio})
    pooled = comparisons[-1]
    primary_by_arm = pooled["primary_by_arm"]
    enough_solved = all(primary_by_arm["selector"]["solved"] >= primary_by_arm[m]["solved"] for m in modes)
    ratios = [part["selector_over_best_fixed"] for part in comparisons]
    defined = all(value is not None for value in ratios)
    meets = (ratios[2] <= 0.90 and enough_solved and ratios[0] < 1 and ratios[1] < 1) if defined else None
    status = "met" if meets else "not_met"
    if not defined:
        status = "inconclusive_undefined_ratio"
    elif tuple(modes) != MODES:
        status = "exploratory_reduced_modes"
    return {"status": status, "confirmatory_rule_met": meets if defined and tuple(modes) == MODES else None,
            "pooled_selector_successes_at_least_each_fixed": enough_solved,
            "reduced_modes": tuple(modes) != MODES, "comparisons": comparisons}


def scenario_sensitivity(records, modes, families):
    """Delete observations following measurement; no rescheduling or recomputation of queues."""
    output = []
    for family in sorted(set(families.values())):
        kept, family_scores = {}, {}
        for arm, rows in records.items():
            kept[arm] = [r for r in rows if families[r["id"]] != family]
            scenario = [r for r in rows if families[r["id"]] == family]
            family_scores[arm] = primary(scenario)
        output.append({"omitted_family": family, "omitted_family_outcomes": family_scores,
                       "remaining_observations": pilot_rule(kept, modes)})
    return output


def calibration_oracle(rows, load, modes):
    """In-sample service-time envelope, excluding queue and engine changes. No runtime policy."""
    paired = {m: {r["id"]: r for r in rows["cal", 0, load, m]} for m in modes}
    ids = list(paired[modes[0]])
    agree = sum(len({paired[m][k]["ok"] for m in modes}) == 1 for k in ids)
    solved = sum(r["ok"] for r in paired[modes[0]].values())
    result = {"load": load, "tasks": len(ids), "same_outcome_tasks": agree, "different_outcome_tasks": len(ids) - agree,
              "oracle_s_per_solved": None, "best_fixed_s_per_solved": None, "oracle_over_best_fixed": None}
    if agree == len(ids) and solved:
        oracle = sum(min(paired[m][k]["service_s"] for m in modes) for k in ids) / solved
        fixed = min(sum(r["service_s"] for r in group.values()) for group in paired.values()) / solved
        result.update(oracle_s_per_solved=oracle, best_fixed_s_per_solved=fixed, oracle_over_best_fixed=oracle / fixed)
    return result


def analyze(events, frozen_file=None, slo=None):
    require(slo is None or positive(slo), "SLO must be positive finite seconds")
    modes, rows, batches, memory, spans, lifecycle = validate(events, frozen_file)
    result = {"seal_sha256": events[-1]["seal_sha256"], "modes": modes, "slo_s": slo, "arms": [], "selector_vs_fixed": [],
              "pilot_by_load": [], "drop_one_family_observed_latencies": [], "calibration_service_oracle": []}
    families = {t["id"]: t["family"] for t in tasks("test")}
    for load in LOADS:
        pooled = {arm: [r for rep in (0, 1) for r in rows["test", rep, load, arm]] for arm in (*modes, "selector")}
        result["pilot_by_load"].append({"load": load, **pilot_rule(pooled, modes)})
        result["drop_one_family_observed_latencies"].append({"load": load, "scenarios": scenario_sensitivity(pooled, modes, families)})
        result["calibration_service_oracle"].append(calibration_oracle(rows, load, modes))
        for reps in ([0], [1], [0, 1]):
            stats, per_arm = {}, {}
            for arm in (*modes, "selector"):
                keys = [("test", rep, load, arm) for rep in reps]
                tags = [f"test-{rep}-{load}-{arm}" for rep in reps]
                records = [r for k in keys for r in rows[k]]
                per_arm[arm] = {(r["rep"], r["id"]): r for r in records}
                stats[arm] = metrics(records, [b for k in keys for b in batches[k]], [spans[t] for t in tags], [memory[t] for t in tags], slo)
                for action in ("startup", "shutdown"):
                    values = [v for tag in tags for v in lifecycle[tag][action]]
                    require(len(values) == stats[arm]["cold_starts"] + stats[arm]["mode_switches"], "launch count differs from batch transitions")
                    stats[arm][f"measured_{action}_s"] = distribution(values)
                result["arms"].append({"load": load, "rep": reps[0] if len(reps) == 1 else "pooled", "arm": arm, **stats[arm]})
            for arm in modes:
                paired = [(r, per_arm["selector"][k]) for k, r in per_arm[arm].items()]
                gains = [r["total_s"] - s["total_s"] for r, s in paired]
                both = [(r, s) for r, s in paired if r["ok"] and s["ok"]]
                fixed, selector = stats[arm], stats["selector"]
                fixed_cost = fixed["sum_final_latency_s_per_solved"]
                route_cost = selector["sum_final_latency_s_per_solved"]
                result["selector_vs_fixed"].append({"load": load, "rep": reps[0] if len(reps) == 1 else "pooled", "fixed": arm,
                    "latency_saved_s": distribution(gains), "both_solved_latency_saved_s": distribution(r["total_s"] - s["total_s"] for r, s in both),
                    "faster": sum(g > 0 for g in gains), "slower": sum(g < 0 for g in gains), "ties": gains.count(0),
                    "both_solved": len(both), "only_selector_solved": sum(s["ok"] and not r["ok"] for r, s in paired),
                    "only_fixed_solved": sum(r["ok"] and not s["ok"] for r, s in paired), "neither_solved": sum(not r["ok"] and not s["ok"] for r, s in paired),
                    "wall_s_saved": fixed["timed_batches_wall_s"] - selector["timed_batches_wall_s"],
                    "primary_ratio_selector_over_fixed": route_cost / fixed_cost if fixed_cost and route_cost is not None else None,
                    "final_latency_per_solved_reduction_fraction": 1 - route_cost / fixed_cost if fixed_cost and route_cost is not None else None,
                    "solved_per_wall_s_change": selector["solved_per_wall_s"] - fixed["solved_per_wall_s"],
                    "reported_output_tokens_per_wall_s_change": selector["reported_output_tokens_per_wall_s"] - fixed["reported_output_tokens_per_wall_s"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run directory, events.jsonl or provider log")
    parser.add_argument("--slo-seconds", type=float, help="optional arrival-to-correct-answer target, in seconds")
    args = parser.parse_args()
    path = args.run / "events.jsonl" if args.run.is_dir() else args.run
    frozen = path.with_name("frozen.json")
    try:
        if args.run.is_dir() and not frozen.is_file():
            raise ValueError("missing frozen.json in run directory")
        result = analyze(read_events(path), frozen if frozen.is_file() else None, args.slo_seconds)
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Campaign rejected: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
