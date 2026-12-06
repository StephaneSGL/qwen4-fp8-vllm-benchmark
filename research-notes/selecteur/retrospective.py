"""Reanalyse paired task timings. Both prompt conditions were actually measured separately."""
import argparse
import hashlib
import json
from pathlib import Path


def paired_quality(profiles, modes, split, condition):
    times, successes, calls = {}, {}, {}
    prefix = "validation_" if split == "validation" else ""
    for mode in modes:
        quality = profiles[mode]["quality"]
        original = {r["id"]: r for r in quality[prefix + "quality_record"]}
        formatted = {r["id"]: r for r in quality[prefix + "format_quality_record"]}
        if original.keys() != formatted.keys() or len(original) != (11 if split == "validation" else 7):
            raise ValueError("coverage mismatch")
        times[mode], successes[mode], calls[mode] = {}, {}, {}
        for case, first in original.items():
            runs = [first] if condition != "format" else [formatted[case]]
            if condition == "retry_replay" and not first["ok"]:
                runs.append(formatted[case])
            times[mode][case] = sum(r["elapsed_s"] for r in runs)
            successes[mode][case] = any(r["ok"] for r in runs)
            calls[mode][case] = len(runs)
    a, b = modes
    if successes[a] != successes[b]:
        raise ValueError("pointwise best-time bound requires identical success masks")
    wins = sum(successes[a].values())
    total = {m: sum(times[m].values()) for m in modes}
    oracle = sum(min(times[a][i], times[b][i]) for i in times[a])
    return {"modes": modes, "tasks": len(times[a]), "successes_each": wins,
            "attempts": {m: sum(calls[m].values()) for m in modes},
            "total_s": total, "s_per_success": {m: total[m] / wins for m in modes},
            "faster_counts": {m: sum(times[m][i] < times[other][i] for i in times[m])
                              for m, other in [(a, b), (b, a)]},
            "free_oracle_total_s": oracle, "gain_over_best_fixed_s": min(total.values()) - oracle}


def analyse(repo):
    result = {}
    for filename, modes in [("dflash2-pair", ["reference_bf16", "dflash2_bf16"]),
                            ("long-prefix", ["reference", "mtp"])]:
        raw = (repo / "results" / (filename + ".json")).read_bytes()
        profiles = json.loads(raw)["profiles"]
        result[filename] = {"input_sha256": hashlib.sha256(raw).hexdigest(),
                            "groups": {split + "/" + cond: paired_quality(profiles, modes, split, cond)
                                       for split in ("tuning", "validation")
                                       for cond in ("original", "format", "retry_replay")}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    print(json.dumps(analyse(parser.parse_args().repo), indent=2, allow_nan=False))
