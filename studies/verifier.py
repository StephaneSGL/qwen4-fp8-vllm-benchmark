"""Check the published measurements using Python 3 and NumPy."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
PHASES = ("natural_first", "natural_repeat", "fixed64")
MATRIX = {
    "000": (130.9, 135.8, 123.2),
    "100": (123.6, 144.6, 131.1),
    "000p": (131.0, 136.1, 123.5),
    "111": (107.2, 141.7, 143.3),
    "111p": (108.5, 143.3, 143.6),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context, tolerance=1e-6):
    require(math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0),
            f"{context}: {actual} != {expected}")


def rate(rows):
    return 1000 * sum(int(r["tokens_sortie"]) for r in rows) / sum(
        float(r["duree_ms"]) for r in rows
    )


def verify_server():
    with (DATA / "mesures-rtx.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["experience"] for r in rows)
    require(counts == {"matrice": 1536, "etapes": 768, "abstention": 936}, str(counts))
    groups = defaultdict(list)
    profiles = defaultdict(list)
    for r in rows:
        key = (r["experience"], int(r["periode"]), r["phase"])
        groups[key].append(r)
        profiles[(r["experience"], r["profil"], r["phase"])].append(r)
        if r["phase"] == "fixed64":
            require(int(r["tokens_sortie"]) == 64, str(key))
    for key, rr in groups.items():
        expected = 8 if key[-1] == "fresh" else 32
        require(len(rr) == expected and len({r["cas"] for r in rr}) == expected, str(key))
    matrix = defaultdict(list)
    for (study, _, phase), rr in groups.items():
        if study == "matrice":
            matrix[(rr[0]["profil"], phase)].append(rate(rr))
    for profile, numbers in MATRIX.items():
        for phase, number in zip(PHASES, numbers):
            close(median(matrix[(profile, phase)]), number, (profile, phase), 0.05)
    for phase, best, number in zip(PHASES, ("00s", "10s", "11s"), (136.4, 147.1, 145.0)):
        candidates = {p: median(v) for (p, ph), v in matrix.items() if ph == phase}
        require(max(candidates, key=candidates.get) == best, phase)
        close(candidates[best], number, phase, 0.05)
    result = json.loads((DATA / "resultats-rtx.json").read_text(encoding="utf-8"))
    for trial in result["etapes"]:
        for phase, expected in trial["phases"].items():
            original = groups["etapes", trial["temoin"], phase]
            patched = groups["etapes", trial["position"], phase]
            close(100 * (rate(patched) / rate(original) - 1), expected["debit_ecart_pct"], phase)
            by_case = {r["cas"]: float(r["duree_ms"]) for r in original}
            delta = median(float(r["duree_ms"]) - by_case[r["cas"]] for r in patched)
            close(delta, expected["temps_apparie_median_ms"], phase)
    for profile, phases in result["abstention"].items():
        for phase, expected in phases.items():
            rr = profiles["abstention", profile, phase]
            close(rate(rr), expected["e2e_tps"], (profile, phase))
            close(median(float(r["premier_token_ms"]) for r in rr),
                  expected["ttft_median_ms"], (profile, phase))
            require(sum(r["reussite"] == "1" for r in rr) == expected["passed"], phase)
            require(sum(r["reussite"] != "" for r in rr) == expected["scored"], phase)
    samples = result["noyau_31"]["results"]
    for row in samples:
        for version in ("stock", "patch"):
            close(median(row[version + "_us"]), row[version + "_median_us"], version)
    faster_original = sum(median(r["stock_us"]) < median(r["patch_us"]) for r in samples)
    require((len(samples), faster_original) == (6, 5), "Stage 31 kernel timings")
    print("Verified 3,240 RTX requests, the configuration matrix, six stage comparisons, five modes and six CUDA trials.")


def verify_routing():
    result = json.loads((DATA / "resultats-routage.json").read_text(encoding="utf-8"))
    with np.load(DATA / "horizons.npz", allow_pickle=False) as evidence:
        hits = evidence["hits"]
        horizons = evidence["horizons"]
        methods = evidence["methods"]
        require(hits.shape == (7, 14774, 6) and int(hits.max()) <= 8, "Expert-hit tensor shape")
        for i, horizon in enumerate(horizons):
            for j, method in enumerate(methods):
                close(hits[i, :, j].mean() / 8, result["horizons"][str(horizon)][method], method)
    for cache, settings in result["cache_lru"].items():
        for s in settings.values():
            require(s["demand_misses"] + s["prefetch_transfers"] == s["transfers_total"], cache)
    with (DATA / "paires-maths.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 200 and len({r["paire"] for r in rows}) == 200, "ProcessBench")
    require(sum(r["meme_generateur"] == "True" for r in rows) == 29, "Solution generators")
    for when, methods in result["processbench"].items():
        for method, expected in methods.items():
            margins = [float(r[f"{when}_{method}"]) for r in rows]
            wins = sum(v > 0 for v in margins)
            ties = sum(v == 0 for v in margins)
            require((wins, ties) == (expected["n_gagnes"], expected["n_ex_aequo"]), method)
            close((wins + ties / 2) / len(margins), expected["concordance"], method)
    print("Verified 42 expert recall values, transfer counts and eight rankings across 200 pairs.")


if __name__ == "__main__":
    verify_server()
    verify_routing()
