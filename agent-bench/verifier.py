"""Recalcule les chiffres du banc d'atelier et vérifie quatre trajets de référence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import zipfile

from cloture_recus import ClotureRecus


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TASKS = ("court-ambre", "court-lilas", "long-etain", "long-opale")
ORDER = ("stock", "combo", "sans-saut", "dflash2", "sans-saut", "combo", "stock")
KIT_SHA256 = "e54dc75129dbfb811dab82ebf82af02fea4bc8fac4fe7b743fa41029b2ae6b49"


def load_episodes():
    with (RESULTS / "agent-episodes.csv").open(encoding="utf-8", newline="") as csvfile:
        rows = list(csv.DictReader(csvfile))
    for row in rows:
        for key in row.keys() - {"profile", "task"}:
            row[key] = float(row[key]) if key.endswith("_s") else int(row[key])
    expected = {(i, profile, task) for i, profile in enumerate(ORDER, 1) for task in TASKS}
    assert len(rows) == len(expected)
    assert {(r["period"], r["profile"], r["task"]) for r in rows} == expected
    return rows


def counts(rows):
    totals = {key: sum(row[key] for row in rows) for key in
              ("model_calls", "tool_calls", "generated_tokens", "state_ok", "strict_report_ok",
               "extracted_report_ok", "replay_model_calls", "replay_tool_calls",
               "replay_state_and_report_ok", "replay_report_equals_extracted", "omitted_output_tokens")}
    totals["episodes"] = len(rows)
    totals["omitted_model_calls"] = totals["model_calls"] - totals["replay_model_calls"]
    totals["omitted_tool_calls"] = totals["tool_calls"] - totals["replay_tool_calls"]
    totals["sum_wall_s"] = round(sum(row["wall_s"] for row in rows), 6)
    totals["sum_omitted_recorded_request_s"] = round(sum(row["omitted_recorded_request_s"] for row in rows), 6)
    return totals


def summary(rows):
    comparison = {}
    for label, tasks in [("short", TASKS[:2]), ("long", TASKS[2:]), ("all", TASKS)]:
        def total(profile):
            return sum(mean(r["wall_s"] for r in rows if r["profile"] == profile and r["task"] == t) for t in tasks)

        baseline, dflash = total("stock"), total("dflash2")
        comparison[label] = {
            "stock_task_means_total_s": round(baseline, 6),
            "dflash2_task_times_total_s": round(dflash, 6),
            "dflash2_wall_change_percent": round(100 * (dflash / baseline - 1), 6),
        }
    return {"by_profile": {p: counts([r for r in rows if r["profile"] == p]) for p in sorted(set(ORDER))},
            "all_profiles": counts(rows), "stock_vs_dflash2": comparison}


def check_reference_receipts():
    path = HERE / "kit-benchmarks-agents-fr.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == KIT_SHA256
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        manifest = archive.read("SHA256SUMS").decode().splitlines()
        for line in manifest:
            checksum, name = line.split(maxsplit=1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == checksum
        for task in TASKS:
            trajectory = json.loads(archive.read(f"evaluateur/trajectoires/{task}.json"))
            reference = json.loads(trajectory["final"])
            receipts = ClotureRecus(reference["dossier"], list(reference["essais"]), "liaison" in reference)
            for step in trajectory["actions"]:
                assert receipts.rapport() is None
                req = step["requete"]
                receipts.observer(req["outil"], req["arguments"], step["retour"])
            assert json.loads(receipts.rapport()) == reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Écrire la synthèse recalculée sur la sortie standard.")
    options = parser.parse_args()
    data = summary(load_episodes())
    check_reference_receipts()
    if options.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        assert data == json.loads((RESULTS / "agent-summary.json").read_bytes())
        print("28 épisodes, 4 trajets de réception et empreintes du kit vérifiés.")
