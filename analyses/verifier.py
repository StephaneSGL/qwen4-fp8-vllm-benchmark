"""Vérifie les principaux résultats à partir des fichiers numériques publiés."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    return json.loads((DATA / name).read_text())


def rows(name):
    with (DATA / name).open() as source:
        return list(csv.DictReader(source))


def verify_acceptance():
    source = read("dflash2-rangs.json")
    windows = [row for row in source["fenetres"] if row["intervalle_logger_entre_les_bornes_des_episodes"]]
    counts = [sum(values) for values in zip(*(row["acceptes_par_rang"] for row in windows))]
    assert counts == [1426, 1106, 829, 634, 492, 378, 286]
    total = sum(row["tours"] for row in windows)
    assert total == 1914 and sum(counts) == 5151
    costs = source["trois_fenetres_internes"]["seuils_sur_memes_departs"]
    for cost in costs:
        remaining = sum(counts[cost["plafond_verifie"]:])
        assert remaining == cost["acceptes_ecartes_sur_memes_departs"]
        assert math.isclose(100 * remaining / (total + sum(counts)), cost["reduction_minimale_cout_tour_pour_equilibre_pct"])
    actual = [sum(row["acceptes_par_rang"]) / row["tours"] for row in windows]
    error = mean(abs(prev - after) for prev, after in zip(actual, actual[1:]))
    forecasts = read("previsions-acceptation.json")["chronologique"]
    assert math.isclose(error, forecasts["synthese"]["derniere_fenetre"]["mae_longueur_egale_par_fenetre"])
    errors = []
    for boundary in (1, 2):
        train = windows[:boundary]
        pool = [sum(v) for v in zip(*(row["acceptes_par_rang"] for row in train))]
        first = pool[0] / sum(row["tours"] for row in train)
        continuation = sum(pool[1:]) / sum(pool[:-1])
        errors.append(abs(actual[boundary] - sum(first * continuation ** j for j in range(7))))
    assert math.isclose(mean(errors), forecasts["synthese"]["deux_parametres"]["mae_longueur_egale_par_fenetre"])


def verify_controls():
    stock = read("ngram-episodes.json")["unique_prompt_output"]["all"]
    assert stock["assistant_turns"] == 50 and stock["policies"]["fixe"]["positions"] == 28900
    assert stock["policies"]["motif"]["positions"] == 17298
    exp = rows("python-54.csv")
    assert len(exp) == 54 and sum(int(row["primaire"]) for row in exp) == 32
    assert sum(row["diagnostic"] == "correcte" for row in exp) == 36
    timing = read("freetoken-temps.json")["lag_vs_union_change"]
    assert timing["forwards"] == 1926
    for name in ("baseline", "plus_union"):
        assert math.isclose(mean(timing[name]["mape_pct_by_run"].values()), timing[name]["macro_mape_pct"])


def verify_llama():
    source = read("llama-propositions.json")
    for name, hist in source["width_histogram"].items():
        totals = source["llama_cpp"][name]["all"]
        assert sum(hist.values()) == totals["turns"]
        assert sum(int(width) * count for width, count in hist.items()) == totals["target_positions"]
    timing = read("llama-cles-courtes.json")
    gains = []
    for group in range(1, 13):
        samples = [s for s in timing["samples"] if s["group"] == group]
        totals = {v: sum(s["hot_ns"] for s in samples if s["version"] == v) for v in ("A", "B")}
        gains.append(100 * (1 - totals["B"] / totals["A"]))
    assert math.isclose(median(gains), timing["median_reduction_percent_hot"])
    measures = read("llama-majorite.json")["mesures"].values()
    for setting, delta in {"k4v2x3h1": -27, "k4v2x3h3": 2}.items():
        assert sum(m[setting]["candidat"]["tours"] - m[setting]["origine"]["tours"] for m in measures) == delta


def verify_routeverify():
    source = read("routeverify-huit-modeles.json")
    table = rows("routeverify-138.csv")
    assert len(table) == 138 and len(source["models"]) == 8
    assert all(int(row["n_rows"]) == 580 and int(row["n_analysis_groups"]) == 235 for row in table)
    for model in source["models"]:
        for name, scores in model["middle"].items():
            relevant = [r for r in table if r["model_id"] == model["model_id"] and r["feature_family"] == name
                        and int(r["layer"]) == model["middle_layer"]]
            assert len(relevant) == 1
            assert math.isclose(float(relevant[0]["micro_oof_auroc"]), scores["auroc"])
        delta = model["residual_plus_logits"]["auroc"] - model["middle"]["post_moe_residual"]["auroc"]
        assert math.isclose(delta, model["paired_differences"]["joint_minus_post_moe_residual"]["delta_auroc"])


if __name__ == "__main__":
    verify_acceptance()
    verify_controls()
    verify_llama()
    verify_routeverify()
    print("Acceptation, prévisions, abstention, Python, FreeToken, llama.cpp et RouteVerify vérifiés.")
