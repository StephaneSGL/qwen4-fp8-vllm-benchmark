"""Reconstruct logical split-K buffer traffic for autoregressive decoding at batch size one."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MATRIX_SHA256 = "10a39acadd877e6abee2a57f53869759b16a66995d61e2ec039cb61a8a557f60"
FIELDS = ("position", "profil", "phase", "cas", "tokens_entree", "tokens_sortie")

# Qwen4-35B-A3B, TP=1, KV BF16, SM120, one active request.
BUDGET, RATIO, TILE, SPLITS = 2048, 4, 64, 33
QSA_LAYERS, QUERY_HEADS, HEAD_DIM, FP32_BYTES = 10, 16, 256, 4
PAYLOAD = QSA_LAYERS * QUERY_HEADS * HEAD_DIM * FP32_BYTES


def empty_splits(visible):
    complete, tail = divmod(visible, RATIO)
    selected = min(complete, BUDGET // RATIO) * RATIO + tail
    active = (selected + TILE - 1) // TILE
    return SPLITS - active


def summarize(rows):
    histogram = Counter()
    for row in rows:
        prompt = int(row["tokens_entree"])
        output = int(row["tokens_sortie"])
        # Prefill emits the first token. When decoding the next token,
        # attention sees the prompt and that first output token.
        histogram.update(empty_splits(prompt + i) for i in range(1, output))
    steps = sum(histogram.values())
    empty = sum(k * v for k, v in histogram.items())
    one_way = empty * PAYLOAD
    # The new merge assigns four programs to the 256 values in one head.
    # Each reads all 33 scalar LSE factors, including those for empty vectors.
    extra_lse_reads = (HEAD_DIM // 64 - 1) * SPLITS * QUERY_HEADS * FP32_BYTES * QSA_LAYERS
    return {
        "requetes": len(rows),
        "pas_de_decodage_reconstitues": steps,
        "pas_avec_partition_vide": steps - histogram[0],
        "histogramme_nombre_vide_par_pas": dict(sorted(histogram.items())),
        "octets_logiques_ecrits_evitables": one_way,
        "octets_logiques_lus_evitables": one_way,
        "mio_logiques_ecriture_plus_lecture_par_pas": round(2 * one_way / steps / 2**20, 6),
        "octets_logiques_lecture_LSE_supplementaire_par_pas": extra_lse_reads,
        "mio_logiques_nets_vecteurs_et_LSE_par_pas": round((2 * one_way / steps - extra_lse_reads) / 2**20, 6),
        "pourcentage_du_tampon_de_vecteurs_partiels": round(100 * empty / (SPLITS * steps), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", "--matrice", dest="matrice", type=Path, help="Original 1,536-request matrix CSV for checking provenance")
    args = parser.parse_args()
    with (ROOT / "longueurs-temoin.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    if args.matrice:
        if hashlib.sha256(args.matrice.read_bytes()).hexdigest() != MATRIX_SHA256:
            parser.error("The archived CSV has a different SHA-256 hash")
        with args.matrice.open(encoding="utf-8-sig", newline="") as src:
            expected = [{k: r[k] for k in FIELDS} for r in csv.DictReader(src) if r["profil"] == "000"]
        if expected != rows:
            parser.error("The extracted rows differ from the baselines in the archived CSV")
    groups = Counter((r["position"], r["phase"]) for r in rows)
    assert len(groups) == 6 and set(groups.values()) == {32}
    assert {r["position"] for r in rows} == {"1", "16"}
    assert all(r["profil"] == "000" and int(r["tokens_sortie"]) >= 1 for r in rows)
    assert [empty_splits(v) for v in (1, 64, 65, 2047, 2048, 2049, 2051, 2052)] == [32, 32, 31, 1, 1, 0, 0, 1]
    print(json.dumps({
        "sha256_matrice": MATRIX_SHA256,
        "ensemble": summarize(rows),
        "par_phase": {phase: summarize([r for r in rows if r["phase"] == phase])
                      for phase in sorted({r["phase"] for r in rows})},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
