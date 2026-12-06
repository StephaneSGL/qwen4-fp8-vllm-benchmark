"""Exhaustively check small lattices and compare paths on scores from the local draft head."""

import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from chemin_prefixe import meilleur_prefixe, longueur_attendue

HERE = Path(__file__).resolve().parent


def enumerer_longueur(q, chemin):
    # Count matches by summing over every output of the small model.
    # A symbol outside the candidate set ends the block.
    largeur = len(q[0])
    total = 0.0
    for cible in product(range(largeur + 1), repeat=len(chemin)):
        p, precedent, longueur = 1.0, 0, 0
        for pos, token in enumerate(cible):
            if precedent == largeur:
                p *= float(token == largeur)
            else:
                ligne = q[pos][precedent]
                p *= 1.0 - sum(ligne) if token == largeur else ligne[token]
            if pos == longueur and chemin[pos] == token:
                longueur += 1
            precedent = token
        total += p * longueur
    return total


def controle():
    rng = torch.Generator().manual_seed(20261206)
    cas = 0
    # Includes a model that can place probability outside the shortlisted candidates.
    for largeur, longueur in [(2, 2), (2, 3), (3, 3)]:
        scores = torch.randn(
            4, longueur, largeur, largeur, generator=rng, dtype=torch.float64
        )
        for masse in [1.0, 0.72]:
            q = scores.softmax(-1) * masse
            chemin, valeur = meilleur_prefixe(q)
            for i in range(len(q)):
                matrice = q[i].tolist()
                maximum = max(
                    enumerer_longueur(matrice, p)
                    for p in product(range(largeur), repeat=longueur)
                )
                assert (
                    abs(enumerer_longueur(matrice, chemin[i].tolist()) - maximum)
                    < 1e-10
                )
                assert abs(valeur[i].item() - maximum) < 1e-10
                cas += 1
    return cas


def evaluer(path):
    from selecteur import chemins_glouton, chemins_viterbi, log_conditionnelles

    with np.load(path, allow_pickle=False) as f:
        data = {nom: torch.from_numpy(f[nom]) for nom in f.files}
    rapport = {}
    for nom, scores in data.items():
        q = log_conditionnelles(scores).exp()
        optimal, valeur = meilleur_prefixe(q)
        glouton = chemins_glouton(scores)
        viterbi = chemins_viterbi(scores)
        proxy = longueur_attendue(q, optimal)
        assert torch.allclose(proxy, valeur, atol=1e-5)
        res = {}
        for politique, chemin in [
            ("glouton", glouton),
            ("viterbi", viterbi),
            ("prefixe", optimal),
        ]:
            autres = longueur_attendue(q, chemin)
            assert (proxy + 1e-5 >= autres).all()
            res[politique] = {
                "longueur_proxy_moyenne": autres.mean().item(),
                "premier_token_different_du_glouton": int(
                    (chemin[:, 0] != glouton[:, 0]).sum().item()
                ),
                "blocs_differents_du_glouton": int(
                    (chemin != glouton).any(dim=1).sum().item()
                ),
            }
        rapport[nom] = {"blocs": len(scores), "comparaison": res}
    return rapport


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lattice", "--treillis", dest="treillis", metavar="SCORES.npz", type=Path, help="Lattice score archive")
    args = cli.parse_args()
    torch.set_num_threads(1)
    rapport = {
        "cas_exhaustifs": controle(),
        "interpretation": "Mathematical objective on synthetic inputs, using selector probabilities renormalized over the top 16. Qwen acceptance and GPU time were not measured.",
    }
    if args.treillis:
        rapport["treillis"] = evaluer(args.treillis)
    print(json.dumps(rapport, ensure_ascii=False, indent=2))
