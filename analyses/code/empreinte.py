"""Compare the observed distinct-expert count per block with the expected count under random token order."""

import argparse
import json
from collections import Counter
from itertools import combinations
from math import comb
from statistics import mean


def mesurer(routes, largeur=8, experts=256, top_k=8):
    if largeur < 1 or len(routes) < largeur or not 1 <= top_k <= experts:
        raise ValueError("Invalid block width, trace length or expert configuration")
    for route in routes:
        if len(route) != top_k or len(set(route)) != top_k:
            raise ValueError("Each token must have top_k distinct routed experts")
        if any(type(e) is not int or not 0 <= e < experts for e in route):
            raise ValueError("Invalid expert ID")

    # Use the same tokens for the control and the observed sequence.
    n = len(routes) // largeur * largeur
    routes = routes[:n]
    effectifs = Counter(e for route in routes for e in route)
    denominator = comb(n, largeur)
    attendu = sum(1 - comb(n - c, largeur) / denominator for c in effectifs.values())
    valeurs = [len(set().union(*routes[i : i + largeur])) for i in range(0, n, largeur)]
    return {
        "tokens_analyses": n,
        "blocs": len(valeurs),
        "largeur": largeur,
        "experts_distincts_par_bloc": valeurs,
        "moyenne_observee": mean(valeurs),
        "moyenne_si_ordre_aleatoire": attendu,
    }


def controle():
    # These orders give the smallest and largest footprints for the same overall histogram.
    groupes = [list(range(8 * i, 8 * (i + 1))) for i in range(8)]
    series = {
        "groupes": [g for g in groupes for _ in range(8)],
        "alternes": groupes * 8,
    }
    resultats = {nom: mesurer(r) for nom, r in series.items()}
    assert resultats["groupes"]["moyenne_observee"] == 8
    assert resultats["alternes"]["moyenne_observee"] == 64
    assert (
        resultats["groupes"]["moyenne_si_ordre_aleatoire"]
        == resultats["alternes"]["moyenne_si_ordre_aleatoire"]
    )
    # Independently check the expectation by enumerating all pairs.
    exemple = [[0, 1], [0, 2], [1, 2], [2, 3], [0, 3], [0, 2]]
    toutes = [len(set(x) | set(y)) for x, y in combinations(exemple, 2)]
    assert (
        abs(mean(toutes) - mesurer(exemple, 2, 4, 2)["moyenne_si_ordre_aleatoire"])
        < 1e-12
    )
    return {
        "nature": "controle_synthetique",
        "deux_ordres": resultats,
        "controle_exhaustif": len(toutes),
    }


def lire_couche(reponse, couche):
    """Extract routes for generated tokens that passed through the model in a single-choice chat response."""
    import base64
    import io
    import numpy as np

    if len(reponse["choices"]) != 1 or not 0 <= couche < 40:
        raise ValueError("Supply a single choice and a layer index from 0 to 39")
    encodage = reponse["choices"][0].get("routed_experts")
    if not encodage:
        raise ValueError("This response contains no expert routes")
    routes = np.load(
        io.BytesIO(base64.b64decode(encodage, validate=True)), allow_pickle=False
    )
    usage = reponse["usage"]
    positions = usage["completion_tokens"] - 1
    if (
        routes.ndim != 3
        or routes.shape[1:] != (40, 8)
        or routes.dtype != np.uint8
        or positions < 1
        or not positions <= len(routes) <= usage["prompt_tokens"] + positions
    ):
        raise ValueError(
            "Unexpected shape or position count for a Qwen4 completion"
        )
    return routes[-positions:, couche, :].tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choix = cli.add_mutually_exclusive_group(required=True)
    choix.add_argument(
        "--check", "--controle", dest="controle", action="store_true",
        help="Check the synthetic example",
    )
    choix.add_argument(
        "--trace",
        type=argparse.FileType("r", encoding="utf8"),
        help="JSON file with single-layer routes for a continuous decoding segment",
    )
    choix.add_argument(
        "--vllm-response", "--reponse-vllm", dest="reponse_vllm", metavar="FILE",
        type=argparse.FileType("r", encoding="utf8"),
        help="Complete non-streaming chat response with one completion",
    )
    cli.add_argument(
        "--layer", "--couche", dest="couche", type=int, metavar="N",
        help="Layer index in the vLLM response",
    )
    cli.add_argument(
        "--width", "--largeur", dest="largeur", type=int, default=8, metavar="N",
        help="Tokens per block (default: 8)",
    )
    args = cli.parse_args()
    if args.controle:
        resultat = controle()
    elif args.reponse_vllm:
        if args.couche is None:
            cli.error("--layer is required with --vllm-response")
        donnees = json.load(args.reponse_vllm)
        resultat = mesurer(lire_couche(donnees, args.couche), args.largeur)
        resultat.update({"episode": donnees["id"], "couche": args.couche})
    else:
        donnees = json.load(args.trace)
        resultat = mesurer(donnees["routes"], args.largeur)
        resultat.update({"episode": donnees["episode"], "couche": donnees["couche"]})
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
