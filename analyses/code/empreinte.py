"""Nombre d'experts distincts par bloc, comparé à une permutation des tokens."""

import argparse
import json
from collections import Counter
from itertools import combinations
from math import comb
from statistics import mean


def mesurer(routes, largeur=8, experts=256, top_k=8):
    if largeur < 1 or len(routes) < largeur or not 1 <= top_k <= experts:
        raise ValueError("Largeur, longueur de trace ou configuration invalide")
    for route in routes:
        if len(route) != top_k or len(set(route)) != top_k:
            raise ValueError("Chaque token doit porter top_k experts routés distincts")
        if any(type(e) is not int or not 0 <= e < experts for e in route):
            raise ValueError("Identifiant d'expert invalide")

    # Pour que le témoin et l'observation utilisent exactement les mêmes tokens.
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
    # Même histogramme global, deux ordres qui provoquent des empreintes opposées.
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
    # Comparaison indépendante de l'espérance à toutes les paires possibles.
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
    """Extrait exclusivement la génération propagée d'une réponse chat à un choix."""
    import base64
    import io
    import numpy as np

    if len(reponse["choices"]) != 1 or not 0 <= couche < 40:
        raise ValueError("Une seule réponse et une couche entre 0 et 39 sont requises")
    encodage = reponse["choices"][0].get("routed_experts")
    if not encodage:
        raise ValueError("Cette réponse ne contient aucune route d'expert")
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
            "Forme ou compte de positions incompatible avec la génération Qwen4 attendue"
        )
    return routes[-positions:, couche, :].tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choix = cli.add_mutually_exclusive_group(required=True)
    choix.add_argument("--controle", action="store_true")
    choix.add_argument(
        "--trace",
        type=argparse.FileType("r", encoding="utf8"),
        help="JSON avec routes d'une seule couche sur un segment de décodage continu",
    )
    choix.add_argument(
        "--reponse-vllm",
        type=argparse.FileType("r", encoding="utf8"),
        help="Réponse chat complète, non streamée, une seule complétion",
    )
    cli.add_argument(
        "--couche", type=int, help="Couche à analyser dans la réponse vLLM"
    )
    cli.add_argument("--largeur", type=int, default=8)
    args = cli.parse_args()
    if args.controle:
        resultat = controle()
    elif args.reponse_vllm:
        if args.couche is None:
            cli.error("--couche est requis pour une réponse vLLM")
        donnees = json.load(args.reponse_vllm)
        resultat = mesurer(lire_couche(donnees, args.couche), args.largeur)
        resultat.update({"episode": donnees["id"], "couche": args.couche})
    else:
        donnees = json.load(args.trace)
        resultat = mesurer(donnees["routes"], args.largeur)
        resultat.update({"episode": donnees["episode"], "couche": donnees["couche"]})
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
