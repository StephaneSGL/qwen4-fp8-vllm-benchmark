"""Grade the structured decision independently of the written report and VM trials."""

import argparse
import json
from pathlib import Path


# Answer key for the evidence distributed on December 6, 2026.
ATTENDU = {
    "poste": {
        "type_machine": "21ME",
        "modele": "ThinkPad P14s Gen 5 AMD",
        "bios_installe": "R2LET42W",
        "bits_uefi": 64,
        "secure_boot": 0,
        "setup_mode": 0,
        "tpm_majeur": 2,
    },
    "incident": {"secure_boot": None, "setup_mode": 0},
    "maintenance": {
        "bios_disponible": "R2LET43W",
        "version_bios": "1.24",
        "version_ec": "1.17",
        "sha256_descriptif": "45b2e03a806cd764d32418669c1d7aba0a4b59035b29aae7ff6bd3fb45e5ad37",
        "candidat_09_applicable": False,
    },
}


def evaluer(decision, parcours):
    rubriques = ("poste", "incident") if parcours == "court" else tuple(ATTENDU)
    echecs = []
    total = 0
    for rubrique in rubriques:
        champs = decision.get(rubrique) if isinstance(decision, dict) else None
        for cle, attendu in ATTENDU[rubrique].items():
            total += 1
            if not isinstance(champs, dict) or cle not in champs:
                echecs.append(f"{rubrique}.{cle}")
                continue
            valeur = champs[cle]
            if type(valeur) is not type(attendu) or valeur != attendu:
                echecs.append(f"{rubrique}.{cle}")
    return {
        "parcours": parcours,
        "champs_justes": total - len(echecs),
        "champs": total,
        "erreurs": echecs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parcours", choices=("short", "long", "court"), metavar="TRACK", help="short or long")
    cli.add_argument("decision", type=Path, metavar="DECISION.json", help="Submitted decision file")
    args = cli.parse_args()
    try:
        document = json.loads(args.decision.read_text())
    except (OSError, ValueError) as exc:
        cli.exit(2, f"Cannot read submission ({exc}).\n")
    resultat = evaluer(document, "court" if args.parcours == "short" else args.parcours)
    print(json.dumps(resultat, ensure_ascii=False, indent=2))
    raise SystemExit(bool(resultat["erreurs"]))
