"""Replay the Pythia experiments offline in a temporary directory."""
import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["prototype/pilot.py", "--model-dir", "prototype/base"],
    ["prototype/export_reference.py"],
    ["prototype/followup.py"],
    ["prototype/verify.py"],
    ["causal/probe.py"],
    ["composition/compose.py", "--out", "composition/results"],
]
def verify(work):
    for name, expected in hashes()["outputs"].items():
        if hashlib.sha256((work / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Output differs: {name}")
    name = "causal/results.json"
    versions = []
    for base in (ROOT, work):
        stats = json.loads((base / name).read_text())
        del stats["elapsed_seconds"]
        versions.append(stats)
    if versions[0] != versions[1]:
        raise ValueError(f"Causal result differs: {name}")


def hashes():
    return json.loads((ROOT / "empreintes.json").read_text())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poids", type=Path, metavar="WEIGHTS", help="Directory containing the five files from the pinned Pythia revision")
    base = parser.parse_args().poids.resolve()
    for name, expected in hashes()["base"].items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Weights or tokenizer differ: {name}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false")
    start = time.monotonic()
    costs = []
    with tempfile.TemporaryDirectory(prefix="rejeu-editions-") as scratch:
        work = Path(scratch)
        for name in ("prototype", "causal", "composition"):
            dest = work / name
            dest.mkdir()
            for file in (ROOT / name).iterdir():
                if file.suffix == ".py" or file.name in ("protocol.json", "design.json", "followup_design.json"):
                    shutil.copyfile(file, dest / file.name)
        (work / "prototype/base").symlink_to(base, target_is_directory=True)
        for cmd in STEPS:
            tick = time.monotonic()
            result = subprocess.run([sys.executable, "-B", *cmd], cwd=work, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                raise RuntimeError(f"{cmd[0]}\n{result.stdout[-2000:]}")
            costs.append({"commande": cmd, "secondes_ecoulees": round(time.monotonic() - tick, 3)})
        verify(work)
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {
        "perimetre": "Local replay with weights already present. Time includes both Pythia parameter grids, export, verification, patching, composition and Python startup. Literature review, development and Qwen preflight are outside the timed interval.",
        "duree_totale_s": round(time.monotonic() - start, 3),
        "secondes_cpu_utilisateur_et_systeme": round(use.ru_utime + use.ru_stime, 3),
        "pic_memoire_processus_Mio": round(use.ru_maxrss / 1024, 2),
        "accelerateur_facture": False,
        "etapes": costs,
        "fichiers_identiques_octet_pour_octet": list(hashes()["outputs"]),
        "resultats_causaux_identiques_hors_chronometrage": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
