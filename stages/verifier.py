"""Vérifier le catalogue ou réappliquer les 44 correctifs aux sources épinglées."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DOSSIER = Path(__file__).resolve().parent


def empreinte(data):
    return hashlib.sha256(data).hexdigest()


def exiger(test, message):
    if not test:
        raise ValueError(message)


def chemin_sain(name):
    path = PurePosixPath(name)
    exiger(not path.is_absolute() and ".." not in path.parts and "\\" not in name, name)
    return name


def lire_sources(couche, encodeur, manifest):
    attendus = manifest["fichiers_originaux_sha256"]
    sources = {"encoding_qwen4.py": encodeur.read_bytes()}
    wanted = {chemin_sain(n) for n in attendus if n.startswith("vllm/")}
    if couche.is_dir():
        for name in wanted:
            sources[name] = (couche / name).read_bytes()
    else:
        with couche.open("rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        exiger(h.hexdigest() == manifest["couche_sha256"], "Empreinte différente pour la couche vLLM")
        prefix = "usr/local/lib/python3.14/dist-packages/"
        with tarfile.open(couche, mode="r|gz") as archive:
            for membre in archive:
                name = membre.name.removeprefix("./").removeprefix(prefix)
                if name in wanted and membre.isfile():
                    sources[name] = archive.extractfile(membre).read()
    return sources


def verifier_correctifs(archive, manifest, sources):
    sources["segment_cache_qwen4.py"] = archive.read("bases/segment_cache_qwen4.py")
    exiger({n: empreinte(b) for n, b in sources.items()} == manifest["fichiers_originaux_sha256"],
           "Les sources ne correspondent pas au manifeste.")
    for nom, cas in manifest["correctifs"].items():
        with TemporaryDirectory() as temporaire:
            root = Path(temporaire)
            for path, data in sources.items():
                dest = root / chemin_sain(path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            for diff in [*cas["parents"], nom]:
                proc = subprocess.run(["patch", "--binary", "--batch", "--forward", "--fuzz=0", "-p1"],
                                      cwd=root, input=archive.read(diff), capture_output=True)
                exiger(proc.returncode == 0, f"{nom} : échec de {diff}\n{proc.stdout.decode()}")
            for path, expected in cas["apres_sha256"].items():
                data = (root / chemin_sain(path)).read_bytes()
                exiger(empreinte(data) == expected, f"{nom} : empreinte différente pour {path}")
                if path.endswith(".py"):
                    compile(data, path, "exec", flags=ast.PyCF_ONLY_AST)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--couche", type=Path, help="archive vllm-layer.tar.gz ou répertoire contenant vllm/")
    cli.add_argument("--encodeur", type=Path, help="encoding_qwen4.py de la révision évaluée")
    args = cli.parse_args()
    if bool(args.couche) != bool(args.encodeur):
        cli.error("La réapplication requiert à la fois --couche et --encodeur.")
    m = json.loads((DOSSIER / "manifest.json").read_text(encoding="utf-8"))
    etapes = m["etapes"]
    exiger(list(etapes) == [f"{n:02}" for n in range(1, 36)], "Étape absente ou dupliquée")
    cas = [k for e in etapes.values() for k in e["diffs"]]
    exiger(len(set(cas)) == len(cas) == 44 and set(cas) == set(m["correctifs"]), "Désaccord des correctifs")
    exiger(empreinte((DOSSIER / "mesures.md").read_bytes()) == m["mesures_md_sha256"], "Tableaux modifiés")
    path = DOSSIER / "correctifs.zip"
    exiger(empreinte(path.read_bytes()) == m["archive_sha256"], "Archive modifiée")
    with ZipFile(path) as z:
        exiger(len(set(z.namelist())) == len(z.namelist()), "Entrée d'archive dupliquée")
        for n in z.namelist():
            chemin_sain(n)
        exiger({n: empreinte(z.read(n)) for n in z.namelist()} == m["fichiers_archive_sha256"],
               "Empreinte d'un membre de l'archive incorrecte")
        for n, meta in m["correctifs"].items():
            exiger(meta["sha256"] == m["fichiers_archive_sha256"][n], n)
        if args.couche:
            verifier_correctifs(z, m, lire_sources(args.couche, args.encodeur, m))
            print("44 correctifs appliqués. Toutes les empreintes des sources résultantes concordent.")
    print(f"35 étapes, {m['tableaux']} tableaux, 44 correctifs et leurs bases vérifiés.")


if __name__ == "__main__":
    main()
