"""Adaptateur de sortie client. Aucune connaissance des tâches, des réponses ou du modèle."""
import json
import re

CLOTURE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$")
AUTRE_CLOTURE = re.compile(r"`{3,}|~{3,}")
AMORCE_OBJET = re.compile(r'\{[ \t\r\n]*"(?:[^"\\]|\\.)*"[ \t\r\n]*:')
MAX_CHARS = 131072


class Rejet(ValueError):
    pass


def objet_unique(paires):
    result = {}
    for cle, valeur in paires:
        if cle in result:
            raise Rejet("cle_dupliquee")
        result[cle] = valeur
    return result


def constante_invalide(_):
    raise Rejet("nombre_non_fini")


def verifier_objet(source):
    try:
        val = json.loads(source, object_pairs_hook=objet_unique, parse_constant=constante_invalide)
        if not isinstance(val,dict):
            raise Rejet("racine_non_objet")
        # JSON numbers must remain finite. Reject lone UTF-16 surrogate code points in keys and values.
        json.dumps(val,allow_nan=False,ensure_ascii=False).encode("utf-8")
    except (OverflowError, UnicodeError, RecursionError) as exc:
        raise Rejet("valeur_non_representable") from exc
    except ValueError as exc:
        if isinstance(exc,Rejet):
            raise
        raise Rejet("json_invalide") from exc


def concurrent(prose):
    # Starting at every opening brace also detects objects embedded in arrays or prose.
    # JSONDecoder handles nested containers and braces inside quoted strings.
    decoder=json.JSONDecoder()
    for m in re.finditer(r"\{",prose):
        start=m.start()
        try:
            found,_=decoder.raw_decode(prose,start)
        except (ValueError, RecursionError):
            if AMORCE_OBJET.match(prose,start):
                return True
            continue
        if isinstance(found,dict):
            return True
    return False


def extraire(texte):
    """Return (source, mode), without reserializing a single character of the object."""
    if type(texte) is not str or len(texte)>MAX_CHARS:
        raise Rejet("entree_invalide")
    candidat=texte.strip(" \t\r\n")
    try:
        verifier_objet(candidat)
        return candidat,"objet_brut"
    except Rejet as brut:
        motif_brut=str(brut)
    marques=[]
    offset=0
    for line in texte.splitlines(keepends=True):
        m=CLOTURE.fullmatch(line.rstrip("\r\n"))
        if m:
            marques.append((offset,offset+len(line),m[1],m[2].strip()))
        offset+=len(line)
    if not marques:
        raise Rejet(motif_brut)
    if len(marques)!=2:
        raise Rejet("clotures_multiples_ou_incompletes")
    depart,fin=marques
    if (depart[3].lower()!="json" or fin[3] or fin[2][0]!=depart[2][0] or len(fin[2])<len(depart[2])):
        raise Rejet("cloture_ambigue_ou_langue_incorrecte")
    avant,apres=texte[:depart[0]],texte[fin[1]:]
    for prose in (avant,apres):
        if AUTRE_CLOTURE.search(prose) or concurrent(prose):
            raise Rejet("sortie_concurrente")
    candidat=texte[depart[1]:fin[0]].strip(" \t\r\n")
    verifier_objet(candidat)
    return candidat,"bloc_avec_prose" if avant.strip() or apres.strip() else "bloc_seul"
