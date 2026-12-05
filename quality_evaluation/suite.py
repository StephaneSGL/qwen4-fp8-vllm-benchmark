"""Petite suite originale et oracles fonctionnels, sans dépendances tierces."""
import json
import random
from pathlib import Path
import subprocess
import sys

from expression import grade_expression

HERE = Path(__file__).resolve().parent
SYSTEM = "Tu es évalué sur la justesse fonctionnelle. Respecte le format final demandé. Utilise les outils lorsque la tâche le demande."


def case(name, family, prompt, **spec):
    return {"id": name, "family": family, "prompt": prompt, **spec}


def query_task(name, schema, rows, expected, question, reference, agent=False):
    # Each independent database has its own expected result, including empty results.
    data = {"schema": schema, "dbs": list(zip(rows, expected)), "reference": reference}
    if agent:
        files = {
            "README.md": "La requête du rapport est dans report.sql. Son contrat est dans contract.md et son schéma dans schema.sql.",
            "schema.sql": schema,
            "contract.md": question,
            "report.sql": "SELECT 0",
        }
        return case(name, "agent", "Répare le rapport du dépôt. Inspecte les fichiers nécessaires, remplace report.sql, "
                    'exécute les tests publics sur la dernière version et termine avec {"done":true}.', files=files, **data)
    return case(name, "code_sql", f"{schema}\n{question}\nÉcris une seule requête SQLite en texte brut.", **data)


def long_case(name, seed, size):
    rng = random.Random(seed)
    events = []
    stations = ["Lys", "If", "Aulne", "Pin", "Orme", "Cèdre", "Houx"]
    for index in range(size):
        events.append((rng.choice(stations), index, rng.choice(["annulé", "validé", "brouillon"]), rng.randrange(500, 5000)))
    # Multiple revisions of one station, including a later rejected revision.
    station = "Hêtre"
    positions = [size // 7, size // 2, 6 * size // 7]
    for pos, state in zip(positions, ["validé", "validé", "annulé"]):
        events[pos] = (station, pos, state, rng.randrange(500, 5000))
    rng.shuffle(events)
    lines = "\n".join(f"{s}|{rev}|{state}|{value}" for s, rev, state, value in events)
    newest = max((row for row in events if row[0] == station and row[2] == "validé"), key=lambda row: row[1])
    return case(name, "contexte", f"Format station|révision|état|valeur. Les lignes sont mélangées. Pour {station}, "
                'retourne {"revision":entier,"valeur":entier} pour la plus grande révision validée.\n' + lines,
                answer={"revision": newest[1], "valeur": newest[3]})


def tool_schema(name, description, **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": list(props),
        "additionalProperties": False}}}


READING = tool_schema("lire_serie", "Lit la somme sur les bornes incluses d'une série de mesures.", serie="string", debut="integer", fin="integer")
REPO_TOOLS = [
    tool_schema("read_file", "Lit un fichier du dépôt. Commence par README.md si nécessaire.", path="string"),
    tool_schema("replace_sql", "Remplace la requête entière du rapport.", sql="string"),
    tool_schema("run_tests", "Exécute le test public sur la requête présente dans le dépôt."),
]


def tool_case(name, series, lower, upper, multiplier, values):
    return case(name, "outils", f"Appelle lire_serie pour la série {series}, de {lower} à {upper} inclus. "
                f'Multiplie la somme retournée par {multiplier}. Réponds avec {{"valeur":entier}}.',
                arguments={"serie": series, "debut": lower, "fin": upper},
                values=values, answer={"valeur": multiplier * sum(values[lower:upper+1])})


def mutant_tests(name, mode):
    if mode == "chunks":
        body = "pages(n,k) donne le nombre minimal de pages de k places pour n éléments, entier n >= 0 et k >= 1."
        schema = '[{"n":0,"k":1,"attendu":0}]'
    else:
        body = "blocs(n,k) donne le nombre de blocs COMPLETS de k éléments dans n éléments, entier n >= 0 et k >= 1."
        schema = '[{"n":0,"k":1,"attendu":0}]'
    return case(name, "generation_tests", body + " Écris entre 1 et 6 cas de test au format " + schema +
                ". Cherche à éliminer les erreurs de division, d'arrondi, de borne zéro et de diviseur. n et k valent au plus 100.",
                mode=mode)


def python_case(name, question, params, vectors, reference):
    prompt = (question + " Remplace uniquement l'expression après return. Réponds avec l'expression Python, "
              "sur une ligne. Opérateurs admis: +, -, *, %, //, comparaisons, if/else, abs, min, max et parenthèses. "
              "Les entrées et le résultat sont des entiers.")
    return case(name, "code_python", prompt, params=params, vectors=vectors, reference=reference)


def suite(split):
    if split == "calibration":
        return [json.loads(line) for line in (HERE / "calibration.jsonl").read_text().splitlines() if line]
    if split == "tuning":
        seats = query_task("T-sql", "CREATE TABLE seats(zone TEXT, libre INTEGER)",
            [[("A",1),("A",0),("B",0)], [("C",1),("C",1),("D",0)], [], [("E",None),("F",0)]],
            [[["A",1],["B",0]], [["C",2],["D",0]], [], [["E",0],["F",0]]],
            "Pour chaque zone, compte les places avec libre=1 (y compris les zones à zéro). Trie par zone.",
            "SELECT zone, count(case when libre=1 then 1 end) FROM seats GROUP BY zone ORDER BY zone")
        agent = query_task("T-agent", "CREATE TABLE samples(site TEXT, v INTEGER)",
            [[("X",1),("X",8),("Y",5)], [("Z",None),("A",0),("B",-1)], []],
            [[["X",8],["Y",5]], [["A",0],["B",-1]], []],
            "Pour chaque site ayant une valeur non nulle au sens SQL, renvoie le site et son maximum. Trie par site.",
            "SELECT site,max(v) FROM samples WHERE v IS NOT NULL GROUP BY site ORDER BY site", True)
        ticks = python_case("T-python-timer",
            "def elapsed(start, stop, modulus): return stop - start. Corrige le temps écoulé pour un compteur qui reboucle "
            "à modulus. Il s'est écoulé strictement moins d'une période. start et stop sont dans [0,modulus[.",
            ["start","stop","modulus"],
            [((a,b,m),(b-a)%m) for m in (1,2,7,16) for a in range(m) for b in range(m)], "(stop-start)%modulus")
        return [seats, ticks, mutant_tests("T-tests","chunks"), agent,
                case("T-raison","raisonnement","Un tampon de 37 places contient 9 pièces. A chaque cycle, ajoute 8 puis retire 5. "
                     'Au premier cycle où cet ajout dépasse la capacité, donne {"cycle":entier}.', answer={"cycle":8}),
                long_case("T-contexte",731,120), tool_case("T-outils","grenat",2,5,3,[7,3,1,6,2,9,4,4])]
    if split != "validation":
        raise ValueError(split)
    logs = query_task("V-sql-dernier", "CREATE TABLE logs(app TEXT, rev INTEGER, ok INTEGER)",
        [[("a",1,1),("a",2,0),("b",3,1)], [("x",5,0),("y",7,1),("y",6,1),("z",9,0)], [], [("a",1,0)]],
        [[["a",1],["b",3]], [["y",7]], [], []],
        "Renvoie la dernière révision réussie (ok=1) de chaque app qui en a une. Trie par app.",
        "SELECT app,max(rev) FROM logs WHERE ok=1 GROUP BY app ORDER BY app")
    gaps = query_task("V-sql-ecarts", "CREATE TABLE readings(t INTEGER PRIMARY KEY, v INTEGER)",
        [[(2,10),(5,14),(9,12)], [(7,-2)], [], [(1,0),(4,-8),(2,-3)]],
        [[[5,4],[9,-2]], [], [], [[2,-3],[4,-5]]],
        "Pour chaque mesure après la première, renvoie t et la différence signée avec la valeur du t immédiatement précédent. Trie par t. v est toujours renseigné.",
        "SELECT t,d FROM (SELECT t,v-lag(v) OVER (ORDER BY t) d FROM readings) WHERE d IS NOT NULL ORDER BY t")
    agent = query_task("V-agent", "CREATE TABLE moves(sku TEXT, qty INTEGER, state TEXT)",
        [[("A",5,"ok"),("A",-2,"ok"),("B",8,"annule")], [("X",-1,"ok"),("X",4,"attente"),("Z",0,"ok"),("A",5,"ok"),("A",2,"annule")], []],
        [[["A",3]], [["A",5],["X",-1],["Z",0]], []],
        "Renvoie par sku la somme signée des mouvements dont state='ok'. Omet les sku sans mouvement ok. Trie par sku.",
        "SELECT sku,sum(qty) FROM moves WHERE state='ok' GROUP BY sku ORDER BY sku", True)
    buckets = python_case("V-python-arrondi",
        "def quantize(n, step): return n // step. Le contrat exige l'indice de grille le plus proche de n / step, "
        "y compris n négatif. En cas d'égalité choisis l'indice le plus éloigné de zéro. step est positif.",
        ["n","step"],
        [((n,k), (1 if n>=0 else -1) * ((2*abs(n)+k)//(2*k))) for n in range(-26,27) for k in range(1,10)],
        "(1 if n>=0 else -1)*((2*abs(n)+step)//(2*step))")
    window = python_case("V-python-recouvrement",
        "Ajoute la fonction overlap(a,b,c,d) qui retourne le nombre d'entiers dans l'intersection des intervalles "
        "fermés [a,b] et [c,d]. Un intervalle inversé est vide. Les bornes égales sont admises.",
        ["a","b","c","d"],
        [((a,b,c,d),len(set(range(a,b+1)).intersection(range(c,d+1))))
         for a in (-3,0,2) for b in (-2,0,2,4) for c in (-2,0,2) for d in (-1,0,2,5)],
        "max(0,min(b,d)-max(a,c)+1)")
    return [logs, gaps, buckets, window, mutant_tests("V-tests","blocks"), agent,
            case("V-raison-plan","raisonnement","Un seul appareil exécute A (4 min) puis C (2 min), dans cet ordre. Un second exécute "
                 "B (7 min), puis D (3 min) qui attend aussi A. E (5 min) démarre dès que C et D sont terminés, sur un troisième appareil. "
                 'Tous sont libres à t=0. Donne {"fin":entier} pour la fin au plus tôt.', answer={"fin":15}),
            case("V-raison-acquisition","raisonnement","Un CAN délivre 11 bits non signés par mesure. Un paquet concatène 17 mesures "
                 "sans espace, complète au prochain octet puis ajoute 4 octets de contrôle. Pour cinq paquets, donne "
                 '{"octets":entier,"bourrage_bits_total":entier}.', answer={"octets":140,"bourrage_bits_total":25}),
            case("V-raison-fraction","raisonnement","Un réservoir de 90 L est homogène et contient 30 L de soluté. On retire 18 L de mélange, "
                 "ajoute 18 L de solvant, brasse et répète exactement une seconde fois. Donne les litres de soluté restants en fraction irréductible "
                 'sous la forme {"numerateur":entier,"denominateur":entier}.', answer={"numerateur":96,"denominateur":5}),
            long_case("V-contexte",1481,480), tool_case("V-outils","azur",1,4,7,[5,9,2,7,3,1,8,5])]


def decode_output(text, lang=""):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) > 2 and lines[-1] == "```" and lines[0].lower() in {"```", "```" + lang}:
            text = "\n".join(lines[1:-1]).strip()
    return text


def exact_json(a,b):
    # Python otherwise treats true as 1 and 1.0 as 1.
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def grade_tests(values, mode):
    if not isinstance(values, list) or not 1 <= len(values) <= 6:
        return False
    killed = set()
    for entry in values:
        if not isinstance(entry, dict) or set(entry) != {"n","k","attendu"} or any(type(v) is not int for v in entry.values()):
            return False
        n,k,y = entry["n"],entry["k"],entry["attendu"]
        if not (0 <= n <= 100 and 1 <= k <= 100):
            return False
        ceiling, floor = (n+k-1)//k, n//k
        expected, mutant = (ceiling, floor) if mode=="chunks" else (floor, ceiling)
        if y != expected:
            return False
        variants = [mutant, max(1,expected), n, floor+1 if mode=="chunks" else max(0,(n-1)//k)]
        killed.update(i for i,v in enumerate(variants) if v != expected)
    return len(killed) == 4


def query_tests(item, sql, public=False):
    sql = decode_output(sql, "sql")
    if not sql or len(sql) > 4096:
        return False, "Requête vide ou supérieure à 4096 caractères."
    dbs = item["dbs"][:1] if public else item["dbs"]
    try:
        proc = subprocess.run([sys.executable, "-I", str(HERE/"sql_runner.py")],
                              input=json.dumps({"dbs":dbs,"schema":item["schema"],"sql":sql}),
                              text=True, capture_output=True, timeout=4)
        if proc.returncode != 0:
            return False, "Limite de ressources de l'oracle SQL."
        result = json.loads(proc.stdout)
        return result["ok"], result["detail"]
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return False, "Erreur de l'oracle SQL ou limite dépassée."


def grade(item, content, state):
    if item["family"] == "code_python":
        return grade_expression(decode_output(content,"python"),item)
    if item["family"] == "code_sql":
        return query_tests(item, content)[0]
    try:
        parsed = json.loads(decode_output(content,"json"))
    except (ValueError, RecursionError):
        return False
    if item["family"] == "agent":
        return exact_json(parsed, {"done":True}) and state["tested"] and query_tests(item, state["sql"])[0]
    if item["family"] == "generation_tests":
        return grade_tests(parsed, item["mode"])
    if item["family"] == "outils" and not state["valid_read"]:
        return False
    return exact_json(parsed, item["answer"])
