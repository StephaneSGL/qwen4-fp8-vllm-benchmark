"""Corpus français synthétique. API publique: tasks(split) et grade(task, text)."""

import ast
from collections import defaultdict
from contextlib import closing
from fnmatch import fnmatchcase
import itertools
import json
import operator
import random
import re
import sqlite3


_FAMILIES = {
    "cal": ("heures", "facture", "archives", "stock", "tickets", "creneaux"),
    "test": ("amplitude", "reserve", "versions", "sondes", "livraisons", "transport"),
}
_COUNTS = {"cal": 4, "test": 6}
_REPAIR = {"cal": "debit_pilote", "test": "arrets_bf16"}
_SYSTEM = "Donne seulement le résultat demandé, sans commentaire ni bloc Markdown."
_CAPS = ((192, 512, 256, 512, 384, 512), (64, 96, 128, 64, 96, 128),
         (32, 48, 64, 32, 48, 64), (96, 1024, 160, 1536, 512, 1024),
         (96, 160, 192, 256, 160, 384), (64, 96, 128, 64, 96, 128))


def _rng(split, family, i, purpose):
    return random.Random(f"corpus-fr-v1/{split}/{family}/{i}/{purpose}")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# Four measured requests per profile, projected from the pinned public exports in CORPUS.md.
_PILOT_ROWS = [
    ("mtp", 256, 3329), ("mtp", 218, 1103), ("mtp", 256, 1252), ("mtp", 256, 1311),
    ("prefix", 256, 2812), ("prefix", 256, 1710), ("prefix", 256, 1709), ("prefix", 256, 1703),
    ("reference", 256, 2879), ("reference", 237, 1659),
    ("reference", 256, 1779), ("reference", 256, 1781),
]
_PAIR_ROWS = [
    ("dflash2_bf16", 0, 846), ("dflash2_bf16", 0, 887),
    ("dflash2_bf16", 1, 1238), ("dflash2_bf16", 1, 1278),
    ("reference_bf16", 0, 1584), ("reference_bf16", 0, 1864),
    ("reference_bf16", 1, 1891), ("reference_bf16", 1, 1890),
]


def _repair_prompt(family):
    if family == "debit_pilote":
        return (
            "Corrige la requête SQLite du rapport de débit du pilote Qwen4. La table "
            "pilote(profil TEXT, sorties INTEGER, ms INTEGER) contient une requête par ligne. "
            "Pour chaque profil, donne profil puis le débit agrégé en tokens/s, arrondi vers "
            "le bas à l'entier. Il faut rapporter les tokens cumulés au temps cumulé, en excluant "
            "les lignes de durée nulle ou négative. Omettre les profils sans durée positive, "
            "trier par profil croissant. Requête défectueuse : SELECT profil, "
            "CAST(AVG(sorties * 1000.0 / ms) AS INTEGER) FROM pilote GROUP BY profil. "
            f"Extrait mesuré dans l'ordre des colonnes : {_json(_PILOT_ROWS)}"
        )
    return (
        "Corrige la requête SQLite du rapport de fins par limite de longueur de la paire "
        "Qwen4 BF16. La table paire(profil TEXT, limite INTEGER, ms INTEGER) contient une "
        "requête par ligne non nulle. limite vaut 1 pour une fin length et 0 pour stop. "
        "Renvoie profil, nombre de fins length, puis somme de leurs durées en ms. Inclure "
        "chaque profil observé, y compris si ses deux indicateurs valent zéro. Trier par "
        "nombre décroissant, puis par profil croissant. Requête défectueuse : SELECT profil, "
        "COUNT(*), SUM(ms) FROM paire WHERE limite=1 GROUP BY profil ORDER BY 2 DESC. "
        f"Extrait mesuré dans l'ordre des colonnes : {_json(_PAIR_ROWS)}"
    )


def _repair_cases(family):
    if family == "debit_pilote":
        for rows in (_PILOT_ROWS, [], [("z", 8, 0), ("y", 789, -2), ("a", 9, 243),
                                      ("a", 197, 712), ("a", 78, 0), ("b", 0, 791)]):
            grouped = defaultdict(list)
            for label, tokens, ms in rows:
                if ms > 0:
                    grouped[label].append((tokens, ms))
            answer = [(label, sum(t for t, _ in vals) * 1000 // sum(ms for _, ms in vals))
                      for label, vals in sorted(grouped.items())]
            yield "pilote", ("profil", "sorties", "ms"), rows, answer
    else:
        for rows in (_PAIR_ROWS, [], [("r", 0, 573), ("r", 0, 112), ("b", 1, 87),
                                      ("a", 0, 95), ("a", 1, 7), ("a", 1, 86), ("c", 1, 251)]):
            by_profile = defaultdict(list)
            for label, flag, ms in rows:
                by_profile[label].append(ms if flag else None)
            answer = []
            for label, elapsed in by_profile.items():
                limited = [ms for ms in elapsed if ms is not None]
                answer.append((label, len(limited), sum(limited)))
            yield "paire", ("profil", "limite", "ms"), rows, sorted(answer, key=lambda x: (-x[1], x[0]))


def _sql_spec(family, i):
    if family == "heures":
        limit = (12, 19, 26, 34)[i]
        if i % 2:
            prompt = (
                "Écris une seule requête SQLite. La table heures(equipe TEXT, duree INTEGER, "
                "valide INTEGER, jour INTEGER) consigne les interventions. Garde valide = 1. "
                f"Pour chaque équipe et chaque jour, additionne les durées, puis plafonne ce "
                f"sous-total à {limit} minutes. Additionne ces sous-totaux plafonnés pour chaque "
                f"équipe. Renvoie equipe puis total plafonné, une ligne par équipe dont le total "
                f"atteint au moins {limit}. Trie par total décroissant, puis equipe croissante. "
                "Les champs sont non nuls. Une équipe sans intervention valide est absente."
            )
            return "heures", ("equipe", "duree", "valide", "jour"), limit, prompt
        prompt = (
            "Écris une seule requête SQLite. La table heures(equipe TEXT, duree INTEGER, "
            "valide INTEGER) consigne des interventions en minutes. Conserve les lignes où "
            f"valide vaut 1. Renvoie equipe puis le total des minutes, pour les équipes "
            f"dont ce total atteint au moins {limit}. Trie par total décroissant, puis par "
            "equipe croissante à égalité. Les colonnes sont non nulles."
        )
        return "heures", ("equipe", "duree", "valide"), limit, prompt
    limit = (5, 7, 9, 12, 14, 17)[i]
    if i % 2:
        prompt = (
            "Écris une seule requête SQLite. La table mesures(site TEXT, degres INTEGER, "
            "statut INTEGER, jour INTEGER) contient des relevés. Isole les mesures fiables "
            "(statut = 0). Pour chaque site et chaque jour, calcule l'amplitude journalière "
            "(maximum moins minimum, zéro pour un seul relevé). Additionne ces amplitudes par "
            f"site. Renvoie site puis somme, pour les sommes strictement supérieures à {limit}, "
            "triées par somme croissante puis par site croissant. Les champs sont non nuls."
        )
        return "mesures", ("site", "degres", "statut", "jour"), limit, prompt
    prompt = (
        "Écris une seule requête SQLite. La table mesures(site TEXT, degres INTEGER, "
        "statut INTEGER) contient des températures entières. Seules les mesures de "
        "statut 0 sont fiables. Pour chaque site, calcule l'amplitude des mesures "
        f"fiables (maximum moins minimum). Renvoie site puis amplitude lorsque celle-ci "
        f"est strictement supérieure à {limit}. Trie par amplitude croissante, puis par "
        "site croissant à égalité. Les colonnes sont non nulles."
    )
    return "mesures", ("site", "degres", "statut"), limit, prompt


def _sql_prompt(split, family, i):
    table, cols, _, prompt = _sql_spec(family, i)
    sample_size = (0, 70, 0, 325, 45, 80)[i]
    if sample_size:
        rng = _rng(split, family, i, "extrait-public")
        sample = []
        for _ in range(sample_size):
            row = [f"ex{rng.randrange(99):02d}", rng.randrange(54), rng.randrange(2)]
            if len(cols) == 4:
                row.append(rng.randint(1, 28))
            sample.append(row)
        prompt += (f"\nExtrait non exhaustif de {table}, dans l'ordre des colonnes déclaré. "
                   f"La requête doit aussi traiter d'autres données.\n{_json(sample)}")
    return prompt


def _sql_cases(split, family, i):
    table, cols, limit, _ = _sql_spec(family, i)
    rng = _rng(split, family, i, "tables")
    valid = int(family == "heures")
    boundary = [(f"{table}{k}", v, valid) for k, pair in enumerate(
        [(0, limit), (0, limit + 1), (0, limit + 1), (0, limit - 1), (1, 2)])
        for v in pair]
    boundary.extend([(f"{table}0", limit + 3, 1 - valid), ("sans", 100, 1 - valid)])
    if family == "heures":
        boundary.extend([("fraction", limit - 1, valid), ("fraction", 2, valid)])
    else:
        boundary.extend([("negatif", -limit, valid), ("negatif", 2, valid)])
    datasets = [[], boundary]
    for n in (12, 23, 41):
        labels = [f"{table}{rng.randrange(1000, 9999)}" for _ in range(5)]
        low = 0 if family == "heures" else -limit
        rows = [(rng.choice(labels), rng.randint(low, limit + 3), rng.randrange(2))
                for _ in range(n)]
        datasets.append(rows)
    for rows in datasets:
        rng.shuffle(rows)
        if len(cols) == 4:
            rows = [(label, value, flag, rng.randrange(3)) for label, value, flag in rows]
            if rows:
                for label in ("departageA", "departageB"):
                    rows.extend([(label, 0, valid, 1), (label, limit + 2, valid, 1),
                                 (label, 1, valid, 2), (label, 4, valid, 2)])
                rows.extend([("seuil", 0, valid, 1), ("seuil", limit, valid, 1)])
            daily = defaultdict(list)
            for label, value, flag, day in rows:
                if flag == valid:
                    daily[label, day].append(value)
            values = defaultdict(int)
            for (label, _day), points in daily.items():
                values[label] += (min(limit, sum(points)) if family == "heures"
                                  else max(points) - min(points))
            if family == "heures":
                expected = sorted(((k, v) for k, v in values.items() if v >= limit),
                                  key=lambda row: (-row[1], row[0]))
            else:
                expected = sorted(((k, v) for k, v in values.items() if v > limit),
                                  key=lambda row: (row[1], row[0]))
            yield table, cols, rows, expected
            continue
        grouped = defaultdict(list)
        for label, value, flag in rows:
            if flag == valid:
                grouped[label].append(value)
        if family == "heures":
            totals = [(key, sum(vals)) for key, vals in grouped.items() if sum(vals) >= limit]
            expected = sorted(totals, key=lambda row: (-row[1], row[0]))
        else:
            spans = [(key, max(vals) - min(vals)) for key, vals in grouped.items()]
            expected = sorted((row for row in spans if row[1] > limit),
                              key=lambda row: (row[1], row[0]))
        yield table, cols, rows, expected


def _sql_ok(split, family, i, text):
    if not re.match(r"(?:select|with)\b", text, re.IGNORECASE):
        return False
    cases = _repair_cases(family) if family in _REPAIR.values() else _sql_cases(split, family, i)
    ncols = 3 if family == "arrets_bf16" else 2
    for table, columns, rows, expected in cases:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            fields = ", ".join([f"{columns[0]} TEXT"] + [f"{c} INTEGER" for c in columns[1:]])
            db.execute(f"CREATE TABLE {table} ({fields})")
            placeholders = ",".join("?" for _ in columns)
            db.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
            for category, value in ((sqlite3.SQLITE_LIMIT_LENGTH, 16384),
                                    (sqlite3.SQLITE_LIMIT_SQL_LENGTH, 2048),
                                    (sqlite3.SQLITE_LIMIT_COLUMN, 16),
                                    (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 48),
                                    (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 6),
                                    (sqlite3.SQLITE_LIMIT_VDBE_OP, 3000)):
                db.setlimit(category, value)
            allowed_functions = {"sum", "count", "min", "max", "abs", "round", "coalesce",
                                 "ifnull", "nullif", "total", "iif", "avg"}

            def authorize(action, arg1, arg2, database, source):
                allowed = (action == sqlite3.SQLITE_SELECT
                           or (action == sqlite3.SQLITE_READ and arg1 == table)
                           or (action == sqlite3.SQLITE_FUNCTION and arg2 in allowed_functions))
                return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

            steps = 0

            def stop():
                nonlocal steps
                steps += 1
                return steps > 300

            db.set_authorizer(authorize)
            db.set_progress_handler(stop, 100)
            cursor = db.execute(text)
            if len(cursor.description or ()) != ncols or cursor.fetchmany(len(expected) + 1) != expected:
                return False
    return True


def _arithmetic_spec(family, i):
    if family == "facture":
        free, block, price, credit = 5 + i * 3, 3 + i, 7 + i, 4 + i
        prompt = (
            f"Un compteur de débit atteint n unités. Les {free} premières sont incluses. "
            f"Chaque tranche entamée de {block} unités supplémentaires coûte {price} centimes. "
            f"Le titulaire d'un forfait (v vaut 1, sinon 0) a un avoir de {credit} centimes. "
            "La facture est au minimum de zéro centime. Calcule le montant entier en centimes."
        )

        def cases():
            for n, v in itertools.product(range(free + 3 * block + 2), (0, 1)):
                units = len(range(free, n, block))
                yield {"n": n, "v": v}, max(0, units * price - credit * v)
    else:
        target, size = 21 + i * 4, 4 + i
        prompt = (
            f"Un atelier veut au moins {target} pièces en réserve et en possède déjà r. "
            f"Chaque caisse contient {size} pièces. Il reste q caisses disponibles. "
            "Renvoie le nombre de caisses à ouvrir pour atteindre l'objectif avec le moins "
            "de caisses possible. Si le stock est insuffisant, ouvre toutes les caisses "
            "disponibles. Si l'objectif est déjà atteint, renvoie zéro."
        )

        def cases():
            for r, q in itertools.product(range(target + size + 2), range(target // size + 4)):
                take = 0
                while take < q and r + take * size < target:
                    take += 1
                yield {"r": r, "q": q}, take
    prompt += (
        " Écris une seule expression Python entière. Les entrées sont des entiers naturels. "
        "Opérations admises : +, -, *, //, %, min, max et parenthèses. Donne l'expression seule."
    )
    return prompt, cases


_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def _integer_expr(node, env):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.Name) and node.id in env:
        value = env[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _integer_expr(node.operand, env)
        value = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        value = _OPERATIONS[type(node.op)](_integer_expr(node.left, env),
                                            _integer_expr(node.right, env))
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in ("min", "max") and not node.keywords and len(node.args) >= 2):
        func = min if node.func.id == "min" else max
        value = func(_integer_expr(arg, env) for arg in node.args)
    else:
        raise ValueError("Expression en dehors du sous-ensemble déclaré")
    if abs(value) > 10**8:
        raise ValueError("Entier trop grand")
    return value


def _glob_spec(family, i):
    if family == "archives":
        low, high = i + 1, i + 4
        allowed = ("AB", "CD", "MN", "XY")[i]
        prefix, suffix, middle = "lot", ".csv", "-"
        prompt = (
            f"Écris un motif glob sensible à la casse. Le nom complet d'une archive commence "
            f"par lot, suivi d'un seul chiffre de {low} à {high} inclus, d'un tiret, "
            f"d'une seule lettre parmi {', '.join(allowed)} puis du suffixe .csv."
        )
        valid = {f"{prefix}{d}{middle}{letter}{suffix}"
                 for d in range(low, high + 1) for letter in allowed}
    else:
        low, high = i, i + 3
        allowed = ("kp", "lt", "mw", "jn", "fq", "az")[i]
        prefix, suffix, middle = "rev_", ".cfg", "_v"
        prompt = (
            f"Écris un motif glob sensible à la casse pour ce format de configuration. Après "
            f"le préfixe rev_, place une seule lettre parmi {', '.join(allowed)}, puis le "
            f"texte littéral _v, un seul chiffre de {low} à {high} inclus et le suffixe .cfg."
        )
        valid = {f"{prefix}{letter}{middle}{d}{suffix}"
                 for d in range(low, high + 1) for letter in allowed}
    prompt += (" Les classes [ab] et [a-z] suivent la syntaxe fnmatchcase de Python. "
               "Donne le motif brut, sans guillemets.")
    return prompt, valid


def _glob_cases(valid):
    probes = "".join(chr(k) for k in range(128)) + "é"
    for name in sorted(valid):
        yield name, True
        for j in range(len(name)):
            for char in probes:
                mutated = name[:j] + char + name[j + 1:]
                if mutated not in valid:
                    yield mutated, False
            yield name[:j] + name[j + 1:], False
            yield name[:j] + "X" + name[j:], False
        yield name + "x", False
    yield "", False


def _interval_case(family, rng):
    start = rng.randint(105, 650)
    last = start + 81
    prefix = "ST" if family == "stock" else "SO"
    records = []
    for offset in range(0, 82, 13):
        lo, hi = start + offset, min(last, start + offset + 12)
        if family == "stock":
            records.append((lo, hi, rng.randint(1, 8), "entree"))
            records.append((lo + 2, hi, rng.randint(1, 5), "sortie"))
        else:
            records.append((lo, hi, rng.randint(-6, 8), 0 if offset == 0 else 1))
            records.append((lo + 2, hi, rng.randint(2, 18), 1))
    if family == "stock":
        answer = {}
        for key in range(start, last + 1):
            balance = 0
            for lo, hi, quantity, mode in records:
                if lo <= key <= hi:
                    balance += quantity if mode == "entree" else -quantity
            answer[f"{prefix}{key}"] = balance
        metric = ("Additionne les quantités entree et déduis les quantités sortie. "
                  "Les quatre colonnes sont [début, fin, quantité, type].")
    else:
        answer = {}
        for key in range(start, last + 1):
            readings = [v for lo, hi, v, flag in records if lo <= key <= hi and flag == 1]
            answer[f"{prefix}{key}"] = max(readings, default=None)
        metric = ("Prends la température maximale des lectures de qualité 1. Inscris null "
                  "en l'absence de lecture fiable. Colonnes [début, fin, température, qualité].")
    rng.shuffle(records)
    request = (f"Le registre couvre les numéros {start} à {last} inclus. Chaque ligne affecte "
               "tous les numéros de son intervalle, bornes incluses. " + metric +
               f" Développe le registre complet en un objet JSON. Pour chaque numéro, écris la "
               f"clé formée du préfixe {prefix} suivi du numéro décimal et sa valeur.\n"
               f"Intervalles : {_json(records)}")
    return request, answer


def _data_case(split, family, i):
    rng = _rng(split, family, i, "dossier")
    tier = i % 3
    n = (4, 6, 9)[tier]
    if family in ("stock", "sondes"):
        if i == 1:
            return _interval_case(family, rng)
        n = (4, 82, 9, 92, 48, 88)[i]
    elif family in ("tickets", "livraisons") and i == 3:
        n = 68 if family == "tickets" else 36
    labels = [f"{family[:2].upper()}{k}" for k in rng.sample(range(101, 998), n)]
    if family == "stock":
        rows = [(key, rng.randint(1, 9), mode) for key in labels
                for mode in ("entree", "sortie", "annule")]
        rows += [(rng.choice(labels), rng.randint(1, 9), "entree") for _ in range(n // 2)]
        if i in (2, 3):
            rows.extend((rng.choice(labels), rng.randint(1, 14), rng.choice(("entree", "sortie")))
                        for _ in range(462 - len(rows)))
        answer = dict.fromkeys(labels, 0)
        for key, quantity, mode in rows:
            answer[key] += quantity * {"entree": 1, "sortie": -1, "annule": 0}[mode]
        request = ("Pour chaque article, donne le solde de ses mouvements. Additionne les "
                   "entrées et déduis les sorties. Ignore les lignes annulées. Inclus aussi les "
                   "soldes nuls ou négatifs. Réponds par un objet JSON article vers solde entier. "
                   "Colonnes [article, quantité, type].")
    elif family == "sondes":
        rows = [(key, rng.randint(-7, 19), rng.randrange(2)) for key in labels for _ in range(3)]
        rows += [(key, rng.randint(-7, 19), int(j != 0)) for j, key in enumerate(labels)]
        if i in (2, 3):
            rows.extend((rng.choice(labels), rng.randint(-7, 19), rng.randrange(2))
                        for _ in range(461 - len(rows)))
        # One sensor has only invalid measurements, including a tempting large reading.
        rows = [(key, val, flag if key != labels[0] else 0) for key, val, flag in rows]
        rows.append((labels[0], 91, 0))
        answer = {key: max((val for sensor, val, flag in rows if sensor == key and flag == 1),
                           default=None) for key in labels}
        request = ("Pour chaque sonde, relève la température maximale des lectures de qualité 1. "
                   "S'il n'y en a aucune, inscris null. Réponds par un objet JSON sonde vers "
                   "température entière ou null. Colonnes [sonde, température, qualité].")
    elif family == "tickets":
        rows = []
        latest = {}
        for j, key in enumerate(labels):
            seqs = sorted(rng.sample(range(5, 90), 3))
            states = [rng.choice(("ouvert", "clos", "attente")) for _ in seqs]
            states[-1] = ("ouvert", "clos", "attente")[j % 3]
            rows.extend((key, seq, state) for seq, state in zip(seqs, states))
            latest[key] = states[-1]
        answer = sorted(key for key, state in latest.items() if state == "ouvert")
        request = ("Reconstitue l'état de chaque ticket. Pour chaque identifiant, le numéro de "
                   "séquence le plus grand donne l'état actuel. Renvoie la liste JSON triée par "
                   "identifiant croissant des tickets actuellement ouverts (état ouvert). "
                   "Colonnes [identifiant, séquence, état].")
    elif family == "livraisons":
        rows = []
        answer = {}
        for j, key in enumerate(labels):
            due, first = rng.randint(9, 18), rng.randint(2, 6)
            diff = (0, 2, -3)[j % 3]
            rows.extend([(key, "commande", due), (key, "recu", first),
                         (key, "recu", due + diff - first)])
            if diff:
                answer[key] = diff
        request = ("Rapproche les quantités reçues des commandes, par référence. Chaque référence "
                   "a une ligne commande et plusieurs lignes recu. Garde celles dont le total reçu "
                   "diffère de la commande. Réponds par un objet JSON référence vers écart entier "
                   "(total reçu moins quantité commandée). Colonnes [référence, type, quantité].")
    elif family == "creneaux":
        duration, wanted = 20 + 5 * i, 2 + i % 2
        rows = [(key, duration + (-2, 0, 3, 4)[j % 4], (j * 3) % 7)
                for j, key in enumerate(labels)]
        eligible = sorted((wait, key) for key, minutes, wait in rows if minutes >= duration)
        answer = [key for wait, key in eligible[:wanted]]
        request = (f"Il faut réserver {duration} minutes. Garde les créneaux au moins aussi longs. "
                   f"Choisis les {wanted} premiers par attente croissante, puis par identifiant "
                   "croissant en cas d'égalité. Donne la liste JSON des identifiants dans cet ordre. "
                   "Colonnes [identifiant, durée disponible, attente].")
    else:
        weight, top = 7 + 2 * i, 2 + i % 2
        rows = [(key, weight + (-1, 0, 2, 4)[j % 4], rng.randint(1, 7), rng.randint(1, 3))
                for j, key in enumerate(labels)]
        ranked = sorted((fixed + weight * rate, key) for key, capacity, fixed, rate in rows
                        if capacity >= weight)
        answer = [key for cost, key in ranked[:top]]
        request = (f"Un colis pèse {weight} kg. Pour toute offre de capacité suffisante, le prix "
                   f"vaut forfait + prix_par_kg × {weight}. Choisis les {top} offres les moins "
                   "chères, départagées par identifiant croissant. Donne la liste JSON des "
                   "identifiants dans cet ordre. Colonnes [identifiant, capacité, forfait, prix_par_kg].")
    rng.shuffle(rows)
    return f"{request}\nDonnées : {_json(rows)}", answer


def tasks(split):
    """Liste de requêtes publiques générées sans cible ni cas de test dans les messages."""
    if split not in _FAMILIES:
        raise ValueError("split doit valoir 'cal' ou 'test'")
    suite = []
    for pos, family in enumerate(_FAMILIES[split]):
        for i in range(_COUNTS[split]):
            scenario = family
            if pos == 0 and i == 0:
                scenario = _REPAIR[split]
                prompt = _repair_prompt(scenario)
            elif pos == 0:
                prompt = _sql_prompt(split, family, i)
            elif pos == 1:
                prompt = _arithmetic_spec(family, i)[0]
            elif pos == 2:
                prompt = _glob_spec(family, i)[0]
            else:
                prompt = _data_case(split, family, i)[0]
            suite.append({"id": f"{split}-{scenario}-{i + 1:02d}", "split": split,
                          "kind": "code" if pos < 3 else "data", "family": scenario,
                          "messages": [{"role": "system", "content": _SYSTEM},
                                       {"role": "user", "content": prompt}],
                          "max_tokens": _CAPS[pos][i]})
    return suite


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Clé JSON dupliquée")
        obj[key] = value
    return obj


def grade(task, text):
    """Succès binaire calculé sur le texte effectivement livré au client."""
    if not isinstance(text, str) or not text.strip() or len(text) > 32768:
        return False
    text = text.strip()
    split, family, number = task["id"].split("-")
    pos = 0 if family == _REPAIR[split] else _FAMILIES[split].index(family)
    i = int(number) - 1
    if not 0 <= i < _COUNTS[split]:
        raise ValueError("Identifiant de tâche inconnu")
    try:
        if pos == 0:
            if len(text) > 2048:
                return False
            return _sql_ok(split, family, i, text)
        if pos == 1:
            if len(text) > 1024:
                return False
            expr = ast.parse(text, mode="eval").body
            if sum(1 for _ in ast.walk(expr)) > 96:
                return False
            _, cases = _arithmetic_spec(family, i)
            return all(_integer_expr(expr, env) == expected for env, expected in cases())
        if pos == 2:
            if len(text) > 80 or not re.fullmatch(r"[a-zA-Z0-9_.*?!\[\]-]+", text):
                return False
            _, valid = _glob_spec(family, i)
            return all(fnmatchcase(name, text) == ok for name, ok in _glob_cases(valid))
        value = json.loads(text, object_pairs_hook=_unique_pairs)
        _, expected = _data_case(split, family, i)
        # Canonical serialization preserves integer vs boolean/float, array order and JSON null.
        return (json.dumps(value, sort_keys=True, allow_nan=False)
                == json.dumps(expected, sort_keys=True, allow_nan=False))
    except (ValueError, SyntaxError, ArithmeticError, sqlite3.Error, RecursionError, MemoryError):
        return False
