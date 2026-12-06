"""Vérification CPU du corpus avec des réponses déduites des contrats publics."""

import json
import re
import unittest

from tasks import grade, tasks


def _reference(task):
    family = task["family"]
    prompt = task["messages"][-1]["content"]
    if family == "debit_pilote":
        return ("SELECT profil, CAST(1000 * SUM(sorties) / SUM(ms) AS INTEGER) "
                "FROM pilote WHERE ms > 0 GROUP BY profil ORDER BY profil")
    if family == "arrets_bf16":
        return ("SELECT profil, SUM(limite) AS n, SUM(limite * ms) FROM paire "
                "GROUP BY profil ORDER BY n DESC, profil")
    if family == "heures":
        threshold = re.search(r"au moins (\d+)", prompt)[1]
        if "jour INTEGER" in prompt:
            return (f"WITH daily AS (SELECT equipe, jour, min({threshold}, sum(duree)) AS t "
                    "FROM heures WHERE valide = 1 GROUP BY equipe, jour) "
                    "SELECT equipe, sum(t) AS n FROM daily GROUP BY equipe "
                    f"HAVING n >= {threshold} ORDER BY n DESC, equipe")
        return (f"SELECT equipe, sum(duree) AS n FROM heures WHERE valide = 1 "
                f"GROUP BY equipe HAVING n >= {threshold} ORDER BY n DESC, equipe")
    if family == "amplitude":
        threshold = re.search(r"supérieures? à (\d+)", prompt)[1]
        if "jour INTEGER" in prompt:
            return ("WITH daily AS (SELECT site, jour, max(degres)-min(degres) AS a "
                    "FROM mesures WHERE statut = 0 GROUP BY site, jour) "
                    "SELECT site, sum(a) AS n FROM daily GROUP BY site "
                    f"HAVING n > {threshold} ORDER BY n, site")
        return ("SELECT site, max(degres)-min(degres) AS a FROM mesures WHERE statut = 0 "
                f"GROUP BY site HAVING a > {threshold} ORDER BY a, site")
    if family == "facture":
        free, block, price = re.findall(r"\b\d+\b", prompt)[:3]
        credit = re.search(r"avoir de (\d+)", prompt)[1]
        return f"max(0, ((max(0, n-{free})+{block}-1)//{block})*{price}-v*{credit})"
    if family == "reserve":
        target, size = re.findall(r"\b\d+\b", prompt)[:2]
        return f"min(q,max(0,({target}-r+{size}-1)//{size}))"
    if family in ("archives", "versions"):
        low, high = re.search(r"chiffre de (\d) à (\d)", prompt).groups()
        a, b = re.search(r"lettre parmi ([a-z]), ([a-z])", prompt, re.I).groups()
        if family == "archives":
            return f"lot[{low}-{high}]-[{a}{b}].csv"
        return f"rev_[{a}{b}]_v[{low}-{high}].cfg"
    if "\nIntervalles : " in prompt:
        rows = json.loads(prompt.split("\nIntervalles : ")[1])
        first, last = map(int, re.search(r"numéros (\d+) à (\d+)", prompt).groups())
        if family == "stock":
            balances = dict.fromkeys(range(first, last + 1), 0)
            for lo, hi, qty, mode in rows:
                for n in range(lo, hi + 1):
                    balances[n] += qty if mode == "entree" else -qty
            return json.dumps({f"ST{n}": v for n, v in balances.items()})
        temps = dict.fromkeys(range(first, last + 1))
        for lo, hi, value, flag in rows:
            if flag:
                for n in range(lo, hi + 1):
                    temps[n] = value if temps[n] is None else max(temps[n], value)
        return json.dumps({f"SO{n}": v for n, v in temps.items()})
    rows = json.loads(prompt.split("\nDonnées : ")[1])
    keys = sorted({row[0] for row in rows})
    if family == "stock":
        result = {key: sum(q if t == "entree" else -q for k, q, t in rows
                           if k == key and t != "annule") for key in keys}
    elif family == "sondes":
        result = dict.fromkeys(keys)
        for key, value, flag in rows:
            if flag and (result[key] is None or value > result[key]):
                result[key] = value
    elif family == "tickets":
        current = {}
        for key, seq, state in sorted(rows, key=lambda row: row[1]):
            current[key] = state
        result = [key for key in keys if current[key] == "ouvert"]
    elif family == "livraisons":
        balance = dict.fromkeys(keys, 0)
        for key, kind, value in rows:
            balance[key] += value if kind == "recu" else -value
        result = {key: value for key, value in balance.items() if value}
    elif family == "creneaux":
        duration, count = map(int, re.findall(r"\b\d+\b", prompt.split("\n")[0])[:2])
        eligible = [row for row in rows if row[1] >= duration]
        result = [row[0] for row in sorted(eligible, key=lambda row: (row[2], row[0]))[:count]]
    else:
        weight = int(re.search(r"pèse (\d+)", prompt)[1])
        count = int(re.search(r"les (\d+) offres", prompt)[1])
        eligible = [row for row in rows if row[1] >= weight]
        ranked = sorted(eligible, key=lambda row: (row[2] + row[3] * weight, row[0]))
        result = [row[0] for row in ranked[:count]]
    return json.dumps(result, ensure_ascii=False)


class CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal, cls.final = tasks("cal"), tasks("test")
        cls.all = cls.cal + cls.final

    def test_splits(self):
        self.assertEqual((len(self.cal), len(self.final)), (24, 36))
        self.assertEqual(self.cal, tasks("cal"))
        self.assertEqual(self.final, tasks("test"))
        self.assertEqual(len({t["id"] for t in self.all}), len(self.all))
        self.assertEqual(len({t["messages"][1]["content"] for t in self.all}), len(self.all))
        self.assertTrue({t["family"] for t in self.cal}.isdisjoint(t["family"] for t in self.final))
        for suite in (self.cal, self.final):
            self.assertEqual(sum(t["kind"] == "data" for t in suite), len(suite) // 2)
            for kind in ("data", "code"):
                subset = [t for t in suite if t["kind"] == kind]
                self.assertGreaterEqual(len({t["family"] for t in subset}), 3)
                self.assertGreaterEqual(len({t["max_tokens"] for t in subset}), 3)
            for t in suite:
                self.assertEqual(set(t), {"messages", "id", "kind", "family", "split", "max_tokens"})
                self.assertEqual([m["role"] for m in t["messages"]], ["system", "user"])
                self.assertTrue(all(set(m) == {"role", "content"} for m in t["messages"]))

    def test_reference_and_truncation(self):
        for t in self.all:
            with self.subTest(id=t["id"]):
                answer = _reference(t)
                self.assertTrue(grade(t, answer))
                self.assertFalse(grade(t, answer[:len(answer) // 2]))
                self.assertFalse(grade(t, ""))
                self.assertFalse(grade(t, f"```\n{answer}\n```"))
                self.assertFalse(grade(t, "Réponse : " + answer))

    def test_plausible_but_wrong(self):
        for t in self.all:
            family = t["family"]
            answer = _reference(t)
            if family in ("debit_pilote", "arrets_bf16"):
                wrong = answer.replace("SUM(sorties) / SUM(ms)", "SUM(sorties / ms)", 1)
                if family == "arrets_bf16":
                    wrong = answer.replace("SUM(limite * ms)", "SUM(ms)")
            elif family in ("heures", "amplitude"):
                wrong = answer.replace(">=", ">") if family == "heures" else answer.replace(">", ">=")
            elif family == "facture":
                wrong = answer.replace("*", "+", 1)
            elif family == "reserve":
                wrong = answer.replace("min(q,", "max(q,")
            elif family in ("archives", "versions"):
                wrong = re.sub(r"\[\d-\d\]", "?", answer)
            else:
                content = json.loads(answer)
                if isinstance(content, list):
                    wrong = json.dumps(content[::-1] if len(content) > 1 else [])
                else:
                    wrong = json.dumps(dict(list(content.items())[1:]))
            with self.subTest(id=t["id"]):
                self.assertNotEqual(wrong, answer)
                self.assertFalse(grade(t, wrong))

    def test_declared_formats_and_limits(self):
        by_family = {t["family"]: t for t in self.all}
        for text in ("SELECT 1", "SELECT sqlite_version()", "VALUES (1, 2)", "PRAGMA table_list",
                     "SELECT 1; SELECT 2", "SELECT 2" + " " * 2048):
            self.assertFalse(grade(by_family["heures"], text))
        for text in ("v.real", "sum([n])", "n**n", "n/2", "n//0", "True"):
            self.assertFalse(grade(by_family["facture"], text))
        t = by_family["stock"]
        answer = json.loads(_reference(t))
        key = next(iter(answer))
        self.assertFalse(grade(t, json.dumps({**answer, key: float(answer[key])})))
        self.assertFalse(grade(t, json.dumps({**answer, key: False})))
        self.assertFalse(grade(t, json.dumps(answer)[:-1] + f', "{key}": {answer[key]}' + "}"))
        self.assertTrue(grade(t, json.dumps(dict(reversed(list(answer.items()))))))

    def test_published_data_repair_examples(self):
        examples = [t for t in self.all if t["family"] in ("debit_pilote", "arrets_bf16")]
        self.assertEqual(len(examples), 2)
        for t in examples:
            broken = t["messages"][1]["content"].split("Requête défectueuse : ")[1].split(". Extrait")[0]
            with self.subTest(id=t["id"]):
                self.assertFalse(grade(t, broken))


if __name__ == "__main__":
    unittest.main()
