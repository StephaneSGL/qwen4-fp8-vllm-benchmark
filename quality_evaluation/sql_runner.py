"""Worker Unix isolé pour évaluer une requête SQLite sur des données en mémoire."""
import json
import resource
import sqlite3
import sys

ALLOWED_FUNCTIONS = {"avg","abs","cast","coalesce","count","dense_rank","first_value","ifnull","iif","lag","last_value",
                     "lead","length","lower","max","min","nullif","rank","round","row_number","sum","total","upper"}


def authorize(action, a, b, dbname, source):
    allowed = action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ)
    if action == sqlite3.SQLITE_FUNCTION:
        allowed = (b or "").lower() in ALLOWED_FUNCTIONS
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def run(spec):
    for rows, expected in spec["dbs"]:
        db = sqlite3.connect(":memory:")
        try:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute(spec["schema"])
            table = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone()[0]
            if rows:
                marks = ",".join("?" for _ in rows[0])
                db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
            db.execute("PRAGMA query_only=ON")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
            db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 75)
            db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8192)
            db.set_authorizer(authorize)
            db.set_progress_handler(lambda: 1, 50000)
            result = [list(row) for row in db.execute(spec["sql"]).fetchmany(len(expected)+1)]
            if result != expected:
                return {"ok":False, "detail":"Résultat différent de la sortie attendue pour cette base."}
        except sqlite3.Error as exc:
            return {"ok":False, "detail":str(exc)[:200]}
        finally:
            db.close()
    return {"ok":True, "detail":"OK"}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (2,2))
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**2,)*2)
    print(json.dumps(run(json.load(sys.stdin))))
