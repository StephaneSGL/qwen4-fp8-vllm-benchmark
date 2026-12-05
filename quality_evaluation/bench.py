#!/usr/bin/env python3
"""Client d'évaluation et comparaison appariée. Python standard sur Linux."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from suite import HERE, READING, REPO_TOOLS, SYSTEM, exact_json, grade, query_tests, suite

TURN_LIMITS = {"agent":8, "outils":3}
MAX_TOOL_CALLS = 8


def utc():
    return datetime.now(timezone.utc).isoformat()


def fingerprint():
    digest = hashlib.sha256()
    for name in ["bench.py", "suite.py", "expression.py", "sql_runner.py", "calibration.jsonl"]:
        digest.update((HERE/name).read_bytes())
    return digest.hexdigest()


def write_line(file, row):
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()
    os.fsync(file.fileno())


def aggregate(chunks, start, deadline):
    content, reasoning = [], []
    calls, usage = {}, {}
    first, visible, finish, done = None, None, None, False
    count = 0
    for line in chunks:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Deadline du protocole atteinte")
        count += len(line)
        if count > 8 * 1024**2:
            raise ValueError("Réponse SSE trop volumineuse")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("Erreur de streaming du moteur: " + str(event["error"])[:300])
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices",[]):
            if choice.get("index",0) != 0:
                raise ValueError("Une seule sortie attendue")
            delta = choice.get("delta",{})
            body = delta.get("content") or ""
            reason = delta.get("reasoning_content") or delta.get("reasoning") or ""
            content.append(body)
            reasoning.append(reason)
            tool_delta = delta.get("tool_calls") or []
            if first is None and (body or reason or tool_delta):
                first = now-start
            if visible is None and body:
                visible = now-start
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            for fragment in tool_delta:
                index = fragment["index"]
                value = calls.setdefault(index, {"id":"", "type":"function","function":{"name":"","arguments":""}})
                value["id"] += fragment.get("id") or ""
                for key in ("name","arguments"):
                    value["function"][key] += (fragment.get("function") or {}).get(key) or ""
    if not done or finish is None:
        raise ValueError("Flux SSE incomplet")
    output = {"role":"assistant","content":"".join(content) or None}
    if calls:
        output["tool_calls"] = [value for _,value in sorted(calls.items())]
        ids = [entry["id"] for entry in output["tool_calls"]]
        if not all(ids) or len(ids) != len(set(ids)):
            raise ValueError("Identifiants d'appels d'outils absents ou dupliqués")
    think = "".join(reasoning)
    if think:
        output["reasoning_content"] = think
    return {"message":output, "finish_reason":finish, "usage":usage, "elapsed_s":time.monotonic()-start,
            "first_payload_s":first, "first_visible_text_s":visible}


class DirectOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def client(base):
    parts = urllib.parse.urlsplit(base.rstrip("/"))
    if parts.scheme != "http" or parts.hostname not in {"127.0.0.1","::1"} or parts.username is not None or parts.password is not None or parts.query or parts.fragment or parts.path != "/v1":
        raise ValueError("Utiliser l'adresse de boucle locale http://127.0.0.1:PORT/v1 ou http://[::1]:PORT/v1")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), DirectOnly())
    def send(body, deadline):
        request = urllib.request.Request(base.rstrip("/")+"/chat/completions", method="POST",
                                         headers={"Content-Type":"application/json"}, data=json.dumps(body).encode())
        start = time.monotonic()
        if start >= deadline:
            raise TimeoutError("Budget temps épuisé")
        try:
            with opener.open(request, timeout=max(0.001, min(deadline-start,300))) as response:
                return aggregate(response,start,deadline)
        except urllib.error.HTTPError as error:
            raise ValueError(f"HTTP {error.code}: {error.read(1000).decode(errors='replace')}") from error
    return send


def dispatch(item, call, state):
    name = call["function"]["name"]
    try:
        args = json.loads(call["function"]["arguments"])
    except (ValueError, TypeError, RecursionError):
        return {"erreur":"arguments JSON invalides"}
    if not isinstance(args,dict):
        return {"erreur":"objet attendu"}
    if item["family"] == "outils" and name == "lire_serie":
        if not exact_json(args,item["arguments"]):
            return {"erreur":"série ou plage indisponible"}
        state["valid_read"] = True
        return {"somme":sum(item["values"][args["debut"]:args["fin"]+1])}
    if item["family"] == "agent":
        if name == "read_file" and set(args)=={"path"} and isinstance(args["path"], str) and args["path"] in item["files"]:
            return {"contenu":state["sql"] if args["path"]=="report.sql" else item["files"][args["path"]]}
        if name == "replace_sql" and set(args)=={"sql"} and isinstance(args["sql"],str) and len(args["sql"])<=4096:
            state["sql"],state["tested"] = args["sql"],False
            state["patches"] += 1
            return {"modifié":"report.sql"}
        if name == "run_tests" and args=={}:
            ok,detail = query_tests(item,state["sql"],public=True)
            state["tested"] = ok
            return {"public_ok":ok, "detail":detail}
    return {"erreur":"outil ou arguments inconnus"}


def run_task(item, rep, opts, send, deadline, trace):
    start = time.monotonic()
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":item["prompt"]}]
    tools = REPO_TOOLS if item["family"] == "agent" else [READING] if item["family"] == "outils" else []
    if item["family"] == "agent" and opts.agent_context == "preload":
        messages[-1]["content"] += "\n\nDépôt initial\n"+json.dumps(item["files"],ensure_ascii=False)
    state = {"tested":False,"sql":item.get("files",{}).get("report.sql",""),"patches":0,"valid_read":False}
    tokens = {"prompt_tokens":0,"completion_tokens":0}
    row = {"record":"task", "id":item["id"],"family":item["family"],"repeat":rep,"ok":False,
           "model_calls":0,"tool_calls":0,"tool_errors":0,"status":"turn_limit"}
    for turn in range(1, TURN_LIMITS.get(item["family"],1)+1):
        request = {"model":opts.model, "messages":list(messages), "temperature":0.0, "top_p":1.0, "seed":rep+opts.seed,
                   "max_tokens":opts.max_tokens, "stream":True, "stream_options":{"include_usage":True},
                   "chat_template_kwargs":{"enable_thinking":False,"reasoning_effort":"off"}}
        if tools:
            request.update({"tools":tools,"tool_choice":"auto"})
        row["model_calls"] += 1
        call_record = {"id":item["id"],"repeat":rep,"turn":turn,"request":request,"start":utc()}
        try:
            response = send(request,deadline)
        except (ValueError, TimeoutError, OSError, KeyError, TypeError, RecursionError) as error:
            call_record["error"] = type(error).__name__ + ": " + str(error)[:1200]
            call_record["elapsed_task_s"] = time.monotonic()-start
            trace(call_record)
            row.update(status="transport_error", error=call_record["error"])
            tokens = dict.fromkeys(tokens)
            break
        call_record["response"] = response
        trace(call_record)
        for key in tokens:
            value = response["usage"].get(key)
            tokens[key] = tokens[key]+value if type(value) is int and value >= 0 and tokens[key] is not None else None
        message = response["message"]
        calls = message.get("tool_calls", [])
        if not calls:
            row["ok"] = grade(item,message["content"] or "",state)
            reason = response["finish_reason"]
            row["status"] = {"stop":"finished", "length":"token_limit"}.get(reason,"other_finish")
            if row["status"] != "finished":
                row["ok"] = False
            break
        messages.append(message)
        for call in calls:
            row["tool_calls"] += 1
            if row["tool_calls"] > MAX_TOOL_CALLS:
                row["status"] = "tool_limit"
                break
            reply = dispatch(item,call,state)
            row["tool_errors"] += int("erreur" in reply)
            messages.append({"role":"tool","tool_call_id":call["id"],"content":json.dumps(reply,ensure_ascii=False)})
        if row["status"] == "tool_limit":
            break
    row.update(tokens)
    row.update(elapsed_s=time.monotonic()-start,patches=state["patches"])
    return row


def run(opts):
    if not re.fullmatch("[0-9a-f]{40}", opts.revision):
        raise ValueError("La révision du checkpoint cible doit être son SHA Git complet.")
    if min(opts.repeats,opts.max_tokens,opts.budget_seconds) < 1:
        raise ValueError("Répétitions, budget et max-tokens doivent être positifs")
    cases = suite(opts.split)
    send = client(opts.base_url)
    coverage = sorted((c["id"],r) for c in cases for r in range(opts.repeats))
    order = list(coverage)
    random.Random(opts.seed).shuffle(order)
    meta = {"record":"meta","schema":1,"start":utc(),"profile":opts.profile,"model":opts.model,"target":opts.target,
            "revision":opts.revision,"suite_sha256":fingerprint(),"split":opts.split,"repeats":opts.repeats,"seed":opts.seed,
            "coverage":coverage,"order":order,"max_tokens":opts.max_tokens,"agent_context":opts.agent_context}
    output = opts.output
    calls_path = output.with_suffix(".calls.jsonl")
    if calls_path == output or calls_path.exists() or output.exists():
        raise ValueError("Choisir un chemin JSONL neuf pour chaque exécution")
    output.parent.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+opts.budget_seconds
    by_id = {c["id"]:c for c in cases}
    with output.open("x",encoding="utf-8") as result, calls_path.open("x",encoding="utf-8") as traces:
        write_line(result,meta)
        completed = 0
        status = "complete"
        for name,rep in order:
            if time.monotonic() >= deadline:
                status = "deadline"
                break
            row = run_task(by_id[name],rep,opts,send,deadline,lambda rec:write_line(traces,rec))
            write_line(result,row)
            if row["status"] == "transport_error":
                status = "transport_error"
                break
            completed += 1
        write_line(result,{"record":"end","status":status,"end":utc(),"completed":completed,"expected":len(coverage)})
    print(json.dumps({"status":status,"completed":completed,"expected":len(coverage),"output":str(output)}))
    return int(status != "complete")


def read_run(path):
    with path.open() as f:
        records = [json.loads(line) for line in f]
    if len(records)<3 or records[0].get("record") != "meta" or records[-1].get("status") != "complete" or records[-1].get("record") != "end":
        raise ValueError(f"{path}: exécution incomplète")
    meta, tasks = records[0],records[1:-1]
    expected = sorted((case["id"],i) for case in suite(meta["split"]) for i in range(meta["repeats"]))
    if not expected or sorted(map(tuple,meta["coverage"])) != expected:
        raise ValueError(f"{path}: couverture annoncée différente du protocole de la suite")
    keyed = {(r["id"],r["repeat"]):r for r in tasks}
    if (len(tasks)!=len(keyed) or sorted(keyed)!=sorted(map(tuple,meta["coverage"])) or
        any(r.get("record")!="task" or r.get("status")=="transport_error" or type(r.get("ok")) is not bool for r in tasks)):
        raise ValueError(f"{path}: couverture ou schéma des observations invalide")
    return meta, keyed


def summarize(rows):
    good = [r for r in rows if r["ok"]]
    sec = sum(r["elapsed_s"] for r in rows)
    result = {"attempted":len(rows),"passed":len(good),"elapsed_s_all_attempts":sec,
              "task_seconds_per_success_including_failures":sec/len(good) if good else None,
              "median_latency_success_s":statistics.median(r["elapsed_s"] for r in good) if good else None}
    for field in ["model_calls","tool_calls","tool_errors","patches","prompt_tokens","completion_tokens"]:
        result[field] = sum(r[field] for r in rows) if all(r[field] is not None for r in rows) else None
    return result


def compare(a,b):
    am,ar = read_run(a)
    bm,br = read_run(b)
    for key in ["schema","suite_sha256","target","revision","split","seed","repeats","max_tokens","order","coverage"]:
        if am[key] != bm[key]:
            raise ValueError("Comparaison non appariée: "+key)
    result = {"baseline":am["profile"],"candidate":bm["profile"],"target":am["target"],"revision":am["revision"],
              "split":am["split"],"family":{}, "regressions":[], "gains":[]}
    families = sorted({r["family"] for r in ar.values()})
    for family in ["all"] + families:
        keys = [k for k in ar if family=="all" or ar[k]["family"]==family]
        good = [k for k in keys if ar[k]["ok"] and br[k]["ok"]]
        sec_a = sum(ar[k]["elapsed_s"] for k in good)
        sec_b = sum(br[k]["elapsed_s"] for k in good)
        transitions = Counter((ar[k]["ok"],br[k]["ok"]) for k in keys)
        result["family"][family] = {"baseline":summarize([ar[k] for k in keys]),"candidate":summarize([br[k] for k in keys]),
                                    "both_correct":len(good),"both_failed":transitions[(False,False)],
                                    "lost":transitions[(True,False)],"new":transitions[(False,True)],
                                    "speed_ratio_on_common_successes": sec_a/sec_b if good and sec_b>0 else None}
    for key in sorted(ar):
        if ar[key]["ok"] != br[key]["ok"]:
            field = "gains" if br[key]["ok"] else "regressions"
            result[field].append({"id":key[0],"repeat":key[1]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd",required=True)
    bench = sub.add_parser("run")
    bench.add_argument("--base-url",default="http://127.0.0.1:8000/v1")
    bench.add_argument("--model",required=True)
    bench.add_argument("--target",required=True)
    bench.add_argument("--revision",required=True)
    bench.add_argument("--profile",required=True)
    bench.add_argument("--output",type=Path,required=True)
    bench.add_argument("--split",choices=["tuning","validation"],required=True)
    bench.add_argument("--agent-context",choices=["on-demand","preload"],default="on-demand")
    bench.add_argument("--repeats",type=int,default=1)
    bench.add_argument("--seed",type=int,default=1701)
    bench.add_argument("--max-tokens",type=int,default=1024)
    bench.add_argument("--budget-seconds",type=int,default=1800)
    sub.add_parser("smoke",help="Auto-test CPU sur réponses fixes et serveur HTTP local")
    paired = sub.add_parser("compare")
    paired.add_argument("baseline",type=Path)
    paired.add_argument("candidate",type=Path)
    opts = parser.parse_args()
    if opts.cmd == "smoke":
        return subprocess.run([sys.executable, "-B", str(HERE/"smoke.py")]).returncode
    if opts.cmd == "compare":
        print(json.dumps(compare(opts.baseline,opts.candidate),ensure_ascii=False,indent=2))
        return 0
    return run(opts)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError) as error:
        sys.exit(str(error))
