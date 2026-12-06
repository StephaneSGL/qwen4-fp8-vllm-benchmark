#!/usr/bin/env python3
"""Run a kit mission against a local Chat Completions HTTP server."""
import argparse
import http.client
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import agent_client
from adaptateur_json import Rejet, constante_invalide, extraire, objet_unique


def conversation(args, mission, tours_max, appels_max, tokens_max, deadline):
    messages = list(mission.messages)
    tours = appels = 0
    texte = ""
    statut = "turn_budget"
    try:
        for _ in range(tours_max):
            body = {"model": args.modele, "messages": messages, "tools": mission.tools,
                    "tool_choice": "auto", "stream": False, "temperature": 0,
                    "max_tokens": tokens_max}
            tours += 1
            with agent_client.request(args.serveur, "/v1/chat/completions", body, deadline, 180) as response:
                choix = json.load(response)["choices"][0]
            message = choix["message"]
            raison = choix["finish_reason"]
            if message["role"] != "assistant":
                raise ValueError("Unexpected response role")
            if raison == "length":
                statut = "length"
                break
            actions = message.get("tool_calls") or []
            if not actions:
                if raison != "stop" or not isinstance(message.get("content"), str):
                    raise ValueError("Incomplete final response")
                texte = message["content"]
                statut = "completed"
                break
            if raison != "tool_calls" or not isinstance(actions, list):
                raise ValueError("Incomplete tool-call batch")
            if appels + len(actions) > appels_max:
                statut = "tool_budget"
                break
            ids = [action["id"] for action in actions]
            if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Missing or duplicate tool-call IDs")
            messages.append({k: message[k] for k in ("role", "content", "tool_calls", "reasoning_content", "reasoning")
                             if k in message})
            for action in actions:
                fonction = action["function"]
                arguments = json.loads(fonction["arguments"], object_pairs_hook=objet_unique,
                                       parse_constant=constante_invalide)
                if action["type"] != "function" or not isinstance(arguments, dict):
                    raise ValueError("Invalid function call")
                retour = mission.call(fonction["name"], arguments)
                appels += 1
                messages.append({"role": "tool", "tool_call_id": action["id"],
                                 "content": agent_client.encode(retour)})
    except agent_client.EpisodeStop as exc:
        statut = exc.status
        print(str(exc), file=sys.stderr)
    except (http.client.HTTPException, OSError, ValueError, TypeError, IndexError, KeyError) as exc:
        statut = "transport_error" if isinstance(exc, (http.client.HTTPException, OSError)) else "protocol_error"
        print(str(exc), file=sys.stderr)
    return statut, texte, tours, appels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", choices=["court-ambre", "court-lilas", "long-etain", "long-opale", "courses"])
    parser.add_argument("--model", "--modele", dest="modele", metavar="MODEL", required=True, help="Model ID exposed by the server")
    parser.add_argument("--server", "--serveur", dest="serveur", metavar="URL", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--kit", type=Path, default=Path("missions"), help="Directory containing the extracted kit")
    parser.add_argument("--turns", "--tours", dest="tours", metavar="COUNT", type=int, help="Maximum number of model requests")
    parser.add_argument("--seconds", "--secondes", dest="secondes", metavar="SECONDS", type=int, help="Episode time limit in seconds")
    parser.add_argument("--xhigh", action="store_true", help="Use the original Qwen4 vLLM benchmark client")
    args = parser.parse_args()
    if not (args.kit / "jouer.py").is_file():
        parser.error("Extract the kit and use --kit to give the directory containing jouer.py.")
    sys.path.insert(0, str(args.kit.resolve()))
    from evaluateur.atelier.taches import AgentTask
    from evaluateur.courses.mission import MissionCourses

    mission = MissionCourses() if args.mission == "courses" else AgentTask(args.mission)
    court = args.mission.startswith("court-")
    tours_max = args.tours if args.tours is not None else (12 if court else 28)
    secondes = args.secondes if args.secondes is not None else (190 if court else 300)
    if min(tours_max, secondes) < 1:
        parser.error("Turn and time limits must be positive.")
    appels_max, tokens_max = (24, 2048) if court else (38, 6144)
    debut = time.monotonic()
    deadline = debut + secondes
    if args.xhigh:
        with TemporaryDirectory() as dossier:
            resultat = agent_client.run_episode(
                args.serveur, args.modele, mission, Path(dossier) / "episode.jsonl",
                max_turns=tours_max, max_tool_calls=appels_max, max_completion_tokens=tokens_max,
                total_completion_budget=4096 if court else 12288, deadline=deadline)
        statut, texte = resultat["status"], resultat["final_text"]
        tours, appels = resultat["attempted_turns"], resultat["tool_calls"]
        if resultat.get("error"):
            print(resultat["error"], file=sys.stderr)
    else:
        statut, texte, tours, appels = conversation(args, mission, tours_max, appels_max, tokens_max, deadline)
    strict = mission.grade(texte)
    rapport = None
    try:
        source, mode = extraire(texte)
        extrait = mission.grade(source)
        rapport = json.loads(source)
    except Rejet as exc:
        mode = str(exc)
        extrait = mission.grade("")
    fini = statut in ("completed", "wrong_final")
    reussi = fini and extrait["passed"]
    sortie = {"mission": args.mission, "modele": args.modele, "protocole": "qwen4-xhigh" if args.xhigh else "chat",
              "statut": "completed" if fini else statut, "duree_s": round(time.monotonic() - debut, 6),
              "tours": tours, "appels_outils": appels, "state_ok": strict["state_ok"],
              "strict_ok": fini and strict["passed"], "extrait_ok": reussi, "extraction": mode, "rapport": rapport}
    print(json.dumps(sortie, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if reussi else (1 if fini else 2)


if __name__ == "__main__":
    sys.exit(main())
