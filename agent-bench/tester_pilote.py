"""Check the driver on a loopback server that replays the kit trajectories."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

import agent_client


class Serveur(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        requete = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = requete["messages"]
        ids = agent_client.XHIGH + [130 + len(messages)] + agent_client.GENERATE_THINK
        if self.path == "/tokenize":
            self.envoyer({"tokens": ids, "count": len(ids), "max_model_len": 16384})
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        outils = [m for m in messages if m["role"] == "tool"]
        ref = self.server.reference
        for i, resultat in enumerate(outils):
            if resultat["tool_call_id"] != str(i) or json.loads(resultat["content"]) != ref["actions"][i]["retour"]:
                self.send_error(400, "Incorrect tool response")
                return
        delta = {}
        if self.server.cas == "sans_actions":
            delta["content"] = ref["final"]
        elif len(outils) == len(ref["actions"]):
            if self.server.cas == "ambigu":
                delta["content"] = ref["final"] + "\n" + ref["final"]
            elif self.server.cas == "strict":
                delta["content"] = ref["final"]
            else:
                delta["content"] = "Compte rendu\n```json\n" + ref["final"] + "\n```"
        else:
            actions = []
            for i in range(len(outils), min(len(outils) + 2, len(ref["actions"]))):
                req = ref["actions"][i]["requete"]
                actions.append({"id": str(i), "type": "function",
                                "function": {"name": req["outil"], "arguments": json.dumps(req["arguments"])}})
            delta["tool_calls"] = actions
        raison = "tool_calls" if "tool_calls" in delta else "stop"
        if not requete.get("stream"):
            self.envoyer({"choices": [{"message": {"role": "assistant", **delta}, "finish_reason": raison}]})
            return
        for i, action in enumerate(delta.get("tool_calls", [])):
            action["index"] = i
        events = [{"prompt_token_ids": ids, "choices": []},
                  {"choices": [{"index": 0, "delta": delta, "token_ids": [456], "finish_reason": raison}]},
                  {"choices": [], "usage": {"prompt_tokens": len(ids), "completion_tokens": 1,
                                            "completion_tokens_details": {"reasoning_tokens": 0}}}]
        elements = ["data: " + json.dumps({"id": "essai", "model": requete["model"], **e}) for e in events]
        self.envoyer("\n\n".join(elements + ["data: [DONE]", ""]), "text/event-stream")

    def envoyer(self, valeur, mime="application/json"):
        data = (json.dumps(valeur) if mime == "application/json" else valeur).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=Path("missions"), help="Directory containing the extracted kit")
    kit = parser.parse_args().kit.resolve()
    script = Path(__file__).with_name("pilote.py")
    with ThreadingHTTPServer(("127.0.0.1", 0), Serveur) as srv:
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            def essai(mission, cas, attendu, *params):
                srv.reference = json.loads((kit / "evaluateur/trajectoires" / (mission + ".json")).read_text(encoding="utf-8"))
                srv.cas = cas
                cmd = [sys.executable, "-B", str(script), mission, "--kit", str(kit), "--modele", "fixture",
                       "--serveur", f"http://127.0.0.1:{srv.server_port}/v1", *params]
                p = subprocess.run(cmd, text=True, encoding="utf-8", capture_output=True, timeout=10)
                bilan = json.loads(p.stdout)
                if (p.returncode, bilan["statut"], bilan["state_ok"], bilan["strict_ok"], bilan["extrait_ok"]) != attendu:
                    raise ValueError((mission, cas, p.stderr, bilan))
                if bilan["extrait_ok"]:
                    assert bilan["appels_outils"] == len(srv.reference["actions"])
                    assert bilan["rapport"] == json.loads(srv.reference["final"])
                assert bilan["duree_s"] > 0 and bilan["tours"] >= 1
                print(mission, cas, bilan["protocole"], bilan["statut"])

            for m in ("court-ambre", "court-lilas", "long-etain", "long-opale", "courses"):
                essai(m, "bloc", (0, "completed", True, False, True))
            essai("court-ambre", "strict", (0, "completed", True, True, True))
            essai("long-opale", "bloc", (0, "completed", True, False, True), "--xhigh")
            essai("court-ambre", "sans_actions", (1, "completed", False, False, False))
            essai("court-ambre", "ambigu", (1, "completed", True, False, False))
            essai("court-ambre", "plafond", (2, "turn_budget", False, False, False), "--tours", "1")
        finally:
            srv.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
