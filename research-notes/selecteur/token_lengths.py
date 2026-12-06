"""Render both attempts with the hash-checked Qwen4 chat encoder on CPU."""
import argparse
import ast
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from bench_run import body
from tasks import tasks


def token_sha(ids):
    raw = json.dumps(ids, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def inspect(folder, repo):
    import tiktoken
    small = json.loads((repo / "model_metadata.json").read_bytes())["small_files"]
    for name in ("tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json", "encoding_qwen4.py"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != small[name]["sha256"]:
            raise ValueError(f"unverified {name}")
    spec = importlib.util.spec_from_file_location("pinned_qwen4_encoding", folder / "encoding_qwen4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    ranks = {base64.b64decode(a): int(b) for a,b in
             (line.split() for line in (folder / "tiktoken.model").read_bytes().splitlines())}
    cfg = json.loads((folder / "tokenizer_config.json").read_bytes())
    specials = {v["content"]: int(k) for k,v in cfg["added_tokens_decoder"].items()}
    tree = ast.parse((folder / "tokenization_qwen4.py").read_bytes())
    pattern = next(n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "pat_str")
    bpe = tiktoken.Encoding("qwen4-local", pat_str=pattern, mergeable_ranks=ranks, special_tokens=specials)

    class Adapter:
        def tokenize_segment(self, text, allow_special=False):
            if allow_special:
                return bpe.encode(text, allowed_special="all")
            return bpe.encode(text, disallowed_special=())

    encoder = mod.Qwen4ChatEncoder(Adapter())
    result = {}
    for split in ("cal", "test"):
        for t in tasks(split):
            attempts = []
            for retry in (False, True):
                payload = body(t, retry)
                ids = encoder.render_tokens(payload["messages"], enable_thinking=False, reasoning_effort="off",
                                            add_generation_prompt=True)
                if len(ids) + t["max_tokens"] > 8192:
                    raise ValueError(t["id"] + " exceeds context with generation")
                attempts.append({"count": len(ids), "token_sha256": token_sha(ids)})
            result[t["id"]] = attempts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("upstream", type=Path)
    a = p.parse_args()
    print(json.dumps(inspect(a.folder, a.upstream), indent=2))
