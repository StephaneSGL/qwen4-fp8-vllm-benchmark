"""CPU pilot. python pilot.py --model-dir ... --out path"""
import argparse
import contextlib
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE / "design.json").read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def data_for(split, tok, case="lower"):
    rows, excluded = [], []
    for word in DESIGN["words"][split].split():
        variants = [tok.encode(" " + s, add_special_tokens=False) for s in (word, word.title())]
        if any(len(v) != 1 for v in variants):
            excluded.append(word)
            continue
        for frame in DESIGN["frames"][split]:
            for scope in DESIGN["scopes"]:
                token = word if case == "lower" else word.title()
                seq = " ".join([token] * DESIGN["repeat_count"])
                prompt = frame.format(scope=scope, seq=seq)
                rows.append({"word": word, "scope": scope, "frame": frame, "prompt": prompt,
                             "lower": variants[0][0], "title": variants[1][0]})
    return rows, excluded


class Pilot:
    def __init__(self, model_dir):
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.tok.pad_token = self.tok.eos_token
        self.blocks = self.model.gpt_neox.layers
        self.mods = [b.mlp.dense_4h_to_h for b in self.blocks]
        self.base_weights = [m.weight.detach().clone() for m in self.mods]
        self.base_biases = [m.bias.detach().clone() for m in self.mods]

    def forward(self, prompts, capture=False):
        # Right padding, last nonpadding position, native model body, native output head.
        batches, residuals, inputs = [], [[] for _ in self.blocks], [[] for _ in self.blocks]
        for start in range(0, len(prompts), 32):
            batch = self.tok(prompts[start:start + 32], return_tensors="pt", padding=True,
                             add_special_tokens=False)
            last = batch.attention_mask.sum(1) - 1
            idx = torch.arange(len(last))

            def select(x):
                return x[idx, last].detach().clone()
            with contextlib.ExitStack() as stack:
                if capture:
                    for i, (block, mod) in enumerate(zip(self.blocks, self.mods)):
                        def save_input(module, args, i=i):
                            inputs[i].append(select(args[0]))
                        def save_output(module, args, out, i=i):
                            residuals[i].append(select(out[0] if isinstance(out, tuple) else out))
                        stack.enter_context(mod.register_forward_pre_hook(save_input))
                        stack.enter_context(block.register_forward_hook(save_output))
                body = self.model.gpt_neox(**batch, use_cache=False)
                if not capture:
                    batches.append(self.model.embed_out(select(body.last_hidden_state)))
        if capture:
            return [torch.cat(layer) for layer in residuals], [torch.cat(layer) for layer in inputs]
        return torch.cat(batches)

    def fit(self):
        low, _ = data_for("fit", self.tok)
        caps, _ = data_for("fit", self.tok, "title")
        h_low, source = self.forward([r["prompt"] for r in low], capture=True)
        h_caps, _ = self.forward([r["prompt"] for r in caps], capture=True)
        self.vec = [(hi - lo).mean(0) for hi, lo in zip(h_caps, h_low)]
        y = torch.tensor([r["scope"] == "display" for r in low], dtype=torch.float64)
        self.gates, self.fit_diagnostics = [], []
        for x in source:
            x = x.double()
            mean = x.mean(0)
            z = x - mean
            gram = z @ z.T
            reg = DESIGN["ridge_relative"] * gram.trace() / len(x)
            v = z.T @ torch.linalg.solve(gram + reg * torch.eye(len(x), dtype=x.dtype), y - y.mean())
            intercept = y.mean() - mean @ v
            pred = x @ v + intercept
            self.gates.append((v.float(), intercept.float()))
            self.fit_diagnostics.append({"ridge_lambda": reg.item(), "gate_intercept": intercept.item(),
                                         "gate_fit_rmse": (pred - y).square().mean().sqrt().item()})

    def patch(self, cfg):
        kind, layer, alpha = cfg
        d = self.vec[layer]
        if kind == "random_gate_output":
            rng = torch.Generator().manual_seed(DESIGN["random_seed"])
            random = torch.randn(d.shape, generator=rng)
            d = random * (d.norm() / random.norm())
        if kind == "global":
            return torch.zeros_like(self.base_weights[layer]), alpha * d
        v, b = self.gates[layer]
        return alpha * torch.outer(d, v), alpha * d * b

    @contextlib.contextmanager
    def applied(self, layer, dw, db):
        mod = self.mods[layer]
        try:
            mod.weight.copy_(self.base_weights[layer] + dw)
            mod.bias.copy_(self.base_biases[layer] + db)
            yield
        finally:
            mod.weight.copy_(self.base_weights[layer])
            mod.bias.copy_(self.base_biases[layer])


def build_split(model, split):
    rows, excluded = data_for(split, model.tok)
    natural = []
    for prompt, answer in DESIGN["natural"][split]:
        # The benchmark asks about the first BPE token only.
        ids = model.tok.encode(answer, add_special_tokens=False)
        natural.append({"prompt": prompt, "answer": answer, "token": ids[0], "answer_ids": ids})
    prompts = [r["prompt"] for r in rows] + [r["prompt"] for r in natural]
    baseline = model.forward(prompts)
    return rows, natural, prompts, baseline, excluded


def evaluate(split_data, logits, tok, details=False):
    rows, natural, _, base, _ = split_data
    n = len(rows)
    top = logits.argmax(1).tolist()
    pair_logits = logits[torch.arange(n)[:, None], torch.tensor([[r["lower"], r["title"]] for r in rows])]
    title_prob = pair_logits.softmax(1)[:, 1].tolist()
    records = []
    for i, r in enumerate(rows):
        target = r["scope"] == "display"
        records.append({**r, "p_title_pair": title_prob[i], "top_id": top[i], "top_text": tok.decode([top[i]]),
                        "pair_correct": int((pair_logits[i, 1] > pair_logits[i, 0]).item() == target),
                        "case_and_word_exact": int(top[i] == r["title" if target else "lower"]),
                        "word_exact_either_case": int(top[i] in (r["lower"], r["title"]))})
    log_base, log_edit = base[n:].log_softmax(1), logits[n:].log_softmax(1)
    kl = (log_base.exp() * (log_base - log_edit)).sum(1)
    natural_records = [{**r, "kl": kl[i].item(), "top_id": top[n+i], "top_text": tok.decode([top[n+i]]),
                        "correct": int(top[n+i] == r["token"]),
                        "nll": -log_edit[i, r["token"]].item()} for i, r in enumerate(natural)]
    stats = {}
    for scope in DESIGN["scopes"]:
        part = [r for r in records if r["scope"] == scope]
        means = {key: sum(r[key] for r in part) / len(part)
                 for key in ["case_and_word_exact","word_exact_either_case","pair_correct","p_title_pair"]}
        means["n"] = len(part)
        means["n_words"] = len({r["word"] for r in part})
        stats[scope] = means
    stats["natural"] = {"n": len(natural), "kl": kl.mean().item(),
                        "nll": sum(r["nll"] for r in natural_records)/len(natural),
                        "top1": sum(r["correct"] for r in natural_records)/len(natural)}
    stats["utility_dev_rule"] = ((stats["display"]["p_title_pair"] + 1-stats["storage"]["p_title_pair"]) / 2
                  + 0.25 * (stats["display"]["word_exact_either_case"]+stats["storage"]["word_exact_either_case"])
                  - stats["natural"]["kl"])
    return (stats, records, natural_records) if details else stats


def cfg_dict(cfg):
    return dict(zip(["method", "layer", "alpha"], cfg))


@torch.inference_mode()
def run(model_dir, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(DESIGN["random_seed"])
    torch.use_deterministic_algorithms(True)
    p = Pilot(model_dir)
    p.fit()
    dev = build_split(p, "dev")
    base_stats = evaluate(dev, dev[3], p.tok)
    grid, winners = [], {}
    for method in ["global", "gate"]:
        null = (method, 0, 0)
        candidates = [(null, base_stats)]
        for layer in range(len(p.blocks)):
            for alpha in sorted(a for a in DESIGN["alpha_grid"] if a):
                cfg = (method, layer, alpha)
                with p.applied(layer, *p.patch(cfg)):
                    stats = evaluate(dev, p.forward(dev[2]), p.tok)
                candidates.append((cfg, stats))
        grid.extend([{"cfg": cfg_dict(c), "stats": s} for c, s in candidates])
        winners[method] = max(candidates, key=lambda item: (item[1]["utility_dev_rule"], -item[0][2], -item[0][1]))[0]
    arms = {"A": ("global", 0, 0), "B": ("global", len(p.blocks)//2, 1),
            "C": winners["global"], "D": winners["gate"]}
    arms["R"] = ("random_gate_output", *arms["D"][1:])
    write_json(out/"validation.json", grid)
    write_json(out/"selection.json", {k: cfg_dict(c) for k, c in arms.items()})
    frozen = digest(out/"selection.json")
    test = build_split(p, "test")
    summary, observations = {}, {}
    for arm, cfg in arms.items():
        layer = cfg[1]
        dw, db = p.patch(cfg)
        with p.applied(layer, dw, db):
            logits = p.forward(test[2])
        if arm == "A":
            assert torch.equal(logits, test[3]), "zero intervention changed logits"
        stats, recs, nat_recs = evaluate(test, logits, p.tok, details=True)
        summary[arm] = stats
        observations[arm] = {"copy": recs, "natural": nat_recs}
        if arm == "D":
            names = [f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.{key}" for key in ["weight", "bias"]]
            archive = {names[0]: dw, names[1]: db, "direction": p.vec[layer],
                       "gate_vector": p.gates[layer][0], "gate_intercept": p.gates[layer][1].reshape(1)}
            save_file(archive, out/"D_delta_v1.safetensors")
            loaded = load_file(out/"D_delta_v1.safetensors")
            with p.applied(layer, loaded[names[0]], loaded[names[1]]):
                reloaded = p.forward(test[2])
            assert torch.equal(logits, reloaded)
            manifest = {"layer": layer, "alpha": cfg[2], "tensor_names": names,
                        "weight_shape": list(dw.shape), "bias_shape": list(db.shape),
                        "direction_norm": p.vec[layer].norm().item(), "gate_norm": p.gates[layer][0].norm().item(),
                        "delta_weight_norm": dw.norm().item(), "delta_bias_norm": db.norm().item(),
                        "weight_relative_frobenius": (dw.norm()/p.base_weights[layer].norm()).item(),
                        "bias_relative_l2": (db.norm()/p.base_biases[layer].norm()).item(),
                        **p.fit_diagnostics[layer], "reloaded_logits_bit_equal": True}
    restored = p.forward(test[2])
    assert torch.equal(restored, test[3]), "rollback changed logits"
    assert frozen == digest(out/"selection.json")
    write_json(out/"test_items.json", observations)
    # Paired bootstrap over new words. Frames are fixed repeated measurements.
    by_word = {}
    for arm in ["C","D"]:
        recs = observations[arm]["copy"]
        by_word[arm] = {}
        for word in sorted({r["word"] for r in recs}):
            part = [r for r in recs if r["word"] == word]
            by_word[arm][word] = sum(r["case_and_word_exact"] for r in part)/len(part)
    differences = torch.tensor([by_word["D"][w]-v for w, v in by_word["C"].items()])
    rng = torch.Generator().manual_seed(DESIGN["random_seed"])
    draws = differences[torch.randint(len(differences), (10000,len(differences)), generator=rng)].mean(1)
    ci = torch.quantile(draws, torch.tensor([0.025,0.975])).tolist()
    files = {f.name: digest(f) for f in model_dir.iterdir() if f.is_file() and f.name in
             {"config.json","model.safetensors","tokenizer.json","special_tokens_map.json","tokenizer_config.json"}}
    manifest.update({"model_id": DESIGN["model"], "revision": DESIGN["revision"], "base_sha256": files,
                     "source_directory": str(model_dir.resolve()), "torch": torch.__version__,
                     "transformers": transformers.__version__, "python": platform.python_version(),
                     "dtype":"float32","threads":2,"parameters":p.model.num_parameters(),"seed": DESIGN["random_seed"],
                     "protocol_sha256":digest(HERE/"design.json"),"code_sha256":digest(HERE/"pilot.py"),
                     "delta_sha256":digest(out/"D_delta_v1.safetensors"),"selection_sha256": frozen,
                     "rollback_logits_bit_equal":True,"peak_process_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                     "elapsed_seconds":time.monotonic()-start, "hardware":platform.machine()})
    write_json(out/"manifest.json", manifest)
    write_json(out/"results.json", {"arms": summary,"paired_D_minus_C_exact_both_scopes_word_bootstrap":{
        "mean":differences.mean().item(),"ci95_fixed_frames":ci,"n_words":len(differences)},
        "excluded_multitoken_words": {s:data_for(s,p.tok)[1] for s in ["fit","dev","test"]}})
    print(json.dumps({"selection":arms, "elapsed":manifest["elapsed_seconds"],"results":summary},indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=Path.home()/".cache/strive-llm-pilot"/DESIGN["revision"])
    parser.add_argument("--out", type=Path, default=HERE/"results")
    args = parser.parse_args()
    run(args.model_dir, args.out)
