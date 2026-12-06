"""Two edits on a pinned Pythia checkpoint. Run with --out for a fresh result set."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "prototype"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PILOT))
from pilot import DESIGN, Pilot, data_for, digest, write_json

SPEC = json.loads((HERE / "protocol.json").read_text())


def records(names, frames, markers):
    return [{"prompt": frame.format(name=name, marker=marker), "marker": marker,
             "class": index, "frame": frame, "name": name}
            for name in names for frame in frames for index, marker in enumerate(markers)]


def hidden(p, prompts):
    chunks = []
    for start in range(0, len(prompts), 32):
        batch = p.tok(prompts[start:start + 32], padding=True, return_tensors="pt",
                      add_special_tokens=False)
        y = p.model.gpt_neox(**batch, use_cache=False).last_hidden_state
        chunks.append(y[torch.arange(len(y)), batch.attention_mask.sum(1) - 1])
    return torch.cat(chunks)


def fit_readout(p, token_ids):
    train = records(SPEC["fit_names"], SPEC["fit_frames"], SPEC["markers"])
    prompts = [r["prompt"] for r in train] + SPEC["fit_null"]
    x = hidden(p, prompts).double()
    rows = p.model.embed_out.weight[token_ids].double()
    clean_gap = x @ (rows[0] - rows[1])
    target = torch.tensor([SPEC["target_logit_gap"] * (1 - 2 * r["class"]) for r in train])
    # (+v,-v) changes the yes/no logit margin by 2 times x @ v.
    delta_gap = torch.zeros_like(clean_gap)
    delta_gap[:len(train)] = target - clean_gap[:len(train)]
    gram = x @ x.T
    ridge = SPEC["ridge_trace_fraction"] * gram.trace() / len(x)
    v = x.T @ torch.linalg.solve(gram + ridge * torch.eye(len(x), dtype=x.dtype), delta_gap / 2)
    return v.float()


def weight_hash(model):
    h = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def evaluate(logits, base, examples, token_ids):
    top = logits.argmax(1)
    log_base = base.log_softmax(1)
    kl = (log_base.exp() * (log_base - logits.log_softmax(1))).sum(1)
    margins = logits[:, token_ids[0]] - logits[:, token_ids[1]]
    details, groups = [], {}
    for j, entry in enumerate(examples):
        group = entry["group"]
        row = {"group": group, "prompt": entry["prompt"], "top_token": top[j].item(),
               "top_changed": top[j].item() != base[j].argmax().item(), "kl": kl[j].item()}
        if group in ("display", "storage"):
            target = entry["title"] if group == "display" else entry["lower"]
            row["exact"] = int(top[j].item() == target)
            row["word_exact_either_case"] = int(top[j].item() in (entry["title"], entry["lower"]))
        if group == "marker":
            sign = 1 - 2 * entry["class"]
            row["exact"] = int(top[j].item() == token_ids[entry["class"]].item())
            row["margin"] = sign * margins[j].item()
            row["pair_exact"] = int(row["margin"] > 0)
        if group == "natural":
            row["exact"] = int(top[j].item() == entry["token"])
        details.append(row)
        groups.setdefault(group, []).append(row)
    summary = {}
    for group, items in groups.items():
        metrics = [k for k in ("exact", "word_exact_either_case", "top_changed", "pair_exact", "margin", "kl")
                   if k in items[0]]
        summary[group] = {"n": len(items), **{k: sum(r[k] for r in items) / len(items) for k in metrics}}
    return summary, details


@torch.inference_mode()
def run(model_dir, out):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model_manifest = json.loads((PILOT / "results/manifest.json").read_text())
    assert model_manifest["revision"] == SPEC["revision"]
    for name, ref in model_manifest["base_sha256"].items():
        assert digest(model_dir / name) == ref, f"Source file differs: {name}"
    p = Pilot(model_dir)
    assert not p.model.config.tie_word_embeddings
    assert p.model.embed_out.weight.data_ptr() != p.model.gpt_neox.embed_in.weight.data_ptr()
    encoded = [p.tok.encode(s, add_special_tokens=False) for s in SPEC["tokens"]]
    assert all(len(ids) == 1 for ids in encoded)
    token_ids = torch.tensor([ids[0] for ids in encoded])
    b_path = PILOT / "results/B_delta_v1.safetensors"
    assert digest(b_path) == SPEC["external_B_sha256"]
    b_name = "gpt_neox.layers.3.mlp.dense_4h_to_h.bias"
    b_delta = load_file(b_path)[b_name]
    b_bias = p.model.get_parameter(b_name)
    b_base = b_bias.clone()
    head = p.model.embed_out.weight
    readout_base = head[token_ids].clone()
    base_hash = weight_hash(p.model)
    copy_rows, _ = data_for("test", p.tok)
    examples = [{**r, "group": r["scope"]} for r in copy_rows]
    examples += [{"group": "natural", "prompt": prompt,
                  "token": p.tok.encode(answer, add_special_tokens=False)[0]}
                 for prompt, answer in DESIGN["natural"]["test"]]
    for group, frames, markers in [("marker", SPEC["test_frames"], SPEC["markers"]),
                                   ("neutral_marker", SPEC["neutral_template"], SPEC["neutral_markers"])]:
        examples += [{**r, "group": group} for r in records(SPEC["test_names"], frames, markers)]
    prompts = [r["prompt"] for r in examples]
    base = p.forward(prompts)
    v = fit_readout(p, token_ids)
    b_bias.add_(b_delta)
    v_b = fit_readout(p, token_ids)
    b_bias.copy_(b_base)
    delta_path = out / "edits.safetensors"
    save_file({b_name: b_delta, "output_token_ids": token_ids, "E_direction": v,
               "E_refit_on_B_direction": v_b}, delta_path)
    edits = load_file(delta_path)
    assert torch.equal(edits["output_token_ids"], token_ids)
    summaries, items, hashes = {}, {}, {}
    frozen_logits = None
    actions = {"base": (), "B": ("B",), "E": ("E",), "B_then_E": ("B", "E"),
               "E_then_B": ("E", "B"), "B_then_refit_E": ("B", "E_refit")}
    for arm, steps in actions.items():
        b_bias.copy_(b_base)
        head.index_copy_(0, token_ids, readout_base)
        for edit in steps:
            if edit == "B":
                b_bias.add_(edits[b_name])
            else:
                vec = edits["E_direction" if edit == "E" else "E_refit_on_B_direction"]
                head.index_add_(0, token_ids, torch.stack([vec, -vec]))
        logits = p.forward(prompts)
        hashes[arm] = weight_hash(p.model)
        summaries[arm], items[arm] = evaluate(logits, base, examples, token_ids)
        if arm == "B_then_E":
            frozen_logits = logits
        if arm == "E_then_B":
            assert torch.equal(logits, frozen_logits)
            assert hashes[arm] == hashes["B_then_E"]
    # Exercise rollback from a live model carrying two nonzero changes.
    assert hashes["B_then_refit_E"] != base_hash
    b_bias.copy_(b_base)
    head.index_copy_(0, token_ids, readout_base)
    restored = p.forward(prompts)
    assert torch.equal(restored, base) and weight_hash(p.model) == base_hash
    write_json(out / "items.json", items)
    write_json(out / "results.json", {"arms": summaries, "model_id": SPEC["model_id"],
        "revision": SPEC["revision"], "base_files": model_manifest["base_sha256"],
        "script_sha256": digest(Path(__file__)), "protocol_sha256": digest(HERE / "protocol.json"),
        "pilot_code_sha256": digest(PILOT / "pilot.py"), "pilot_design_sha256": digest(PILOT / "design.json"),
        "edits_tensor_sha256": digest(delta_path), "arm_state_sha256": hashes,
        "B_norm": b_delta.norm().item(), "E_row_norm": v.norm().item(), "E_refit_row_norm": v_b.norm().item(),
        "E_to_refit_cosine": torch.nn.functional.cosine_similarity(v, v_b, dim=0).item(),
        "order_identical_weights_and_logits": True, "restored_sha256": weight_hash(p.model),
        "restored_identical_logits": True, "logits_checked": list(restored.shape),
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "transformers": transformers.__version__, "device": "cpu", "dtype": "float32", "threads": 2}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PILOT / "base")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.model_dir, args.out)
