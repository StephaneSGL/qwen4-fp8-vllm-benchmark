"""Rejouer sans réglage les deux interventions non nulles archivées."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from followup import LastTokenPilot
from pilot import HERE, digest


def read(path):
    return json.loads(path.read_text())


def compare_copy(model, logits, records):
    index = torch.arange(len(records))[:,None]
    ids = torch.tensor([[r["lower"],r["title"]] for r in records])
    prob = logits[index,ids].softmax(1)[:,1]
    expected = torch.tensor([r["p_title_pair"] for r in records])
    assert torch.equal(prob,expected)
    assert logits.argmax(1).tolist() == [r["top_id"] for r in records]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    first,second = HERE/"results",HERE/"followup_results"
    fm,sm = read(first/"manifest.json"),read(second/"manifest.json")
    for name, sha in fm["base_sha256"].items():
        assert digest(HERE/"base"/name)==sha, name
    for file, sha in [(HERE/"design.json",fm["protocol_sha256"]),(HERE/"pilot.py",fm["code_sha256"]),
                      (first/"selection.json",fm["selection_sha256"]),(HERE/"followup_design.json",sm["design_sha256"]),
                      (HERE/"followup.py",sm["code_sha256"]),(second/"selection.json",sm["selection_sha256"]),
                      (second/"D_hook_v1.safetensors",sm["D_patch_sha256"]),
                      (first/"B_delta_v1.safetensors",read(first/"B_manifest.json")["delta_sha256"]),
                      (first/"D_delta_v1.safetensors",fm["delta_sha256"])]:
        assert digest(file)==sha, str(file)
    p = LastTokenPilot(HERE/"base")
    rec = read(first/"test_items.json")["B"]["copy"]
    prompts = [r["prompt"] for r in rec]
    initial = p.forward(prompts)
    cfg = read(first/"selection.json")["B"]
    layer = cfg["layer"]
    saved = load_file(first/"B_delta_v1.safetensors")
    name = read(first/"B_manifest.json")["tensor"]
    with p.applied(layer,torch.zeros_like(p.base_weights[layer]),saved[name]):
        compare_copy(p,p.forward(prompts),rec)
    assert torch.equal(initial,p.forward(prompts))
    obs = read(second/"test_items.json")
    rec = obs["D"]["copy"]
    prompts = [r["prompt"] for r in rec]
    initial = p.forward(prompts)
    cfg = read(second/"selection.json")["D"]
    layer = cfg["layer"]
    saved = load_file(second/"D_hook_v1.safetensors")
    p.vec = [None]*len(p.blocks)
    p.vec[layer] = saved["direction"]
    p.prototypes = saved["marker_prototypes_normalized"]
    all_prompts = prompts+[r["prompt"] for r in obs["D"]["natural"]+obs["D"]["stress"]]
    batches = p.prepared(all_prompts)
    full_d = p.changed_logits(batches,("embedding",layer,cfg["alpha"]))
    full_x = p.changed_logits(batches,("lexical",layer,cfg["alpha"]))
    assert torch.equal(full_d,full_x)
    compare_copy(p,full_d[:len(rec)],rec)
    assert torch.equal(initial,p.forward(prompts))
    print("SHA-256 base, protocoles et deltas vérifiés. Rejeu exact de B et D sur les cas de copie.")
    print("Retours aux logits initiaux exacts. Logits D et X identiques sur 176+16+8 préfixes du suivi.")

if __name__=="__main__":
    main()
