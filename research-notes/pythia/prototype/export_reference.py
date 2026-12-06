"""Archive et vérifie le biais non nul de la référence B sur le test du premier essai."""
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from pilot import HERE, Pilot, build_split, digest, write_json


@torch.inference_mode()
def export():
    torch.set_num_threads(2)
    root = HERE/"results"
    p = Pilot(HERE/"base")
    p.fit()
    cfg = json.loads((root/"selection.json").read_text())["B"]
    layer = cfg["layer"]
    dw, db = p.patch(("global", layer, cfg["alpha"]))
    assert not dw.any() and db.norm() > 0
    name = f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.bias"
    save_file({name: db}, root/"B_delta_v1.safetensors")
    test = build_split(p, "test")
    with p.applied(layer, dw, db):
        logits = p.forward(test[2])
    loaded = load_file(root/"B_delta_v1.safetensors")[name]
    with p.applied(layer, dw, loaded):
        assert torch.equal(logits, p.forward(test[2]))
    ref = json.loads((root/"test_items.json").read_text())["B"]
    assert logits.argmax(1).tolist() == [r["top_id"] for r in ref["copy"] + ref["natural"]]
    assert torch.equal(test[3], p.forward(test[2]))
    print(json.dumps({"name":name, "norm":db.norm().item(), "sha256":digest(root/"B_delta_v1.safetensors")}))
    write_json(root/"B_manifest.json", {"tensor":name,"rule":"b_new = b_base + alpha * direction",
        "alpha":cfg["alpha"],"shape":list(db.shape),"delta_l2":db.norm().item(),
        "bias_relative_l2":(db.norm()/p.base_biases[layer].norm()).item(),
        "delta_sha256":digest(root/"B_delta_v1.safetensors"),"verified_logits_reload":True,
        "verified_original_test_top1":True,"verified_logits_rollback":True})

if __name__ == "__main__":
    export()
