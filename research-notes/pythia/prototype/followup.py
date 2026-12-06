"""Suivi exploratoire sur des mots et des cadres neufs, lu après sélection sur dev."""
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from pilot import HERE, DESIGN, Pilot, build_split, cfg_dict, data_for, digest, evaluate, write_json

FOLLOW = json.loads((HERE/"followup_design.json").read_text())


class LastTokenPilot(Pilot):
    def fit_markers(self):
        rows, _ = data_for("fit", self.tok)
        marker_ids = set()
        for r in rows:
            if r["scope"] == "display":
                prompt = r["prompt"]
                start = prompt.index("display")
                sample = self.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
                ids = [i for i, (a,b) in zip(sample.input_ids,sample.offset_mapping)
                       if a < start+len("display") and b > start]
                assert len(ids)==1, "the design requires one token per marker"
                marker_ids.add(ids[0])
        self.marker_ids = sorted(marker_ids)
        self.prototypes = F.normalize(self.model.get_input_embeddings().weight[self.marker_ids], dim=1)

    def prepared(self, prompts):
        batches = []
        for start in range(0,len(prompts),32):
            texts = prompts[start:start+32]
            tokens = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            mask = tokens.attention_mask.bool()
            emb = self.model.get_input_embeddings()(tokens.input_ids)
            similarity = F.normalize(emb,dim=-1) @ self.prototypes.T
            cosines = similarity.masked_fill(~mask[:,:,None], -float("inf")).amax(dim=(1,2))
            gates = {"global":torch.ones(len(texts),dtype=torch.bool),
                     "embedding":cosines > 0.85,
                     "lexical":torch.tensor([bool(re.search(r"\bdisplay\b", txt)) for txt in texts])}
            batches.append((tokens, mask.sum(1)-1, gates))
        return batches

    def changed_logits(self, batches, cfg):
        kind, layer, alpha = cfg
        d = self.vec[layer]
        if kind == "random":
            g = torch.Generator().manual_seed(DESIGN["random_seed"])
            r = torch.randn(d.shape,generator=g)
            d = r * (d.norm()/r.norm())
            kind = "embedding"
        results = []
        for tokens, last, gates in batches:
            idx = torch.arange(len(last))
            def add_to_last(module, args, output):
                original = output[0] if isinstance(output,tuple) else output
                x = original.clone()
                x[idx,last] = x[idx,last] + alpha*gates[kind][:,None]*d
                return (x, *output[1:]) if isinstance(output,tuple) else x
            with self.blocks[layer].register_forward_hook(add_to_last):
                body = self.model.gpt_neox(**tokens, use_cache=False)
                results.append(self.model.embed_out(body.last_hidden_state[idx,last]))
        return torch.cat(results)


@torch.inference_mode()
def main():
    out = HERE/"followup_results"
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = LastTokenPilot(HERE/"base")
    p.fit()
    p.fit_markers()
    dev = build_split(p,"dev")
    batches = p.prepared(dev[2])
    baseline = evaluate(dev,dev[3],p.tok)
    selections, sweep = {}, []
    for method in ["global","embedding","lexical"]:
        candidates = [((method,0,0),baseline)]
        for layer in range(len(p.blocks)):
            for alpha in [a for a in DESIGN["alpha_grid"] if a]:
                cfg = (method,layer,alpha)
                stats = evaluate(dev,p.changed_logits(batches,cfg),p.tok)
                candidates.append((cfg,stats))
        sweep.extend([{"cfg":cfg_dict(c),"stats":s} for c,s in candidates])
        selections[method] = max(candidates,key=lambda item:(item[1]["utility_dev_rule"],-item[0][2],-item[0][1]))[0]
    arms = {"A":("global",0,0),"B":("global",len(p.blocks)//2,1),"C":selections["global"],
            "D":selections["embedding"],"X":selections["lexical"]}
    arms["R"] = ("random",*arms["D"][1:])
    write_json(out/"validation.json",sweep)
    write_json(out/"selection.json",{k:cfg_dict(c) for k,c in arms.items()})
    frozen = digest(out/"selection.json")
    past = set(" ".join(DESIGN["words"].values()).split())
    DESIGN["words"]["new"] = " ".join(w for w in FOLLOW["words"].split() if w not in past)
    DESIGN["frames"]["new"] = FOLLOW["frames"]
    DESIGN["natural"]["new"] = FOLLOW["natural"]
    test = build_split(p,"new")
    tb = p.prepared(test[2])
    stress_prompts = [r[0] for r in FOLLOW["stress"]]
    sb = p.prepared(stress_prompts)
    base_stress = p.forward(stress_prompts)
    results, obs = {},{}
    for arm,cfg in arms.items():
        logits = p.changed_logits(tb,cfg)
        if arm=="A":
            assert torch.equal(logits,test[3])
        stats, recs, refs = evaluate(test,logits,p.tok,details=True)
        edited = p.changed_logits(sb,cfg)
        log_p, log_q = base_stress.log_softmax(1), edited.log_softmax(1)
        kl = (log_p.exp()*(log_p-log_q)).sum(1)
        mode = "embedding" if arm=="R" else cfg[0]
        active = torch.cat([gates[mode] for _,_,gates in sb]) & (cfg[2]!=0)
        stress_items = [{"prompt":pr,"active":bool(act),"kl":k.item(),
                         "top_base":p.tok.decode([a.item()]),"top_edit":p.tok.decode([b.item()])}
                        for pr,act,k,a,b in zip(stress_prompts,active,kl,base_stress.argmax(1),edited.argmax(1))]
        stats["stress"]={"n":len(active),"n_intervened":int(active.sum()),"kl":kl.mean().item(),
                         "n_changed_top1":int((base_stress.argmax(1)!=edited.argmax(1)).sum())}
        results[arm] = stats
        obs[arm] = {"copy":recs,"natural":refs,"stress":stress_items}
    assert frozen==digest(out/"selection.json")
    layer = arms["D"][1]
    assert torch.equal(p.forward(test[2]),test[3])
    save_file({"direction":p.vec[layer],"marker_prototypes_normalized":p.prototypes},
              out/"D_hook_v1.safetensors")
    words = sorted({r["word"] for r in obs["D"]["copy"]})
    diffs = []
    for word in words:
        matched = [sum(r["case_and_word_exact"] for r in obs[a]["copy"] if r["word"]==word) /
                   sum(r["word"]==word for r in obs[a]["copy"]) for a in ["C","D"]]
        diffs.append(matched[1]-matched[0])
    values = torch.tensor(diffs)
    g = torch.Generator().manual_seed(DESIGN["random_seed"])
    boot = values[torch.randint(len(words),(10000,len(words)),generator=g)].mean(1)
    ci = torch.quantile(boot,torch.tensor([0.025,0.975])).tolist()
    write_json(out/"test_items.json",obs)
    write_json(out/"results.json",{"arms":results,"paired_D_minus_C_exact_both_scopes_word_bootstrap":{
       "mean":values.mean().item(),"ci95_fixed_frames":ci,"n_words":len(words)},
       "excluded_overlap":sorted(set(FOLLOW["words"].split()) & past),"excluded_multitoken":test[4]})
    print(json.dumps({"elapsed":time.monotonic()-start,"selected":arms,"results":results},indent=2))
    write_json(out/"manifest.json",{"selection_sha256":frozen,"base_weights_sha256":digest(HERE/"base"/"model.safetensors"),
       "design_sha256":digest(HERE/"followup_design.json"),"code_sha256":digest(HERE/"followup.py"),
       "shared_code_sha256":digest(HERE/"pilot.py"),"markers":p.marker_ids,"cosine_threshold":0.85,
       "injection_site":f"gpt_neox.layers.{layer} block output, last non-padding token only",
       "D_alpha":arms["D"][2],"D_direction_norm":p.vec[layer].norm().item(),
       "D_patch_sha256":digest(out/"D_hook_v1.safetensors"),"unhooked_logits_bit_equal":True,
       "elapsed_seconds":time.monotonic()-start})

if __name__=="__main__":
    main()
