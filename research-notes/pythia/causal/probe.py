"""Tester le pouvoir prédictif de deux classements interventionnels sur six sites."""
import contextlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent/"prototype"
sys.path.insert(0,str(PROTO))
from pilot import Pilot, data_for, digest, write_json


def run_pass(p, prompts, capture=False, patch=None):
    saved = {}
    predictions = []
    modules = {"residual":p.blocks,"mlp_out":p.mods}
    for start in range(0,len(prompts),32):
        batch = p.tok(prompts[start:start+32],return_tensors="pt",padding=True,add_special_tokens=False)
        last = batch.attention_mask.sum(1)-1
        rows = torch.arange(len(last))
        with contextlib.ExitStack() as stack:
            if capture:
                for kind,blocks in modules.items():
                    for i,module in enumerate(blocks):
                        def keep(mod,args,output,key=(kind,i)):
                            original = output[0] if isinstance(output,tuple) else output
                            saved.setdefault(key,[]).append(original[rows,last].clone())
                        stack.enter_context(module.register_forward_hook(keep))
            if patch is not None:
                kind,layer,donor = patch
                def restore(mod,args,output):
                    original = output[0] if isinstance(output,tuple) else output
                    x = original.clone()
                    x[rows,last] = donor[start:start+len(rows)]
                    return (x,*output[1:]) if isinstance(output,tuple) else x
                stack.enter_context(modules[kind][layer].register_forward_hook(restore))
            hidden = p.model.gpt_neox(**batch,use_cache=False).last_hidden_state
            predictions.append(p.model.embed_out(hidden[rows,last]))
    return torch.cat(predictions),{key:torch.cat(values) for key,values in saved.items()}


def ranks(scores):
    return [1+sum(y>x for y in scores)+(sum(y==x for y in scores)-1)/2 for x in scores]


def correlation(a,b):
    x,y = (torch.tensor(ranks(v),dtype=torch.float64) for v in [a,b])
    return torch.corrcoef(torch.stack((x,y)))[0,1].item()


def reference(path):
    grid = json.loads(path.read_text())
    results = sorted((a for a in grid if a["cfg"]["method"]=="global" and a["cfg"]["alpha"]==1),
                     key=lambda a:a["cfg"]["layer"])
    assert [a["cfg"]["layer"] for a in results]==list(range(6))
    return {k:[a["stats"]["utility_dev_rule"] if k=="utility" else a["stats"]["display"]["case_and_word_exact"]
               for a in results] for k in ["utility","display_exact"]}


@torch.inference_mode()
def main():
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = Pilot(PROTO/"base")
    low,_ = data_for("fit",p.tok)
    high,_ = data_for("fit",p.tok,"title")
    ids = torch.tensor([[r["lower"],r["title"]] for r in low])
    own = torch.arange(len(low))
    words = list(dict.fromkeys(r["word"] for r in low))
    next_word = dict(zip(words,words[1:]+words[:1]))
    index = {(r["word"],r["scope"],r["frame"]):i for i,r in enumerate(low)}
    other = [index[next_word[r["word"]],r["scope"],r["frame"]] for r in low]

    def margin(logits):
        return logits[own,ids[:,1]]-logits[own,ids[:,0]]

    prompts = [r["prompt"] for r in low]
    low_logits,corrupt = run_pass(p,prompts,capture=True)
    high_logits,clean = run_pass(p,[r["prompt"] for r in high],capture=True)
    base_margin = margin(low_logits)
    gap = margin(high_logits) - base_margin
    assert gap.mean()>0 and len(low)==96
    table, probe_scores = {},{}
    for kind in ["residual","mlp_out"]:
        nodes,bymodel = [],[]
        for i in range(len(p.blocks)):
            row = {"layer":i}
            for condition,donor in [("clean",clean[kind,i]),("other",clean[kind,i][other]),
                                    ("identity",corrupt[kind,i])]:
                patched,_ = run_pass(p,prompts,patch=(kind,i,donor))
                if condition=="identity":
                    assert torch.equal(patched,low_logits)
                if kind=="residual" and i==len(p.blocks)-1 and condition=="clean":
                    assert torch.equal(patched,high_logits)
                gain = (margin(patched)-base_margin)
                row[condition] = {"recovery":(gain.mean()/gap.mean()).item(),
                                  "title_word_top1":int((patched.argmax(1)==ids[:,1]).sum())}
                if condition=="clean":
                    bymodel.append([gain[[j for j,r in enumerate(low) if r["word"]==w]].mean().item() for w in words])
            nodes.append(row)
        # For a resample, the denominator is shared by every site. Verify all resampled denominators positive.
        diff = torch.tensor(bymodel)
        g = torch.Generator().manual_seed(9427)
        ix = torch.randint(len(words),(10000,len(words)),generator=g)
        g_word = torch.tensor([gap[[j for j,r in enumerate(low) if r["word"]==w]].mean().item() for w in words])
        assert g_word[ix].mean(1).min()>0
        winners = diff[:,ix].mean(2).argmax(0)
        table[kind] = {"layers":nodes,"bootstrap_winner_shares":[(winners==i).float().mean().item() for i in range(len(nodes))]}
        probe_scores[kind] = [r["clean"]["recovery"] for r in nodes]
    weight = PROTO/"results"/"validation.json"
    hook = PROTO/"followup_results"/"validation.json"
    comparisons = {}
    for label,path in [("weight_all_positions",weight),("activation_last_position",hook)]:
        metrics = reference(path)
        comparisons[label] = {}
        for metric,scores in metrics.items():
            method_stats={}
            for kind,pred in probe_scores.items():
                winner = max(range(len(pred)),key=pred.__getitem__)
                method_stats[kind]={"chosen":winner,"score":scores[winner],"rank_of_chosen":ranks(scores)[winner],
                                    "spearman":correlation(pred,scores)}
            comparisons[label][metric]={"scores_layer_order":scores,"best_layers":[i for i,x in enumerate(scores) if x==max(scores)],
                                         "simple_middle":scores[3],"simple_last":scores[5],"predictions":method_stats}
    summary = {"n_paired":len(low),"n_words":len(words),"mean_lower_margin":base_margin.mean().item(),
               "mean_title_margin":margin(high_logits).mean().item(),"mean_margin_gap":gap.mean().item(),
               "original_lower_title_word_top1":int((low_logits.argmax(1)==ids[:,1]).sum()),
               "original_title_title_word_top1":int((high_logits.argmax(1)==ids[:,1]).sum()),
               "probes":table,"comparisons":comparisons,"elapsed_seconds":time.monotonic()-start,
               "sha256":{str(f.relative_to(HERE.parent)):digest(f) for f in
                         [HERE/"design.json",HERE/"probe.py",weight,hook,PROTO/"base"/"model.safetensors"]}}
    write_json(HERE/"results.json",summary)
    print(json.dumps(summary["comparisons"],indent=2))

if __name__=="__main__":
    main()
