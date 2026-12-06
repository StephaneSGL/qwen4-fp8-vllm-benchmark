# Changing a word's case while preserving its identity

Pythia-14M had to copy a word with an initial capital in display mode and in lowercase in storage mode. The construction, validation and test splits used separate words and sentence frames. The December 4–5, 2026 experiments used the public Pythia weights on CPU in float32 with two threads. The evaluation scored the first token. [Experiment designs in English](DESIGNS.md) · [Original protocol and word sets](prototype/design.json) · [Model revision](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac)

| Intervention | Results on held-out data |
|---|---|
| Shift an MLP bias at every position | Exact display copies rose from 0 to 74/100. Exact storage copies fell from 96 to 8/100. The correct first choice on 18 ordinary continuations fell from 6 to 1. The combined validation objective selected zero intervention strength. |
| Trigger the intervention on the final token based on the prefix | On a fresh test, 60/88 display copies and 86/88 storage copies were correct. A lexical trigger produced exactly the same logits on all 200 prefixes. The first choice changed on 6 of the 8 trap sentences. |
| Combine a bias edit with an edit to two output-head rows | The second rule required a marker. It succeeded 62/64 times on its own, 24/64 with the first edit and 31/64 after refitting. Restoring the original weights reproduced the logits for all 50,304 tokens across 314 prefixes exactly. |
| Select a block by causal activation patching | Patching the residual stream selected block 5, and patching MLP outputs selected block 0. At fixed intervention strength their bias edits ranked second and sixth of six on validation. Block 4 had the best utility among nonzero edits. |

The evaluations scored exact token copying, forced choice between the two case variants, and preservation of ordinary continuations. An activation donor carrying a different word could recover 78.7% of the capitalization margin while ranking the required word first on 0 of 96 cases. [Global edit](prototype/results/results.json) · [Conditional trigger](prototype/followup_results/results.json) · [Composition and rollback](composition/results/results.json) · [Layer-by-layer patching](causal/results.json)

## Qwen3.8 checkpoint inventory

The public Qwen3.8-27B checkpoint has 48 linear-attention blocks and 16 full-attention blocks. Its index lists 1,199 tensors and 27,781,427,952 BF16 parameters. The 18 shards are identical across the two revisions inspected. The model card, chat template and tokenizer configuration differ. The Qwen3.8 inventory covers the architecture and available weights. Pythia supplied the behavioral measurements above. [Inventory and hashes of the 18 shards](inventaire-qwen38.json)

## Reproducing the four experiments

The pilot used Python 3.12.3, PyTorch 2.11.0+cu130 on CPU and Transformers 5.7.0. From this directory, with PyTorch, Transformers, NumPy, safetensors and the Hugging Face CLI installed, run:

```bash
hf download EleutherAI/pythia-14m --revision cf967c0a9a04383db6f7b1108d86b2962634b4ac --local-dir weights config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json
python3 -B reproduire.py weights
```

The driver verifies all five input files before computing. It writes intermediate outputs to a temporary directory, checks 12 output and delta hashes, and compares every causal measurement other than timing. [Expected hashes](empreintes.json)
