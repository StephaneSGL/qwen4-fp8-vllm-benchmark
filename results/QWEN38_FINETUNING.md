# Fine-tuning Qwen3.8-27B

On November 6, 2026, we gave an abliterated Qwen3.8-27B NVFP4-v2 checkpoint 24 coding problems, then gave the same problems to the same checkpoint with our V11 Python LoRA. The base solved 12. V11 solved 13.

[![On 24 coding problems the base solved 12 and V11 solved 13. Four passed only with V11 and three passed only with the base.](../assets/qwen38-finetuning.png)](../assets/qwen38-finetuning.png)

Each model got one attempt per problem, with the same prompt, temperature 0, a 16,384-token output cap and no agent. We ran each answer against hidden tests. Three base responses reached the cap, compared with one for V11.

The one extra pass hides seven changes. V11 solved four problems the base missed and missed three the base solved. These were 24 public coding problems picked for development. They may have appeared in pretraining. This small set leaves the effect on new problems open.

## What happened with the later adapter

Training continued after V11. The later adapter reached 1,464 optimizer steps across 20 runs. The training records count 1,436 distinct problem IDs and 5,829 supervised actions. The records identify 425 locally written problems, 30 supplied by the user and 981 from historical public sources. The 13/24 result above belongs to V11.

**SWE-bench Pro.** We tried one Ansible issue with the later adapter and the official Qwen3.8-27B model. Both used the same agent and time limit, and both patches passed all 30 unchanged tests for the issue. Our agent environment differed from the official protocol in two ways. It blocked IP connections, including loopback, and stopped background processes after each command. The adapted model took 19.5 minutes and the official model took 16.5 minutes, excluding startup. A guard stopped the adapted run, so the grader used the patch the agent had already written. The official model submitted its patch. The adapted model also used abliterated NVFP4 weights and the official model used BF16. Those differences leave the contribution of fine-tuning unresolved.

**Humanity's Last Exam.** We selected 24 text-only multiple-choice questions for the later adapter. It started six before time ran out. Two answers were correct, two were wrong, one had no final answer and one was interrupted. Eighteen questions went untouched. The full benchmark score is unknown.

The December Qwen4 runs in this repository measure inference speed on a different model. The November figures here come from the archived Qwen3.8 evaluations. The historical prompts, raw outputs and adapter weights are not included, so these aggregates alone do not allow independent reproduction of the Qwen3.8 comparison. [Aggregate counts](./qwen38-finetuning.json) · [Qwen4 inference results](./README.md)

To redraw the figure from a checkout with Python and Matplotlib installed, run the following command from the repository root.

```bash
python3 assets/create_qwen38_chart.py
```
