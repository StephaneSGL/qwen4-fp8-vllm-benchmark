# Five French-language tool-use missions

An agent uses tools to calibrate an instrument, commission a conveyor or reserve a grocery order. The grader checks the state of the simulation and the submitted report. Quoting an acceptance record without performing the operations fails the mission. The kit includes English operating instructions. The original French prompts, tool contracts and reference trajectories are the ones used for evaluation. [Download the five-mission Python kit](kit-benchmarks-agents-fr.zip)

## Running an agent

From the repository root, extract the kit and check the five simulators with Python 3.9 or later.

```sh
python3 -m zipfile -e agent-bench/kit-benchmarks-agents-fr.zip missions
python3 missions/verifier.py
```

Start a local Chat Completions server with tool calling enabled. Replace `served-model-id` with the identifier exposed by your server.

```sh
python3 agent-bench/pilote.py court-ambre --model served-model-id
python3 agent-bench/pilote.py long-opale --model served-model-id
```

The driver connects to `http://127.0.0.1:8000/v1`. Use `--server` for a different loopback address. The model receives the task instruction, tool schemas and results of its own actions. Keep the evaluator directory (`evaluateur/`) out of the model's reach. Each run starts with a fresh mission. The two short workshop tasks default to 12 turns and 190 seconds. Other missions default to 28 turns and 300 seconds. Set `--turns` and `--seconds` to override the limits.

The driver's JSON includes the number of model turns and tool calls, elapsed seconds, the final state check (`state_ok`), whether the unmodified text passed (`strict_ok`), and whether the extracted JSON passed (`extrait_ok`). The `rapport` field contains the extracted object. Exit code 0 means the mission passed after extraction, 1 means the submission failed, and 2 means the episode was interrupted. The extractor accepts a raw JSON object or a single `json` code block that may be surrounded by prose.

To use the [original Qwen4 benchmark client](agent_client.py) with a vLLM instance configured for Qwen4 and its tools, add `--xhigh`. This client checks the reasoning prefix, the `/tokenize` response and the token IDs in the SSE stream. The ordinary Chat Completions mode uses JSON responses. The driver's timer includes grading and extraction. The historical measurements below stopped before extraction.

```sh
python3 agent-bench/pilote.py long-opale --model served-model-id --xhigh
python3 -B agent-bench/tester_pilote.py --kit missions
```

The second command tests the five missions, batched tool calls, both protocols, an ambiguous report, a correct report without the required actions, and termination at the turn limit. The simulated server listens on loopback only. To connect a different driver, start `python3 missions/jouer.py long-opale` and exchange one JSON object per line on standard input and output.

| Mission ID | Task | Tool calls in the reference trajectory |
|---|---|---:|
| `court-ambre` | Calibrate a gauge reader | 3 |
| `court-lilas` | Correct a revolution counter | 3 |
| `long-etain` | Qualify three conveyor stations from upstream to downstream | 9 |
| `long-opale` | Identify the encoder channel, verify the connection, then qualify three stations | 15 |
| `courses` | Plan five dinners for two on €15, handle a stockout and reserve pickup | 11 |

The kit verifier replays five reference solutions and fifteen invalid submissions. Qwen4 was measured on the four workshop tasks. The grocery mission has a grader and two acceptable baskets.

## Qwen4 on the four workshop tasks

The dataset contains 28 episodes with one active request and `xhigh` reasoning. Each n-gram profile ran each task twice. DFlash2 ran each task once. After warmup, the timer covered model requests, workshop operations and production of the final report. JSON extraction ran separately. [All 28 episodes in CSV](../results/agent-episodes.csv) · [Totals by configuration](../results/agent-summary.json)

| Cumulative time | N-gram drafting, three proposals | DFlash2 |
|---|---:|---:|
| Two short tasks | 17.18 s | 13.43 s |
| Two long tasks | 29.87 s | 22.98 s |
| All four tasks | 47.05 s | 36.41 s |

The baseline sums the mean of two runs per task. DFlash2 reduced total elapsed time across these four cases by 22.62%. Its recovery run used a second RTX PRO 6000 Blackwell Server Edition with driver 620.70.06. The baseline used driver 620.73.04. Both jobs loaded the same FP8 checkpoint and vLLM version.

In the CSV, `stock` is the original n-gram proposer. The `sans-saut` profile applies drafting abstention and the loader and lexer changes. The `combo` profile also skips GPU proposer launches when the scheduler requests zero proposals. The `period` column identifies the run period. Period 4 was measured during recovery.

All 28 episodes reached the expected workshop state. Every report included text around the requested JSON, and all failed strict parsing. Extracting the single object required by the contract produced 28 valid reports.

## Completing the report from the last tool receipt

The client can construct the final report from the public receipts returned by the last batch of tool calls. Changing an upstream setting invalidates downstream receipts. After the router is locked again, the client waits for a new connection record and fresh station acceptance records. [Receipt-based completion module](cloture_recus.py)

On replay, the rule delivered the same 28 valid reports with 210 model requests instead of 250. For DFlash2, the six omitted requests had taken 9.28 s in total in the recorded RTX runs. End-to-end GPU time with this client remains unmeasured.

In the CSV, `wall_s` and the request, tool-call and token counts come from measured episodes. The `replay_*` columns describe the modified client's replay. The `omitted_recorded_request_s` column sums the recorded durations of the omitted requests. Each `*_ok` field and `replay_report_equals_extracted` is 1 on success and 0 on failure.

From the repository root, this command recalculates the tables from the 28 published rows, checks the kit hashes and constructs the four reference workshop reports from their receipts:

```sh
python3 agent-bench/verifier.py
```

The archive containing this English guide has SHA-256 `12d38ef498de31408bc6506f0196882d0f625514d490cde4c917eddf1c654a53`. The [original French-language release](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/blob/2b2727eba044369ec19002fcde5558330fe288dc/agent-bench/kit-benchmarks-agents-fr.zip) had SHA-256 `e54dc75129dbfb811dab82ebf82af02fea4bc8fac4fe7b743fa41029b2ae6b49`. The 13 simulator, driver, grading and trajectory files have the same individual hashes in both archives.
