# Choosing ordinary decoding, MTP or DFlash2

The December 5 benchmark recorded each task's elapsed time and grade. With a BF16 cache, DFlash2 finished faster than the baseline on **all eleven validation tasks** under both instructions. The two modes passed the same individual tasks. Even a selector that knew both completion times in advance and could switch engines instantly would have saved **0 seconds** over fixed DFlash2.

| Instruction, all 11 tasks including failures | Tasks passed per mode | BF16 baseline, s per success | DFlash2, s per success |
|---|---:|---:|---:|
| Original instruction | 3 | 6.145 | 3.479 |
| Format instruction | 5 | 1.098 | 0.731 |
| Original, then format instruction on failure | 5 | 4.269 | 2.399 |

The last row combines two separately recorded series. It counts 19 attempts per mode, totaling 21.346 s and 11.994 s, respectively. The available MTP experiment used an NVFP4 cache. MTP with a BF16 cache and the timings of a live GPU selector remain unmeasured. [Twelve comparisons by data split and instruction](relecture.json)

## Running a selector comparison

The corpus contains 24 calibration requests and 36 test requests, split evenly between code and data processing. The selector estimates runtime and probability of success for requests that have arrived, then charges queued requests for engine shutdown and startup time. At a known load, it keeps the resident engine if switching promises less than a 5% gain. Comparing all three fixed engines against the selector on the same hardware captures this switching cost. [Corpus and grading](CORPUS.md) · [Selector](selector.py) · [Campaign driver](campaign.py)

CPU checks used simulated transport with the benchmark SSE parser, graders and engine-switch logs. The simulation executed 720 tasks to check orchestration. The Python selection step alone took a median 16.96 µs for one request and 105.36 µs for a queue of twelve. [Recorded CPU check](cpu-observe.json)

Both commands run from the repository root on CPU.

```bash
python3 -B research-notes/selecteur/retrospective.py .
python3 -B -m unittest discover -s research-notes/selecteur -p 'test_*.py'
```

The `cpu_check.py` integration check and the campaign driver verify the original benchmark manifest. Their upstream repository parameter must point to revision `603bf0c9bea6177678c7c403743b8c61df900d01`. [Original benchmark](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/tree/603bf0c9bea6177678c7c403743b8c61df900d01)
