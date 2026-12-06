# Research notes, December 4–6, 2026

| Date | Question | Findings and evidence |
|---|---|---|
| December 4–5 | Can a small model learn a writing rule while retaining a related rule? | Two edits that worked individually interfered during generation. [Four Pythia-14M experiments and the Qwen3.8-27B checkpoint inventory](pythia/README.md) |
| December 5 | Does choosing a decoding mode per request reduce the time required for a correct answer? | DFlash2 finished first on all 11 BF16 validation tasks. [Per-task comparison, selector and 60 calibration and test requests](selecteur/README.md) |
| December 6 | Can the last token and recently active experts predict which experts the first layer will use? | On the same 14,774 starting positions, next-token recall was 22.28% for frequent experts and 45.63% for the predictor. At 16 tokens ahead, recall was 22.33% and 22.41%, respectively. [Routing measurements and cache simulation](../studies/routage.md) |
| December 6 | How should DFlash2 choose seven draft tokens? | The most probable complete path can have a shorter expected accepted prefix. [Comparison on 768 lattices and exhaustive small-case checks](chemins/README.md) |
| December 6 | What can a UEFI diagnostic read when the firmware allows it to start? | The reference distinguishes values read by the application from a firmware refusal to load it. [C source, observations and two reproducible Q35 trials](ovmf/README.md) |
