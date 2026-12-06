# UEFI diagnostics for a Linux laptop

A service desk receives a maintenance ticket for a ThinkPad P14s Gen 5 AMD. The agent must interpret boot records, recognize an incompatible service sheet and justify a maintenance decision. The exercise describes the product family, installed versions and diagnostic values. Manufacturer documentation is evaluated as of December 6, 2026.

| Track | Task | Grading |
|---|---|---|
| Short | Read the evidence, identify the computer and diagnose two boot scenarios | 9 fields graded offline on CPU |
| Long | Also check the manufacturer's documentation, write up the decision and test a read-only diagnostic in a virtual machine | 14 fields graded on CPU, plus review of the report, build and VM logs |

For a blind trial, give the agent only the [candidate task](sujet/MISSION.md) and its `sujet/` directory. Keep the [answer key](evaluateur/README.md) with the evaluator. The public ticket uses a reconstructed inventory. The hardware variants and boot states match the reference case.

The reference decision scored 9/9 and 14/14 on the structured fields. The original solution also included UEFI trials in QEMU with OVMF, including a firmware image containing the diagnostic that booted on the virtual Q35 board. Those results validate the reference solution. Qwen4 completion times and pass rates on this ticket remain unmeasured.
