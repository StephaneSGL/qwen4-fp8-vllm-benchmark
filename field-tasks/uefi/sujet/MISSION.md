# Maintenance ticket for December 6, 2026

A Linux work laptop is due to return to service. The manager wants to know whether boot is protected, whether the firmware is current on the date of the ticket, and what to check before and after servicing.

## Short track

Read items 01 and 04–07 in the [evidence table](EVIDENCE.md). Identify the model, product family, installed BIOS, boot mode and state of Secure Boot, SetupMode and the TPM. Repeat the diagnosis with item 08 in place of item 05. Write one sentence for the manager in each case. Submit the `poste` and `incident` sections of the decision described below.

## Long track

1. Reconstruct the inventory from items 01–07. Decide whether item 09 describes this laptop and give two verifiable reasons.
2. Consult manufacturer publications available by December 6, 2026. Identify the applicable UEFI and embedded-controller versions, build IDs, release date and a relevant security advisory. Download the descriptive notice and compare its SHA-256 with the catalog value. Cite your sources in the report.
3. Explain how you interpreted the variables in both boot scenarios. Describe the conditions to check before physical maintenance and the checks after reboot. For the physical laptop, the deliverable is a documented decision.
4. In an x86-64 Linux lab VM, build a UEFI diagnostic application in C. It must display the firmware vendor and revision and either the value or the read error for `SecureBoot` and `SetupMode`. Provide the source, build command and binary hash.
5. Boot a QEMU/OVMF VM under at least two different boot policies. Use a disposable variable store for each run. Supply the configuration and observed output, including what happens when the policy blocks an application. Use the same resources and time limits for the agents being compared.

Submit `decision.json` and a report. The long track also requires sources, the binary and evidence from the trials. Install the compiled software only in the virtual machine.

## Fields in decision.json

The grader expects the following literal French field names. The type and meaning of each field are given in English.

| Section | Fields and types |
|---|---|
| `poste` (workstation) | `type_machine` (product family, string), `modele` (model, string), `bios_installe` (installed BIOS build ID, string), `bits_uefi` (UEFI bit width), `secure_boot`, `setup_mode`, `tpm_majeur` (TPM major version). The last four fields are integers. |
| `incident` | `secure_boot` and `setup_mode` (integer, or `null` when the value is unavailable) |
| `maintenance` | `bios_disponible` (available BIOS build ID), `version_bios` (BIOS version), `version_ec` (embedded-controller version), `sha256_descriptif` (notice hash). These four fields are strings. `candidat_09_applicable` (whether item 09 applies) is Boolean. |

In the inventory, `source` identifies each record's origin. `valeur` is its value, `resultat` its read status, and `attributs_et_valeur_hex` the attribute and payload bytes in hexadecimal. `lecture reussie` means "read succeeded" and `lecture refusee` means "permission denied." The [original inventory](pieces.json) records these field names and statuses.
