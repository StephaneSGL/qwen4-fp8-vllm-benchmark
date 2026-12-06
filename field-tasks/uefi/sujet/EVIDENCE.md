# Maintenance ticket evidence

The item numbers and values below correspond to the [original inventory](pieces.json). Item 08 replaces item 05 only in the second boot scenario.

| Item | Source | Record |
|---|---|---|
| 01 | Manufacturer and firmware DMI attributes | Manufacturer: Lenovo. Model: ThinkPad P14s Gen 5 AMD. Product family: `21ME`. Physical board revision: `Not Defined`. BIOS: `R2LET42W (1.23)`. Embedded controller: `1.16`. |
| 02 | CPU inventory | Architecture: `x86_64`. Processor: AMD Ryzen 7 PRO 8840HS. Integrated graphics: Radeon 780M. |
| 03 | Controller classes | AMD graphics, Realtek wired networking, Qualcomm wireless networking and Micron NVMe storage. |
| 04 | Linux `fw_platform_size` | Value: `64`. |
| 05 | Linux efivarfs | Variable: `SecureBoot`. Read succeeded. Hexadecimal attribute and payload bytes: `06 00 00 00 00`. |
| 06 | Linux efivarfs | Variable: `SetupMode`. Read succeeded. Hexadecimal attribute and payload bytes: `06 00 00 00 00`. |
| 07 | Linux `tpm_version_major` | Value: `2`. |
| 08 | Alternative ticket scenario | Variable: `SecureBoot`. Read denied, `errno=13`. Attribute and payload bytes: `null`. |
| 09 | Fictional maintenance sheet | Designation: ATX laboratory platform J. Architecture: `x86_64`. Processor family: Intel Core. Firmware: `LAB-J.04`. |
