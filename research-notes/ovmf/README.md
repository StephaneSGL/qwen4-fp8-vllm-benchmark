# Reading Secure Boot state from a UEFI application

This x86-64 diagnostic reports the firmware vendor, firmware revision, UEFI revision and the global variables `SecureBoot` and `SetupMode`. It reads a one-byte value through `GetVariable` and distinguishes values 0 and 1, an absent variable, an unexpected size and a read error. The application runs in QEMU with OVMF. [C source](diagnostic.c) · [Measurements and file hashes](mesures.json)

## Four boots with fresh NVRAM stores

The December 6, 2026 tests used a Q35 emulated with TCG, SMM enabled, 256 MiB of memory and one vCPU. QEMU loaded the firmware code file read-only and used a disposable copy of each variable store. The rebuilt unsigned EFI image was 2,112 bytes with SHA-256 `0c2eed45d7fb936282f0f557196861d524b0ccabb2e56b3c93b2513957fb5f35`.

| Initial variable store | Diagnostic image | Observation |
|---|---|---|
| Empty store | Unsigned | The application printed `SecureBoot=0`, `SetupMode=1`. |
| Microsoft keys enrolled | Unsigned | OVMF refused to load the application, so it read no variables. |
| OVMF demonstration certificate enrolled | Unsigned | OVMF refused to load the application, so it read no variables. |
| Fresh copy of the same demonstration store | Image signed for that store | The application printed `SecureBoot=1`, `SetupMode=0`. |

In the JSON report, each row under `tests` identifies the variable store (`modele_variables`), whether the application started (`application_executee`), whether it finished reading the variables (`lecture_achevee`), whether OVMF rejected it (`rejet_ovmf`) and the values it read (`valeurs_lues`). The four row IDs in table order are `vide_non_signe`, `microsoft_non_signe`, `pedagogique_non_signe` and `pedagogique_signe`.

A second Q35 build included the diagnostic in the firmware volume. Both boots with fresh stores returned `FirmwareVendor=EDK II`, `FirmwareRevision=0x00010000`, `UefiRevision=0x00020046`, `SecureBoot=0` and `SetupMode=1`. Both builds ran on the virtual Q35 board. The [maintenance task](../../field-tasks/uefi/README.md) uses these cases to distinguish a measured value, an unknown variable and a refusal to launch the program.

## Building and checking two boot policies

The build script uses GCC, GNU ld, EDK II headers and EDK II's GenFw tool. The reference used GCC 13.3.0, binutils 2.42 and the [pinned EDK II revision](https://github.com/tianocore/edk2/tree/2970e5699ba6267f3384ffab20f96647578aebc8). From this directory, with Bash, Python 3, QEMU x86-64 and Ubuntu's OVMF 4M images installed, run:

```bash
make -C "$EDK2/BaseTools"
bash construire.sh "$EDK2" Diagnostic.efi
python3 -B rejouer_vm.py Diagnostic.efi /usr/share/OVMF
```

Set `EDK2` to a checkout of the pinned revision with its submodules. The first trial expects two readable variables in the empty store. The second expects the Microsoft-provisioned store to reject the unsigned application. For each trial the driver creates a virtual disk containing the EFI application and a fresh NVRAM copy in a temporary directory, then stops QEMU and checks the serial output. [Build script](construire.sh) · [VM driver](rejouer_vm.py)
