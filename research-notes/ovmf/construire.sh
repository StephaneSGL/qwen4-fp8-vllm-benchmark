#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo 'Usage : bash construire.sh /chemin/vers/edk2 /chemin/vers/Diagnostic.efi' >&2
    exit 2
fi
edk=$(realpath "$1")
source_efi=$(dirname "$(realpath "$0")")/diagnostic.c
sortie=$(realpath -m "$2")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export SOURCE_DATE_EPOCH=0 LC_ALL=C
# Les chemins relatifs du lien ELF maintiennent également le nom du module stable.
cd "$tmp"
gcc -m64 '-DEFIAPI=__attribute__((ms_abi))' -maccumulate-outgoing-args \
    -mno-red-zone -mcmodel=small -fpie -fshort-wchar -ffreestanding -fno-builtin \
    -fno-stack-protector -fno-asynchronous-unwind-tables -ffunction-sections \
    -fdata-sections -Wall -Wextra -Werror -Os -std=c11 \
    -I"$edk/MdePkg/Include" -I"$edk/MdePkg/Include/X64" -c "$source_efi" -o diagnostic.o
ld -nostdlib -n -q --gc-sections -z common-page-size=0x40 -melf_x86_64 \
    --oformat=elf64-x86-64 -pie --build-id=none --defsym=PECOFF_HEADER_SIZE=0x228 \
    -T "$edk/BaseTools/Scripts/GccBase.lds" -e UefiMain diagnostic.o -o diagnostic.dll
"$edk/BaseTools/Source/C/bin/GenFw" -e UEFI_APPLICATION -o diagnostic.efi diagnostic.dll
install -m 0644 diagnostic.efi "$sortie"
sha256sum "$sortie"
