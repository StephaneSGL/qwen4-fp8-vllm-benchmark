# Lire l'état de Secure Boot depuis une application UEFI

Ce diagnostic x86-64 affiche le fournisseur et la révision du firmware, la révision UEFI et deux variables globales, `SecureBoot` et `SetupMode`. Il lit une valeur d'un octet via `GetVariable`. Il distingue les valeurs 0 et 1, une variable absente, une taille incorrecte et une erreur de lecture. L'application s'exécute dans QEMU avec OVMF. [Source C](diagnostic.c) · [Mesures et empreintes](mesures.json)

## Quatre démarrages avec une NVRAM neuve

Le 6 décembre 2026, sur une Q35 émulée en TCG avec SMM, 256 Mio et un vCPU, le fichier de code du firmware est monté en lecture seule. QEMU utilise une copie jetable de chaque magasin de variables. L'image EFI non signée reconstruite fait 2 112 octets, avec une empreinte SHA-256 `0c2eed45d7fb936282f0f557196861d524b0ccabb2e56b3c93b2513957fb5f35`.

| Magasin initial | Diagnostic présenté | Résultat observé |
|---|---|---|
| Magasin vide | Non signé | L'application affiche `SecureBoot=0`, `SetupMode=1`. |
| Clés Microsoft provisionnées | Non signé | OVMF refuse le chargement. Aucune valeur lue par l'application. |
| Certificat de démonstration OVMF provisionné | Non signé | OVMF refuse le chargement. Aucune valeur lue par l'application. |
| Même magasin de démonstration réinitialisé | Copie signée pour ce magasin | L'application affiche `SecureBoot=1`, `SetupMode=0`. |

Dans une seconde construction Q35, le diagnostic a été intégré au volume firmware et lancé deux fois avec un magasin neuf. Les deux démarrages ont donné `FirmwareVendor=EDK II`, `FirmwareRevision=0x00010000`, `UefiRevision=0x00020046`, `SecureBoot=0` et `SetupMode=1`. Les deux essais utilisent la carte virtuelle Q35. Le [ticket de maintenance](../../field-tasks/uefi/README.md) utilise ces lectures pour exercer la distinction entre une mesure, une variable inconnue et le refus d'exécuter un programme.

## Compiler et vérifier deux politiques en VM

Le script de construction utilise GCC, GNU ld, les en-têtes et l'outil GenFw d'EDK II. La mesure de référence emploie GCC 13.3.0, binutils 2.42 et la [révision EDK II du test](https://github.com/tianocore/edk2/tree/2970e5699ba6267f3384ffab20f96647578aebc8). Depuis ce dossier, avec Bash, Python 3, QEMU x86-64 et les images OVMF 4M de la distribution Ubuntu :

```bash
make -C "$EDK2/BaseTools"
bash construire.sh "$EDK2" Diagnostic.efi
python3 -B rejouer_vm.py Diagnostic.efi /usr/share/OVMF
```

`EDK2` désigne la copie de la révision épinglée avec ses sous-modules. Le premier essai attend deux valeurs lisibles avec le magasin vide. Le suivant attend le rejet de l'application non signée avec le magasin préconfiguré Microsoft. Le pilote crée le disque virtuel contenant l'EFI et une copie de NVRAM par essai dans un dossier temporaire. Il termine QEMU et vérifie le résultat sur la console série. [Construction](construire.sh) · [Deux essais en VM](rejouer_vm.py)
