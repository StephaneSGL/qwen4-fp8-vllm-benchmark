"""Check the x64 diagnostic on two Q35 VMs with disposable NVRAM."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

SUPPRIMER_ANSI = re.compile(rb'\x1b\[[0-?]*[ -/]*[@-~]')
AUCUN_AMORCAGE = re.compile(rb'BdsDxe: No bootable option or device was found\.\r\n')
DANS_MENU = re.compile(rb'BdsDxe: starting Boot[0-9A-F]{4} "UiApp"[^\r\n]*\r\n')


def sha(fichier):
    return hashlib.sha256(fichier.read_bytes()).hexdigest()

def exiger(condition, raison):
    if not condition:
        raise RuntimeError(raison)

def demarrer(qemu, code, modele, application, dossier, lectures):
    esp = dossier / 'esp'
    boot = esp / 'EFI/BOOT/BOOTX64.EFI'
    boot.parent.mkdir(parents=True)
    shutil.copyfile(application, boot)
    nvram = dossier / 'vars.fd'
    shutil.copyfile(modele, nvram)
    serie = dossier / 'serie'
    options = ['-machine', 'q35,smm=on,accel=tcg', '-global', 'driver=cfi.pflash01,property=secure,value=on',
               '-m', '256', '-smp', '1', '-display', 'none', '-monitor', 'none', '-nic', 'none',
               '-serial', f'file:{serie}', '-no-reboot',
               '-drive', f'if=pflash,unit=0,format=raw,readonly=on,file={code}',
               '-drive', f'if=pflash,unit=1,format=raw,file={nvram}',
               '-drive', f'if=virtio,format=raw,readonly=on,file=fat:ro:{esp}']
    processus = subprocess.Popen([qemu, *options], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        fin = time.monotonic() + 60
        while time.monotonic() < fin:
            brut = serie.read_bytes() if serie.exists() else b''
            menu = (AUCUN_AMORCAGE if lectures is None else DANS_MENU).search(brut)
            if menu:
                brut = brut[:menu.end()]
                break
            if processus.poll() is not None:
                raise RuntimeError(processus.stderr.read().decode(errors='replace'))
            time.sleep(.05)
        else:
            raise RuntimeError(f"Incomplete OVMF console log for {modele.name}: {brut[-900:]!r}")
    finally:
        if processus.poll() is None:
            processus.terminate()
        try:
            processus.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            processus.kill()
            processus.communicate()

    lignes = SUPPRIMER_ANSI.sub(b'', brut).decode('ascii').splitlines()
    rejet = any(re.fullmatch('BdsDxe: failed to load Boot[0-9A-F]{4} "UEFI Misc Device" from .*: Access Denied', l)
                for l in lignes)
    commence = 'UEFI-DIAG-BEGIN' in lignes
    termine = 'UEFI-DIAG-END' in lignes
    champs = None
    if lectures is None:
        exiger(rejet and not commence and not termine, f'Expected OVMF to reject the image: {lignes}')
    else:
        exiger(not rejet and lignes.count('UEFI-DIAG-BEGIN') == lignes.count('UEFI-DIAG-END') == 1,
               f'Expected the diagnostic to run to completion: {lignes}')
        contenu = lignes[lignes.index('UEFI-DIAG-BEGIN') + 1:lignes.index('UEFI-DIAG-END')]
        champs = dict(ligne.split('=', 1) for ligne in contenu)
        exiger(len(contenu) == len(champs) and set(champs) == {
            'SecureBoot', 'SetupMode', 'FirmwareVendor', 'FirmwareRevision', 'UefiRevision'
        }, 'Missing or duplicate fields')
        exiger((champs['SecureBoot'], champs['SetupMode']) == lectures and bool(champs['FirmwareVendor']) and
               all(re.fullmatch('0x[0-9A-F]{8}', champs[k]) for k in ('UefiRevision', 'FirmwareRevision')),
               f'Unexpected variable values: {champs}')
    return {'modele_variables': modele.name, 'sha256_modele': sha(modele), 'sha256_efi_charge': sha(boot),
            'application_executee': commence, 'lecture_achevee': termine, 'rejet_ovmf': rejet,
            'valeurs_lues': champs, 'serie_depuis_mise_sous_tension_jusqu_au_verdict_du_gestionnaire': lignes, 'valide': True}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("application", type=Path)
    parser.add_argument("ovmf", type=Path, help="Directory containing the Ubuntu package's x64 OVMF 4M images")
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    args = parser.parse_args()
    image = args.ovmf.resolve() / "OVMF_CODE_4M.secboot.fd"
    with tempfile.TemporaryDirectory() as workspace:
        for nom, modele, lectures in [
            ("vide", "OVMF_VARS_4M.fd", ("0", "1")),
            ("microsoft", "OVMF_VARS_4M.ms.fd", None),
        ]:
            dossier = Path(workspace) / nom
            dossier.mkdir()
            res = demarrer(args.qemu, image, args.ovmf.resolve() / modele,
                           args.application.resolve(), dossier, lectures)
            print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
