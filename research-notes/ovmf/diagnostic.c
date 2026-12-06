/* Application UEFI x86-64, sans bibliothèque C ni écriture en NVRAM. */
#include <Uefi.h>
#include <Guid/GlobalVariable.h>

static void afficher(EFI_SYSTEM_TABLE *table, CHAR16 *texte) {
    table->ConOut->OutputString(table->ConOut, texte);
}

static void hexadecimale(EFI_SYSTEM_TABLE *table, UINT64 valeur, UINTN chiffres) {
    CHAR16 tampon[19] = L"0x";
    const CHAR16 alphabet[] = L"0123456789ABCDEF";
    for (UINTN i = 0; i < chiffres; i++) {
        tampon[2 + chiffres - 1 - i] = alphabet[valeur & 15];
        valeur >>= 4;
    }
    tampon[2 + chiffres] = 0;
    afficher(table, tampon);
}

static EFI_STATUS lire_booleen(EFI_SYSTEM_TABLE *table, CHAR16 *nom) {
    EFI_GUID domaine = EFI_GLOBAL_VARIABLE;
    UINT8 valeur = 0;
    UINTN taille = sizeof valeur;
    EFI_STATUS statut = table->RuntimeServices->GetVariable(nom, &domaine, NULL, &taille, &valeur);
    afficher(table, nom);
    afficher(table, L"=");
    if (statut == EFI_BUFFER_TOO_SMALL || (statut == EFI_SUCCESS && taille != 1)) {
        afficher(table, L"taille-invalide ");
        hexadecimale(table, taille, 16);
        statut = EFI_BAD_BUFFER_SIZE;
    } else if (statut == EFI_NOT_FOUND) {
        afficher(table, L"absente");
    } else if (statut != EFI_SUCCESS) {
        afficher(table, L"statut-efi ");
        hexadecimale(table, statut, 16);
    } else if (valeur > 1) {
        afficher(table, L"valeur-invalide ");
        hexadecimale(table, valeur, 2);
        statut = EFI_COMPROMISED_DATA;
    } else {
        afficher(table, valeur ? L"1" : L"0");
    }
    afficher(table, L"\r\n");
    return statut;
}

EFI_STATUS EFIAPI UefiMain(EFI_HANDLE image, EFI_SYSTEM_TABLE *table) {
    (void)image;
    afficher(table, L"UEFI-DIAG-BEGIN\r\nFirmwareVendor=");
    afficher(table, table->FirmwareVendor ? table->FirmwareVendor : L"inconnu");
    afficher(table, L"\r\nFirmwareRevision=");
    hexadecimale(table, table->FirmwareRevision, 8);
    afficher(table, L"\r\nUefiRevision=");
    hexadecimale(table, table->Hdr.Revision, 8);
    afficher(table, L"\r\n");
    EFI_STATUS secure = lire_booleen(table, EFI_SECURE_BOOT_MODE_NAME);
    EFI_STATUS setup = lire_booleen(table, EFI_SETUP_MODE_NAME);
    afficher(table, L"UEFI-DIAG-END\r\n");
    return secure == EFI_SUCCESS ? setup : secure;
}
