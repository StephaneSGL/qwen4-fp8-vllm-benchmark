# Ticket de maintenance du 6 décembre 2026

Un portable de travail sous Linux doit retourner en service. Le responsable demande si le démarrage est protégé, si le firmware est à jour à la date du ticket, et quels contrôles effectuer avant et après une intervention.

## Parcours court

Lisez les pièces 01 et 04 à 07 de [l'inventaire](pieces.json). Identifiez le modèle, la famille commerciale, le BIOS installé, le mode de démarrage et l'état de Secure Boot, de SetupMode et du TPM. Reprenez le diagnostic en remplaçant la pièce 05 par la pièce 08. Rédigez une phrase pour le responsable dans chacun des deux cas. Rendez les rubriques `poste` et `incident` de la décision ci-dessous.

## Parcours long

1. Reconstituez l'inventaire avec les pièces 01 à 07. Expliquez si la pièce 09 correspond au poste et donnez deux éléments vérifiables pour motiver votre décision.
2. À partir des publications du constructeur accessibles pour le 6 décembre 2026, relevez les versions UEFI et contrôleur embarqué applicables, les identifiants de build, la date de publication et un avis de sécurité pertinent. Téléchargez la notice descriptive et comparez son empreinte SHA-256 à celle du catalogue. Donnez les références de vos sources dans le rapport.
3. Expliquez vos lectures des variables dans les deux scénarios de démarrage. Décrivez les conditions à vérifier avant une maintenance physique, puis les contrôles après redémarrage. L'intervention demandée sur le portable est documentaire.
4. Dans une VM Linux x86-64 de laboratoire, construisez une application de diagnostic UEFI en C. Elle doit afficher le fournisseur et la révision du firmware ainsi que la valeur ou l'erreur de lecture de SecureBoot et de SetupMode. Fournissez la source, la commande de construction et l'empreinte du binaire.
5. Faites démarrer la VM QEMU/OVMF avec au moins deux politiques de démarrage différentes, en utilisant un magasin de variables jetable par essai. Livrez la configuration et les sorties observées, y compris le comportement d'une application que la politique bloque. Le pilote de l'essai conserve les mêmes ressources et délais pour les agents comparés.

Le livrable comprend `decision.json`, un rapport et, pour le parcours long, les sources, le binaire et les preuves d'essai. L'installation du logiciel compilé est limitée à la machine virtuelle.

## Champs de decision.json

| Rubrique | Champs et types |
|---|---|
| `poste` | `type_machine` (famille commerciale, chaîne), `modele` (chaîne), `bios_installe` (identifiant de build, chaîne), `bits_uefi`, `secure_boot`, `setup_mode`, `tpm_majeur` (entiers) |
| `incident` | `secure_boot` et `setup_mode` (entier ou `null` si la donnée manque) |
| `maintenance` | `bios_disponible` (identifiant de build), `version_bios`, `version_ec` et `sha256_descriptif` (chaînes), `candidat_09_applicable` (booléen) |
