"""Choix d'un brouillon qui maximise l'espérance du nombre de tokens initiaux acceptés."""

import torch


def meilleur_prefixe(probabilites):
    """Entrée [lots, positions, prédécesseurs, candidats]. La ligne 0 représente l'ancre.

    Les probabilités sont conditionnées au préfixe déjà correct. Leur somme peut
    être inférieure à 1 si la cible peut choisir un token hors des candidats.
    """
    if probabilites.ndim != 4:
        raise ValueError("Il faut un tenseur de transitions à quatre dimensions.")
    lots, positions, predecesseurs, candidats = probabilites.shape
    if not positions or not candidats or predecesseurs != candidats:
        raise ValueError(
            "Le treillis doit avoir des positions et une largeur carrée non nulle."
        )
    if not probabilites.is_floating_point() or not torch.isfinite(probabilites).all():
        raise ValueError("Toutes les probabilités doivent être des flottants finis.")
    if (probabilites < 0).any() or (probabilites.sum(-1) > 1.00001).any():
        raise ValueError("Masse de probabilité invalide.")
    valeur = probabilites.new_zeros((lots, candidats))
    choix = []
    for t in reversed(range(positions)):
        # Un match ajoute un token et permet de continuer ; un rejet arrête ce bloc.
        # Le coût d'un passage de vérification est supposé identique pour tous les chemins.
        valeur, suivant = (probabilites[:, t] * (1 + valeur.unsqueeze(1))).max(dim=-1)
        choix.append(suivant)
    precedent = torch.zeros(lots, dtype=torch.long, device=probabilites.device)
    index = torch.arange(lots, device=probabilites.device)
    chemin = []
    for suivant in reversed(choix):
        precedent = suivant[index, precedent]
        chemin.append(precedent)
    return torch.stack(chemin, dim=1), valeur[:, 0]


def longueur_attendue(probabilites, chemin):
    """Somme des probabilités de chaque préfixe du chemin."""
    lots, positions = chemin.shape
    index = torch.arange(lots, device=chemin.device)
    precedent = torch.zeros(lots, dtype=torch.long, device=chemin.device)
    facteurs = []
    for t in range(positions):
        courant = chemin[:, t]
        facteurs.append(probabilites[index, t, precedent, courant])
        precedent = courant
    return torch.stack(facteurs, dim=1).cumprod(dim=1).sum(dim=1)
