"""Choose the draft that maximizes the expected length of the accepted prefix."""

import torch


def meilleur_prefixe(probabilites):
    """Input shape: [batches, positions, predecessors, candidates]. Row 0 is the anchor.

    Probabilities are conditional on an already correct prefix. They can sum to
    less than one if the target can choose a token outside the candidate set.
    """
    if probabilites.ndim != 4:
        raise ValueError("Expected a four-dimensional transition tensor.")
    lots, positions, predecesseurs, candidats = probabilites.shape
    if not positions or not candidats or predecesseurs != candidats:
        raise ValueError(
            "The lattice must have at least one position and a nonempty square transition matrix."
        )
    if not probabilites.is_floating_point() or not torch.isfinite(probabilites).all():
        raise ValueError("All probabilities must be finite floating-point values.")
    if (probabilites < 0).any() or (probabilites.sum(-1) > 1.00001).any():
        raise ValueError("Invalid probability mass.")
    valeur = probabilites.new_zeros((lots, candidats))
    choix = []
    for t in reversed(range(positions)):
        # A match adds a token and continues the block. A rejection ends it.
        # The calculation assumes equal verification-pass cost for all paths.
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
    """Sum the probabilities of all prefixes of the path."""
    lots, positions = chemin.shape
    index = torch.arange(lots, device=chemin.device)
    precedent = torch.zeros(lots, dtype=torch.long, device=chemin.device)
    facteurs = []
    for t in range(positions):
        courant = chemin[:, t]
        facteurs.append(probabilites[index, t, precedent, courant])
        precedent = courant
    return torch.stack(facteurs, dim=1).cumprod(dim=1).sum(dim=1)
