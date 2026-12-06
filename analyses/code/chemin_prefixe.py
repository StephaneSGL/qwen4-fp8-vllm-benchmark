"""Select the draft that maximizes the expected length of the accepted prefix."""

import torch


def meilleur_prefixe(probabilites):
    """Input shape: [batch, positions, predecessors, candidates]. Row 0 denotes the anchor.

    Probabilities are conditional on the prefix matching so far. They can sum to
    less than one if the target can choose a token outside the candidate set.
    """
    if probabilites.ndim != 4:
        raise ValueError("The transition tensor must have four dimensions.")
    lots, positions, predecesseurs, candidats = probabilites.shape
    if not positions or not candidats or predecesseurs != candidats:
        raise ValueError(
            "The lattice must have at least one position and equal, nonzero predecessor and candidate counts."
        )
    if not probabilites.is_floating_point() or not torch.isfinite(probabilites).all():
        raise ValueError("All probabilities must be finite floating-point values.")
    if (probabilites < 0).any() or (probabilites.sum(-1) > 1.00001).any():
        raise ValueError("Invalid probability mass.")
    valeur = probabilites.new_zeros((lots, candidats))
    choix = []
    for t in reversed(range(positions)):
        # A match adds one token and lets the block continue. A rejection ends the block.
        # The calculation assumes that verifying a block costs the same for every path.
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
    """Sum the probabilities of all prefixes along the path."""
    lots, positions = chemin.shape
    index = torch.arange(lots, device=chemin.device)
    precedent = torch.zeros(lots, dtype=torch.long, device=chemin.device)
    facteurs = []
    for t in range(positions):
        courant = chemin[:, t]
        facteurs.append(probabilites[index, t, precedent, courant])
        precedent = courant
    return torch.stack(facteurs, dim=1).cumprod(dim=1).sum(dim=1)
