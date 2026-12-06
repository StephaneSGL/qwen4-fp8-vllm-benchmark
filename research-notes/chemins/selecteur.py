"""Greedy and exact maximum-probability paths on the same DFlash2 candidate scores."""

import torch


def log_conditionnelles(scores):
    """Unit temperature proxy, normalized separately for each predecessor."""
    return torch.log_softmax(scores.float(), dim=-1)


def chemins_glouton(scores):
    batch, steps, _, _ = scores.shape
    rows = torch.arange(batch, device=scores.device)
    previous = torch.zeros(batch, dtype=torch.long, device=scores.device)
    path = []
    for t in range(steps):
        previous = scores[rows, t, previous].argmax(dim=-1)
        path.append(previous)
    return torch.stack(path, dim=1)


def chemins_viterbi(scores):
    logq = log_conditionnelles(scores)
    batch, steps, _, _ = logq.shape
    value = logq[:, 0, 0]
    predecessors = []
    for t in range(1, steps):
        value, pred = (value[:, :, None] + logq[:, t]).max(dim=1)
        predecessors.append(pred)
    selected = value.argmax(dim=-1)
    rows = torch.arange(batch, device=scores.device)
    reverse_path = [selected]
    for pred in reversed(predecessors):
        selected = pred[rows, selected]
        reverse_path.append(selected)
    return torch.stack(list(reversed(reverse_path)), dim=1)


def logs_chemin(scores, indices):
    batch, steps = indices.shape
    prev = torch.cat((torch.zeros_like(indices[:, :1]), indices[:, :-1]), dim=1)
    logq = log_conditionnelles(scores)
    return logq[
        torch.arange(batch, device=scores.device)[:, None],
        torch.arange(steps, device=scores.device)[None, :],
        prev,
        indices,
    ]
