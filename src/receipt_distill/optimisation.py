"""Schedule du learning rate et découpage d'une epoch en steps d'optimisation."""

import math


def facteur_lr(pas: int, total: int, part_warmup: float) -> float:
    """Facteur du learning rate de pic au step donné : warmup linéaire, puis cosinus jusqu'à 0."""
    warmup = max(1, round(total * part_warmup))
    if pas < warmup:
        return (pas + 1) / warmup
    avance = (pas - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, avance)))


def steps_par_epoch(sequences: int, micro_batch: int, accumulation: int) -> int:
    """Steps d'optimisation par epoch : un step toutes les `accumulation` micro-batches."""
    return math.ceil(math.ceil(sequences / micro_batch) / accumulation)
