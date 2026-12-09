"""Test de mémorisation : le modèle continue-t-il mot pour mot un reçu dont il voit le début ?"""

from statistics import mean, median
from typing import Any

SUITE_MAX = 256  # jetons de suite comparés au plus, pour borner le temps de génération


def couper(ids: list[int], suite_max: int = SUITE_MAX) -> tuple[list[int], list[int]]:
    """Coupe les jetons d'un texte en deux moitiés : début donné au modèle, suite attendue."""
    milieu = len(ids) // 2
    return ids[:milieu], ids[milieu : milieu + suite_max]


def part_reproduite(suite: list[int], generee: list[int]) -> float:
    """Part de la suite reproduite à l'identique depuis son début (arrêt au premier écart)."""
    if not suite:
        return 0.0
    communs = 0
    for attendu, produit in zip(suite, generee, strict=False):
        if attendu != produit:
            break
        communs += 1
    return communs / len(suite)


def resumer(parts: list[float]) -> dict[str, Any]:
    """Moyenne, médiane, et part des reçus reproduits à moitié au moins, ou en entier."""
    return {
        "recus": len(parts),
        "moyenne": mean(parts),
        "mediane": median(parts),
        "au_moins_moitie": sum(p >= 0.5 for p in parts) / len(parts),
        "en_entier": sum(p == 1.0 for p in parts) / len(parts),
    }
