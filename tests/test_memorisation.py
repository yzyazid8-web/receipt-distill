"""Tests du test de mémorisation."""

import pytest

from receipt_distill.evaluation.memorisation import couper, part_reproduite, resumer


def test_couper_en_deux() -> None:
    """Début et suite de même taille (à un près) ; la suite est bornée."""
    assert couper(list(range(10))) == ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
    assert couper(list(range(7))) == ([0, 1, 2], [3, 4, 5, 6])
    debut, suite = couper(list(range(1000)), suite_max=256)
    assert len(debut) == 500 and suite == list(range(500, 756))


@pytest.mark.parametrize(
    ("generee", "attendu"),
    [
        ([1, 2, 3, 4], 1.0),  # reproduite en entier
        ([1, 2, 9, 4], 0.5),  # arrêt au premier écart, même si la suite recolle
        ([9, 2, 3, 4], 0.0),
        ([1, 2], 0.5),  # génération plus courte que la suite
        ([1, 2, 3, 4, 5, 6], 1.0),  # tokens en trop ignorés
    ],
)
def test_part_reproduite(generee: list[int], attendu: float) -> None:
    """Part de la suite [1, 2, 3, 4] reproduite depuis son début."""
    assert part_reproduite([1, 2, 3, 4], generee) == attendu


def test_part_reproduite_suite_vide() -> None:
    """Rien à reproduire : 0, sans division par zéro."""
    assert part_reproduite([], [1]) == 0.0


def test_resumer() -> None:
    """Moyenne, médiane, part à moitié au moins, part en entier."""
    r = resumer([0.0, 0.25, 0.5, 1.0])
    assert r == {
        "recus": 4,
        "moyenne": 0.4375,
        "mediane": 0.375,
        "au_moins_moitie": 0.5,
        "en_entier": 0.25,
    }
