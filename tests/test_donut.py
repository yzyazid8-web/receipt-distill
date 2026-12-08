"""Tests des métriques de Donut, sur des cas calculés à la main."""

import pytest

from receipt_distill.evaluation.donut import (
    aplatir,
    comptes_f1,
    levenshtein,
    normaliser_json,
    ted_acc,
)

VRAI = {"total": "16,500"}  # arbre : racine -> total -> feuille '16,500' (6 caractères)


def test_normaliser_json() -> None:
    """Vides retirés, clés triées par (longueur, nom), feuilles en listes de chaînes."""
    donnee = {"b": "x", "aa": None, "a": [], "articles": [{"nom": "N", "sous_articles": []}]}
    sortie = normaliser_json(donnee)
    assert sortie == {"b": ["x"], "articles": [{"nom": ["N"]}]}
    assert list(sortie) == ["b", "articles"]
    assert normaliser_json(None) == {} == normaliser_json({})


def test_aplatir() -> None:
    """Chemins pointés ; les listes d'objets sont traversées."""
    assert aplatir(normaliser_json({"b": "x", "articles": [{"nom": "N"}, {"nom": "M"}]})) == [
        ("b", "x"),
        ("articles.nom", "N"),
        ("articles.nom", "M"),
    ]


def test_comptes_f1() -> None:
    """Un total faux : 1 VP (espèces), et 2 erreurs (le total prédit, le total attendu manqué)."""
    vrai = {"total": "16,500", "especes": "20,000"}
    assert comptes_f1({"total": "16,000", "especes": "20,000"}, vrai) == (1, 2)
    assert comptes_f1(vrai, vrai) == (2, 0)
    assert comptes_f1({}, vrai) == (0, 2)


def test_comptes_f1_valeurs_repetees() -> None:
    """Deux articles de même nom : chaque paire attendue ne sert qu'une fois."""
    vrai = {"articles": [{"nom": "TEH"}, {"nom": "TEH"}]}
    assert comptes_f1({"articles": [{"nom": "TEH"}]}, vrai) == (1, 1)
    assert comptes_f1({"articles": [{"nom": "TEH"}] * 3}, vrai) == (2, 1)


@pytest.mark.parametrize(
    ("a", "b", "attendu"),
    [("16,000", "16,500", 1), ("kitten", "sitting", 3), ("", "abc", 3), ("abc", "abc", 0)],
)
def test_levenshtein(a: str, b: str, attendu: int) -> None:
    """Distances connues."""
    assert levenshtein(a, b) == attendu


@pytest.mark.parametrize(
    ("predit", "attendu"),
    [
        (VRAI, 1.0),
        ({}, 0.0),
        # un caractère faux dans la feuille : 1 / (1 nœud + 6 caractères)
        ({"total": "16,000"}, 1 - 1 / 7),
        # une clé en trop : supprimer le nœud (1) et sa feuille '0' (1)
        ({"total": "16,500", "rendu": "0"}, 1 - 2 / 7),
        # une clé mal nommée : renommer le nœud (1)
        ({"totl": "16,500"}, 1 - 1 / 7),
        # tout faux et plus long que la référence : borné à 0
        ({"a": "x" * 50, "b": "y" * 50}, 0.0),
    ],
)
def test_ted_acc(predit: dict, attendu: float) -> None:
    """TED-acc = 1 - distance(prédit, vrai) / distance(vide, vrai), bornée à 0."""
    assert ted_acc(predit, VRAI) == pytest.approx(attendu)


def test_ted_acc_verite_vide() -> None:
    """Rien à extraire : 1 si rien n'est prédit, 0 sinon (pas de division par zéro)."""
    assert ted_acc({}, {}) == 1.0
    assert ted_acc({"total": "1"}, {}) == 0.0
