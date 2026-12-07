"""Tests du vocabulaire du générateur synthétique."""

import pytest

from receipt_distill.donnees.vocabulaire import (
    construire,
    forme_quantite,
    libelle,
    prix_unitaire,
    style_montant,
)


def recu(partie: str = "train") -> dict:
    """Petit reçu au format de nos fichiers CORD."""
    return {
        "id": f"{partie}-000",
        "partie": partie,
        "texte": "",
        "gt_parse": {
            "menu": [
                {"nm": "NASI PUTIH", "cnt": "2 x", "price": "10,000"},
                {
                    "nm": "ES TEH",
                    "cnt": "1",
                    "unitprice": "5,000",
                    "price": "5,000",
                    "sub": [{"nm": "Less Ice"}],
                },
            ],
            "sub_total": {"subtotal_price": "15,000", "tax_price": "1,500"},
            "total": {"total_price": "16,500", "cashprice": "20,000", "changeprice": "3,500"},
        },
        "lignes": [
            {"categorie": "sub_total.tax_price", "texte": "PB1 10% 1,500"},
            {"categorie": "total.total_price", "texte": "TOTAL 16,500"},
            {"categorie": "total.changeprice", "texte": "Kembali : 3,500"},
            {"categorie": "sub_total.subtotal_price", "texte": "15,000"},
        ],
    }


@pytest.mark.parametrize(
    ("ligne", "valeur", "attendu"),
    [
        ("TOTAL 20,000", "20,000", "TOTAL"),
        ("PB1: 2,727", "2,727", "PB1"),
        ("41,000", "41,000", None),
        ("CASH 50,000", "60,000", None),
    ],
)
def test_libelle(ligne: str, valeur: str, attendu: str | None) -> None:
    """Le libellé est la ligne sans sa valeur ; None si rien ne reste ou si la valeur manque."""
    assert libelle(ligne, valeur) == attendu


@pytest.mark.parametrize(
    ("texte", "attendu"),
    [
        ("20,000", "9,999"),
        ("Rp. 25.000", "9.999"),
        ("9.500,00", "9.999,99"),
        ("113,000.00", "9,999.99"),
        ("15000", "9999"),
        ("500", None),
        (None, None),
    ],
)
def test_style_montant(texte: str | None, attendu: str | None) -> None:
    """Chaque forme de montant de CORD est reconnue ; '500' est ambigu."""
    assert style_montant(texte) == attendu


def test_forme_quantite() -> None:
    """Les nombres deviennent 9, le reste est gardé."""
    assert [forme_quantite(q) for q in ["2", "x1", "1 X", "0.25"]] == ["9", "x9", "9 X", "9"]


def test_prix_unitaire() -> None:
    """Imprimé s'il existe ; sinon prix / quantité quand la division tombe juste."""
    assert prix_unitaire("@5,000", "10,000", "2") == 5000
    assert prix_unitaire(None, "10,000", "2 x") == 5000
    assert prix_unitaire(None, "10,000", "3") is None
    assert prix_unitaire(None, "0", "1") is None


def test_construire() -> None:
    """Articles, sous-articles, libellés et taux sont tirés du reçu."""
    v = construire([recu()])
    assert v.articles == [("NASI PUTIH", 5000), ("ES TEH", 5000)]
    assert v.sous_articles == [("Less Ice", None)]
    assert v.libelles["taxe"] == {"PB1 10%": 1}
    assert v.libelles["rendu"] == {"Kembali": 1}
    assert not v.libelles["sous_total"]
    assert v.styles_montant == {"9,999": 1}
    assert v.formes_quantite == {"9 x": 1, "9": 1}
    assert v.taux_champs["taxe"] == 1.0
    assert v.taux_champs["carte"] == 0.0
    assert v.taux_prix_unitaire == 0.5
    assert v.taux_sous_articles == 1.0


def test_refuse_hors_train() -> None:
    """Un reçu de validation ou de test est refusé : aucune fuite vers l'évaluation."""
    with pytest.raises(ValueError, match="train"):
        construire([recu(), recu("test")])
