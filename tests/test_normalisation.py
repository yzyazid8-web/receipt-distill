"""Tests de la normalisation des reçus."""

import pytest

from receipt_distill.donnees.normalisation import (
    centimes_non_nuls,
    depuis_cord,
    montant,
    normaliser,
    quantite,
)


@pytest.mark.parametrize(
    ("texte", "attendu"),
    [
        ("1,346,000", 1346000),  # virgule des milliers
        ("1.346.000", 1346000),  # point des milliers
        ("99,999.00", 99999),  # centimes à l'anglaise
        ("8.500,00", 8500),  # centimes à l'indonésienne
        ("39,200.0", 39200),  # une seule décimale
        ("Rp 35,636.36", 35636),  # préfixe et centimes arrondis
        ("@20.000", 20000),  # prix unitaire
        ("40,000.", 40000),  # point final parasite
        ("-16,000", -16000),  # signe moins
        ("0", 0),
        ("Rp 57,0000", None),  # groupe de quatre chiffres : ambigu
        ("30.273 200", None),  # deux montants collés
        ("---", None),
        (None, None),
    ],
)
def test_montant(texte: str | None, attendu: int | None) -> None:
    """Chaque forme rencontrée dans CORD donne le bon entier, ou None si ambiguë."""
    assert montant(texte) == attendu


def test_centimes_non_nuls() -> None:
    """Seuls les centimes différents de zéro sont signalés."""
    assert centimes_non_nuls("Rp 35,636.36")
    assert not centimes_non_nuls("99,999.00")
    assert not centimes_non_nuls("1,346,000")


@pytest.mark.parametrize(
    ("texte", "attendu"),
    [
        ("2", 2.0),
        ("2 x", 2.0),
        ("x2", 2.0),
        ("2pcs", 2.0),
        ("0.25", 0.25),
        ("0,5", 0.5),
        ("ABC", None),
    ],
)
def test_quantite(texte: str, attendu: float | None) -> None:
    """La quantité est extraite de ses différentes écritures ; le séparateur est décimal."""
    assert quantite(texte) == attendu


GT = {
    "menu": [
        {"nm": "THAI ICED TEA", "unitprice": "@20.000", "cnt": "2", "price": "40.000"},
        {
            "nm": "PEPPER AUS",
            "cnt": "1",
            "price": "165,000",
            "discountprice": "-15,000",
            "sub": {"nm": "WELL DONE"},
        },
    ],
    "sub_total": {"subtotal_price": ["190,000", "190,000"], "etc": "-45"},
    "total": {"total_price": "189,955", "cashprice": "200,000", "changeprice": "-10,045"},
}


def test_depuis_cord() -> None:
    """Les clés CORD sont renommées, les valeurs recopiées telles quelles, les listes journalisées."""
    brut, journal = depuis_cord(GT)
    assert brut.articles[0].prix_unitaire == "@20.000"
    assert brut.articles[1].remise == "-15,000"
    assert brut.articles[1].sous_articles[0].nom == "WELL DONE"
    assert brut.articles[0].sous_articles == []
    assert brut.sous_total == "190,000"
    assert brut.autres_frais == "-45"
    assert brut.taxe is None
    assert journal == ["sous_total : 2 valeurs, première gardée"]


def test_depuis_cord_article_seul() -> None:
    """Un article seul (dictionnaire dans CORD) donne une liste d'un article."""
    brut, _ = depuis_cord(
        {"menu": {"nm": "KOPI", "price": "18,000"}, "total": {"total_price": "18,000"}}
    )
    assert [a.nom for a in brut.articles] == ["KOPI"]


def test_normaliser() -> None:
    """Montants en entiers ; remise et rendu en positif ; autres montants gardent leur signe."""
    recu, journal = normaliser(depuis_cord(GT)[0])
    assert recu.articles[0].prix == 40000
    assert recu.articles[0].quantite == 2.0
    assert recu.articles[1].remise == 15000
    assert recu.rendu == 10045
    assert recu.autres_frais == -45
    assert journal == []


def test_normaliser_journalise_l_illisible() -> None:
    """Un montant illisible devient None et laisse une trace."""
    brut, _ = depuis_cord({"total": {"total_price": "Rp 57,0000"}})
    recu, journal = normaliser(brut)
    assert recu.total is None
    assert journal == ["total : montant illisible 'Rp 57,0000'"]
