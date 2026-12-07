"""Tests du vocabulaire du générateur synthétique."""

import pytest

from receipt_distill.donnees.vocabulaire import (
    construire,
    disposition,
    forme_quantite,
    gabarit,
    libelle,
    present,
    prix_unitaire,
    style_montant,
)
from receipt_distill.schema import ArticleBrut


def recu(partie: str = "train") -> dict:
    """Petit reçu au format de nos fichiers CORD."""
    return {
        "id": f"{partie}-000",
        "partie": partie,
        "texte": "2 x NASI PUTIH 10,000\nES TEH 1 5,000 5,000\nLess Ice\nTotal Item: 2",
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
            {"categorie": "total.menuqty_cnt", "texte": "Total Item: 2"},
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
    assert v.dispositions == {"Q N P": 1}
    assert v.quantites == {2: 1, 1: 1}
    assert v.taux_arobase == 0.0
    assert v.paiements == {"especes": 1}
    assert v.gabarits_parasites == {"Total Item: {n}": 1}
    assert v.taux_parasites == 1.0


def test_refuse_hors_train() -> None:
    """Un reçu de validation ou de test est refusé : aucune fuite vers l'évaluation."""
    with pytest.raises(ValueError, match="train"):
        construire([recu(), recu("test")])


def test_present_en_mots_entiers() -> None:
    """'1' n'est pas présent dans '10,000' ; on peut exiger deux occurrences."""
    assert present("1", "ES TEH 1 5,000")
    assert not present("1", "NASI 10,000")
    assert present("5,000", "1 5,000 5,000", fois=2)
    assert not present("5,000", "1 5,000", fois=2)


def article(q: str | None = "1", u: str | None = None, prix: str = "5,000") -> ArticleBrut:
    """Article minimal pour les tests de disposition."""
    return ArticleBrut(
        nom="ES TEH", quantite=q, prix_unitaire=u, prix=prix, remise=None, sous_articles=[]
    )


@pytest.mark.parametrize(
    ("lignes", "art", "attendu"),
    [
        (["1 x ES TEH 5,000"], article("1 x"), "Q N P"),
        (["ES TEH", "2 @2,500 5,000"], article("2", "@2,500"), "N / Q U P"),
        (["ES TEH 5,000"], article(None), "N P"),
        (["ES TEH 1 5,000"], article(), "N Q P"),
        (["ES TEH 1 5,000 5,000"], article("1", "5,000"), "N Q U P"),
        (["1 ES TEH 5,000 5,000"], article("1", "5,000"), "Q N U P"),
        (["AUTRE 5,000"], article(), None),
    ],
)
def test_disposition(lignes: list[str], art: ArticleBrut, attendu: str | None) -> None:
    """Chaque disposition est reconnue ; un prix unitaire égal au prix doit figurer deux fois."""
    assert disposition(lignes, art) == attendu


def test_gabarit() -> None:
    """Le premier nombre devient {n} ; une ligne sans nombre n'a pas de gabarit."""
    assert gabarit("Total Item: 3") == "Total Item: {n}"
    assert gabarit("2 Items,") == "{n} Items,"
    assert gabarit("ITEMS") is None
