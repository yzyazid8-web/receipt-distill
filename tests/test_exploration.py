"""Tests des fonctions d'exploration de CORD."""

from receipt_distill.donnees.exploration import (
    articles,
    controles,
    feuilles,
    montant_naif,
    motif,
    valeur,
)

RECU = {
    "menu": [
        {"nm": "Ice Tea", "cnt": "2 x", "price": "36,000"},
        {"nm": "Nasi", "price": "40,000."},
    ],
    "sub_total": {"subtotal_price": "76,000", "tax_price": "7,600"},
    "total": {"total_price": "83,600", "cashprice": "100,000", "changeprice": "-16,400"},
}


def test_feuilles_traverse_les_listes() -> None:
    """Chaque valeur est rendue avec son chemin, listes comprises."""
    assert ("menu.nm", "Nasi") in list(feuilles(RECU))


def test_articles_toujours_en_liste() -> None:
    """Un article seul (dictionnaire) est rendu dans une liste."""
    assert articles({"menu": {"nm": "Kopi"}}) == [{"nm": "Kopi"}]
    assert articles({}) == []


def test_valeur_et_motif() -> None:
    """On lit un champ de section et on en tire la forme."""
    assert valeur(RECU, "total.total_price") == "83,600"
    assert valeur(RECU, "sub_total.service_price") is None
    assert motif("@20.000") == "@99.999"
    assert motif("1 x") == "9 a"


def test_montant_naif() -> None:
    """Les séparateurs et le point final sont ignorés, le signe moins est gardé."""
    assert montant_naif("40,000.") == 40000
    assert montant_naif("-16,000") == -16000
    assert montant_naif("abc") is None


def test_controles() -> None:
    """Les trois contrôles arithmétiques passent sur un reçu cohérent."""
    assert controles(RECU) == {
        "articles_eq_sous_total": True,
        "sous_total_plus_ajouts_eq_total": True,
        "especes_moins_total_eq_rendu": True,
    }


def test_cause_ecart_articles() -> None:
    """Une remise par article explique l'écart ; un reçu cohérent n'a pas d'écart."""
    from receipt_distill.donnees.exploration import cause_ecart_articles

    recu = {
        "menu": [{"nm": "Wajik", "price": "7,000", "discountprice": "-2,100"}],
        "sub_total": {"subtotal_price": "4,900"},
        "total": {"total_price": "4,900"},
    }
    assert cause_ecart_articles(recu) == "remises par article"
    assert cause_ecart_articles(RECU) is None
