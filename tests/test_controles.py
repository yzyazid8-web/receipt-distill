"""Tests des contrôles arithmétiques."""

import pytest

from receipt_distill.schema import Article, Recu
from receipt_distill.service.controles import controler


def article(prix: int | None, remise: int | None = None) -> Article:
    """Article réduit à ses montants."""
    return Article(
        nom="A", quantite=1, prix_unitaire=None, prix=prix, remise=remise, sous_articles=[]
    )


def recu(*prix: int | None, **champs: int) -> Recu:
    """Reçu dont les champs non donnés sont absents."""
    vides = dict.fromkeys(c for c in Recu.model_fields if c != "articles")
    return Recu(articles=[article(p) for p in prix], **(vides | champs))


def noms(r: Recu) -> list[str]:
    """Noms des contrôles échoués."""
    return [a.controle for a in controler(r)]


@pytest.mark.parametrize(
    "r",
    [
        recu(
            20_000, 30_000, sous_total=50_000, taxe=5_000, total=55_000, especes=60_000, rendu=5_000
        ),
        recu(50_000, sous_total=50_000, taxe=4_545, total=50_000),  # taxe incluse
        recu(50_000, sous_total=50_000, taxe=5_000, total=55_000, autres_frais=55_000),
        recu(50_000, sous_total=50_000, autres_frais=-40, total=50_000),  # arrondi
        recu(50_000, remise=5_000, total=45_000),  # sans sous-total
        recu(50_000, total=50_000, especes=100_000),  # monnaie rendue non imprimée
        recu(None, 30_000, total=99_000),  # un prix manque : somme inapplicable
        recu(),
    ],
)
def test_recus_coherents(r):
    assert controler(r) == []


def test_total_faux():
    assert noms(recu(50_000, sous_total=50_000, taxe=5_000, total=85_000)) == ["totaux"]


def test_article_manquant():
    alerte = controler(recu(20_000, sous_total=50_000, total=50_000))[0]
    assert (alerte.controle, alerte.lu, alerte.calcule) == ("articles", 50_000, 20_000)


def test_paiement_faux():
    assert noms(recu(total=50_000, especes=60_000, rendu=1_000)) == ["paiement"]
    assert noms(recu(total=50_000, especes=5_000)) == ["paiement"]


def test_remise_par_article_incluse_ou_non():
    for total in (50_000, 45_000):
        r = recu(total=total).model_copy(update={"articles": [article(50_000, remise=5_000)]})
        assert controler(r) == []
