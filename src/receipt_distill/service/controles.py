"""Contrôles arithmétiques d'un reçu extrait : signalent une réponse douteuse, sans la corriger.

Règles établies sur les annotations du train de CORD, qui n'est pas toujours cohérent : taxe parfois
incluse, total arrondi, `autres_frais` souvent égal à un sous-total intermédiaire.
"""

from dataclasses import dataclass

from receipt_distill.schema import Article, Recu

TOLERANCE = 0.01  # arrondis des caisses, en part du montant attendu
TOLERANCE_MIN = 100  # en roupies


@dataclass(frozen=True)
class Alerte:
    """Contrôle échoué : montant lu sur le reçu et montant calculé le plus proche."""

    controle: str
    message: str
    lu: int
    calcule: int


def proche(lu: int, calcule: int) -> bool:
    """Égalité à l'arrondi de caisse près."""
    return abs(lu - calcule) <= max(TOLERANCE_MIN, TOLERANCE * abs(lu))


def verifier(controle: str, message: str, lu: int, calculs: set[int]) -> list[Alerte]:
    """Aucune alerte si l'un des calculs possibles retombe sur le montant lu."""
    meilleur = min(calculs, key=lambda c: (abs(lu - c), c))
    return [] if proche(lu, meilleur) else [Alerte(controle, message, lu, meilleur)]


# calculs possibles


def ajustes(base: int, recu: Recu) -> set[int]:
    """Totaux possibles depuis une base : taxe incluse ou non, autres frais ajoutés ou non."""
    socle = base - abs(recu.remise or 0) + (recu.service or 0)
    return {
        socle + taxe + autres
        for taxe in (0, recu.taxe or 0)
        for autres in (0, recu.autres_frais or 0)
    }


def sommes_articles(articles: list[Article]) -> set[int]:
    """Sommes possibles des lignes : sous-articles et remises comptés à part ou déjà inclus."""
    lignes = sum(a.prix or 0 for a in articles)
    sous_lignes = sum(s.prix or 0 for a in articles for s in a.sous_articles)
    remises = sum(abs(a.remise or 0) for a in articles)
    return {lignes + s - r for s in (0, sous_lignes) for r in (0, remises)}


# contrôles


def controler(recu: Recu) -> list[Alerte]:
    """Contrôles applicables au reçu ; un montant absent rend le contrôle inapplicable."""
    alertes: list[Alerte] = []
    total, sous_total = recu.total, recu.sous_total
    if total is not None and sous_total is not None:
        alertes += verifier(
            "totaux",
            "le sous-total, les frais et la remise ne donnent pas le total",
            total,
            ajustes(sous_total, recu),
        )

    if recu.articles and all(a.prix is not None for a in recu.articles):
        sommes = sommes_articles(recu.articles)
        if sous_total is not None:
            alertes += verifier(
                "articles", "la somme des articles ne donne pas le sous-total", sous_total, sommes
            )
        elif total is not None:
            alertes += verifier(
                "articles",
                "la somme des articles ne donne pas le total",
                total,
                {t for s in sommes for t in ajustes(s, recu)},
            )

    paiements = [recu.especes, recu.carte, recu.paiement_electronique]
    if total is not None and any(p is not None for p in paiements):
        verse = sum(p or 0 for p in paiements)
        # sans monnaie rendue sur le reçu, payer plus que le total reste normal
        if recu.rendu is not None or verse < total:
            alertes += verifier(
                "paiement",
                "le paiement moins la monnaie rendue ne donne pas le total",
                total,
                {verse - (recu.rendu or 0)},
            )
    return alertes
