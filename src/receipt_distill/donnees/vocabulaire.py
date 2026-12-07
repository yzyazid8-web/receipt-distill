"""Vocabulaire du générateur synthétique, tiré uniquement de CORD train."""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from receipt_distill.donnees.normalisation import CHAMPS_CORD, depuis_cord, montant, quantite

# catégorie de ligne CORD -> champ du schéma (ex. 'sub_total.tax_price' -> 'taxe')
CATEGORIES = {
    f"{section}.{cle}": champ for champ, (section, cles) in CHAMPS_CORD.items() for cle in cles
}

# styles d'écriture des montants, du plus au moins précis
STYLES = {
    "9,999.99": r"\d{1,3}(?:,\d{3})*\.\d{2}",
    "9.999,99": r"\d{1,3}(?:\.\d{3})*,\d{2}",
    "9,999": r"\d{1,3}(?:,\d{3})+",
    "9.999": r"\d{1,3}(?:\.\d{3})+",
    "9999": r"\d{4,}",
}


@dataclass
class Vocabulaire:
    """Ce que le générateur tire au hasard, avec les fréquences observées dans CORD train."""

    articles: list[tuple[str, int]]  # (nom, prix unitaire)
    sous_articles: list[tuple[str, int | None]]  # (nom, prix ; None si non imprimé)
    libelles: dict[str, Counter[str]]  # champ → libellés imprimés devant la valeur
    styles_montant: Counter[str]  # style du total, un par reçu
    taux_rp: float  # part des reçus dont les montants portent « Rp »
    formes_quantite: Counter[str]  # ex. '9', 'x9', '9 x'
    nombre_articles: Counter[int]  # nombre d'articles par reçu
    taux_champs: dict[str, float]  # part des reçus où chaque champ est présent
    taux_prix_unitaire: float  # part des articles dont le prix unitaire est imprimé
    taux_sous_articles: float  # part des reçus qui ont au moins un sous-article


# lecture des formes


def libelle(ligne: str, valeur: str) -> str | None:
    """Libellé d'une ligne annotée : son texte sans la valeur ('TOTAL 20,000' -> 'TOTAL')."""
    position = ligne.rfind(valeur)
    if position < 0:
        return None
    reste = (ligne[:position] + ligne[position + len(valeur) :]).strip(" :")
    return reste or None


def style_montant(texte: str | None) -> str | None:
    """Style d'écriture d'un montant ('25.000' -> '9.999') ; None s'il est ambigu (ex. '500')."""
    if texte is None:
        return None
    s = re.sub(r"[^\d.,]", "", texte).strip(".,")
    return next((nom for nom, motif in STYLES.items() if re.fullmatch(motif, s)), None)


def forme_quantite(texte: str) -> str:
    """Forme d'une quantité, nombres remplacés par 9 ('x2' → 'x9', '1 X' -> '9 X')."""
    return re.sub(r"\d+(?:[.,]\d+)?", "9", texte.strip())


def prix_unitaire(prix_u: str | None, prix: str | None, qte: str | None) -> int | None:
    """Prix d'une unité : imprimé, sinon prix de la ligne / quantité si la division tombe juste."""
    if (pu := montant(prix_u)) and pu > 0:
        return pu
    total, q = montant(prix), quantite(qte)
    if total and total > 0 and q and q == int(q) and total % int(q) == 0:
        return total // int(q)
    return None


# construction


def construire(recus: list[dict[str, Any]]) -> Vocabulaire:
    """Construit le vocabulaire ; refuse tout reçu qui n'est pas de CORD train (pas de fuite)."""
    if any(r["partie"] != "train" for r in recus):
        raise ValueError("le vocabulaire ne doit venir que de CORD train")

    articles, sous_articles = [], []
    libelles: dict[str, Counter[str]] = {champ: Counter() for champ in CHAMPS_CORD}
    styles, formes, nombres = Counter[str](), Counter[str](), Counter[int]()
    presences = Counter[str]()
    avec_rp = avec_sous = imprimes = total_articles = 0

    for r in recus:
        brut, _ = depuis_cord(r["gt_parse"])
        nombres[len(brut.articles)] += 1
        for a in brut.articles:
            total_articles += 1
            imprimes += a.prix_unitaire is not None
            if a.quantite:
                formes[forme_quantite(a.quantite)] += 1
            if a.nom and (pu := prix_unitaire(a.prix_unitaire, a.prix, a.quantite)):
                articles.append((a.nom, pu))
            sous_articles += [(s.nom, montant(s.prix)) for s in a.sous_articles if s.nom]
        avec_sous += any(a.sous_articles for a in brut.articles)

        for champ in CHAMPS_CORD:
            presences[champ] += getattr(brut, champ) is not None
        if style := style_montant(brut.total):
            styles[style] += 1
        avec_rp += bool(brut.total and "rp" in brut.total.lower())

        # libellés : texte des lignes annotées, valeur retirée
        for ligne in r["lignes"]:
            cible = CATEGORIES.get(ligne["categorie"])
            valeur = getattr(brut, cible) if cible else None
            if cible and valeur and (lib := libelle(ligne["texte"], valeur)):
                libelles[cible][lib] += 1

    n = len(recus)
    return Vocabulaire(
        articles=articles,
        sous_articles=sous_articles,
        libelles=libelles,
        styles_montant=styles,
        taux_rp=avec_rp / n,
        formes_quantite=formes,
        nombre_articles=nombres,
        taux_champs={champ: presences[champ] / n for champ in CHAMPS_CORD},
        taux_prix_unitaire=imprimes / max(total_articles, 1),
        taux_sous_articles=avec_sous / n,
    )
