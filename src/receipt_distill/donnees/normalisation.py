"""Normalisation : annotations CORD → extraction brute → reçu normalisé."""

import re
from typing import Any

from receipt_distill.schema import (
    Article,
    ArticleBrut,
    ExtractionBrute,
    Recu,
    SousArticle,
    SousArticleBrut,
)

# correspondance champ du schéma (section CORD, clés CORD par ordre de priorité)
CHAMPS_CORD = {
    "sous_total": ("sub_total", ("subtotal_price",)),
    "remise": ("sub_total", ("discount_price",)),
    "service": ("sub_total", ("service_price",)),
    "taxe": ("sub_total", ("tax_price",)),
    "autres_frais": ("sub_total", ("etc", "othersvc_price")),
    "total": ("total", ("total_price",)),
    "especes": ("total", ("cashprice",)),
    "carte": ("total", ("creditcardprice",)),
    "paiement_electronique": ("total", ("emoneyprice",)),
    "rendu": ("total", ("changeprice",)),
}

# champs stockés en valeur positive : leur nom dit déjà ce qu'ils représentent
CHAMPS_POSITIFS = {"remise", "rendu"}


# lecture des valeurs


def montant(texte: str | None) -> int | None:
    """Convertit un montant écrit en roupies entières ; None si la forme est ambiguë."""
    if texte is None:
        return None
    negatif = "-" in texte
    # on ne garde que chiffres et séparateurs ; un séparateur en début ou en fin est du bruit
    s = re.sub(r"[^\d.,]", "", texte).strip(".,")
    if not s:
        return None
    # séparateur suivi d'un ou deux chiffres en fin : des décimales (centimes), arrondies
    centimes = 0
    if m := re.search(r"[.,](\d{1,2})$", s):
        centimes = int(m.group(1).ljust(2, "0"))
        s = s[: m.start()]
    # les séparateurs restants doivent délimiter des groupes de trois chiffres (milliers)
    groupes = re.split(r"[.,]", s)
    if not groupes[0] or any(len(g) != 3 for g in groupes[1:]):
        return None
    valeur = int("".join(groupes)) + (1 if centimes >= 50 else 0)
    return -valeur if negatif else valeur


def centimes_non_nuls(texte: str | None) -> bool:
    """Vrai si le montant porte des centimes différents de 00 (arrondis par `montant`)."""
    return bool(
        texte and re.search(r"[.,](?!0{1,2}$)\d{1,2}$", re.sub(r"[^\d.,]", "", texte).strip(".,"))
    )


def quantite(texte: str | None) -> float | None:
    """Extrait la quantité ('2 x', 'x2', '0.25' …) ; point ou virgule = séparateur décimal."""
    if texte is None:
        return None
    m = re.search(r"\d+(?:[.,]\d+)?", texte)
    return float(m.group().replace(",", ".")) if m else None


# CORD  extraction brute


def _premiere(valeur: Any, nom: str, journal: list[str]) -> str | None:
    """Première valeur d'un champ CORD (parfois une liste), en chaîne ; journalise les listes."""
    if isinstance(valeur, list):
        if len(valeur) > 1:
            journal.append(f"{nom} : {len(valeur)} valeurs, première gardée")
        valeur = valeur[0] if valeur else None
    return None if valeur is None else str(valeur)


def _en_liste(x: Any) -> list[Any]:
    """x en liste : tel quel si liste, [x] sinon, [] si absent."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _section(gt: dict[str, Any], nom: str) -> dict[str, Any]:
    """Section CORD ('sub_total', 'total') en dictionnaire, même si CORD l'écrit en liste."""
    fusion: dict[str, Any] = {}
    for bloc in _en_liste(gt.get(nom)):
        if isinstance(bloc, dict):
            for cle, val in bloc.items():
                fusion.setdefault(cle, val)
    return fusion


def depuis_cord(gt: dict[str, Any]) -> tuple[ExtractionBrute, list[str]]:
    """Construit l'extraction brute attendue à partir du gt_parse CORD, avec un journal."""
    journal: list[str] = []
    articles = []
    for i, a in enumerate(a for a in _en_liste(gt.get("menu")) if isinstance(a, dict)):
        sous = [
            SousArticleBrut(
                nom=_premiere(s.get("nm"), f"article {i} sous-article nom", journal),
                quantite=_premiere(s.get("cnt"), f"article {i} sous-article quantité", journal),
                prix=_premiere(s.get("price"), f"article {i} sous-article prix", journal),
            )
            for s in _en_liste(a.get("sub"))
            if isinstance(s, dict)
        ]
        articles.append(
            ArticleBrut(
                nom=_premiere(a.get("nm"), f"article {i} nom", journal),
                quantite=_premiere(a.get("cnt"), f"article {i} quantité", journal),
                prix_unitaire=_premiere(a.get("unitprice"), f"article {i} prix unitaire", journal),
                prix=_premiere(a.get("price"), f"article {i} prix", journal),
                remise=_premiere(a.get("discountprice"), f"article {i} remise", journal),
                sous_articles=sous,
            )
        )

    totaux: dict[str, str | None] = {}
    for champ, (section, cles) in CHAMPS_CORD.items():
        bloc = _section(gt, section)
        valeurs = [bloc[c] for c in cles if c in bloc]
        if len(valeurs) > 1:
            journal.append(f"{champ} : plusieurs clés CORD, première gardée")
        totaux[champ] = _premiere(valeurs[0], champ, journal) if valeurs else None
    return ExtractionBrute(articles=articles, **totaux), journal


# extraction brute  reçu normalisé


def normaliser(brut: ExtractionBrute) -> tuple[Recu, list[str]]:
    """Convertit les chaînes recopiées en nombres ; journalise ce qui n'a pas pu l'être."""
    journal: list[str] = []

    def lire(texte: str | None, nom: str, positif: bool = False) -> int | None:
        valeur = montant(texte)
        if texte is not None and valeur is None:
            journal.append(f"{nom} : montant illisible {texte!r}")
        if centimes_non_nuls(texte):
            journal.append(f"{nom} : centimes non nuls arrondis {texte!r}")
        return abs(valeur) if positif and valeur is not None else valeur

    def lire_qte(texte: str | None, nom: str) -> float | None:
        valeur = quantite(texte)
        if texte is not None and valeur is None:
            journal.append(f"{nom} : quantité illisible {texte!r}")
        return valeur

    articles = [
        Article(
            nom=a.nom,
            quantite=lire_qte(a.quantite, f"article {i} quantité"),
            prix_unitaire=lire(a.prix_unitaire, f"article {i} prix unitaire"),
            prix=lire(a.prix, f"article {i} prix"),
            remise=lire(a.remise, f"article {i} remise", positif=True),
            sous_articles=[
                SousArticle(
                    nom=s.nom,
                    quantite=lire_qte(s.quantite, f"article {i} sous-article quantité"),
                    prix=lire(s.prix, f"article {i} sous-article prix"),
                )
                for s in a.sous_articles
            ],
        )
        for i, a in enumerate(brut.articles)
    ]
    totaux = {
        champ: lire(getattr(brut, champ), champ, positif=champ in CHAMPS_POSITIFS)
        for champ in CHAMPS_CORD
    }
    return Recu(articles=articles, **totaux), journal
