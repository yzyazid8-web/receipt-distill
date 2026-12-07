"""Fonctions d'exploration des annotations brutes de CORD (avant toute normalisation)."""

import re
from collections.abc import Iterator
from typing import Any

# champs des sections fixes du reçu (hors articles), chemin CORD
CHAMPS_TOTAUX = (
    "sub_total.subtotal_price",
    "sub_total.discount_price",
    "sub_total.service_price",
    "sub_total.othersvc_price",
    "sub_total.tax_price",
    "sub_total.etc",
    "total.total_price",
    "total.total_etc",
    "total.cashprice",
    "total.changeprice",
    "total.creditcardprice",
    "total.emoneyprice",
    "total.menutype_cnt",
    "total.menuqty_cnt",
)


def feuilles(x: Any, chemin: str = "") -> Iterator[tuple[str, str]]:
    """Parcourt un gt_parse et renvoie chaque (chemin, valeur), les listes sont traversées."""
    if isinstance(x, dict):
        for cle, val in x.items():
            yield from feuilles(val, f"{chemin}.{cle}" if chemin else cle)
    elif isinstance(x, list):
        for val in x:
            yield from feuilles(val, chemin)
    else:
        yield chemin, str(x)


def en_liste(x: Any) -> list[Any]:
    """Renvoie x tel quel s'il est une liste, sinon une liste d'un élément (vide si absent)."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def articles(gt: dict[str, Any]) -> list[dict[str, Any]]:
    """Articles du reçu, toujours sous forme de liste."""
    return [a for a in en_liste(gt.get("menu")) if isinstance(a, dict)]


def valeur(gt: dict[str, Any], chemin: str) -> str | None:
    """Première valeur d'un champ de section (ex. 'total.total_price'), ou None si absent."""
    section, cle = chemin.split(".")
    for bloc in en_liste(gt.get(section)):
        if isinstance(bloc, dict) and cle in bloc:
            vals = en_liste(bloc[cle])
            return str(vals[0]) if vals else None
    return None


def motif(texte: str) -> str:
    """Forme d'une valeur : chiffres → 9, lettres → a ; ex. '1,346,000' → '9,999,999'."""
    return re.sub(r"[^\W\d_]", "a", re.sub(r"\d", "9", texte))


def montant_naif(texte: str | None) -> int | None:
    """Lecture naïve d'un montant : tous les chiffres, signe moins s'il y en a un."""
    if texte is None:
        return None
    chiffres = re.sub(r"\D", "", texte)
    if not chiffres:
        return None
    return -int(chiffres) if "-" in texte else int(chiffres)


def controles(gt: dict[str, Any]) -> dict[str, bool | None]:
    """Controles arithmétiques sur la vérité ; None si un montant nécessaire est absent."""
    prix = [montant_naif(str(en_liste(a.get("price"))[0])) for a in articles(gt) if a.get("price")]
    sous_total = montant_naif(valeur(gt, "sub_total.subtotal_price"))
    total = montant_naif(valeur(gt, "total.total_price"))
    especes = montant_naif(valeur(gt, "total.cashprice"))
    rendu = montant_naif(valeur(gt, "total.changeprice"))

    def ajouts() -> int:
        noms = ("tax_price", "service_price", "othersvc_price", "etc")
        bruts = [montant_naif(valeur(gt, f"sub_total.{n}")) for n in noms]
        remise = montant_naif(valeur(gt, "sub_total.discount_price")) or 0
        return sum(b for b in bruts if b is not None) - abs(remise)

    ok_prix = [p for p in prix if p is not None]
    # le rendu est parfois noté négatif (« -16,000 ») : on compare sa valeur absolue
    ok_rendu = None
    if especes is not None and total is not None and rendu is not None:
        ok_rendu = especes - total == abs(rendu)
    return {
        "articles_eq_sous_total": (
            sum(ok_prix) == sous_total if ok_prix and sous_total is not None else None
        ),
        "sous_total_plus_ajouts_eq_total": (
            sous_total + ajouts() == total if sous_total is not None and total is not None else None
        ),
        "especes_moins_total_eq_rendu": ok_rendu,
    }


def cause_ecart_articles(gt: dict[str, Any]) -> str | None:
    """Explique un écart entre somme des articles et sous-total ; None s'il n'y a pas d'écart."""
    if controles(gt)["articles_eq_sous_total"] is not False:
        return None

    def premier(article: dict[str, Any], cle: str) -> int:
        return montant_naif(str(en_liste(article[cle])[0])) or 0 if article.get(cle) else 0

    somme = sum(premier(a, "price") for a in articles(gt))
    remises = sum(abs(premier(a, "discountprice")) for a in articles(gt))
    if remises and somme - remises == montant_naif(valeur(gt, "sub_total.subtotal_price")):
        return "remises par article"
    if somme == montant_naif(valeur(gt, "total.total_price")):
        return "prix TTC (somme = total)"
    return "autre"
