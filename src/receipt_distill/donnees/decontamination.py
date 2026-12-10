"""Décontamination : retirer de l'entraînement les reçus qui sont la même commande qu'un reçu évalué."""

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from receipt_distill.schema import ExtractionBrute

SEUIL_NOMS = 0.9  # similarité minimale des noms d'articles pour parler de même commande

# comparaison de deux reçus


def chiffres(valeur: str | None) -> str:
    """Chiffres seuls d'un montant : « Rp 30.000 » et « 30,000 » deviennent « 30000 »."""
    return re.sub(r"\D", "", valeur or "")


def signature(extraction: ExtractionBrute) -> tuple[str, tuple[str, ...]]:
    """Total et prix des articles : deux reçus de même commande ont la même signature."""
    return chiffres(extraction.total), tuple(sorted(chiffres(a.prix) for a in extraction.articles))


def noms(extraction: ExtractionBrute) -> str:
    """Noms des articles en minuscules, dans l'ordre du reçu."""
    return " | ".join((a.nom or "").lower() for a in extraction.articles)


def similarite(a: str, b: str) -> float:
    """Similarité au caractère, entre 0 et 1, robuste aux petites erreurs d'OCR."""
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def origine(id_exemple: str) -> str:
    """Reçu d'origine d'un exemple : une copie bruitée renvoie à son original."""
    return id_exemple.removesuffix("-b")


# recherche des jumeaux


def jumeaux(
    evaluation: dict[str, tuple[str, ExtractionBrute]],
    entrainement: dict[str, tuple[str, ExtractionBrute]],
    seuil: float = SEUIL_NOMS,
) -> list[dict[str, Any]]:
    """Paires (évaluation, entraînement) de même commande : mêmes montants, noms proches.

    Les reçus sont indexés par signature : on ne compare les noms qu'entre reçus aux mêmes
    montants, ce qui évite de comparer toutes les paires.
    """
    index: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for id_ent, (_, extraction) in entrainement.items():
        index.setdefault(signature(extraction), []).append(id_ent)

    paires = []
    for id_eval, (texte, extraction) in evaluation.items():
        noms_eval = noms(extraction)
        if not noms_eval.strip(" |"):
            continue  # sans nom d'article, rien ne permet de reconnaître la commande
        for id_ent in index.get(signature(extraction), []):
            texte_ent, extraction_ent = entrainement[id_ent]
            proximite = similarite(noms_eval, noms(extraction_ent))
            if proximite >= seuil:
                paires.append(
                    {
                        "evaluation": id_eval,
                        "entrainement": id_ent,
                        "noms": round(proximite, 3),
                        "texte": round(similarite(texte, texte_ent), 3),
                    }
                )
    return paires


# retrait


def decontaminer(
    distillation: list[dict[str, str]],
    reference: list[dict[str, str]],
    evaluation: dict[str, tuple[str, ExtractionBrute]],
    seuil: float = SEUIL_NOMS,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Retire des deux variantes les reçus d'origine qui ont un jumeau évalué, et leurs copies.

    Les montants et les noms sont lus dans les cibles de référence : les deux variantes ont les
    mêmes textes, elles perdent donc exactement les mêmes exemples.
    """
    entrainement = {
        e["id"]: (e["texte"], ExtractionBrute.model_validate_json(e["cible"])) for e in reference
    }
    paires = jumeaux(evaluation, entrainement, seuil)
    origines = {origine(p["entrainement"]) for p in paires}
    retires = [e for e in reference if origine(e["id"]) in origines]
    bilan = {
        "seuil_noms": seuil,
        "evaluation_touches": len({p["evaluation"] for p in paires}),
        "origines_retirees": sorted(origines),
        "exemples_retires": dict(Counter(e["source"] for e in retires)),
        "paires": paires,
    }

    def garder(exemples: list[dict[str, str]]) -> list[dict[str, str]]:
        return [e for e in exemples if origine(e["id"]) not in origines]

    return garder(distillation), garder(reference), bilan
