"""Lecture des prédictions et appariement des articles prédits aux articles vrais."""

import re
from typing import Any

from pydantic import ValidationError
from scipy.optimize import linear_sum_assignment

from receipt_distill.donnees.normalisation import depuis_cord, normaliser
from receipt_distill.schema import Article, ExtractionBrute, Recu

# sous-champs comparés pour chaque article (les sous-articles comptent dans « reçu correct »)
CHAMPS_ARTICLE = ("nom", "quantite", "prix_unitaire", "prix", "remise")


# lecture


def extraire_json(reponse: str) -> str:
    """Isole l'objet JSON d'une réponse (bloc ```json, texte autour) : de la 1re '{' à la dernière '}'."""
    debut, fin = reponse.find("{"), reponse.rfind("}")
    return reponse[debut : fin + 1] if 0 <= debut < fin else reponse


def lire_prediction(reponse: str) -> tuple[ExtractionBrute | None, bool]:
    """Extraction brute lue dans la réponse (None si invalide) ; vrai si lue sans nettoyage."""
    try:
        return ExtractionBrute.model_validate_json(reponse), True
    except ValidationError:
        pass
    try:
        return ExtractionBrute.model_validate_json(extraire_json(reponse)), False
    except ValidationError:
        return None, False


def verite(gt: dict[str, Any]) -> tuple[ExtractionBrute, Recu]:
    """Extraction brute et reçu normalisé attendus, à partir du gt_parse CORD."""
    brut, _ = depuis_cord(gt)
    return brut, normaliser(brut)[0]


# comparaison des noms


def nom_souple(nom: str | None) -> str | None:
    """Nom sans distinction de casse ni d'espaces multiples ('Nasi  PUTIH' -> 'nasi putih')."""
    return None if nom is None else re.sub(r"\s+", " ", nom).strip().casefold()


# appariement des articles


def score(predit: Article, vrai: Article) -> int:
    """Nombre de sous-champs identiques, en ignorant ceux qui sont nuls des deux côtés."""
    return sum(
        getattr(predit, c) == getattr(vrai, c)
        and (getattr(predit, c) is not None or getattr(vrai, c) is not None)
        for c in CHAMPS_ARTICLE
    )


def apparier(predits: list[Article], vrais: list[Article]) -> list[tuple[int, int]]:
    """Paires (i prédit, j vrai) qui maximisent les sous-champs communs (algorithme hongrois).

    Une paire sans aucun sous-champ commun n'est pas gardée : ces articles restent non appariés.
    """
    if not predits or not vrais:
        return []
    scores = [[score(p, v) for v in vrais] for p in predits]
    lignes, colonnes = linear_sum_assignment(scores, maximize=True)
    return [(int(i), int(j)) for i, j in zip(lignes, colonnes, strict=True) if scores[i][j] > 0]
