"""Schéma JSON de la réponse de l'élève, pour le décodage contraint de llama.cpp.

Il reprend exactement la forme des cibles d'entraînement : JSON compact, clés dans l'ordre du
schéma Pydantic, clés vides omises, valeurs en chaînes, aucune clé inconnue. llama.cpp le
convertit en grammaire GBNF : chaque token généré doit garder la réponse conforme.
"""

import json
from typing import Any

from pydantic import BaseModel

from receipt_distill.schema import ArticleBrut, ExtractionBrute, SousArticleBrut

CHAINE: dict[str, Any] = {"type": "string"}


# schéma


def objet(
    modele: type[BaseModel], proprietes: dict[str, Any], requises: list[str]
) -> dict[str, Any]:
    """Objet JSON aux clés dans l'ordre du modèle Pydantic, sans clé supplémentaire."""
    if list(proprietes) != list(modele.model_fields):
        raise ValueError(f"clés de {modele.__name__} différentes du modèle Pydantic")
    return {
        "type": "object",
        "properties": proprietes,
        "required": requises,
        "additionalProperties": False,
    }


def schema_reponse() -> dict[str, Any]:
    """Schéma de la réponse : seule la liste des articles est obligatoire."""
    sous_article = objet(SousArticleBrut, dict.fromkeys(SousArticleBrut.model_fields, CHAINE), [])
    champs_article: dict[str, Any] = dict.fromkeys(ArticleBrut.model_fields, CHAINE)
    champs_article["sous_articles"] = {"type": "array", "items": sous_article}
    article = objet(ArticleBrut, champs_article, [])
    champs: dict[str, Any] = dict.fromkeys(ExtractionBrute.model_fields, CHAINE)
    champs["articles"] = {"type": "array", "items": article}
    return objet(ExtractionBrute, champs, ["articles"])


# conformité, vérifiée en Python (mêmes règles que la grammaire, ordre des clés compris)


def _conforme(valeur: Any, schema: dict[str, Any]) -> bool:
    """Valeur conforme au schéma : types, clés connues, requises présentes, ordre respecté."""
    if schema["type"] == "string":
        return isinstance(valeur, str)
    if schema["type"] == "array":
        return isinstance(valeur, list) and all(_conforme(v, schema["items"]) for v in valeur)
    if not isinstance(valeur, dict):
        return False
    ordre = list(schema["properties"])
    if any(c not in ordre for c in valeur) or any(c not in valeur for c in schema["required"]):
        return False
    rangs = [ordre.index(c) for c in valeur]
    return rangs == sorted(rangs) and all(
        _conforme(v, schema["properties"][c]) for c, v in valeur.items()
    )


def conforme(reponse: str) -> bool:
    """La réponse est un JSON que la grammaire aurait pu produire."""
    try:
        donnee = json.loads(reponse)
    except json.JSONDecodeError:
        return False
    return _conforme(donnee, schema_reponse())
