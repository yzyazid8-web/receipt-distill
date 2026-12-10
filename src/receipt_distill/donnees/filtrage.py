"""Filtrage des étiquettes du professeur avant l'entraînement."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from receipt_distill.schema import ExtractionBrute

# lecture du cache


def charger_etiquettes(dossier: Path) -> list[dict[str, Any]]:
    """Enregistrements du cache du professeur, triés par identifiant."""
    return [
        json.loads(chemin.read_text(encoding="utf-8")) for chemin in sorted(dossier.glob("*.json"))
    ]


# contrôle des valeurs


def valeurs(extraction: ExtractionBrute) -> Iterator[tuple[str, str]]:
    """Valeurs non nulles de l'extraction, avec leur chemin (ex. 'articles.prix')."""
    for article in extraction.articles:
        for cle, valeur in article:
            if cle == "sous_articles":
                for sous_article in valeur:
                    for sous_cle, sous_valeur in sous_article:
                        if sous_valeur is not None:
                            yield f"sous_articles.{sous_cle}", sous_valeur
            elif valeur is not None:
                yield f"articles.{cle}", valeur
    for cle, valeur in extraction:
        if cle != "articles" and valeur is not None:
            yield cle, valeur


def compacter(texte: str) -> str:
    """Retire tous les blancs : un nom d'article peut s'étaler sur deux lignes du reçu."""
    return re.sub(r"\s+", "", texte)


def valeurs_absentes(extraction: ExtractionBrute, texte: str) -> list[tuple[str, str]]:
    """Valeurs de l'extraction introuvables dans le texte du reçu (inventées par le modèle)."""
    texte_compact = compacter(texte)
    return [(chemin, v) for chemin, v in valeurs(extraction) if compacter(v) not in texte_compact]


# filtrage


def filtrer(
    etiquettes: list[dict[str, Any]], textes: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Garde les étiquettes valides dont chaque valeur figure dans le texte ; renvoie aussi le bilan."""
    gardees = []
    invalides = []
    absentes = {}
    for etiquette in etiquettes:
        if etiquette["extraction"] is None:
            invalides.append(etiquette["id"])
            continue
        extraction = ExtractionBrute.model_validate(etiquette["extraction"])
        if manquantes := valeurs_absentes(extraction, textes[etiquette["id"]]):
            absentes[etiquette["id"]] = [list(m) for m in manquantes]
            continue
        gardees.append({"id": etiquette["id"], "extraction": extraction})
    bilan = {
        "etiquettes": len(etiquettes),
        "gardees": len(gardees),
        "invalides": invalides,
        "valeurs_absentes": absentes,
    }
    return gardees, bilan
