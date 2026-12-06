"""Reconstruction du texte OCR d'un reçu CORD à partir de ses mots annotés."""

from collections import defaultdict
from typing import Any


def texte_ocr(ground_truth: dict[str, Any]) -> str:
    """Rassemble les mots par ligne (row_id), de haut en bas puis de gauche à droite."""
    lignes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for groupe in ground_truth["valid_line"]:
        for mot in groupe["words"]:
            lignes[mot["row_id"]].append(mot)

    # ordre vertical : position haute moyenne de la ligne ; ordre horizontal : bord gauche du mot
    def haut(mots: list[dict[str, Any]]) -> float:
        return sum(m["quad"]["y1"] for m in mots) / len(mots)

    rangees = sorted(lignes.values(), key=haut)
    return "\n".join(
        " ".join(m["text"] for m in sorted(mots, key=lambda m: m["quad"]["x1"])) for mots in rangees
    )
