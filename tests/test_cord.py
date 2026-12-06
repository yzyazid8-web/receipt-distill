"""Tests de la reconstruction du texte OCR de CORD."""

from receipt_distill.donnees.cord import texte_ocr


def _mot(texte: str, ligne: int, x: int, y: int) -> dict:
    """Construit un mot annoté minimal au format CORD."""
    return {"text": texte, "row_id": ligne, "quad": {"x1": x, "y1": y}}


def test_ordre_des_lignes_et_des_mots() -> None:
    """Les lignes sont triées de haut en bas et les mots de gauche à droite."""
    gt = {
        "valid_line": [
            {"words": [_mot("75,000", 2, 300, 50), _mot("TOTAL", 2, 10, 52)]},
            {"words": [_mot("Nasi", 1, 10, 10), _mot("Goreng", 1, 60, 11)]},
        ]
    }
    assert texte_ocr(gt) == "Nasi Goreng\nTOTAL 75,000"
