"""Tests de la reconstruction du texte OCR de CORD et de l'écriture des fichiers."""

import json
from pathlib import Path

from receipt_distill.donnees.cord import ecrire_jsonl, texte_ocr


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


def test_enregistrement_et_relecture(tmp_path) -> None:
    """Un enregistrement garde l'identifiant, le texte, la vérité et les lignes annotées."""
    from receipt_distill.donnees.cord import charger, enregistrement

    gt = {
        "gt_parse": {"total": {"total_price": "75,000"}},
        "valid_line": [
            {
                "category": "total.total_price",
                "words": [_mot("TOTAL", 1, 10, 5), _mot("75,000", 1, 90, 5)],
            }
        ],
    }
    rec = enregistrement(gt, "train", 7)
    assert rec["id"] == "train-007"
    assert rec["texte"] == "TOTAL 75,000"
    assert rec["lignes"] == [{"categorie": "total.total_price", "texte": "TOTAL 75,000"}]

    (tmp_path / "train.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert charger(tmp_path, "train") == [rec]


def test_ecrire_jsonl(tmp_path: Path) -> None:
    """Un reçu par ligne, relu à l'identique ; empreinte stable pour un même contenu."""
    recus = [{"id": "a", "texte": "NASI"}, {"id": "b", "texte": "ÉTÉ"}]
    infos = ecrire_jsonl(tmp_path / "x.jsonl", recus)
    assert infos["recus"] == 2
    lignes = (tmp_path / "x.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(ligne) for ligne in lignes] == recus
    assert ecrire_jsonl(tmp_path / "y.jsonl", recus)["sha256"] == infos["sha256"]
