"""Tests du filtrage des étiquettes du professeur."""

import json

from receipt_distill.donnees.filtrage import (
    charger_etiquettes,
    compacter,
    filtrer,
    valeurs,
    valeurs_absentes,
)
from receipt_distill.schema import ExtractionBrute

TEXTE = "1 Kopi Susu\nSudirman 25,000\nTOTAL 25,000\nCASH 50,000"


def extraction(**changements: object) -> ExtractionBrute:
    """Extraction cohérente avec TEXTE, modifiable champ par champ."""
    donnees = {
        "articles": [
            {
                "nom": "Kopi Susu Sudirman",
                "quantite": "1",
                "prix_unitaire": None,
                "prix": "25,000",
                "remise": None,
                "sous_articles": [],
            }
        ],
        "sous_total": None,
        "remise": None,
        "service": None,
        "taxe": None,
        "autres_frais": None,
        "total": "25,000",
        "especes": "50,000",
        "carte": None,
        "paiement_electronique": None,
        "rendu": None,
    }
    donnees.update(changements)
    return ExtractionBrute.model_validate(donnees)


# contrôle des valeurs


def test_valeurs_parcourt_articles_sous_articles_et_champs():
    sous = {"nom": "Ice", "quantite": None, "prix": "2,000"}
    e = extraction(
        articles=[
            {
                "nom": "Kopi",
                "quantite": None,
                "prix_unitaire": None,
                "prix": "25,000",
                "remise": None,
                "sous_articles": [sous],
            }
        ]
    )
    assert list(valeurs(e)) == [
        ("articles.nom", "Kopi"),
        ("articles.prix", "25,000"),
        ("sous_articles.nom", "Ice"),
        ("sous_articles.prix", "2,000"),
        ("total", "25,000"),
        ("especes", "50,000"),
    ]


def test_compacter_retire_espaces_et_retours_a_la_ligne():
    assert compacter("Kopi Susu\nSudirman \t1") == "KopiSusuSudirman1"


def test_nom_sur_deux_lignes_accepte():
    assert valeurs_absentes(extraction(), TEXTE) == []


def test_valeur_inventee_detectee():
    e = extraction(rendu="25,500")
    assert valeurs_absentes(e, TEXTE) == [("rendu", "25,500")]


def test_quantite_inventee_detectee():
    texte = TEXTE.replace("1 Kopi", "Kopi")
    assert valeurs_absentes(extraction(), texte) == [("articles.quantite", "1")]


# filtrage


def test_filtrer_ecarte_invalides_et_hallucinations():
    etiquettes = [
        {"id": "a", "extraction": extraction().model_dump()},
        {"id": "b", "extraction": None},
        {"id": "c", "extraction": extraction(total="99,000").model_dump()},
    ]
    gardees, bilan = filtrer(etiquettes, {"a": TEXTE, "b": TEXTE, "c": TEXTE})
    assert [g["id"] for g in gardees] == ["a"]
    assert isinstance(gardees[0]["extraction"], ExtractionBrute)
    assert bilan == {
        "etiquettes": 3,
        "gardees": 1,
        "invalides": ["b"],
        "valeurs_absentes": {"c": [["total", "99,000"]]},
    }


def test_charger_etiquettes_trie_par_identifiant(tmp_path):
    for i in ("train-002", "train-001"):
        (tmp_path / f"{i}.json").write_text(json.dumps({"id": i}), encoding="utf-8")
    assert [e["id"] for e in charger_etiquettes(tmp_path)] == ["train-001", "train-002"]
