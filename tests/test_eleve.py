"""Tests de la consigne et du format de réponse de l'élève."""

import re

from receipt_distill.eleve import CONSIGNE, cible
from receipt_distill.schema import ArticleBrut, ExtractionBrute, SousArticleBrut


def test_consigne_liste_les_cles_dans_l_ordre_du_schema():
    cles = re.findall(r"[a-z_]+", CONSIGNE.split("Clés, dans cet ordre :")[1].split(".")[0])
    attendues = [
        "articles",
        *ArticleBrut.model_fields,
        *SousArticleBrut.model_fields,
        *[c for c in ExtractionBrute.model_fields if c != "articles"],
    ]
    mots_du_schema = [c for c in cles if c in attendues]
    # chaque clé du schéma apparaît, et l'ordre des champs du reçu est respecté
    assert set(attendues) <= set(mots_du_schema)
    champs = [c for c in mots_du_schema if c in ExtractionBrute.model_fields][-10:]
    assert champs == [c for c in ExtractionBrute.model_fields if c != "articles"]


def test_cible_omet_les_null_et_les_listes_vides():
    extraction = ExtractionBrute.model_validate(
        {
            "articles": [
                {"nom": "Kopi", "quantite": "1", "prix": "25,000", "sous_articles": []},
                {"nom": "Teh", "sous_articles": [{"nom": "Less Ice"}]},
            ],
            "total": "25,000",
            "taxe": None,
        }
    )
    assert cible(extraction) == (
        '{"articles":[{"nom":"Kopi","quantite":"1","prix":"25,000"},'
        '{"nom":"Teh","sous_articles":[{"nom":"Less Ice"}]}],"total":"25,000"}'
    )


def test_cible_relue_a_l_identique():
    extraction = ExtractionBrute.model_validate(
        {"articles": [{"nom": "Kopi", "prix": "25,000"}], "especes": "50,000"}
    )
    assert ExtractionBrute.model_validate_json(cible(extraction)) == extraction


def test_cible_garde_une_liste_d_articles_vide():
    assert cible(ExtractionBrute(articles=[])) == '{"articles":[]}'
