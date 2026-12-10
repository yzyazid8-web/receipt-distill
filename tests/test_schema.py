"""Tests du schéma des reçus."""

import pytest
from pydantic import ValidationError

from receipt_distill.schema import ExtractionBrute, Recu, schema_json

VIDE = {
    "sous_total": None,
    "remise": None,
    "service": None,
    "taxe": None,
    "autres_frais": None,
    "total": None,
    "especes": None,
    "carte": None,
    "paiement_electronique": None,
    "rendu": None,
}

ARTICLE = {
    "nom": "THAI ICED TEA",
    "quantite": "2",
    "prix_unitaire": "@20.000",
    "prix": "40.000",
    "remise": None,
    "sous_articles": [],
}


def test_extraction_valide() -> None:
    """Une extraction complète, avec null pour les champs absents, est acceptée."""
    brut = ExtractionBrute.model_validate({"articles": [ARTICLE], **VIDE, "total": "40.000"})
    assert brut.articles[0].prix == "40.000"
    assert brut.taxe is None


def test_cle_absente_vaut_null() -> None:
    """Une clé absente vaut null (liste vide pour les sous-articles) ; articles reste obligatoire."""
    brut = ExtractionBrute.model_validate({"articles": [{"nom": "Ayam"}]})
    assert brut.rendu is None
    assert brut.articles[0].prix is None and brut.articles[0].sous_articles == []
    with pytest.raises(ValidationError, match="articles"):
        ExtractionBrute.model_validate({"total": "40.000"})


def test_cle_inconnue_refusee() -> None:
    """Une clé hors schéma (ex. inventée par le modèle) est refusée."""
    with pytest.raises(ValidationError, match="magasin"):
        ExtractionBrute.model_validate({"articles": [], **VIDE, "magasin": "X"})


def test_montant_brut_doit_etre_une_chaine() -> None:
    """Dans l'extraction brute, un montant est recopié tel qu'écrit, donc une chaîne."""
    with pytest.raises(ValidationError):
        ExtractionBrute.model_validate({"articles": [], **VIDE, "total": 40000})


def test_recu_normalise() -> None:
    """Le reçu normalisé porte des entiers et des quantités décimales."""
    article = {
        "nom": "Ayam",
        "quantite": 0.25,
        "prix_unitaire": None,
        "prix": 18000,
        "remise": None,
        "sous_articles": [],
    }
    recu = Recu.model_validate({"articles": [article], **VIDE, "total": 18000})
    assert recu.articles[0].quantite == 0.25


def test_schema_json_ordre_et_obligation() -> None:
    """Le JSON Schema garde l'ordre des champs ; seul articles est obligatoire."""
    schema = schema_json()
    assert list(schema["properties"]) == ["articles", *VIDE]
    assert schema["required"] == ["articles"]
    assert schema["additionalProperties"] is False
