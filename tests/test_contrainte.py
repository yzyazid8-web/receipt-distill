"""Tests du schéma de la réponse (décodage contraint)."""

import json
from pathlib import Path

import pytest

from receipt_distill.contrainte import conforme, schema_reponse
from receipt_distill.schema import ExtractionBrute

ENTRAINEMENT = Path("data/entrainement")


def test_schema_suit_l_ordre_du_modele() -> None:
    """Clés dans l'ordre de ExtractionBrute ; seuls les articles sont obligatoires."""
    schema = schema_reponse()
    assert list(schema["properties"]) == list(ExtractionBrute.model_fields)
    assert schema["required"] == ["articles"]
    assert schema["additionalProperties"] is False
    article = schema["properties"]["articles"]["items"]
    assert list(article["properties"])[-1] == "sous_articles"


def test_reponses_acceptees() -> None:
    """Clés omises, liste d'articles vide, sous-articles : tout cela reste conforme."""
    assert conforme('{"articles":[]}')
    assert conforme('{"articles":[{"nom":"TEH","prix":"5,000"}],"total":"5,000"}')
    assert conforme('{"articles":[{"nom":"NASI","sous_articles":[{"nom":"PEDAS"}]}],"rendu":"0"}')


@pytest.mark.parametrize(
    "reponse",
    [
        '{"total":"5,000"}',  # articles manquants
        '{"articles":[],"discount":"1,000"}',  # clé inventée
        '{"articles":[],"total":"5,000","sous_total":"5,000"}',  # ordre inversé
        '{"articles":[{"prix":"5,000","nom":"TEH"}]}',  # ordre inversé dans un article
        '{"articles":[{"nom":"TEH","prix":5000}]}',  # montant en nombre
        '{"articles":[],"total":null}',  # null au lieu d'une clé omise
        '{"articles":[]',  # JSON tronqué
    ],
)
def test_reponses_refusees(reponse: str) -> None:
    """Tout ce que la grammaire interdit est refusé."""
    assert not conforme(reponse)


@pytest.mark.skipif(not ENTRAINEMENT.exists(), reason="jeu d'entraînement absent")
def test_toutes_les_cibles_sont_conformes() -> None:
    """La grammaire n'interdit aucune réponse apprise : sinon elle bloquerait des réponses justes."""
    for nom in ("distillation", "reference", "validation"):
        with (ENTRAINEMENT / f"{nom}.jsonl").open(encoding="utf-8") as f:
            for ligne in f:
                exemple = json.loads(ligne)
                assert conforme(exemple["cible"]), exemple["id"]
