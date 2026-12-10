"""Schéma des reçus : extraction brute (produite par le modèle) et reçu normalisé."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    """Base commune : aucune clé inconnue acceptée."""

    model_config = ConfigDict(extra="forbid")


# extraction brute : les valeurs sont recopiées telles qu'elles sont écrites sur le reçu


class SousArticleBrut(Strict):
    """Précision rattachée à un article (cuisson, supplément…), telle qu'écrite."""

    nom: str | None = Field(default=None, description="Libellé du sous-article")
    quantite: str | None = Field(
        default=None, description="Quantité telle qu'écrite, ex. '1' ou '2 x'"
    )
    prix: str | None = Field(
        default=None, description="Montant de la ligne tel qu'écrit, ex. '5,000'"
    )


class ArticleBrut(Strict):
    """Ligne d'article, valeurs recopiées telles qu'écrites."""

    nom: str | None = Field(default=None, description="Libellé de l'article")
    quantite: str | None = Field(
        default=None, description="Quantité telle qu'écrite, ex. '2', '2 x', '0.25'"
    )
    prix_unitaire: str | None = Field(
        default=None, description="Prix d'une unité s'il est imprimé, tel qu'écrit, ex. '@20.000'"
    )
    prix: str | None = Field(
        default=None,
        description="Montant total de la ligne (quantité x prix unitaire), tel qu'écrit",
    )
    remise: str | None = Field(
        default=None, description="Remise propre à cet article, telle qu'écrite"
    )
    sous_articles: list[SousArticleBrut] = Field(
        default_factory=list,
        description="Sous-lignes rattachées à l'article ; liste vide s'il n'y en a pas",
    )


class ExtractionBrute(Strict):
    """Sortie du modèle ; une clé absente vaut null (liste vide pour les sous-articles)."""

    articles: list[ArticleBrut] = Field(description="Articles du reçu, dans l'ordre du reçu")
    sous_total: str | None = Field(default=None, description="Sous-total avant taxe et service")
    remise: str | None = Field(default=None, description="Remise globale sur le reçu")
    service: str | None = Field(default=None, description="Frais de service")
    taxe: str | None = Field(default=None, description="Taxe (ex. PB1, PPN, TAX)")
    autres_frais: str | None = Field(
        default=None, description="Autres montants du sous-total (arrondi, frais divers)"
    )
    total: str | None = Field(default=None, description="Total à payer")
    especes: str | None = Field(default=None, description="Montant payé en espèces")
    carte: str | None = Field(default=None, description="Montant payé par carte bancaire")
    paiement_electronique: str | None = Field(
        default=None, description="Montant payé par paiement électronique"
    )
    rendu: str | None = Field(default=None, description="Monnaie rendue")


# reçu normalisé : montants en roupies entières, quantités décimales


class SousArticle(Strict):
    """Sous-article normalisé."""

    nom: str | None
    quantite: float | None
    prix: int | None


class Article(Strict):
    """Article normalisé."""

    nom: str | None
    quantite: float | None
    prix_unitaire: int | None
    prix: int | None
    remise: int | None
    sous_articles: list[SousArticle]


class Recu(Strict):
    """Reçu normalisé, utilisé pour l'évaluation et renvoyé par l'API."""

    articles: list[Article]
    sous_total: int | None
    remise: int | None
    service: int | None
    taxe: int | None
    autres_frais: int | None
    total: int | None
    especes: int | None
    carte: int | None
    paiement_electronique: int | None
    rendu: int | None


def schema_json() -> dict[str, Any]:
    """JSON Schema de l'extraction brute, partagé par le professeur et le décodage contraint."""
    return ExtractionBrute.model_json_schema()
