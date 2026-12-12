"""Extraction d'un reçu : élève, contrôles, et repli facultatif vers le professeur."""

import asyncio
from collections.abc import AsyncIterator
from importlib.resources import files
from typing import Any, Literal

import groq
from pydantic import BaseModel, Field, ValidationError

from receipt_distill.donnees.normalisation import normaliser
from receipt_distill.professeur import etiqueter
from receipt_distill.schema import ExtractionBrute, Recu
from receipt_distill.service.controles import Alerte, controler
from receipt_distill.service.moteur import Generation, Moteur

# issue du repli : pas demandé ou inutile, réponse remplacée, réponse refusée, professeur injoignable
Repli = Literal["non", "remplace", "rejete", "indisponible"]


class ReponseInvalide(Exception):
    """L'élève n'a pas rendu un JSON complet et le repli n'a pas pu le remplacer."""


class Resultat(BaseModel):
    """Réponse du service pour un reçu."""

    recu: Recu = Field(description="Montants en nombres, quantités décimales")
    extraction: ExtractionBrute = Field(description="Valeurs recopiées telles qu'écrites")
    source: Literal["eleve", "professeur"]
    a_verifier: bool = Field(description="Au moins un contrôle arithmétique a échoué")
    alertes: list[Alerte]
    repli: Repli
    tokens_generes: int
    duree_moteur_ms: float = Field(description="Temps de calcul de l'élève, hors attente")


# professeur


def consigne_professeur() -> str:
    """Consigne évaluée du professeur, avec son reçu d'exemple."""
    ressource = files("receipt_distill") / "ressources" / "consigne_professeur.txt"
    return ressource.read_text(encoding="utf-8").removesuffix("\n")


class Professeur:
    """Appel au professeur chez Groq : le texte du reçu quitte alors le service."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.consigne = consigne_professeur()

    async def extraire(self, texte: str) -> ExtractionBrute | None:
        """Extraction du professeur, None si elle ne suit pas le schéma ; lève groq.GroqError."""
        recu = {"id": "", "texte": texte}
        # client synchrone, partagé avec l'étiquetage : exécuté hors de la boucle asyncio
        reponse = await asyncio.to_thread(etiqueter, self.client, self.consigne, recu)
        return ExtractionBrute.model_validate(reponse["extraction"]) if reponse["valide"] else None


# élève, contrôles, repli


def lire(texte: str) -> ExtractionBrute | None:
    """Réponse de l'élève validée par le schéma ; None si le JSON est tronqué."""
    try:
        return ExtractionBrute.model_validate_json(texte)
    except ValidationError:
        return None


async def demander_repli(
    professeur: Professeur | None, texte: str
) -> tuple[Repli, ExtractionBrute | None]:
    """Réponse du professeur, retenue seulement si elle passe elle-même les contrôles."""
    if professeur is None:
        return "indisponible", None
    try:
        extraction = await professeur.extraire(texte)
    except groq.GroqError:
        return "indisponible", None
    if extraction is None or controler(normaliser(extraction)[0]):
        return "rejete", None
    return "remplace", extraction


async def conclure(
    generation: Generation, texte: str, professeur: Professeur | None, repli: bool
) -> Resultat:
    """Contrôle la réponse de l'élève et, si elle est douteuse et si c'est demandé, se replie."""
    extraction = lire(generation.texte)
    source: Literal["eleve", "professeur"] = "eleve"
    alertes = controler(normaliser(extraction)[0]) if extraction else []
    issue: Repli = "non"
    if repli and (extraction is None or alertes):
        issue, remplacante = await demander_repli(professeur, texte)
        if remplacante is not None:
            extraction, source, alertes = remplacante, "professeur", []
    if extraction is None:
        raise ReponseInvalide("réponse du modèle incomplète : reçu probablement trop long")
    return Resultat(
        recu=normaliser(extraction)[0],
        extraction=extraction,
        source=source,
        a_verifier=bool(alertes),
        alertes=alertes,
        repli=issue,
        tokens_generes=generation.tokens_generes,
        duree_moteur_ms=round(generation.duree_ms, 1),
    )


async def extraire(
    moteur: Moteur, professeur: Professeur | None, texte: str, repli: bool
) -> Resultat:
    """Extraction complète d'un reçu."""
    return await conclure(await moteur.completer(texte), texte, professeur, repli)


async def extraire_flux(
    moteur: Moteur, professeur: Professeur | None, texte: str, repli: bool
) -> AsyncIterator[str | Resultat]:
    """Morceaux de la réponse de l'élève, puis le résultat contrôlé."""
    async for element in moteur.flux(texte):
        if isinstance(element, Generation):
            yield await conclure(element, texte, professeur, repli)
        else:
            yield element
