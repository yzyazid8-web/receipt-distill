"""API du service : extraction d'un reçu, en une fois ou en flux, état du moteur et page de démo.

Lancement : uvicorn --factory receipt_distill.service.api:creer_app
Réglages : MOTEUR_URL (llama-server), GROQ_API_KEY (facultatif, active le repli), FILE_MAX.
Le texte des reçus n'est jamais journalisé.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import groq
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from receipt_distill.service.extraction import (
    Professeur,
    ReponseInvalide,
    Resultat,
    extraire,
    extraire_flux,
)
from receipt_distill.service.moteur import Moteur, MoteurIndisponible, TexteTropLong

TEXTE_MAX = 2_000  # caractères : trois fois le plus long reçu de CORD (627)

PAGE = Path(__file__).parent / "static" / "index.html"
SURVEILLANCE_S = 0.5  # délai entre deux vérifications de la présence du client
journal = logging.getLogger(__name__)
ERREURS: dict[type[Exception], int] = {
    MoteurIndisponible: 503,
    TexteTropLong: 413,
    ReponseInvalide: 502,
}


class Demande(BaseModel):
    """Texte OCR d'un reçu."""

    texte: str = Field(
        min_length=1, max_length=TEXTE_MAX, description="Texte OCR, une ligne par ligne"
    )
    repli: bool = Field(
        default=False,
        description="Si un contrôle échoue, envoie le reçu au professeur, chez un tiers (Groq)",
    )


class FilePleine(Exception):
    """Trop de requêtes attendent déjà."""


class ClientParti(Exception):
    """Le client a fermé la connexion avant la réponse."""


async def tant_que_present(requete: Request, travail: Coroutine[Any, Any, Resultat]) -> Resultat:
    """Résultat du travail, annulé si le client part : sa place dans la file se libère."""
    tache = asyncio.create_task(travail)
    try:
        while not (await asyncio.wait({tache}, timeout=SURVEILLANCE_S))[0]:
            if await requete.is_disconnected():
                raise ClientParti
        return tache.result()
    finally:
        if not tache.done():
            tache.cancel()
            await asyncio.wait({tache})


class FileAttente:
    """Une extraction à la fois (un seul slot dans llama-server), attente bornée."""

    def __init__(self, maximum: int) -> None:
        self.maximum = maximum  # requêtes admises, celle en cours comprise
        self.admises = 0
        self.verrou = asyncio.Lock()

    def verifier(self) -> None:
        """Refuse tout de suite plutôt que de faire attendre plusieurs minutes."""
        if self.admises >= self.maximum:
            raise FilePleine

    @asynccontextmanager
    async def tour(self) -> AsyncIterator[None]:
        """Attend son tour, puis le garde jusqu'à la sortie du bloc."""
        self.verifier()
        self.admises += 1
        try:
            async with self.verrou:
                yield
        finally:
            self.admises -= 1


def message(e: Exception) -> str:
    """Message pour l'appelant ; le détail d'une panne du moteur reste dans le journal."""
    if isinstance(e, MoteurIndisponible):
        journal.warning("moteur indisponible : %s", e)
        return "modèle indisponible"
    return str(e)


def evenement(nom: str, corps: BaseModel) -> str:
    """Message Server-Sent Events."""
    return f"event: {nom}\ndata: {corps.model_dump_json()}\n\n"


class Morceau(BaseModel):
    """Suite de la réponse en cours de génération."""

    texte: str


class Erreur(BaseModel):
    """Échec survenu après le début du flux."""

    detail: str


def creer_app(
    moteur: Moteur | None = None, professeur: Professeur | None = None, file_max: int | None = None
) -> FastAPI:
    """Application ; le moteur et le professeur sont fournis en test, lus dans l'environnement sinon."""

    @asynccontextmanager
    async def vie(app: FastAPI) -> AsyncIterator[None]:
        """Ouvre les clients au démarrage et ferme celui du moteur à l'arrêt."""
        app.state.file = FileAttente(file_max or int(os.environ.get("FILE_MAX", "4")))
        app.state.moteur, app.state.professeur = moteur, professeur
        if moteur is not None:
            yield
            return
        url = os.environ.get("MOTEUR_URL", "http://127.0.0.1:8080")
        async with httpx.AsyncClient(base_url=url, timeout=180) as client:
            app.state.moteur = Moteur(client)
            if cle := os.environ.get("GROQ_API_KEY"):
                app.state.professeur = Professeur(groq.Groq(api_key=cle, timeout=20, max_retries=0))
            yield

    app = FastAPI(title="receipt-distill", lifespan=vie)

    @app.exception_handler(FilePleine)
    async def file_pleine(_: Request, __: Exception) -> JSONResponse:
        """Service saturé : le client peut réessayer."""
        return JSONResponse(
            {"detail": "service saturé, réessayer plus tard"},
            status_code=503,
            headers={"Retry-After": "30"},
        )

    @app.exception_handler(ClientParti)
    async def client_parti(_: Request, __: Exception) -> Response:
        """Réponse que personne ne lira (499 : requête fermée par le client)."""
        return Response(status_code=499)

    @app.get("/", include_in_schema=False)
    async def page() -> FileResponse:
        """Page de démonstration."""
        return FileResponse(PAGE)

    @app.get("/sante")
    async def sante(requete: Request) -> dict[str, bool]:
        """Prêt quand le modèle est chargé ; dit aussi si le repli est configuré."""
        if not await requete.app.state.moteur.pret():
            raise HTTPException(503, "modèle non chargé")
        return {"pret": True, "repli_disponible": requete.app.state.professeur is not None}

    @app.post("/extraire")
    async def route_extraire(demande: Demande, requete: Request) -> Resultat:
        """Extraction complète, renvoyée en une fois."""
        etat = requete.app.state

        async def travail() -> Resultat:
            async with etat.file.tour():
                return await extraire(etat.moteur, etat.professeur, demande.texte, demande.repli)

        try:
            return await tant_que_present(requete, travail())
        except tuple(ERREURS) as e:
            raise HTTPException(ERREURS[type(e)], message(e)) from e

    @app.post("/extraire/flux")
    async def route_flux(demande: Demande, requete: Request) -> StreamingResponse:
        """Événements `morceau` pendant la génération, puis `resultat` (ou `erreur`)."""
        etat = requete.app.state
        etat.file.verifier()  # le code 503 n'est possible qu'avant le début du flux

        async def evenements() -> AsyncIterator[str]:
            try:
                async with etat.file.tour():
                    async for x in extraire_flux(
                        etat.moteur, etat.professeur, demande.texte, demande.repli
                    ):
                        if isinstance(x, Resultat):
                            yield evenement("resultat", x)
                        else:
                            yield evenement("morceau", Morceau(texte=x))
            except FilePleine:
                yield evenement("erreur", Erreur(detail="service saturé, réessayer plus tard"))
            except tuple(ERREURS) as e:
                yield evenement("erreur", Erreur(detail=message(e)))

        return StreamingResponse(evenements(), media_type="text/event-stream")

    return app
