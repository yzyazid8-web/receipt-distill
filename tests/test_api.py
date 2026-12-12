"""Tests de l'API, avec un faux moteur et un faux professeur."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import groq
import pytest
from fastapi.testclient import TestClient

from receipt_distill.donnees.cord import charger
from receipt_distill.professeur import consigne_depuis
from receipt_distill.schema import ExtractionBrute
from receipt_distill.service.api import TEXTE_MAX, FileAttente, FilePleine, creer_app
from receipt_distill.service.extraction import consigne_professeur
from receipt_distill.service.moteur import Generation, MoteurIndisponible, TexteTropLong

JUSTE = '{"articles":[{"nom":"A","prix":"5,000"}],"total":"5,000"}'
DOUTEUX = '{"articles":[{"nom":"A","prix":"5,000"}],"total":"50,000"}'


class FauxMoteur:
    """Répond toujours la même chose, ou lève l'erreur donnée."""

    def __init__(self, reponse: str | Exception, charge: bool = True) -> None:
        self.reponse, self.charge = reponse, charge

    async def pret(self) -> bool:
        return self.charge

    async def completer(self, texte: str) -> Generation:
        if isinstance(self.reponse, Exception):
            raise self.reponse
        return Generation(self.reponse, True, 80, 134, 20, 1500.0)

    async def flux(self, texte: str) -> AsyncIterator[str | Generation]:
        fin = await self.completer(texte)
        yield fin.texte[:10]
        yield fin.texte[10:]
        yield fin


class FauxProfesseur:
    """Compte ses appels ; renvoie une extraction ou lève l'erreur donnée."""

    def __init__(self, reponse: str | Exception) -> None:
        self.reponse, self.appels = reponse, 0

    async def extraire(self, texte: str) -> ExtractionBrute:
        self.appels += 1
        if isinstance(self.reponse, Exception):
            raise self.reponse
        return ExtractionBrute.model_validate_json(self.reponse)


def poster(moteur, professeur=None, route="/extraire", **demande):
    """Requête à l'API montée sur les faux composants."""
    with TestClient(creer_app(moteur, professeur)) as client:
        return client.post(route, json={"texte": "A 5,000\nTOTAL 5,000"} | demande)


def evenements(texte: str) -> list[tuple[str, dict]]:
    """Événements SSE : nom et contenu."""
    blocs = [b.split("\n") for b in texte.strip().split("\n\n")]
    return [(b[0].removeprefix("event: "), json.loads(b[1].removeprefix("data: "))) for b in blocs]


# extraction


def test_extraire():
    corps = poster(FauxMoteur(JUSTE)).json()
    assert corps["recu"]["total"] == 5_000 and corps["extraction"]["total"] == "5,000"
    assert (corps["source"], corps["a_verifier"], corps["repli"]) == ("eleve", False, "non")


def test_signale_sans_repli_par_defaut():
    """Reçu douteux : signalé, et rien n'est envoyé au professeur sans demande explicite."""
    professeur = FauxProfesseur(JUSTE)
    corps = poster(FauxMoteur(DOUTEUX), professeur).json()
    assert corps["a_verifier"] and corps["alertes"][0]["controle"] == "articles"
    assert corps["repli"] == "non" and professeur.appels == 0


@pytest.mark.parametrize(
    ("professeur", "repli", "source", "a_verifier"),
    [
        (FauxProfesseur(JUSTE), "remplace", "professeur", False),
        (FauxProfesseur(DOUTEUX), "rejete", "eleve", True),
        (FauxProfesseur(groq.GroqError("quota")), "indisponible", "eleve", True),
        (None, "indisponible", "eleve", True),
    ],
)
def test_repli_demande(professeur, repli, source, a_verifier):
    corps = poster(FauxMoteur(DOUTEUX), professeur, repli=True).json()
    assert (corps["repli"], corps["source"], corps["a_verifier"]) == (repli, source, a_verifier)


def test_repli_inutile_si_le_recu_est_coherent():
    professeur = FauxProfesseur(JUSTE)
    assert poster(FauxMoteur(JUSTE), professeur, repli=True).json()["repli"] == "non"
    assert professeur.appels == 0


def test_reponse_tronquee():
    assert poster(FauxMoteur('{"art')).status_code == 502
    corps = poster(FauxMoteur('{"art'), FauxProfesseur(JUSTE), repli=True).json()
    assert corps["source"] == "professeur"


# flux


def test_flux():
    *morceaux, (nom, resultat) = evenements(poster(FauxMoteur(JUSTE), route="/extraire/flux").text)
    assert "".join(m["texte"] for _, m in morceaux) == JUSTE
    assert nom == "resultat" and resultat["recu"]["total"] == 5_000


def test_flux_en_erreur():
    reponse = poster(FauxMoteur(MoteurIndisponible("http://interne")), route="/extraire/flux")
    assert evenements(reponse.text) == [("erreur", {"detail": "modèle indisponible"})]


# page de démo


def test_page():
    with TestClient(creer_app(FauxMoteur(JUSTE))) as client:
        reponse = client.get("/")
    assert reponse.status_code == 200 and "text/html" in reponse.headers["content-type"]
    assert f'maxlength="{TEXTE_MAX}"' in reponse.text  # même limite que l'API


# erreurs et état


def test_erreurs():
    panne = poster(FauxMoteur(MoteurIndisponible("http://interne")))
    assert panne.status_code == 503 and "interne" not in panne.text
    assert poster(FauxMoteur(TexteTropLong("trop long"))).status_code == 413
    assert poster(FauxMoteur(JUSTE), texte="").status_code == 422
    assert poster(FauxMoteur(JUSTE), texte="a" * (TEXTE_MAX + 1)).status_code == 422


def test_sante():
    for charge, statut in ((True, 200), (False, 503)):
        with TestClient(creer_app(FauxMoteur(JUSTE, charge))) as client:
            assert client.get("/sante").status_code == statut


def test_file_une_a_la_fois_puis_pleine():
    async def scenario() -> None:
        file = FileAttente(2)
        actives = maximum = 0

        async def travail() -> None:
            nonlocal actives, maximum
            async with file.tour():
                actives += 1
                maximum = max(maximum, actives)
                await asyncio.sleep(0.01)
                actives -= 1

        taches = [asyncio.create_task(travail()) for _ in range(3)]
        issues = await asyncio.gather(*taches, return_exceptions=True)
        assert maximum == 1 and sum(isinstance(i, FilePleine) for i in issues) == 1
        await travail()  # la place est rendue après usage

    asyncio.run(scenario())


# consigne du professeur


def test_client_parti_libere_la_file():
    """Le calcul d'un client parti est annulé, au lieu d'occuper la file pour personne."""
    annule = []

    class MoteurLent(FauxMoteur):
        async def completer(self, texte: str) -> Generation:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                annule.append(True)
                raise
            return await super().completer(texte)

    corps = json.dumps({"texte": "A 5,000"}).encode()
    recus = [{"type": "http.request", "body": corps}, {"type": "http.disconnect"}]
    statuts = []

    async def receive():
        return recus.pop(0) if len(recus) > 1 else recus[0]

    async def send(m):
        statuts.append(m.get("status"))

    async def scenario() -> int:
        app = creer_app(MoteurLent(JUSTE))
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/extraire",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
            return app.state.file.admises

    assert asyncio.run(scenario()) == 0
    assert annule == [True] and statuts[0] == 499


def test_consigne_embarquee_identique_a_celle_evaluee():
    if not Path("data/cord/train.jsonl").exists():
        pytest.skip("CORD absent")
    assert consigne_professeur() == consigne_depuis(charger(Path("data/cord"), "train"))
