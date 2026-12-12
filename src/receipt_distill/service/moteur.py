"""Client de llama-server : prompt de l'élève, décodage contraint, réponse entière ou en flux.

Le prompt est envoyé en texte et découpé en tokens par llama-server : l'image du service n'a besoin
ni de transformers ni de torch. Ces tokens sont ceux de l'entraînement (scripts/verifier_moteur.py).
"""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from receipt_distill.contrainte import schema_reponse
from receipt_distill.eleve import CONSIGNE

FIN = "<|im_end|>"
TOKENS_MAX = 768


class MoteurIndisponible(Exception):
    """llama-server ne répond pas, ou répond par une erreur."""


class TexteTropLong(Exception):
    """Le prompt dépasse le contexte du modèle."""


@dataclass(frozen=True)
class Generation:
    """Réponse de l'élève et mesures du moteur."""

    texte: str
    complete: bool  # False : coupée à TOKENS_MAX, le JSON est tronqué
    tokens_prompt: int  # tokens lus pour cette requête, hors consigne réutilisée
    tokens_reutilises: int
    tokens_generes: int
    duree_ms: float


# prompt


def prompt_texte(texte: str) -> str:
    """Chat template de Qwen : consigne en system, reçu en user, ouverture du tour assistant."""
    # un reçu contenant une balise spéciale pourrait fermer son tour et ajouter des instructions
    propre = texte.replace("<|", "< |")
    return (
        f"<|im_start|>system\n{CONSIGNE}{FIN}\n"
        f"<|im_start|>user\n{propre}{FIN}\n"
        "<|im_start|>assistant\n"
    )


def requete(texte: str, flux: bool = False) -> dict[str, Any]:
    """Corps de /completion : greedy sans pénalité, réponse contrainte par le schéma."""
    return {
        "prompt": prompt_texte(texte),
        "n_predict": TOKENS_MAX,
        "temperature": 0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "stop": [FIN],
        "json_schema": schema_reponse(),
        "cache_prompt": True,  # la consigne, commune à tous les reçus, n'est lue qu'une fois
        "stream": flux,
    }


def lire_generation(corps: dict[str, Any], texte: str) -> Generation:
    """Mesures du dernier message de llama-server, avec le texte complet de la réponse."""
    t = corps["timings"]
    return Generation(
        texte=texte,
        complete=corps.get("stop_type") != "limit",
        tokens_prompt=t["prompt_n"],
        tokens_reutilises=t.get("cache_n", 0),
        tokens_generes=t["predicted_n"],
        duree_ms=t["prompt_ms"] + t["predicted_ms"],
    )


# client


async def verifier_statut(reponse: httpx.Response) -> None:
    """Distingue un reçu qui dépasse le contexte d'une panne ou d'un refus du moteur."""
    if reponse.status_code == 400 and b"exceed_context_size" in await reponse.aread():
        raise TexteTropLong("reçu trop long pour le modèle")
    reponse.raise_for_status()


class Moteur:
    """Accès à llama-server ; le client HTTP est fourni, ce qui permet de le remplacer en test."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def pret(self) -> bool:
        """Le modèle est-il chargé et prêt à répondre ?"""
        try:
            return (await self.client.get("/health")).status_code == 200
        except httpx.HTTPError:
            return False

    async def completer(self, texte: str) -> Generation:
        """Réponse entière de l'élève pour le texte d'un reçu."""
        try:
            reponse = await self.client.post("/completion", json=requete(texte))
            await verifier_statut(reponse)
        except httpx.HTTPError as e:
            raise MoteurIndisponible(str(e) or type(e).__name__) from e
        corps = reponse.json()
        return lire_generation(corps, corps["content"])

    async def flux(self, texte: str) -> AsyncIterator[str | Generation]:
        """Morceaux de la réponse des qu'ils sont générés, puis la Generation complète."""
        morceaux: list[str] = []
        try:
            async with self.client.stream(
                "POST", "/completion", json=requete(texte, flux=True)
            ) as reponse:
                await verifier_statut(reponse)
                async for ligne in reponse.aiter_lines():
                    if not ligne.startswith("data: "):
                        continue
                    corps = json.loads(ligne.removeprefix("data: "))
                    if corps.get("content"):
                        morceaux.append(corps["content"])
                        yield corps["content"]
                    if corps.get("stop"):
                        yield lire_generation(corps, "".join(morceaux))
                        return
        except httpx.HTTPError as e:
            raise MoteurIndisponible(str(e) or type(e).__name__) from e
        raise MoteurIndisponible("flux interrompu avant la fin de la réponse")
