"""Contrôle du client avec le vrai llama-server : tokens du prompt, réponses et latence."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import median

import httpx
from transformers import AutoTokenizer

from receipt_distill.eleve import CONSIGNE
from receipt_distill.evaluation.rapport import lire_jsonl
from receipt_distill.sequences import prompt
from receipt_distill.service.moteur import Moteur, prompt_texte

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION_MODELE = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8089")
parser.add_argument("--nombre", type=int, default=20, help="reçus de validation à générer")
parser.add_argument("--sans-cache", type=Path, default=Path("data/service/latence-Q8_0.jsonl"))
args = parser.parse_args()


async def verifier() -> None:
    """Tokens sur tous les reçus réels, puis réponses comparées à celles obtenues sans cache."""
    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION_MODELE)
    async with httpx.AsyncClient(base_url=args.url, timeout=300) as client:
        for partie in ("train", "validation", "test"):
            recus = lire_jsonl(Path(f"data/cord/{partie}.jsonl"))
            identiques = 0
            for r in recus:
                corps = {"content": prompt_texte(r["texte"]), "parse_special": True}
                tokens = (await client.post("/tokenize", json=corps)).json()["tokens"]
                identiques += tokens == prompt(tok, CONSIGNE, r["texte"])
            print(f"tokens {partie} : {identiques}/{len(recus)} identiques", flush=True)

        attendues = {x["id"]: x["reponse"] for x in lire_jsonl(args.sans_cache)}
        moteur = Moteur(client)
        recus = lire_jsonl(Path("data/cord/validation.jsonl"))[: args.nombre]
        await moteur.completer(recus[-1]["texte"])  # première requête, non mesurée
        durees, premiers, memes, reutilises = [], [], 0, []
        for r in recus:
            debut = time.perf_counter()
            premier = None
            async for x in moteur.flux(r["texte"]):
                premier = premier or time.perf_counter() - debut
                fin = x
            durees.append(time.perf_counter() - debut)
            premiers.append(premier)
            reutilises.append(fin.tokens_reutilises)
            json.loads(fin.texte)
            if fin.texte == attendues[r["id"]]:
                memes += 1
            else:
                print(f"{r['id']}\n  sans cache : {attendues[r['id']]}\n  avec cache : {fin.texte}")
        print(f"réponses identiques avec et sans cache : {memes}/{len(recus)}")
        print(f"tokens réutilisés (médiane) : {median(reutilises)}")
        print(f"latence médiane {median(durees):.1f} s, maximum {max(durees):.1f} s")
        print(f"premier morceau après {median(premiers):.1f} s (médiane)")


asyncio.run(verifier())
