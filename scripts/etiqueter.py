"""Étiquette les reçus CORD par le professeur, jusqu'à épuisement du quota du jour ; relançable."""

import argparse
import os
import sys
import time
from pathlib import Path

import groq
from dotenv import load_dotenv

from receipt_distill.donnees.cord import charger
from receipt_distill.professeur import (
    a_faire,
    consigne_depuis,
    empreinte,
    enregistrer,
    etiqueter,
    pause_apres,
    sous_ensemble,
)

parser = argparse.ArgumentParser(description=__doc__)
# le test bruité vient de data/synthetique (poe synthetique --test), le reste de data/cord
SOURCES = {p: Path("data/cord") for p in ("train", "validation", "test")}
SOURCES["cord_test_bruite"] = Path("data/synthetique")
parser.add_argument("--partie", default="train", choices=list(SOURCES))
parser.add_argument(
    "--nombre", type=int, default=400, help="taille du sous-ensemble tiré au hasard"
)
parser.add_argument("--limite", type=int, default=None, help="nombre maximal de reçus à traiter")
parser.add_argument("--ids", type=Path, help="fichier d'ids (un par ligne) à étiqueter seuls")
args = parser.parse_args()

DONNEES = Path("data/cord")
CACHE = Path("data/professeur") / args.partie

# consigne construite à partir du reçu d'exemple et de sa vraie réponse
systeme = consigne_depuis(charger(DONNEES, "train"))

# sous-ensemble fixe (graine 0) : les mêmes reçus d'un jour à l'autre
recus = sous_ensemble(charger(SOURCES[args.partie], args.partie), args.nombre)
if args.ids:
    voulus = set(args.ids.read_text(encoding="utf-8").split())
    recus = [r for r in charger(SOURCES[args.partie], args.partie) if r["id"] in voulus]
restants = a_faire(recus, CACHE, empreinte(systeme))
print(f"{args.partie} : {len(recus) - len(restants)} déjà faits, {len(restants)} à faire")
restants = restants[: args.limite]

load_dotenv()
client = groq.Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)

faits = tokens_jour = 0
for recu in restants:
    for _essai in range(5):
        try:
            rec = etiqueter(client, systeme, recu)
            break
        except groq.RateLimitError as e:
            message = str(e)
            # quota du jour épuisé : arrêt propre, la suite reprendra demain depuis le cache
            if "per day" in message or "TPD" in message or "RPD" in message:
                print(f"\nQuota du jour atteint après {faits} reçus. Relancer demain.")
                sys.exit(0)
            attente = float(e.response.headers.get("retry-after", 20))
            print(f"  limite par minute, pause {attente:.0f} s")
            time.sleep(attente)
    else:
        print("\nTrop d'échecs successifs, arrêt.")
        sys.exit(1)

    enregistrer(CACHE, rec)
    faits += 1
    tokens = rec["usage"]["total_tokens"] if rec["usage"] else 0
    tokens_jour += tokens
    etat = "ok" if rec["valide"] else "INVALIDE"
    print(f"{rec['id']} : {etat}, {tokens} tokens, {rec['duree_s']} s")
    time.sleep(pause_apres(tokens, rec["duree_s"]))

print(f"\nTerminé : {faits} reçus étiquetés, {tokens_jour} tokens consommés.")
