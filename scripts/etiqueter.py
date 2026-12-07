"""Étiquette les reçus CORD par le professeur, jusqu'à épuisement du quota du jour ; relançable."""

import argparse
import os
import sys
import time
from pathlib import Path

import groq
from dotenv import load_dotenv

from receipt_distill.donnees.cord import charger
from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.professeur import (
    ID_EXEMPLE,
    a_faire,
    consigne,
    empreinte,
    enregistrer,
    etiqueter,
    pause_apres,
    sous_ensemble,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--partie", default="train", choices=["train", "validation", "test"])
parser.add_argument(
    "--nombre", type=int, default=400, help="taille du sous-ensemble tiré au hasard"
)
parser.add_argument("--limite", type=int, default=None, help="nombre maximal de reçus à traiter")
args = parser.parse_args()

DONNEES = Path("data/cord")
CACHE = Path("data/professeur") / args.partie

# consigne construite à partir du reçu d'exemple et de sa vraie réponse
recus_train = {r["id"]: r for r in charger(DONNEES, "train")}
exemple = recus_train[ID_EXEMPLE]
systeme = consigne(exemple["texte"], depuis_cord(exemple["gt_parse"])[0])

# sous-ensemble fixe (graine 0) : les mêmes reçus d'un jour à l'autre
recus = sous_ensemble(charger(DONNEES, args.partie), args.nombre)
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
