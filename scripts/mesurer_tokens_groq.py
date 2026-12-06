"""Mesure les tokens consommés par le professeur (gpt-oss-120b sur Groq) sur 10 reçus CORD."""

import json
import os
import statistics
import time
from itertools import islice

from datasets import load_dataset
from dotenv import load_dotenv
from groq import Groq

from receipt_distill.donnees.cord import texte_ocr

MODELE = "openai/gpt-oss-120b"
N_RECUS = 10
QUOTA_TOKENS_JOUR = 200_000  # offre gratuite, page « Rate limits » de Groq (ref 44)
PAUSE_S = 10  # reste sous 8 000 tokens par minute

CONSIGNE = (
    "Tu extrais les informations d'un reçu à partir de son texte OCR. "
    "Réponds uniquement par un objet JSON avec les clés : articles (liste de "
    "{nom, quantite, prix}), sous_total, taxe, service, remise, total, especes, rendu. "
    "Recopie les montants tels qu'ils apparaissent ; mets null pour un champ absent."
)

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
flux = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True).select_columns(
    ["ground_truth"]
)

mesures = []
for i, exemple in enumerate(islice(flux, N_RECUS)):
    texte = texte_ocr(json.loads(exemple["ground_truth"]))
    debut = time.perf_counter()
    reponse = client.chat.completions.create(
        model=MODELE,
        messages=[{"role": "system", "content": CONSIGNE}, {"role": "user", "content": texte}],
        response_format={"type": "json_object"},
        reasoning_effort="low",
        temperature=0,
    )
    duree = time.perf_counter() - debut
    u = reponse.usage
    details = getattr(u, "completion_tokens_details", None)
    raisonnement = getattr(details, "reasoning_tokens", None) if details else None
    mesures.append(u.total_tokens)
    print(
        f"reçu {i} : entrée {u.prompt_tokens}, sortie {u.completion_tokens} "
        f"(dont raisonnement {raisonnement}), total {u.total_tokens}, {duree:.1f} s"
    )
    if i < N_RECUS - 1:
        time.sleep(PAUSE_S)

moyenne = statistics.mean(mesures)
print(f"\nMoyenne : {moyenne:.0f} tokens par reçu (min {min(mesures)}, max {max(mesures)})")
print(f"Capacité estimée : {QUOTA_TOKENS_JOUR / moyenne:.0f} reçus par jour")
print("\nExemple de réponse (dernier reçu) :")
print(reponse.choices[0].message.content)
