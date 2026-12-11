"""Convertit le cache du professeur au format unique des prédictions : {id, reponse} par ligne."""

import argparse
import json
from pathlib import Path

from receipt_distill.donnees.cord import ecrire_jsonl

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--partie", default="test", choices=["train", "validation", "test", "cord_test_bruite"]
)
args = parser.parse_args()

cache = sorted((Path("data/professeur") / args.partie).glob("*.json"))
predictions = []
for chemin in cache:
    enregistrement = json.loads(chemin.read_text(encoding="utf-8"))
    predictions.append({"id": enregistrement["id"], "reponse": enregistrement["reponse"]})

sortie = Path("data/predictions") / f"professeur-{args.partie}.jsonl"
sortie.parent.mkdir(parents=True, exist_ok=True)
infos = ecrire_jsonl(sortie, predictions)
print(f"{sortie} : {infos['recus']} prédictions")
