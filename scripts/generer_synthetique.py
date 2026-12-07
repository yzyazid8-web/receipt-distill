"""Écrit dans data/synthetique/ les reçus synthétiques et les copies bruitées, avec un manifeste."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from receipt_distill.donnees.bruit import Reglages, copies_bruitees
from receipt_distill.donnees.cord import charger, ecrire_jsonl
from receipt_distill.donnees.synthetique import generer_lot
from receipt_distill.donnees.vocabulaire import construire

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--nombre", type=int, default=800, help="nombre de reçus synthétiques")
parser.add_argument("--graine", type=int, default=0)
parser.add_argument(
    "--test", action="store_true", help="écrit aussi le test bruité (évaluation seulement)"
)
args = parser.parse_args()

CORD, SORTIE = Path("data/cord"), Path("data/synthetique")
SORTIE.mkdir(parents=True, exist_ok=True)
reglages = Reglages()

# une graine par fichier, dérivée de la graine principale
train = charger(CORD, "train")
synthetiques = generer_lot(construire(train), args.nombre, args.graine)
lots = {
    "synthetique": (synthetiques, 0),
    "synthetique_bruite": copies_bruitees(synthetiques, random.Random(args.graine + 1), reglages),
    "cord_train_bruite": copies_bruitees(train, random.Random(args.graine + 2), reglages),
}
if args.test:
    test = charger(CORD, "test")
    lots["cord_test_bruite"] = copies_bruitees(test, random.Random(args.graine + 3), reglages)

manifeste = {
    "graine": args.graine,
    "reglages_bruit": asdict(reglages),
    "cord": json.loads((CORD / "manifeste.json").read_text(encoding="utf-8"))["revision"],
    "fichiers": {},
}
for nom, (recus, identiques) in lots.items():
    infos = ecrire_jsonl(SORTIE / f"{nom}.jsonl", recus)
    manifeste["fichiers"][nom] = {**infos, "copies_identiques_ecartees": identiques}
    print(f"{nom} : {infos['recus']} reçus ({identiques} copies identiques écartées)")

(SORTIE / "manifeste.json").write_text(
    json.dumps(manifeste, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
