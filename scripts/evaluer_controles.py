"""Utilité des contrôles : erreurs détectées et fausses alertes, par contrôle."""

import argparse
from pathlib import Path

from receipt_distill.donnees.normalisation import depuis_cord, normaliser
from receipt_distill.evaluation.comparaison import lire_prediction
from receipt_distill.evaluation.rapport import lire_jsonl, lire_predictions
from receipt_distill.schema import Recu
from receipt_distill.service.controles import controler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recus", type=Path, default=Path("data/cord/validation.jsonl"))
parser.add_argument("--predictions", type=Path, help="sans ce fichier : annotations CORD")
parser.add_argument("--signales", type=Path, help="écrit ici les ids des reçus signalés")
args = parser.parse_args()


def montants(recu: Recu) -> tuple:
    """Montants du reçu et de ses lignes, sans les noms ni les quantités."""
    champs = recu.model_dump(exclude={"articles"})
    return tuple(champs.values()), tuple((a.prix, a.remise) for a in recu.articles)


recus = lire_jsonl(args.recus)
predictions = lire_predictions(args.predictions) if args.predictions else {}
lignes, signales_ids = [], []
for r in recus:
    vrai = normaliser(depuis_cord(r["gt_parse"])[0])[0]
    if args.predictions:
        brut = lire_prediction(predictions[r["id"]])[0]
        if brut is None:
            continue  # JSON invalide : déjà détecté sans contrôle
        predit = normaliser(brut)[0]
    else:
        predit = vrai
    alertes = {a.controle for a in controler(predit)}
    if alertes:
        signales_ids.append(r["id"])
    lignes.append((alertes, predit != vrai, montants(predit) != montants(vrai)))

print(
    f"{len(lignes)} reçus, {sum(x[1] for x in lignes)} faux, {sum(x[2] for x in lignes)} à montant faux"
)
for nom in ("totaux", "articles", "paiement", "au moins un"):
    signales = [x for x in lignes if nom in x[0] or (nom == "au moins un" and x[0])]
    faux, montant = sum(x[1] for x in signales), sum(x[2] for x in signales)
    print(f"{nom:12} {len(signales):3} signalés, dont {faux:3} faux et {montant:3} à montant faux")

if args.signales:
    args.signales.write_text("\n".join(signales_ids) + "\n", encoding="utf-8")
