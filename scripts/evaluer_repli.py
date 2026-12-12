"""Le professeur corrige-t-il les reçus signalés par les contrôles ? (cache data/professeur)"""

import argparse
import json
from collections import Counter
from pathlib import Path

from scipy.stats import binomtest

from receipt_distill.donnees.normalisation import normaliser
from receipt_distill.evaluation.comparaison import lire_prediction
from receipt_distill.evaluation.metriques import evaluer_recu
from receipt_distill.evaluation.rapport import lire_jsonl, lire_predictions
from receipt_distill.service.controles import controler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--partie", default="validation")
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument("--signales", type=Path, required=True)
args = parser.parse_args()

recus = {r["id"]: r for r in lire_jsonl(Path(f"data/cord/{args.partie}.jsonl"))}
eleve = lire_predictions(args.predictions)
comptes: dict[str, Counter[str]] = {
    "toujours remplacer": Counter(),
    "remplacer si le professeur est cohérent": Counter(),
}
for i in args.signales.read_text(encoding="utf-8").split():
    cache = Path("data/professeur") / args.partie / f"{i}.json"
    reponse = json.loads(cache.read_text(encoding="utf-8"))["reponse"]
    brut = lire_prediction(reponse)[0]
    coherent = brut is not None and not controler(normaliser(brut)[0])
    avant, prof = (evaluer_recu(x, recus[i]["gt_parse"]) for x in (eleve[i], reponse))
    print(
        f"{i} : élève total {avant['total_correct']}, reçu {avant['recu_correct']} ; "
        f"professeur cohérent {coherent}, total {prof['total_correct']}, reçu {prof['recu_correct']}"
    )
    for nom, remplace in zip(comptes, (True, coherent), strict=True):
        apres = prof if remplace else avant
        comptes[nom]["remplacés"] += remplace
        for m in ("recu_correct", "total_correct"):
            comptes[nom][f"{m} gagnés"] += apres[m] and not avant[m]
            comptes[nom][f"{m} perdus"] += avant[m] and not apres[m]

for nom, c in comptes.items():
    print(f"\n{nom} : {c['remplacés']} reçus remplacés")
    for m in ("recu_correct", "total_correct"):
        g, p = c[f"{m} gagnés"], c[f"{m} perdus"]
        valeur = binomtest(g, g + p).pvalue if g + p else 1.0
        print(f"  {m} : +{g} / -{p}, McNemar p = {valeur:.3f}")
