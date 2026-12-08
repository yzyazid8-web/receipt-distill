"""Évalue un fichier de prédictions {id, reponse} : métriques, IC, comparaison à une référence."""

import argparse
import json
from pathlib import Path

from receipt_distill.evaluation.rapport import en_markdown, lire_jsonl, lire_predictions, rapport

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument(
    "--recus", type=Path, default=Path("data/cord/test.jsonl"), help="reçus et vérité (JSONL)"
)
parser.add_argument("--nom", help="nom du système (par défaut : nom du fichier)")
parser.add_argument("--reference", type=Path, help="rapport JSON d'un autre système à comparer")
parser.add_argument(
    "--seulement-predits",
    action="store_true",
    help="écarte les reçus sans prédiction (essai partiel, jamais pour un résultat)",
)
parser.add_argument("--tirages", type=int, default=10_000, help="tirages du bootstrap")
args = parser.parse_args()

nom = args.nom or args.predictions.stem
reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
resultat = rapport(
    nom,
    lire_predictions(args.predictions),
    lire_jsonl(args.recus),
    reference=reference,
    seulement_predits=args.seulement_predits,
    tirages=args.tirages,
)
resultat["fichiers"] = {"predictions": str(args.predictions), "recus": str(args.recus)}

# rapport complet (JSON, réutilisable comme référence) et version lisible (Markdown)
dossier = Path("data/evaluations")
dossier.mkdir(parents=True, exist_ok=True)
(dossier / f"{nom}.json").write_text(
    json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8"
)
texte = en_markdown(resultat)
(dossier / f"{nom}.md").write_text(texte, encoding="utf-8")
print(texte)
