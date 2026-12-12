"""Écrit dans data/entrainement/ les deux variantes du jeu d'entraînement, la validation et un manifeste."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from receipt_distill.donnees.bruit import Reglages
from receipt_distill.donnees.cord import charger, ecrire_jsonl
from receipt_distill.donnees.decontamination import decontaminer
from receipt_distill.donnees.entrainement import construire_jeux, effectifs, exemple, verite
from receipt_distill.donnees.filtrage import charger_etiquettes
from receipt_distill.eleve import CONSIGNE
from receipt_distill.professeur import empreinte

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--graine", type=int, default=0)
parser.add_argument("--synthetique", type=int, default=400, help="reçus synthétiques propres")
args = parser.parse_args()

CORD, SYNTHETIQUE, SORTIE = Path("data/cord"), Path("data/synthetique"), Path("data/entrainement")
SORTIE.mkdir(parents=True, exist_ok=True)
reglages = Reglages()


def lire_jsonl(chemin: Path) -> list[dict]:
    """Lit un fichier JSONL."""
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()]


# construction
etiquettes = charger_etiquettes(Path("data/professeur/train"))
distillation, reference, bilan = construire_jeux(
    charger(CORD, "train"),
    etiquettes,
    lire_jsonl(SYNTHETIQUE / "synthetique.jsonl"),
    lire_jsonl(SYNTHETIQUE / "synthetique_bruite.jsonl"),
    args.synthetique,
    args.graine,
    reglages,
)
validation = [
    exemple(r["id"], "validation", r["texte"], verite(r)) for r in charger(CORD, "validation")
]

# décontamination : aucun reçu de validation ou de test ne doit être vu à l'entraînement
evaluation = {
    r["id"]: (r["texte"], verite(r))
    for partie in ("validation", "test")
    for r in charger(CORD, partie)
}
distillation, reference, bilan["decontamination"] = decontaminer(
    distillation, reference, evaluation
)

# écriture et manifeste
manifeste = {
    "graine": args.graine,
    "synthetique_propres": args.synthetique,
    "reglages_bruit": asdict(reglages),
    "cord": json.loads((CORD / "manifeste.json").read_text(encoding="utf-8"))["revision"],
    "consigne_eleve": empreinte(CONSIGNE),
    "consigne_professeur": sorted({e["empreinte_consigne"] for e in etiquettes}),
    "bilan": bilan,
    "fichiers": {},
}
for nom, exemples in [
    ("distillation", distillation),
    ("reference", reference),
    ("validation", validation),
]:
    infos = ecrire_jsonl(SORTIE / f"{nom}.jsonl", exemples)
    manifeste["fichiers"][nom] = {**infos, "sources": effectifs(exemples)}
    print(f"{nom} : {infos['recus']} exemples {effectifs(exemples)}")

(SORTIE / "manifeste.json").write_text(
    json.dumps(manifeste, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
