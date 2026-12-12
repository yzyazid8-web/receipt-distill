"""Résumé du test de charge, en Markdown. Bibliothèque standard seulement."""

import json
import sys
from pathlib import Path
from statistics import median, quantiles

mesures = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
duree_palier = float(sys.argv[2])  # secondes

print(
    "| Utilisateurs | Reçus | Échecs | Latence p50 | Latence p95 | Calcul p50 | Reçus par heure |"
)
print("|---|---|---|---|---|---|---|")
for n in sorted({m["utilisateurs"] for m in mesures}):
    palier = [m for m in mesures if m["utilisateurs"] == n]
    ok = [m for m in palier if m["statut"] == 200]
    latences, moteur = [m["latence_s"] for m in ok], [m["moteur_s"] for m in ok]
    p95 = quantiles(latences, n=20, method="inclusive")[-1]
    print(
        f"| {n} | {len(ok)} | {len(palier) - len(ok)} | {median(latences):.1f} s | {p95:.1f} s "
        f"| {median(moteur):.1f} s | {3600 * len(ok) / duree_palier:.0f} |"
    )
