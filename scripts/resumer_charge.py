"""Résumé du test de charge et coût par reçu, en Markdown. Bibliothèque standard seulement."""

import json
import sys
from pathlib import Path
from statistics import mean, median, quantiles

# Azure Container Apps, plan Consumption, France Centre, USD (API des prix, relevés le 12/12/2026)
PRIX_VCPU_S, PRIX_GO_S = 2.4e-5, 3e-6
OCTROI_VCPU_S, OCTROI_GO_S = 180_000, 360_000  # gratuits chaque mois, par abonnement
VCPU, GO = 2, 4
# Groq, gpt-oss-120b, USD par million de tokens (documentation, relevés le 12/12/2026)
PRIX_ENTREE, PRIX_SORTIE = 0.33, 0.71
TOKENS_ENTREE, TOKENS_SORTIE = 983, 361  # moyennes du professeur sur le test CORD

mesures = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
duree_palier = float(sys.argv[2])  # secondes

print(
    "| Utilisateurs | Reçus | Échecs | Latence p50 | Latence p95 | Calcul p50 | Reçus par heure |"
)
print("|---|---|---|---|---|---|---|")
calculs = []
for n in sorted({m["utilisateurs"] for m in mesures}):
    palier = [m for m in mesures if m["utilisateurs"] == n]
    ok = [m for m in palier if m["statut"] == 200]
    latences, moteur = [m["latence_s"] for m in ok], [m["moteur_s"] for m in ok]
    calculs += moteur
    p95 = quantiles(latences, n=20, method="inclusive")[-1]
    print(
        f"| {n} | {len(ok)} | {len(palier) - len(ok)} | {median(latences):.1f} s | {p95:.1f} s "
        f"| {median(moteur):.1f} s | {3600 * len(ok) / duree_palier:.0f} |"
    )

temps = mean(calculs)
azure = 1000 * temps * (VCPU * PRIX_VCPU_S + GO * PRIX_GO_S)
groq = 1000 * (TOKENS_ENTREE * PRIX_ENTREE + TOKENS_SORTIE * PRIX_SORTIE) / 1e6
gratuits = min(OCTROI_VCPU_S / VCPU, OCTROI_GO_S / GO) / temps
print("\n| Coût | Valeur |\n|---|---|")
print(f"| Temps de calcul moyen par reçu | {temps:.1f} s |")
print(f"| Azure, service occupé en continu | {azure:.2f} $ pour 1 000 reçus |")
print(f"| Azure, reçus couverts par l'octroi gratuit | {gratuits:,.0f} par mois au plus |")
print(f"| Professeur chez Groq, tarif payant | {groq:.2f} $ pour 1 000 reçus |")
