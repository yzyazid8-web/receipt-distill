"""Test de fumée du conteneur : démarrage, page, extractions attendues, contrôles, limites.

Bibliothèque standard seulement. Usage : python scripts/tester_image.py http://127.0.0.1:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ATTENTE_MAX = 180  # secondes, chargement du modèle compris

# reçus inventés ; réponses du modèle publié, vérifiées à la main
CAS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "simple",
        "2 NASI GORENG 50,000\n1 ES TEH 8,000\nTOTAL 58,000\nCASH 100,000\nCHANGE 42,000",
        {"total": 58_000, "especes": 100_000, "rendu": 42_000, "articles": 2, "a_verifier": False},
    ),
    (
        "taxe et service",
        "1 AYAM BAKAR 35,000\n2 x KOPI SUSU @18,000 36,000\n1 CHEESE CAKE 29,000\n"
        "SUBTOTAL 100,000\nSERVICE 5% 5,000\nPB1 10% 10,500\nTOTAL 115,500\nDEBIT BCA 115,500",
        {"total": 115_500, "taxe": 10_500, "service": 5_000, "articles": 3, "a_verifier": False},
    ),
    (
        "total incohérent",
        "1 MIE AYAM 25,000\n1 ES JERUK 10,000\nTOTAL 85,000\nCASH 100,000\nCHANGE 15,000",
        {"total": 85_000, "articles": 2, "a_verifier": True},
    ),
]


def appeler(chemin: str, corps: dict[str, Any] | None = None) -> tuple[int, bytes]:
    """Statut et contenu de la réponse, erreurs HTTP comprises."""
    donnees = json.dumps(corps).encode() if corps is not None else None
    requete = urllib.request.Request(
        URL + chemin, data=donnees, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(requete, timeout=180) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def attendre() -> float:
    """Secondes avant que le modèle soit prêt."""
    debut = time.perf_counter()
    while time.perf_counter() - debut < ATTENTE_MAX:
        try:
            if appeler("/sante")[0] == 200:
                return time.perf_counter() - debut
        except OSError:
            pass
        time.sleep(0.5)
    sys.exit(f"service non prêt après {ATTENTE_MAX} s")


def verifier(nom: str, obtenu: Any, attendu: Any) -> None:
    """Arrête le test à la première différence."""
    if obtenu != attendu:
        sys.exit(f"{nom} : obtenu {obtenu!r}, attendu {attendu!r}")


print(f"| Démarrage jusqu'au modèle prêt | {attendre():.1f} s |")
verifier("page", appeler("/")[0], 200)
verifier("texte vide refusé", appeler("/extraire", {"texte": ""})[0], 422)
for nom, texte, attendu in CAS:
    debut = time.perf_counter()
    statut, contenu = appeler("/extraire", {"texte": texte})
    duree = time.perf_counter() - debut
    verifier(f"{nom}, statut", statut, 200)
    resultat = json.loads(contenu)
    obtenu = resultat["recu"] | {
        "articles": len(resultat["recu"]["articles"]),
        "a_verifier": resultat["a_verifier"],
    }
    verifier(nom, {c: obtenu[c] for c in attendu}, attendu)
    print(f"| Reçu « {nom} » | {duree:.1f} s |")
statut, contenu = appeler("/extraire/flux", {"texte": CAS[0][1]})
verifier("flux", (statut, contenu.count(b"event: resultat")), (200, 1))
