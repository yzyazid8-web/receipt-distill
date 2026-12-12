"""Utilisateurs qui envoient chacun un reçu dès que le précédent est traité.

Une ligne JSON par requête dans le fichier MESURES : utilisateurs, latence vue du client, temps de
calcul du moteur. La différence est surtout l'attente dans la file.
"""

import itertools
import json
import os
from pathlib import Path

from locust import HttpUser, constant, task

RECUS = [
    json.loads(ligne)["texte"]
    for ligne in Path(__file__).with_name("recus.jsonl").read_text(encoding="utf-8").splitlines()
]
SUIVANT = itertools.cycle(RECUS)  # partagé : tous les reçus passent, quel que soit le palier
MESURES = Path(os.environ["MESURES"])


class Utilisateur(HttpUser):
    """Utilisateur sans temps de réflexion : charge maximale pour ce nombre d'utilisateurs."""

    wait_time = constant(0)

    @task
    def extraire(self) -> None:
        """Extraction d'un reçu."""
        with self.client.post(
            "/extraire", json={"texte": next(SUIVANT)}, timeout=180, catch_response=True
        ) as r:
            correct = r.status_code == 200
            if not correct:
                r.failure(f"statut {r.status_code}")
            mesure = {
                "utilisateurs": self.environment.runner.user_count,
                "latence_s": r.request_meta["response_time"] / 1000,
                "moteur_s": r.json()["duree_moteur_ms"] / 1000 if correct else None,
                "statut": r.status_code,
            }
        with MESURES.open("a", encoding="utf-8") as f:
            f.write(json.dumps(mesure) + "\n")
