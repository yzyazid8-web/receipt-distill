"""Télécharge CORD (annotations seulement) dans data/cord/ et affiche le manifeste."""

import json
from pathlib import Path

from receipt_distill.donnees.cord import extraire

manifeste = extraire(Path("data/cord"))
print(json.dumps(manifeste, indent=2, ensure_ascii=False))
