"""Affiche le texte OCR reconstruit de quelques reçus CORD, pour contrôle visuel."""

import json
import sys
from itertools import islice

from datasets import load_dataset

from receipt_distill.donnees.cord import texte_ocr

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
flux = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True).select_columns(
    ["ground_truth"]
)
for i, exemple in enumerate(islice(flux, n)):
    print(f"=== Reçu {i} ===\n{texte_ocr(json.loads(exemple['ground_truth']))}\n")
