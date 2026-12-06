"""Explore la structure réelle de CORD v2 sur quelques reçus, sans tout télécharger."""

import json
from itertools import islice

from datasets import load_dataset

# streaming : lit les reçus un à un, sans télécharger les images de tout le jeu
flux = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True)
# seule la colonne texte nous intéresse : les images ne sont pas décodées
flux = flux.select_columns(["ground_truth"])

for i, exemple in enumerate(islice(flux, 3)):
    gt = json.loads(exemple["ground_truth"])
    print(f"\n=== Reçu {i} ===")
    print("colonnes :", list(exemple.keys()))
    print("clés de ground_truth :", list(gt.keys()))
    print("gt_parse :", json.dumps(gt["gt_parse"], ensure_ascii=False, indent=1))
    if "valid_line" in gt:
        ligne = gt["valid_line"][0]
        print("clés d'une valid_line :", list(ligne.keys()))
        print("clés d'un mot :", list(ligne["words"][0].keys()))
