"""Extraction de CORD : texte OCR reconstruit et annotations, sans les images."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# jeu de données figé à une révision précise du Hub, pour que l'extraction soit reproductible
DEPOT = "naver-clova-ix/cord-v2"
REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
PARTIES = ("train", "validation", "test")


def texte_ocr(ground_truth: dict[str, Any]) -> str:
    """Rassemble les mots par ligne (row_id), de haut en bas puis de gauche à droite."""
    lignes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for groupe in ground_truth["valid_line"]:
        for mot in groupe["words"]:
            lignes[mot["row_id"]].append(mot)

    # ordre vertical : position haute moyenne de la ligne ; ordre horizontal : bord gauche du mot
    def haut(mots: list[dict[str, Any]]) -> float:
        return sum(m["quad"]["y1"] for m in mots) / len(mots)

    rangees = sorted(lignes.values(), key=haut)
    return "\n".join(
        " ".join(m["text"] for m in sorted(mots, key=lambda m: m["quad"]["x1"])) for mots in rangees
    )


def enregistrement(ground_truth: dict[str, Any], partie: str, rang: int) -> dict[str, Any]:
    """Construit l'enregistrement d'un reçu : identifiant, texte, vérité et lignes annotées."""
    return {
        "id": f"{partie}-{rang:03d}",
        "partie": partie,
        "texte": texte_ocr(ground_truth),
        "gt_parse": ground_truth["gt_parse"],
        # catégorie et texte de chaque ligne annotée, utiles pour l'exploration
        "lignes": [
            {"categorie": g["category"], "texte": " ".join(m["text"] for m in g["words"])}
            for g in ground_truth["valid_line"]
        ],
    }


def lire_hub(partie: str) -> Iterator[dict[str, Any]]:
    """Parcourt une partie de CORD depuis le Hub, en ne lisant que la colonne d'annotations."""
    from datasets import load_dataset

    flux = load_dataset(DEPOT, split=partie, revision=REVISION, streaming=True)
    for rang, exemple in enumerate(flux.select_columns(["ground_truth"])):
        yield enregistrement(json.loads(exemple["ground_truth"]), partie, rang)


def ecrire_jsonl(chemin: Path, recus: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Écrit un reçu par ligne ; renvoie l'effectif et l'empreinte SHA-256 du fichier."""
    n = 0
    with chemin.open("w", encoding="utf-8", newline="\n") as f:
        for rec in recus:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return {"recus": n, "sha256": hashlib.sha256(chemin.read_bytes()).hexdigest()}


def extraire(dossier: Path) -> dict[str, Any]:
    """Écrit un fichier JSONL par partie et un manifeste (révision, effectifs, empreintes)."""
    dossier.mkdir(parents=True, exist_ok=True)
    manifeste: dict[str, Any] = {"depot": DEPOT, "revision": REVISION, "parties": {}}
    for partie in PARTIES:
        manifeste["parties"][partie] = ecrire_jsonl(dossier / f"{partie}.jsonl", lire_hub(partie))
    (dossier / "manifeste.json").write_text(
        json.dumps(manifeste, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifeste


def charger(dossier: Path, partie: str) -> list[dict[str, Any]]:
    """Relit les reçus extraits d'une partie."""
    with (dossier / f"{partie}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f]
