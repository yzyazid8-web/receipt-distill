"""Tests de la construction du jeu d'entraînement."""

import json
import random

from receipt_distill.donnees.bruit import Reglages
from receipt_distill.donnees.entrainement import (
    construire_jeux,
    copies_appariees,
    effectifs,
    exemple,
    partie_synthetique,
    verite,
)
from receipt_distill.schema import ExtractionBrute

TEXTE = "2 x NASI PUTIH 10,000\nES TEH 5,000\nTOTAL Rp 15,000\nCASH 20,000\nKembali 5,000"
GT = {
    "menu": [
        {"nm": "NASI PUTIH", "cnt": "2 x", "price": "10,000"},
        {"nm": "ES TEH", "price": "5,000"},
    ],
    "total": {"total_price": "Rp 15,000", "cashprice": "20,000", "changeprice": "5,000"},
}
FORTS = Reglages(mots=0.3, coupures=0.3, fusions=0.3, inversions=0.3)


def recu(i: int, partie: str = "train") -> dict:
    """Reçu au format CORD."""
    prefixe = "synth" if partie == "synthetique" else partie
    return {
        "id": f"{prefixe}-{i:03d}",
        "partie": partie,
        "texte": TEXTE,
        "gt_parse": GT,
        "lignes": [],
    }


def etiquette(i: int) -> dict:
    """Étiquette du professeur, au format du cache."""
    return {"id": f"train-{i:03d}", "extraction": verite(recu(i)).model_dump()}


# exemples


def test_exemple_porte_la_cible_compacte():
    e = exemple("train-000", "reel", TEXTE, verite(recu(0)))
    assert e["source"] == "reel" and e["texte"] == TEXTE
    assert json.loads(e["cible"])["total"] == "Rp 15,000"
    assert "null" not in e["cible"]


def test_effectifs():
    assert effectifs([{"source": "reel"}, {"source": "reel"}, {"source": "synthetique"}]) == {
        "reel": 2,
        "synthetique": 1,
    }


# synthétique


def test_partie_synthetique_copies_prises_parmi_les_autres_recus():
    synthetiques = [recu(i, "synthetique") for i in range(20)]
    bruites = [{**r, "id": f"{r['id']}-b"} for r in synthetiques]
    exemples = partie_synthetique(synthetiques, bruites, 8, random.Random(0))
    propres = {e["id"] for e in exemples if e["source"] == "synthetique"}
    copies = {e["id"].removesuffix("-b") for e in exemples if e["source"] == "synthetique_bruite"}
    assert len(propres) == 8 and len(copies) == 12
    assert not propres & copies
    assert exemples == partie_synthetique(synthetiques, bruites, 8, random.Random(0))


# appariement des copies réelles


def test_copies_appariees_ecarte_seulement_les_pertes_dues_au_bruit():
    original = recu(0)
    intacte = {
        "id": "train-000-b",
        "texte": TEXTE.replace("NASI", "NA5I"),
        "bruit": {"mots": {"NASI": "NA5I"}},
    }
    perdue = {
        "id": "train-000-b",
        "texte": TEXTE.replace("ES TEH", "ES\nX\nTEH"),
        "bruit": {"mots": {}},
    }
    gardees, ecartees = copies_appariees([intacte, perdue], {"train-000": original})
    assert ecartees == 1
    ((copie, reference),) = gardees
    assert copie is intacte and reference.articles[0].nom == "NA5I PUTIH"


def test_copies_appariees_tolere_une_annotation_deja_non_recopiable():
    # nom annoté absent du texte d'origine : ce n'est pas une perte due au bruit
    original = {**recu(0), "texte": TEXTE.replace("ES TEH", "ES-TEH")}
    copie = {"id": "train-000-b", "texte": original["texte"] + "\n", "bruit": {"mots": {}}}
    gardees, ecartees = copies_appariees([copie], {"train-000": original})
    assert ecartees == 0 and len(gardees) == 1


# assemblage


def test_construire_jeux_memes_textes_cibles_differentes():
    recus = [recu(i) for i in range(30)]
    etiquettes = [etiquette(i) for i in range(30)]
    # le professeur se trompe sur le total d'un reçu : seule sa variante change
    etiquettes[0]["extraction"]["total"] = "20,000"
    synthetiques = [recu(i, "synthetique") for i in range(10)]
    bruites = [{**r, "id": f"{r['id']}-b"} for r in synthetiques]
    distillation, reference, bilan = construire_jeux(
        recus, etiquettes, synthetiques, bruites, 4, 0, FORTS
    )
    assert [e["texte"] for e in distillation] == [e["texte"] for e in reference]
    # seules les cibles du reçu train-000 (et de sa copie bruitée) diffèrent
    differents = {d["id"] for d, r in zip(distillation, reference, strict=True) if d != r}
    assert "train-000" in differents and differents <= {"train-000", "train-000-b"}
    sources = effectifs(distillation)
    assert sources["reel"] == 30 and sources["synthetique"] == 4
    assert sources["synthetique_bruite"] == 6
    assert distillation[-10:] == reference[-10:]
    assert bilan["filtrage"]["gardees"] == 30
    assert all(ExtractionBrute.model_validate_json(e["cible"]) for e in distillation)
